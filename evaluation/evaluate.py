"""Quantitative evaluation of SyndromeMark (CNN and ViT-B) across manipulations and distortions."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cases as ev
import forensics as api
import lpips
import numpy as np
import tamper_ops as ops
import torch
from syndromemark import load_family


def ranks(score, gt):
    order = np.argsort(score)[::-1]
    s = score[order]
    end = np.r_[np.flatnonzero(s[1:] != s[:-1]), s.size - 1]
    tp = np.cumsum(gt[order], dtype=np.int64)[end]
    fp = end + 1 - tp
    dt = np.diff(tp, prepend=0)
    df = np.diff(fp, prepend=0)
    auc = np.sum(df * (2 * tp - dt)) / (2.0 * tp[-1] * fp[-1])
    ap = np.sum(dt * (tp / (end + 1))) / tp[-1]
    return float(auc), float(ap)


def psnr(mse):
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def avg(x):
    return x.flatten(1).mean(1)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["attack"], row["condition"])].append(row)
    metrics = (
        "f1",
        "auc",
        "average_precision",
        "ownership_ber",
        "ownership_sre",
        "reconstruction_psnr",
        "lpips",
        "syndrome_mse_before",
        "syndrome_mse_after",
        "clean_image_false_positive",
    )
    summary = []
    for (attack, condition), items in sorted(grouped.items()):
        entry = {"attack": attack, "condition": condition, "n": len(items)}
        for key in metrics:
            vals = [r[key] for r in items if r[key] is not None]
            entry[key] = float(np.mean(vals)) if vals else None
        summary.append(entry)
    return summary


@torch.no_grad()
def execute(args):
    ev.seed_everything(args.seed)
    dest = args.output
    dest.mkdir(exist_ok=False, parents=True)
    nets = load_family(args.weights, args.device, args.model, args.inventory)
    loc, H = nets["LNet"], nets["H"]
    pair = (nets["RNet1"], nets["RNet2"])
    perc = lpips.LPIPS(net="vgg", verbose=False).to(args.device).eval().requires_grad_(False)

    records = ev.load_inputs(args.images, args.kind, limit=args.max_images)
    ev.embed(records, nets, args.seed, args.batch_size, args.device)
    wm_psnr = [float(psnr((r["image"] - r["watermarked"]).square().mean())) for r in records]
    cases = ev.make_cases(records, args.kind, args.seed, ops)
    conditions = [args.condition] if args.condition else list(ev.DISTORTION_NAMES)

    rows = []
    for cond in conditions:
        for start in range(0, len(cases), args.batch_size):
            block = cases[start : start + args.batch_size]
            imgs = []
            for c in block:
                with ev.isolated_seed(ev.seed_for(args.seed, c["file_sha256"], "distortion:" + cond)):
                    imgs.append(ev.apply_distortion(c["tampered"].unsqueeze(0), cond)[0])
            ref_cpu = torch.stack([records[c["index"]]["watermarked"] for c in block])
            msg_cpu = torch.stack([records[c["index"]]["message"] for c in block])
            gt_cpu = torch.stack([c["mask"] for c in block]).float()
            inp = torch.stack(imgs)
            x, ref, msg, gt = (v.to(args.device) for v in [inp, ref_cpu, msg_cpu, gt_cpu])

            target = nets["G"](msg)
            err = H(x) - target
            prior = api.back_project_syndrome(err, H)
            prob = loc(ev.localization_input(x, prior)).float().sigmoid()
            mask = (prob >= args.threshold).float()
            rec, _, _ = api.reconstruct(x, mask, target, H, pair[0], pair[1], 0.1)
            if not torch.equal((rec - x) * (1 - mask), torch.zeros_like(rec)):
                raise AssertionError("Reconstruction modified pixels outside predicted mask")

            ber = ((nets["Dec"](x) > 0).float() != msg).float().mean(1)
            loss = (rec - ref).square()
            tp = (gt * mask).flatten(1).sum(1)
            gtcount = gt.flatten(1).sum(1)
            predcount = mask.flatten(1).sum(1)
            div = gtcount + predcount
            f1 = torch.where(div > 0, 2 * tp / div.clamp_min(1), torch.ones_like(div))

            vals = {
                "f1": f1,
                "ownership_ber": ber,
                "ownership_sre": (ber < 0.15).float(),
                "reconstruction_psnr": psnr(avg(loss)),
                "lpips": perc(rec, ref, normalize=True).flatten(),
                "syndrome_mse_before": avg(err.square()),
                "syndrome_mse_after": avg((H(rec) - target).square()),
                "fp": predcount - tp,
            }
            nums = torch.stack(list(vals.values()), dim=1).cpu().numpy()
            scores = prob.flatten(1).cpu().numpy()

            for j, c in enumerate(block):
                metric_map = dict(zip(vals, map(float, nums[j])))
                gtvec = gt_cpu[j].numpy().ravel()
                row = {
                    "index": c["index"],
                    "source": Path(c["path"]).name,
                    "attack": c["attack"],
                    "condition": cond,
                    "protected_psnr": wm_psnr[c["index"]],
                    "f1": metric_map["f1"],
                    "auc": None,
                    "average_precision": None,
                    "ownership_ber": metric_map["ownership_ber"],
                    "ownership_sre": metric_map["ownership_sre"],
                    "reconstruction_psnr": metric_map["reconstruction_psnr"],
                    "lpips": metric_map["lpips"],
                    "syndrome_mse_before": metric_map["syndrome_mse_before"],
                    "syndrome_mse_after": metric_map["syndrome_mse_after"],
                    "clean_image_false_positive": int(metric_map["fp"] > 0)
                    if c["attack"] == "clean"
                    else None,
                }
                if c["attack"] != "clean":
                    row["auc"], row["average_precision"] = ranks(scores[j], gtvec)
                rows.append(row)

    with (dest / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {len(rows)} evaluation records to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "vitb"], required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Directory containing best_*.pth")
    parser.add_argument(
        "--inventory",
        type=Path,
        default=None,
        help="Optional JSON checkpoint inventory with bytes and sha256",
    )
    parser.add_argument("--images", type=Path, required=True, help="Directory of test images")
    parser.add_argument(
        "--kind",
        choices=["natural", "deepfake"],
        default="natural",
        help="natural: evaluate splicing, copy-move, and clean; deepfake: 4/5-panel deepfake composites",
    )
    parser.add_argument("--condition", choices=ev.DISTORTION_NAMES, default=None)
    parser.add_argument("--max_images", type=int, default=0, help="0 evaluates all images in --images")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    execute(parser.parse_args())
