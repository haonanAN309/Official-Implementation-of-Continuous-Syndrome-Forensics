# encoding: utf-8
"""Phase 3 training: two-stage syndrome-guided semantic reconstruction (RNet) for CNN and ViT-B families."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import time

import lpips
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from models.HidingUNet import UnetGenerator
from models.transformer import DinoSyndromeLocalizer, ReconstructionTransformer
from phase1 import G_Network, H_Network, MLP_Network, weights_init
from phase2 import LNet, back_project_syndrome
from protocol import (
    DISTORTION_NAMES,
    PROTOCOL,
    apply_distortion,
    isolated_seed,
    localization_input,
    sample_distortion_batch,
    seed_everything,
    tamper_batch,
)


class ImageDataset(Dataset):
    def __init__(self, directory):
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}
        self.paths = sorted(
            p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions
        )
        if not self.paths:
            raise ValueError(f"No images found in {directory}")
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def freeze(model):
    model.eval()
    model.requires_grad_(False)
    return model


def reconstruct(images_atk, mask, syndrome_target, H, RNet1, RNet2, residual_scale=0.1):
    """Two-stage realization of Eq. (7); pixels outside predicted mask are strictly preserved."""
    images_masked = images_atk * (1.0 - mask)
    hallucinated = RNet1(torch.cat((images_masked, mask), dim=1))
    coarse = images_masked + hallucinated * mask
    hint = back_project_syndrome(H(coarse) - syndrome_target, H)
    delta = residual_scale * RNet2(torch.cat((coarse, hint), dim=1))
    replacement = (coarse + delta).clamp(0.0, 1.0)
    reconstructed = images_atk * (1.0 - mask) + replacement * mask
    return reconstructed, coarse, hint


def reconstruction_losses(reconstructed, reference, syndrome_target, H, perceptual, lpips_weight=0.5):
    """Eq. (8): full-frame visual fidelity (MSE + LPIPS) plus continuous syndrome consistency MSE."""
    pixel = F.mse_loss(reconstructed, reference)
    perceptual_loss = perceptual(2.0 * reconstructed - 1.0, 2.0 * reference - 1.0).mean()
    visual = pixel + lpips_weight * perceptual_loss
    syndrome = F.mse_loss(H(reconstructed), syndrome_target)
    return visual, syndrome, pixel, perceptual_loss


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(data, path):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


def atomic_torch_save(data, path):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def worker_seed(_worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def resolve_frozen_paths(opt):
    paths = {}
    base = Path(opt.phase1_dir) if opt.phase1_dir else None
    for name in ("Enc", "MLP", "H", "G"):
        explicit = getattr(opt, name)
        path = Path(explicit) if explicit else (base / f"best_{name}.pth" if base else None)
        if path is None or not path.is_file():
            raise FileNotFoundError(
                f"Phase 3 requires {name} checkpoint (pass --phase1_dir or --{name}): {path}"
            )
        paths[name] = path.resolve()
    lnet_path = Path(opt.LNet).resolve()
    if not lnet_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 LNet checkpoint: {lnet_path}")
    paths["LNet"] = lnet_path
    return paths


def build_rnet_pair(model_family, num_downs=7):
    if model_family == "cnn":
        r1 = UnetGenerator(4, 3, num_downs, output_function=torch.nn.Sigmoid)
        r2 = UnetGenerator(6, 3, num_downs, output_function=torch.nn.Tanh)
        r1.apply(weights_init)
        r2.apply(weights_init)
        return r1, r2
    if model_family == "vitb":
        return (
            ReconstructionTransformer(4, torch.nn.Sigmoid),
            ReconstructionTransformer(6, torch.nn.Tanh),
        )
    raise ValueError(f"Unknown model family: {model_family}")


def run_epoch(loader, models, perceptual, opt, epoch, training, optimizer=None):
    Enc, MLP, H, G, LNet_model, RNet1, RNet2 = models
    for frozen_mod in (Enc, MLP, H, G, LNet_model, perceptual):
        freeze(frozen_mod)
    RNet1.train(training)
    RNet2.train(training)
    keys = ("visual", "syndrome", "pixel_mse", "lpips", "objective")
    totals = dict.fromkeys(keys, 0.0)
    count = 0
    limit = opt.max_train_batches if training else opt.max_val_batches
    context = nullcontext() if training else isolated_seed(opt.validation_seed)

    with context, torch.set_grad_enabled(training):
        for index, images in enumerate(loader):
            if limit > 0 and index >= limit:
                break
            images = images.to(opt.device)
            batch = images.shape[0]
            with torch.no_grad():
                message = torch.randint(0, 2, (batch, opt.message_length), device=images.device).float()
                watermarked = Enc(torch.cat((images, MLP(message)), dim=1))
                tampered, _ = tamper_batch(watermarked)
                target = G(message)

            if training and opt.distortion_sampling == "sample":
                conditions = ("MixedPerSample",)
            else:
                conditions = (random.choice(DISTORTION_NAMES),) if training else DISTORTION_NAMES

            for distortion in conditions:
                with torch.no_grad():
                    if distortion == "MixedPerSample":
                        attacked, _ = sample_distortion_batch(tampered, training=True)
                    else:
                        attacked = apply_distortion(tampered, distortion, training=training)
                    prior = back_project_syndrome(H(attacked) - target, H)
                    probability = torch.sigmoid(LNet_model(localization_input(attacked, prior)))
                    mask = (probability >= opt.mask_threshold).to(attacked.dtype)

                reconstructed, _, _ = reconstruct(
                    attacked, mask, target, H, RNet1, RNet2, opt.residual_scale
                )
                visual, syndrome, pixel, perceptual_val = reconstruction_losses(
                    reconstructed, watermarked, target, H, perceptual, opt.lpips_weight
                )
                objective = opt.lambda_vis * visual + opt.lambda_syn * syndrome
                if not torch.isfinite(objective):
                    raise FloatingPointError(
                        f"Non-finite Phase 3 objective at epoch {epoch}, batch {index}"
                    )
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    objective.backward()
                    if opt.model == "vitb" and opt.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            list(RNet1.parameters()) + list(RNet2.parameters()), opt.grad_clip
                        )
                    optimizer.step()

                for name, value in (
                    ("visual", visual),
                    ("syndrome", syndrome),
                    ("pixel_mse", pixel),
                    ("lpips", perceptual_val),
                    ("objective", objective),
                ):
                    totals[name] += value.item() * batch
                count += batch
                if training and opt.logFrequency > 0 and index % opt.logFrequency == 0:
                    print(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "batch": index,
                                "split": "train",
                                "loss": objective.item(),
                                "visual": visual.item(),
                                "syndrome": syndrome.item(),
                            }
                        ),
                        flush=True,
                    )
    if count == 0:
        raise ValueError("No batches evaluated")
    return {name: value / count for name, value in totals.items()}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "vitb"), default="cnn")
    parser.add_argument("--datasets", default="./datasets/sd_synthetic", help="Dataset root containing train/ and val/")
    parser.add_argument("--train_dir", default="")
    parser.add_argument("--val_dir", default="")
    parser.add_argument("--checkpoint_dir", default="./output_phase3")
    parser.add_argument("--phase1_dir", default="", help="Directory containing Phase 1 best_*.pth checkpoints")
    for name in ("Enc", "MLP", "H", "G"):
        parser.add_argument(f"--{name}", default="", help=f"Path to Phase 1 {name} checkpoint")
    parser.add_argument("--LNet", required=True, help="Path to trained Phase 2 best_LNet.pth checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--validation_seed", type=int, default=2345)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batchSize", "--batch_size", type=int, default=16, dest="batchSize")
    parser.add_argument("--niter", "--epochs", type=int, default=100, dest="niter")
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_downs", type=int, default=7)
    parser.add_argument("--message_length", type=int, default=128)
    parser.add_argument("--lambda_vis", "--lambda_fidelity", type=float, default=100.0, dest="lambda_vis")
    parser.add_argument("--lambda_syn", type=float, default=10000.0)
    parser.add_argument("--lpips_weight", type=float, default=0.5)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--residual_scale", type=float, default=0.1)
    parser.add_argument("--distortion_sampling", choices=("batch", "sample"), default="sample")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--logFrequency", type=int, default=10)
    return parser


def main(argv=None):
    opt = build_parser().parse_args(argv)
    if not 0.0 < opt.mask_threshold < 1.0:
        raise ValueError("--mask_threshold must lie strictly between 0 and 1")
    seed_everything(opt.seed)
    out = Path(opt.checkpoint_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    train_dir = (Path(opt.train_dir) if opt.train_dir else Path(opt.datasets) / "train").resolve()
    val_dir = (Path(opt.val_dir) if opt.val_dir else Path(opt.datasets) / "val").resolve()
    if train_dir == val_dir:
        raise ValueError("Training and validation directories must differ")

    train_data, val_data = ImageDataset(train_dir), ImageDataset(val_dir)
    loader_generator = torch.Generator().manual_seed(opt.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=opt.batchSize,
        shuffle=True,
        num_workers=opt.workers,
        worker_init_fn=worker_seed,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=opt.batchSize,
        shuffle=False,
        num_workers=opt.workers,
        worker_init_fn=worker_seed,
    )

    frozen_paths = resolve_frozen_paths(opt)
    frozen_files = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in frozen_paths.items()
    }
    lnet_manifest_path = frozen_paths["LNet"].parent / "best_manifest.json"
    if lnet_manifest_path.is_file():
        lnet_manifest = json.loads(lnet_manifest_path.read_text())
        if "model" in lnet_manifest and lnet_manifest["model"] != opt.model:
            raise ValueError(
                f"LNet checkpoint model ({lnet_manifest['model']}) does not match --model {opt.model}"
            )
        for name in ("Enc", "MLP", "H", "G"):
            if lnet_manifest.get("phase1", {}).get(name, {}).get("sha256") not in (
                None,
                frozen_files[name]["sha256"],
            ):
                raise ValueError(f"LNet and Phase 3 use different Phase 1 {name} checkpoints")

    Enc = UnetGenerator(4, 3, opt.num_downs, output_function=torch.nn.Sigmoid).to(opt.device)
    MLP = MLP_Network(opt.message_length).to(opt.device)
    H = H_Network().to(opt.device)
    G = G_Network(opt.message_length).to(opt.device)
    LNet_model = (
        LNet().to(opt.device)
        if opt.model == "cnn"
        else DinoSyndromeLocalizer(load_pretrained=False).to(opt.device)
    )
    for name, module in (
        ("Enc", Enc),
        ("MLP", MLP),
        ("H", H),
        ("G", G),
        ("LNet", LNet_model),
    ):
        module.load_state_dict(
            torch.load(frozen_paths[name], map_location="cpu", weights_only=True), strict=True
        )
        freeze(module)

    RNet1, RNet2 = (m.to(opt.device) for m in build_rnet_pair(opt.model, opt.num_downs))
    perceptual = freeze(lpips.LPIPS(net="vgg", verbose=False).to(opt.device))
    optimizer = optim.Adam(
        list(RNet1.parameters()) + list(RNet2.parameters()),
        lr=opt.lr,
        betas=(opt.beta1, 0.999),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=8
    )

    models = (Enc, MLP, H, G, LNet_model, RNet1, RNet2)
    best_score = float("inf")
    for epoch in range(opt.niter):
        started = time.time()
        train_metrics = run_epoch(train_loader, models, perceptual, opt, epoch, True, optimizer)
        val_metrics = run_epoch(val_loader, models, perceptual, opt, epoch, False)
        score = val_metrics["objective"]
        scheduler.step(score)
        improved = score < best_score
        if improved:
            best_score = score
            s1 = {k: v.detach().cpu() for k, v in RNet1.state_dict().items()}
            s2 = {k: v.detach().cpu() for k, v in RNet2.state_dict().items()}
            atomic_torch_save(s1, out / "best_RNet1.pth")
            atomic_torch_save(s2, out / "best_RNet2.pth")
            atomic_json(
                {
                    "model": opt.model,
                    "epoch": epoch,
                    "validation": val_metrics,
                    "frozen_checkpoints": frozen_files,
                    "protocol": PROTOCOL,
                    "pair": {
                        name: {
                            "path": str(out / f"{name}.pth"),
                            "sha256": sha256_file(out / f"{name}.pth"),
                        }
                        for name in ("best_RNet1", "best_RNet2")
                    },
                },
                out / "best_manifest.json",
            )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "model": opt.model,
                    "train": train_metrics,
                    "val": val_metrics,
                    "selected_best": improved,
                    "seconds": round(time.time() - started, 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
