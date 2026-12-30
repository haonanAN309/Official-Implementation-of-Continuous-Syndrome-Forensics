# encoding: utf-8
"""Phase 2 training: syndrome-driven localization network (LNet) for CNN and ViT-B families."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from models.HidingUNet import UnetGenerator
from models.transformer import DinoSyndromeLocalizer
from phase1 import G_Network, H_Network, MLP_Network
from protocol import (
    DISTORTION_NAMES,
    PROTOCOL,
    apply_distortion,
    isolated_seed,
    localization_input,
    random_distortion,
    sample_distortion_batch,
    seed_everything,
    tamper_batch,
)


class LNet(nn.Module):
    """CNN localization network operating on 9-channel [I_atk, |f_syn|, |f_syn|^2] inputs."""

    def __init__(self, input_nc=9, output_nc=1):
        super().__init__()
        self.backbone = UnetGenerator(
            input_nc=input_nc, output_nc=output_nc, num_downs=5, output_function=nn.Identity
        )

    def forward(self, concat_input):
        return self.backbone(concat_input)


class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.smooth = 1.0

    def forward(self, pred, target):
        pred = pred.flatten(1)
        target = target.flatten(1)
        intersection = (pred * target).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum(dim=1) + target.sum(dim=1) + self.smooth
        )
        return (1.0 - dice).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce_loss)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_loss = alpha_t * (1.0 - pt) ** self.gamma * bce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def back_project_syndrome(syndrome, H_net):
    H_module = H_net.module if isinstance(H_net, nn.DataParallel) else H_net
    weight = H_module.get_weight()
    return F.conv_transpose2d(syndrome, weight, stride=2, padding=0)


class ImageDataset(Dataset):
    def __init__(self, directory):
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}
        self.paths = sorted(
            p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in extensions
        )
        if not self.paths:
            raise ValueError(f"No images found in {directory}")
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def resolve_phase1_paths(opt):
    paths = {}
    base = Path(opt.phase1_dir) if opt.phase1_dir else None
    for name in ("Enc", "G", "MLP", "H"):
        explicit = getattr(opt, name)
        path = Path(explicit) if explicit else (base / f"best_{name}.pth" if base else None)
        if path is None or not path.is_file():
            raise FileNotFoundError(
                f"Phase 2 requires {name} checkpoint (pass --phase1_dir or --{name}): {path}"
            )
        paths[name] = path.resolve()
    dec_explicit = opt.Dec
    dec_path = Path(dec_explicit) if dec_explicit else (base / "best_Dec.pth" if base else None)
    if dec_path is not None and dec_path.is_file():
        paths["Dec"] = dec_path.resolve()
    return paths


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "vitb"), default="cnn")
    parser.add_argument(
        "--dinov2_pretrained",
        default="",
        help="Path to dinov2_vitb14_pretrain.pth when initializing --model vitb from scratch",
    )
    parser.add_argument("--datasets", default="./datasets/sd_synthetic", help="Dataset root containing train/ and val/")
    parser.add_argument("--train_dir", default="")
    parser.add_argument("--val_dir", default="")
    parser.add_argument("--checkpoint_dir", default="./output_phase2")
    parser.add_argument("--phase1_dir", default="", help="Directory containing Phase 1 best_*.pth checkpoints")
    for name in ("Enc", "G", "MLP", "H", "Dec"):
        parser.add_argument(f"--{name}", default="", help=f"Path to Phase 1 {name} checkpoint")
    parser.add_argument("--LNet", default="", help="Optional LNet checkpoint for warm start")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batchSize", "--batch_size", type=int, default=16, dest="batchSize")
    parser.add_argument("--niter", "--epochs", type=int, default=100, dest="niter")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate (head LR for vitb)")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="DINOv2 backbone LR when --model vitb")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay when --model vitb")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--message_length", type=int, default=128)
    parser.add_argument("--num_downs", type=int, default=7)
    parser.add_argument("--lambda_dice", type=float, default=1.0)
    parser.add_argument("--lambda_focal", type=float, default=1.0)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--distortion_sampling", choices=("batch", "sample"), default="sample")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--logFrequency", type=int, default=10)
    return parser


def main(argv=None):
    opt = build_parser().parse_args(argv)
    seed_everything(opt.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if opt.device == "auto" else opt.device
    )
    train_dir = Path(opt.train_dir) if opt.train_dir else Path(opt.datasets) / "train"
    val_dir = Path(opt.val_dir) if opt.val_dir else Path(opt.datasets) / "val"
    train_data = ImageDataset(train_dir)
    val_data = ImageDataset(val_dir)
    if {p.resolve() for p in train_data.paths} & {p.resolve() for p in val_data.paths}:
        raise ValueError("Training and validation image paths overlap")

    out = Path(opt.checkpoint_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shuffle_rng = torch.Generator().manual_seed(opt.seed + 17)
    train_loader = DataLoader(
        train_data,
        batch_size=opt.batchSize,
        shuffle=True,
        num_workers=opt.workers,
        pin_memory=device.type == "cuda",
        generator=shuffle_rng,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=opt.batchSize,
        shuffle=False,
        num_workers=opt.workers,
        pin_memory=device.type == "cuda",
    )

    p1_paths = resolve_phase1_paths(opt)
    frozen = {
        "Enc": UnetGenerator(4, 3, opt.num_downs, output_function=nn.Sigmoid),
        "G": G_Network(opt.message_length),
        "MLP": MLP_Network(opt.message_length),
        "H": H_Network(),
    }
    dependencies = {}
    for name, module in frozen.items():
        module.load_state_dict(torch.load(p1_paths[name], map_location="cpu", weights_only=True), strict=True)
        module.to(device).requires_grad_(False).eval()
        dependencies[name] = {"path": str(p1_paths[name]), "sha256": sha256_file(p1_paths[name])}
    if "Dec" in p1_paths:
        dependencies["Dec"] = {"path": str(p1_paths["Dec"]), "sha256": sha256_file(p1_paths["Dec"])}

    if opt.model == "cnn":
        model = LNet().to(device)
        if opt.LNet:
            model.load_state_dict(torch.load(opt.LNet, map_location="cpu", weights_only=True), strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    else:
        load_dinov2 = bool(opt.dinov2_pretrained) and not bool(opt.LNet)
        model = DinoSyndromeLocalizer(
            pretrained_path=opt.dinov2_pretrained or None,
            load_pretrained=load_dinov2,
        ).to(device)
        if opt.LNet:
            model.load_state_dict(torch.load(opt.LNet, map_location="cpu", weights_only=True), strict=True)
        backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": head_params, "lr": opt.lr},
                {"params": backbone_params, "lr": opt.backbone_lr},
            ],
            weight_decay=opt.weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=8
    )
    dice = DiceLoss()
    focal = FocalLoss()

    def step_batch(images, distortion=None, cached=None):
        with torch.no_grad():
            if cached is None:
                messages = torch.randint(0, 2, (len(images), opt.message_length), device=device).float()
                watermarked = frozen["Enc"](torch.cat((images, frozen["MLP"](messages)), dim=1))
                tampered, gt = tamper_batch(watermarked)
            else:
                tampered, gt, messages, watermarked = cached
            if distortion is None:
                if opt.distortion_sampling == "sample":
                    attacked, _ = sample_distortion_batch(tampered)
                else:
                    attacked, _ = random_distortion(tampered)
            else:
                attacked = apply_distortion(tampered, distortion)
            residual = frozen["H"](attacked) - frozen["G"](messages)
            hint = back_project_syndrome(residual, frozen["H"])
            inputs = localization_input(attacked, hint)
        logits = model(inputs)
        probabilities = logits.sigmoid()
        ld = opt.lambda_dice * dice(probabilities, gt)
        lf = opt.lambda_focal * focal(logits, gt)
        loss = ld + lf
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Phase 2 loss")
        with torch.no_grad():
            pred = probabilities >= opt.mask_threshold
            target = gt.bool()
            tp = (pred & target).flatten(1).sum(1).float()
            denom = pred.flatten(1).sum(1) + target.flatten(1).sum(1)
            f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.ones_like(tp)).mean()
        return (
            loss,
            {"loss": loss.item(), "dice": ld.item(), "focal": lf.item(), "f1": f1.item()},
            (tampered, gt, messages, watermarked),
        )

    best_val = float("inf")
    for epoch in range(opt.niter):
        started = time.time()
        model.train()
        train_sums = {"count": 0, "loss": 0.0, "dice": 0.0, "focal": 0.0, "f1": 0.0}
        for i, images in enumerate(train_loader):
            if opt.max_train_batches > 0 and i >= opt.max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            loss, metrics, _ = step_batch(images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if opt.model == "vitb" and opt.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip)
            optimizer.step()
            train_sums["count"] += len(images)
            for k in ("loss", "dice", "focal", "f1"):
                train_sums[k] += metrics[k] * len(images)
            if opt.logFrequency > 0 and i % opt.logFrequency == 0:
                print(json.dumps({"epoch": epoch, "batch": i, "split": "train", **metrics}), flush=True)

        model.eval()
        val_sums = {"count": 0, "loss": 0.0, "dice": 0.0, "focal": 0.0, "f1": 0.0}
        with isolated_seed(opt.seed + 100000), torch.no_grad():
            for i, images in enumerate(val_loader):
                if opt.max_val_batches > 0 and i >= opt.max_val_batches:
                    break
                images = images.to(device, non_blocking=True)
                cache = None
                for cond in DISTORTION_NAMES:
                    _, metrics, cache = step_batch(images, cond, cache)
                    val_sums["count"] += len(images)
                    for k in ("loss", "dice", "focal", "f1"):
                        val_sums[k] += metrics[k] * len(images)

        train_avg = {k: train_sums[k] / train_sums["count"] for k in ("loss", "dice", "focal", "f1")}
        val_avg = {k: val_sums[k] / val_sums["count"] for k in ("loss", "dice", "focal", "f1")}
        scheduler.step(val_avg["loss"])
        improved = val_avg["loss"] < best_val
        if improved:
            best_val = val_avg["loss"]
            atomic_save(model.state_dict(), out / "best_LNet.pth")
            write_json(
                {
                    "model": opt.model,
                    "selected_epoch": epoch,
                    "best_val_loss": best_val,
                    "mask_threshold": opt.mask_threshold,
                    "output_contract": "raw logits; apply sigmoid once for probability",
                    "phase1": dependencies,
                    "protocol": PROTOCOL,
                    "checkpoint": str(out / "best_LNet.pth"),
                    "checkpoint_sha256": sha256_file(out / "best_LNet.pth"),
                },
                out / "best_manifest.json",
            )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "model": opt.model,
                    "train": train_avg,
                    "val": val_avg,
                    "selected_best": improved,
                    "seconds": round(time.time() - started, 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
