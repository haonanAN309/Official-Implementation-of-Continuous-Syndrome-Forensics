# encoding: utf-8
"""Phase 1 training: joint Enc, MLP, Dec, and semi-orthogonal H optimization with frozen G."""

import argparse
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
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrizations as parametrizations
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.HidingUNet import UnetGenerator
from protocol import (
    DISTORTION_NAMES,
    apply_distortion,
    isolated_seed,
    sample_distortion_batch,
    seed_everything,
)


class H_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(12, 8, bias=False)
        parametrizations.orthogonal(self.linear, "weight")

    def forward(self, x):
        w = self.linear.weight.view(8, 3, 2, 2)
        return F.conv2d(x, w, stride=2, padding=0)

    def get_weight(self):
        return self.linear.weight.view(8, 3, 2, 2)


class G_Network(nn.Module):
    def __init__(self, message_length=128):
        super().__init__()
        self.fc = nn.Linear(message_length, 128 * 4 * 4)

        def make_block(in_c, out_c):
            return nn.ModuleDict(
                {
                    "main": nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1),
                    "shortcut_conv": nn.Conv2d(in_c, out_c, kernel_size=1),
                }
            )

        self.block1 = make_block(128, 64)
        self.block2 = make_block(64, 32)
        self.block3 = make_block(32, 16)
        self.block4 = make_block(16, 16)
        self.block5 = make_block(16, 16)
        self.final_proj = nn.Conv2d(16, 8, kernel_size=3, padding=1)

    def forward(self, m):
        x = self.fc(m).view(-1, 128, 4, 4)

        def run_block(x, block):
            main = block["main"](x)
            shortcut = block["shortcut_conv"](F.interpolate(x, scale_factor=2))
            return F.relu(main + shortcut)

        x = run_block(x, self.block1)
        x = run_block(x, self.block2)
        x = run_block(x, self.block3)
        x = run_block(x, self.block4)
        x = run_block(x, self.block5)
        return self.final_proj(x) * 0.1


class MLP_Network(nn.Module):
    def __init__(self, message_length=128):
        super().__init__()
        self.fc = nn.Linear(message_length, 128 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
        )

    def forward(self, m):
        return self.deconv(self.fc(m).view(-1, 128, 4, 4))


class Decoder(nn.Module):
    def __init__(self, message_length=128):
        super().__init__()

        def make_res_block(channels):
            return nn.Sequential(
                nn.Conv2d(channels, channels, 3, 1, 1),
                nn.BatchNorm2d(channels),
                nn.ReLU(True),
                nn.Conv2d(channels, channels, 3, 1, 1),
                nn.BatchNorm2d(channels),
            )

        class ResBlock(nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.block = make_res_block(channels)
                self.relu = nn.ReLU(True)

            def forward(self, x):
                return self.relu(x + self.block(x))

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            ResBlock(64),
            ResBlock(64),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            ResBlock(128),
            ResBlock(128),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            ResBlock(256),
            ResBlock(256),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.linear = nn.Linear(256, message_length)

    def forward(self, x):
        feat = self.net(x)
        return self.linear(feat.view(feat.size(0), -1))


def weights_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def get_state_dict(model):
    return (model.module if isinstance(model, nn.DataParallel) else model).state_dict()


class ImageDataset(Dataset):
    def __init__(self, directory, limit=0):
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm"}
        self.paths = sorted(
            p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions
        )
        if not self.paths:
            raise ValueError(f"No images found in {directory}")
        if limit > len(self.paths):
            raise ValueError(f"{directory}: requested {limit} images, found {len(self.paths)}")
        if limit > 0:
            self.paths = self.paths[:limit]
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def adjust_loss_weights(epoch, total_epochs, targets=(100.0, 1.0, 10000.0), warmup_fidelity=1.0):
    target_fid, target_wm, target_syn = targets
    if epoch < total_epochs * 0.3:
        return warmup_fidelity, max(100.0, target_wm), min(1.0, target_syn)
    if epoch < total_epochs * 0.7:
        progress = (epoch / total_epochs - 0.3) / 0.4
        return tuple(
            start + progress * (end - start)
            for start, end in zip(
                (warmup_fidelity, max(100.0, target_wm), min(1.0, target_syn)), targets
            )
        )
    return targets


def h_orthogonality_error(model):
    matrix = (model.module if isinstance(model, nn.DataParallel) else model).linear.weight
    identity = torch.eye(matrix.size(0), dtype=matrix.dtype, device=matrix.device)
    return (matrix @ matrix.T - identity).abs().max().item()


def run_epoch(models, loader, perceptual, args, device, epoch, optimizer=None):
    training = optimizer is not None
    for name, model in models.items():
        model.train(training and name != "G")
    sums = {name: 0.0 for name in ("mse", "lpips", "wm_bce", "syn_mse", "ber", "psnr", "loss")}
    count = 0
    limits = args.max_train_batches if training else args.max_val_batches
    target_weights = (args.lambda_fidelity, args.lambda_wm, args.lambda_syn)
    weights = (
        adjust_loss_weights(epoch, args.niter, target_weights, args.warmup_fidelity)
        if training and args.loss_schedule == "curriculum"
        else target_weights
    )
    start_time = time.time()
    with torch.set_grad_enabled(training):
        for batch_index, images in enumerate(loader):
            if limits > 0 and batch_index >= limits:
                break
            images = images.to(device)
            batch_size = images.size(0)
            message = torch.randint(0, 2, (batch_size, args.message_length), device=device).float()
            if training:
                optimizer.zero_grad(set_to_none=True)
            wm = models["Enc"](torch.cat((images, models["MLP"](message)), dim=1))
            mse = F.mse_loss(wm, images)
            perceptual_loss = perceptual(wm, images, normalize=True).mean()
            with torch.no_grad():
                target = models["G"](message)
            syndrome = F.mse_loss(models["H"](wm), target)
            if training and args.distortion_sampling == "sample":
                attacked, names = sample_distortion_batch(wm, training=True)
                logits = models["Dec"](attacked)
                wm_bce = F.binary_cross_entropy_with_logits(logits, message)
                ber = ((logits > 0).float() != message).float().mean()
            else:
                names = [random.choice(DISTORTION_NAMES)] if training else DISTORTION_NAMES
                bce_values, ber_values = [], []
                for name in names:
                    attacked = apply_distortion(wm, name, training=training)
                    logits = models["Dec"](attacked)
                    bce_values.append(F.binary_cross_entropy_with_logits(logits, message))
                    ber_values.append(((logits > 0).float() != message).float().mean())
                wm_bce = torch.stack(bce_values).mean()
                ber = torch.stack(ber_values).mean()

            loss = (
                weights[0] * mse
                + args.lambda_perceptual * perceptual_loss
                + weights[1] * wm_bce
                + weights[2] * syndrome
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch}, batch={batch_index}")
            if training:
                loss.backward()
                optimizer.step()
            psnr = (
                -10
                * torch.log10((wm.detach() - images).square().flatten(1).mean(1).clamp_min(1e-12))
            ).mean()
            for key, value in zip(
                sums, (mse, perceptual_loss, wm_bce, syndrome, ber, psnr, loss)
            ):
                sums[key] += value.detach().item() * batch_size
            count += batch_size
            if training and args.logFrequency > 0 and batch_index % args.logFrequency == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": batch_index,
                            "loss": loss.item(),
                            "ber": ber.item(),
                        }
                    ),
                    flush=True,
                )
    if count == 0:
        raise RuntimeError("No batches were processed.")
    result = {key: value / count for key, value in sums.items()}
    result.update(
        count=count,
        seconds=time.time() - start_time,
        loss_weights=list(weights),
        h_orthogonality_max_error=h_orthogonality_error(models["H"]),
    )
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="./datasets/sd_synthetic", help="Dataset root containing train/ and val/")
    parser.add_argument("--train_dir", default="")
    parser.add_argument("--val_dir", default="")
    parser.add_argument("--checkpoint_dir", default="./output_phase1")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batchSize", "--batch_size", type=int, default=16, dest="batchSize")
    parser.add_argument("--niter", "--epochs", type=int, default=100, dest="niter")
    parser.add_argument("--train_limit", type=int, default=0, help="0 uses all training images")
    parser.add_argument("--val_limit", type=int, default=0, help="0 uses all validation images")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_val_batches", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--lambda_fidelity", type=float, default=100.0)
    parser.add_argument("--lambda_perceptual", type=float, default=0.1)
    parser.add_argument("--lambda_wm", type=float, default=1.0)
    parser.add_argument("--lambda_syn", type=float, default=10000.0)
    parser.add_argument("--loss_schedule", choices=("fixed", "curriculum"), default="curriculum")
    parser.add_argument("--warmup_fidelity", type=float, default=1.0)
    parser.add_argument("--distortion_sampling", choices=("batch", "sample"), default="sample")
    parser.add_argument("--message_length", type=int, default=128)
    parser.add_argument("--num_downs", type=int, default=7)
    parser.add_argument("--logFrequency", type=int, default=10)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.niter < 1 or args.batchSize < 1 or args.message_length != 128:
        raise ValueError("niter and batchSize must be positive; message_length must be 128.")
    seed_everything(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    output = Path(args.checkpoint_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    train_dir = Path(args.train_dir) if args.train_dir else Path(args.datasets) / "train"
    val_dir = Path(args.val_dir) if args.val_dir else Path(args.datasets) / "val"
    train_data = ImageDataset(train_dir, args.train_limit)
    val_data = ImageDataset(val_dir, args.val_limit)

    train_generator = torch.Generator().manual_seed(args.seed)
    validation_generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batchSize,
        shuffle=True,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        generator=train_generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batchSize,
        shuffle=False,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        generator=validation_generator,
        drop_last=False,
    )

    models = {
        "Enc": UnetGenerator(4, 3, args.num_downs, output_function=nn.Sigmoid),
        "Dec": Decoder(args.message_length),
        "G": G_Network(args.message_length),
        "MLP": MLP_Network(args.message_length),
        "H": H_Network(),
    }
    for name, model in models.items():
        if name != "H":
            model.apply(weights_init)
        model.to(device)
    models["G"].requires_grad_(False).eval()

    parameters = [p for name, model in models.items() if name != "G" for p in model.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=args.lr, betas=(args.beta1, 0.999))
    perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)

    best_loss = float("inf")
    frozen_g = {k: v.detach().cpu().clone() for k, v in models["G"].state_dict().items()}
    for epoch in range(args.niter):
        training = run_epoch(models, train_loader, perceptual, args, device, epoch, optimizer)
        with isolated_seed(args.seed + 100000):
            validation_generator.manual_seed(args.seed + 1)
            validation = run_epoch(models, val_loader, perceptual, args, device, epoch)
        if validation["h_orthogonality_max_error"] > 1e-4:
            raise AssertionError("H lost row orthogonality.")
        if any(
            not torch.equal(v.detach().cpu(), frozen_g[k])
            for k, v in models["G"].state_dict().items()
        ):
            raise AssertionError("Frozen G changed during Phase 1 training.")

        improved = validation["loss"] < best_loss
        if improved:
            best_loss = validation["loss"]
            for name, model in models.items():
                atomic_save(get_state_dict(model), output / f"best_{name}.pth")
            best_manifest = {
                "epoch": epoch,
                "validation": validation,
                "paths": {name: str(output / f"best_{name}.pth") for name in models},
                "sha256": {name: sha256_file(output / f"best_{name}.pth") for name in models},
            }
            (output / "best_manifest.json").write_text(json.dumps(best_manifest, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": training["loss"],
                    "val_loss": validation["loss"],
                    "val_ber": validation["ber"],
                    "val_psnr": validation["psnr"],
                    "selected_best": improved,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
