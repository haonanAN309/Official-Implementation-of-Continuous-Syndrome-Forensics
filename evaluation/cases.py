"""Dataset loading, watermark message seeding, and post-processing distortions."""

import hashlib
import math
import random
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

DISTORTION_NAMES = ("Identity", "GaussianBlur", "GaussianNoise", "JPEG", "PatchRemove")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_for(seed, digest, kind):
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{digest}:{kind}".encode()).digest()[:8], "little"
    ) % (2**31)


def list_images(root):
    return sorted(
        p
        for p in Path(root).iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
    )


def image_tensor(image):
    return transforms.ToTensor()(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))


def load_inputs(root, kind, limit=0):
    paths = list_images(root)
    if limit > 0:
        paths = paths[:limit]
    records = []
    for path in paths:
        with Image.open(path) as image:
            if kind == "deepfake":
                width, height = image.size
                if width % height or width // height not in (4, 5):
                    raise ValueError(f"Expected four/five square panels: {path} {image.size}")
                original = image_tensor(image.crop((0, 0, height, height)))
                mask_pil = image.crop((2 * height, 0, 3 * height, height)).convert("L")
                mask = (
                    transforms.ToTensor()(mask_pil.resize((256, 256), Image.Resampling.NEAREST))
                    > 0.5
                )
                material = image_tensor(image.crop((3 * height, 0, 4 * height, height)))
                if not mask.any() or mask.all():
                    raise ValueError(f"Invalid deepfake mask: {path}")
            else:
                original = image_tensor(image)
                mask, material = None, None
        digest = sha(path)
        records.append(
            {
                "path": str(path),
                "file_sha256": digest,
                "resized_rgb_sha256": hashlib.sha256(original.numpy().tobytes()).hexdigest(),
                "image": original,
                "mask": mask,
                "material": material,
            }
        )
    if not records:
        raise ValueError(f"No images in {root}")
    return records


@torch.no_grad()
def embed(records, models, seed, batch_size, device):
    for record in records:
        generator = torch.Generator().manual_seed(
            seed_for(seed, record["file_sha256"], "message")
        )
        record["message"] = torch.randint(0, 2, (128,), generator=generator).float()
    for offset in range(0, len(records), batch_size):
        chunk = records[offset : offset + batch_size]
        images = torch.stack([r["image"] for r in chunk]).to(device)
        messages = torch.stack([r["message"] for r in chunk]).to(device)
        watermarked = models["Enc"](torch.cat((images, models["MLP"](messages)), 1)).cpu()
        for record, value in zip(chunk, watermarked):
            record["watermarked"] = value


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextmanager
def isolated_seed(seed):
    state = get_rng_state()
    seed_everything(seed)
    try:
        yield
    finally:
        set_rng_state(state)


def real_jpeg(images, quality=40, training=False):
    arrays = (
        (images.detach().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255)
        .round()
        .astype(np.uint8)
    )
    decoded = []
    for arr in arrays:
        with BytesIO() as buffer:
            Image.fromarray(arr).save(buffer, format="JPEG", quality=int(quality), subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as image:
                decoded.append(np.asarray(image.convert("RGB")).copy())
    encoded = torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2).to(images) / 255
    return encoded + (images - images.detach()) if training else encoded


def apply_distortion(images, name, training=False):
    aliases = {
        "None": "Identity",
        "No Distortion": "Identity",
        "Gaussian Blur": "GaussianBlur",
        "Gaussian Noise": "GaussianNoise",
        "Patch Remove": "PatchRemove",
    }
    name = aliases.get(name, name)
    if name == "Identity":
        return images
    if name == "GaussianNoise":
        return (images + 0.05 * torch.randn_like(images)).clamp(0, 1)
    if name == "GaussianBlur":
        axis = torch.arange(-2, 3, dtype=images.dtype, device=images.device)
        kernel = torch.exp(-axis.square() / 2)
        kernel /= kernel.sum()
        kernel = torch.outer(kernel, kernel).expand(images.shape[1], 1, 5, 5)
        return F.conv2d(
            F.pad(images, (2, 2, 2, 2), mode="reflect"), kernel, groups=images.shape[1]
        ).clamp(0, 1)
    if name == "JPEG":
        return real_jpeg(images, quality=40, training=training)
    if name == "PatchRemove":
        result = images.clone()
        height, width = images.shape[-2:]
        patch = min(16, max(1, height // 8), max(1, width // 8))
        positions = [
            (y, x)
            for y in range(0, height - patch + 1, patch)
            for x in range(0, width - patch + 1, patch)
        ]
        lower = math.ceil(0.1 * height * width / patch**2)
        upper = min(len(positions), math.floor(0.2 * height * width / patch**2))
        if lower > upper:
            raise ValueError("Image too small for the declared patch removal area")
        for i in range(images.shape[0]):
            count = random.randint(lower, upper)
            for y, x in random.sample(positions, count):
                result[i, :, y : y + patch, x : x + patch] = 0
        return result
    raise ValueError(f"Unknown distortion {name!r}; expected one of {DISTORTION_NAMES}")


def localization_input(attacked, f_syn):
    magnitude = f_syn.abs()
    return torch.cat((attacked, magnitude, magnitude.square()), dim=1)


def make_cases(records, kind, seed, ops):
    """Build test cases for natural manipulations (splicing, copy-move, clean) or deepfake panels."""
    cases = []
    for index, record in enumerate(records):
        host = record["watermarked"].unsqueeze(0)
        common = {
            "kind": kind,
            "index": index,
            "path": record["path"],
            "file_sha256": record["file_sha256"],
        }
        cases.append(
            {
                **common,
                "attack": "clean",
                "tampered": host[0],
                "mask": torch.zeros_like(host[0, :1]),
                "donor_index": None,
            }
        )
        if kind == "deepfake":
            mask = record["mask"].float()
            cases.append(
                {
                    **common,
                    "attack": "deepfake",
                    "tampered": host[0] * (1 - mask) + record["material"] * mask,
                    "mask": mask,
                    "donor_index": None,
                }
            )
            continue
        for attack in ("splicing", "copy-move"):
            case_seed = seed_for(seed, record["file_sha256"], f"eval:{attack}:rect:large")
            rng = np.random.default_rng(case_seed)
            target_area = float(rng.uniform(0.1, 0.5))
            donor_index = None
            source = None
            if attack == "splicing":
                if len(records) < 2:
                    raise ValueError("Splicing evaluation requires at least 2 distinct images")
                donor_index = (index + 1) % len(records)
                while records[donor_index]["resized_rgb_sha256"] == record["resized_rgb_sha256"]:
                    donor_index = (donor_index + 1) % len(records)
                    if donor_index == index:
                        raise ValueError("Need at least two distinct images for splicing")
                source = records[donor_index]["watermarked"].unsqueeze(0)
            tampered, mask, _ = ops.tamper_batch(
                host,
                mode=attack,
                geometry="rect",
                area_mode="large",
                seed=case_seed,
                sources=source,
                donor_indices=[donor_index] if attack == "splicing" else None,
                target_areas=[target_area],
            )
            cases.append(
                {
                    **common,
                    "attack": attack,
                    "tampered": tampered[0],
                    "mask": mask[0],
                    "donor_index": donor_index,
                }
            )
    return cases
