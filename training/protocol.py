"""Shared manipulation and post-processing distortion protocol for SyndromeMark training."""

from contextlib import contextmanager
from io import BytesIO
import math
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

DISTORTION_NAMES = ("Identity", "GaussianBlur", "GaussianNoise", "JPEG", "PatchRemove")
MASK_THRESHOLD = 0.5
PROTOCOL = {
    "tamper_area": [0.1, 0.5],
    "distortion_scope": "whole image after local manipulation",
    "blur": {"kernel_size": 5, "sigma": 1.0, "padding": "reflect"},
    "noise": {"std": 0.05, "clip": [0, 1]},
    "jpeg": {
        "quality": 40,
        "subsampling": 2,
        "codec": "Pillow JPEG",
        "training_gradient": "identity straight-through, forward is real codec",
    },
    "patch_remove": {
        "area": [0.1, 0.2],
        "patch_size": 16,
        "sampling": "non-overlapping grid without replacement",
        "fill": 0,
    },
    "mask_threshold": MASK_THRESHOLD,
}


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
    """Repeatable validation without changing the training RNG stream."""
    state = get_rng_state()
    seed_everything(seed)
    try:
        yield
    finally:
        set_rng_state(state)


def _rectangle(height, width, area_range):
    lo, hi = map(float, area_range)
    if not (0 < lo <= hi < 1):
        raise ValueError("Area bounds must satisfy 0 < low <= high < 1")
    total = height * width
    target = random.uniform(lo, hi) * total
    aspect = math.exp(random.uniform(math.log(0.5), math.log(2.0)))
    h = max(1, min(height, round(math.sqrt(target / aspect))))
    w = max(1, min(width, round(target / h)))
    min_pixels, max_pixels = math.ceil(lo * total), math.floor(hi * total)
    if not (min_pixels <= h * w <= max_pixels):
        candidates = [
            (hh, ww)
            for hh in range(1, height + 1)
            for ww in {
                max(1, min(width, round(target / hh))),
                max(1, min(width, math.ceil(min_pixels / hh))),
                max(1, min(width, math.floor(max_pixels / hh))),
            }
            if min_pixels <= hh * ww <= max_pixels
        ]
        if not candidates:
            if lo != hi:
                raise ValueError("No rectangular mask satisfies the area interval")
        else:
            h, w = min(
                candidates,
                key=lambda hw: abs(hw[0] * hw[1] - target) + 1e-3 * abs(hw[1] / hw[0] - aspect),
            )
    y = random.randrange(height - h + 1)
    x = random.randrange(width - w + 1)
    return y, x, h, w


def tamper_batch(images, mode=None, area_range=(0.1, 0.5), sources=None):
    """Simulate local manipulation (splicing, copy-move, or removal) and return (tampered, mask)."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected Bx3xHxW image tensor")
    batch, _, height, width = images.shape
    if sources is not None and sources.shape != images.shape:
        raise ValueError("Source and target batch shapes must match")
    allowed = ["copy-move", "removal"]
    if batch > 1 or sources is not None:
        allowed.append("splicing")
    if mode is not None and mode not in ("splicing", "copy-move", "removal"):
        raise ValueError(f"Unknown tamper mode: {mode}")
    if mode == "splicing" and batch == 1 and sources is None:
        raise ValueError("Single-image splicing requires a distinct source image")
    result = images.clone()
    mask = images.new_zeros((batch, 1, height, width))
    for i in range(batch):
        selected = mode or random.choice(allowed)
        y, x, h, w = _rectangle(height, width, area_range)
        if selected == "splicing":
            donor = (
                sources[i] if sources is not None else images[(i + random.randrange(1, batch)) % batch]
            )
            if torch.equal(donor, images[i]):
                raise ValueError("Splicing donor equals target")
            patch = donor[:, y : y + h, x : x + w]
        elif selected == "copy-move":
            sy = random.randrange(height - h + 1)
            sx = random.randrange(width - w + 1)
            if sy == y and sx == x:
                if width > w:
                    sx = (sx + 1) % (width - w + 1)
                else:
                    sy = (sy + 1) % (height - h + 1)
            patch = images[i, :, sy : sy + h, sx : sx + w].clone()
        else:
            patch = torch.rand_like(images[i, :, y : y + h, x : x + w])
        result[i, :, y : y + h, x : x + w] = patch
        mask[i, :, y : y + h, x : x + w] = 1
    return result, mask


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


def random_distortion(images, training=False):
    name = random.choice(DISTORTION_NAMES)
    return apply_distortion(images, name, training=training), name


def sample_distortion_batch(images, training=False):
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[1] != 3:
        raise ValueError("Expected a nonempty Bx3xHxW image tensor")
    names = [random.choice(DISTORTION_NAMES) for _ in range(images.shape[0])]
    attacked = torch.cat(
        [apply_distortion(images[i : i + 1], name, training=training) for i, name in enumerate(names)],
        dim=0,
    )
    return attacked, names


def localization_input(attacked, f_syn):
    """Construct Eq. (5) 9-channel localization input: I_atk || |f_syn| || |f_syn|^2."""
    magnitude = f_syn.abs()
    return torch.cat((attacked, magnitude, magnitude.square()), dim=1)
