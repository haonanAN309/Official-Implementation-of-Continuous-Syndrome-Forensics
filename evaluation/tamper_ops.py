"""Seeded, differentiable local tampering with strictly paired pixel areas.

The GT denotes the overwritten support before benign postprocessing. Shapes
are rasterized to exactly round(area * H * W) pixels (a rectangle can have one
partial boundary row). Copy-move samples a translated source without wrapping.
No global random state is consumed when an explicit seed is supplied.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

GEOMETRIES = ("rect", "ellipse", "polygon", "brush")
ATTACKS = ("splicing", "copy-move", "removal")


def sample_target_areas(count, area_mode="multiscale", seed=None):
    rng = np.random.default_rng(seed)
    if area_mode not in ("large", "small", "multiscale"):
        raise ValueError(f"Unknown area mode {area_mode}")
    values = []
    for _ in range(count):
        small = area_mode == "small" or (area_mode == "multiscale" and rng.random() < 0.5)
        values.append(
            float(np.exp(rng.uniform(math.log(0.001), math.log(0.05))))
            if small
            else float(rng.uniform(0.1, 0.5))
        )
    return values


def _item(value, index):
    return value[index] if isinstance(value, (list, tuple, np.ndarray)) else value


def _mask(height, width, target, geometry, rng):
    if not 0 < target < 0.75:
        raise ValueError("Mask target must lie in (0, .75)")
    count = max(1, min(height * width - 1, round(target * height * width)))
    # A compact support with at least one free border always admits a genuine
    # nonzero translation. Restricting a support box avoids toroidal copy-move.
    ratio = float(np.exp(rng.uniform(math.log(0.65), math.log(1.55))))
    occupancy = 0.83 if geometry == "rect" else 0.68
    box_area = min((height - 2) * (width - 2), max(count + 1, math.ceil(count / occupancy)))
    bh = min(height - 2, max(2, round(math.sqrt(box_area / ratio))))
    bw = min(width - 2, max(2, math.ceil(box_area / bh)))
    bh = min(height - 2, max(bh, math.ceil(box_area / bw)))
    if bh * bw < count:
        raise ValueError("Requested mask cannot fit the non-wrapping support")
    yy, xx = np.meshgrid(np.linspace(-1, 1, bh), np.linspace(-1, 1, bw), indexing="ij")
    if geometry == "rect":
        # Row-major raster rectangle with at most one partial boundary row.
        rh = max(1, min(bh, round(math.sqrt(count / ratio))))
        rw = min(bw, max(1, math.ceil(count / rh)))
        rh = math.ceil(count / rw)
        if rh > bh:
            rw, rh = math.ceil(count / bh), bh
        local = np.zeros((bh, bw), np.bool_)
        oy, ox = (bh - rh) // 2, (bw - rw) // 2
        rr, cc = np.divmod(np.arange(count), rw)
        local[oy + rr, ox + cc] = True
    else:
        if geometry == "ellipse":
            theta = rng.uniform(-math.pi, math.pi)
            xr, yr = (
                np.cos(theta) * xx - np.sin(theta) * yy,
                np.sin(theta) * xx + np.cos(theta) * yy,
            )
            score = xr * xr / rng.uniform(0.6, 1.2) + yr * yr / rng.uniform(0.6, 1.2)
        elif geometry == "polygon":
            # Convex irregular polygon as intersection of randomized halfplanes.
            n = int(rng.integers(4, 9))
            angles = (
                np.arange(n) * (2 * math.pi / n)
                + rng.uniform(-0.15, 0.15, n)
                + rng.uniform(0, 2 * math.pi)
            )
            score = np.maximum.reduce(
                [
                    (np.cos(a) * xx + np.sin(a) * yy) / r
                    for a, r in zip(angles, rng.uniform(0.7, 1.1, n))
                ]
            )
        elif geometry == "brush":
            n = int(rng.integers(3, 6))
            points = rng.uniform(-0.7, 0.7, (n, 2))
            points[:, 0] = np.linspace(-0.75, 0.75, n)
            if rng.random() < 0.5:
                points = points[:, ::-1]
            distances = []
            for p, q in itertools.pairwise(points):
                d = q - p
                t = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / np.dot(d, d), 0, 1)
                distances.append(
                    ((xx - p[0] - t * d[0]) ** 2 + (yy - p[1] - t * d[1]) ** 2)
                    / rng.uniform(0.7, 1.3)
                )
            score = np.minimum.reduce(distances)
        else:
            raise ValueError(f"Unknown geometry {geometry}")
        # Float tie breaking is deterministic and prevents arbitrary islands on
        # rasterized equal-distance boundaries; exact area is shared by groups.
        score = score + np.arange(bh * bw).reshape(bh, bw) * 1e-14
        local = np.zeros((bh, bw), np.bool_)
        local.flat[np.argpartition(score.ravel(), count - 1)[:count]] = True
    ys, xs = np.nonzero(local)
    local = local[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mh, mw = local.shape
    y, x = int(rng.integers(height - mh + 1)), int(rng.integers(width - mw + 1))
    result = np.zeros((height, width), np.bool_)
    result[y : y + mh, x : x + mw] = local
    if int(result.sum()) != count:
        raise AssertionError("Rasterized mask has wrong area")
    return result, (y, x, mh, mw)


def tamper_batch(
    images,
    mode=None,
    geometry="mixed",
    area_mode="multiscale",
    *,
    seed=None,
    sources=None,
    donor_indices=None,
    target_areas=None,
    clean_prob=0.0,
):
    """Return (tampered B3HW, mask B1HW, per-image metadata).

    Explicit sources must contain different donor images at matching indices;
    donor_indices are provenance labels when sources are supplied. With no
    sources, distinct in-batch donors are chosen. Supplying seed makes every
    geometry/source/mask choice independent of global RNG and execution device.
    """
    if images.ndim != 4 or images.shape[1] != 3 or min(images.shape[-2:]) < 8:
        raise ValueError("Expected nonempty Bx3xHxW, H/W >= 8")
    batch, _, height, width = images.shape
    if batch == 0 or not 0 <= clean_prob <= 1:
        raise ValueError("Invalid empty batch or clean probability")
    if sources is not None and sources.shape != images.shape:
        raise ValueError("sources must have the same shape as images")
    rng = np.random.default_rng(seed)
    areas = (
        list(target_areas)
        if target_areas is not None
        else sample_target_areas(batch, area_mode, int(rng.integers(2**63)))
    )
    if len(areas) != batch:
        raise ValueError("target_areas must have one value per image")
    values, masks, records = [], [], []
    for i in range(batch):
        selected = _item(mode, i)
        if selected is None:
            allowed = ATTACKS if batch > 1 or sources is not None else ATTACKS[1:]
            selected = str(rng.choice(allowed))
        if rng.random() < clean_prob:
            selected = "clean"
        shape = _item(geometry, i)
        if shape == "mixed":
            shape = str(rng.choice(GEOMETRIES))
        if shape not in GEOMETRIES:
            raise ValueError(f"Unknown geometry {shape}")
        if selected == "clean":
            values.append(images[i : i + 1])
            masks.append(images.new_zeros((1, 1, height, width)))
            records.append(
                {
                    "mode": "clean",
                    "geometry": shape,
                    "target_area": 0.0,
                    "actual_area": 0.0,
                    "pixels": 0,
                }
            )
            continue
        if selected not in ATTACKS:
            raise ValueError(f"Unknown attack {selected}")
        support, bbox = _mask(height, width, float(areas[i]), shape, rng)
        y, x, h, w = bbox
        mask = torch.as_tensor(support, device=images.device, dtype=images.dtype)[None, None]
        record = {
            "mode": selected,
            "geometry": shape,
            "target_area": float(areas[i]),
            "actual_area": float(support.mean()),
            "pixels": int(support.sum()),
            "target_bbox": list(bbox),
            "donor_index": None,
        }
        if selected == "splicing":
            if sources is not None:
                replacement = sources[i : i + 1]
                record["donor_index"] = (
                    int(donor_indices[i]) if donor_indices is not None else "explicit"
                )
            else:
                if batch < 2:
                    raise ValueError("Single-image splicing needs an explicit distinct donor")
                j = (i + int(rng.integers(1, batch))) % batch
                replacement = images[j : j + 1]
                record["donor_index"] = j
            if torch.equal(replacement, images[i : i + 1]):
                raise ValueError("Splicing donor is identical to host; GT would be false")
            result = images[i : i + 1] * (1 - mask) + replacement * mask
        elif selected == "copy-move":
            legal_corners = [
                (sy, sx) for sy in (0, height - h) for sx in (0, width - w) if (sy, sx) != (y, x)
            ]
            if not legal_corners:
                raise ValueError("Support cannot be translated without wrapping")
            candidates = legal_corners + [
                (int(rng.integers(height - h + 1)), int(rng.integers(width - w + 1)))
                for _ in range(8)
            ]

            # Randomly choose a displacement that is at least half the largest
            # feasible one. This avoids nearly identical one-pixel moves.
            def distance(p, y=y, x=x):
                return (p[0] - y) ** 2 + (p[1] - x) ** 2

            maximum = max(map(distance, candidates))
            candidates = [
                p for p in candidates if distance(p) >= 0.25 * maximum and distance(p) > 0
            ]
            sy, sx = candidates[int(rng.integers(len(candidates)))]
            local_mask = mask[..., y : y + h, x : x + w]
            host = images[i : i + 1]
            patch = host[..., sy : sy + h, sx : sx + w]
            result = host.clone()
            result[..., y : y + h, x : x + w] = (
                host[..., y : y + h, x : x + w] * (1 - local_mask) + patch * local_mask
            )
            record["source_bbox"] = [sy, sx, h, w]
        else:
            replacement = torch.as_tensor(
                rng.random((1, 3, height, width), dtype=np.float32),
                device=images.device,
                dtype=images.dtype,
            )
            result = images[i : i + 1] * (1 - mask) + replacement * mask
        values.append(result)
        masks.append(mask)
        records.append(record)
    return torch.cat(values), torch.cat(masks), records
