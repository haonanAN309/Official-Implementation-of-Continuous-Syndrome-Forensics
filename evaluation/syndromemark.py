"""Inference and single-image forensic demo for SyndromeMark CNN and ViT-B families."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from embedding import Decoder, G_Network, H_Network, MLP_Network, UnetGenerator
from forensics import (
    DinoSyndromeLocalizer,
    LNet,
    ReconstructionTransformer,
    back_project_syndrome,
    reconstruct,
)
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_pil_image, to_tensor


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_family(directory, device, model, inventory_path=None):
    """Load the 8-component checkpoint family, optionally verifying against a SHA-256 inventory."""
    if model not in ("cnn", "vitb"):
        raise ValueError(model)
    cnn = model == "cnn"
    directory = Path(directory)
    inventory = json.loads(Path(inventory_path).read_text()) if inventory_path else None
    components = {
        "Enc": UnetGenerator(4, 3, 7, output_function=nn.Sigmoid),
        "Dec": Decoder(128),
        "G": G_Network(128),
        "MLP": MLP_Network(128),
        "H": H_Network(),
        "LNet": LNet() if cnn else DinoSyndromeLocalizer(),
        "RNet1": UnetGenerator(4, 3, 7, output_function=nn.Sigmoid)
        if cnn
        else ReconstructionTransformer(4, nn.Sigmoid),
        "RNet2": UnetGenerator(6, 3, 7, output_function=nn.Tanh)
        if cnn
        else ReconstructionTransformer(6, nn.Tanh),
    }
    for name, net in components.items():
        path = directory / f"best_{name}.pth"
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")
        if inventory is not None:
            info = inventory[path.name]
            if path.stat().st_size != info["bytes"] or file_digest(path) != info["sha256"]:
                raise ValueError(f"Checkpoint mismatch for {name}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        net.eval().requires_grad_(False).to(device)
        del state
    return components


@torch.no_grad()
def protect(models, rgb, message):
    return models["Enc"](torch.cat([rgb, models["MLP"](message)], dim=1))


@torch.no_grad()
def analyze(models, suspect, registered_message):
    """Run ownership verification, localization, and semantic reconstruction on a protected image."""
    target = models["G"](registered_message)
    err = models["H"](suspect) - target
    prior = back_project_syndrome(err, models["H"]).abs()
    inputs = torch.cat((suspect, prior, prior.square()), dim=1)
    prob = models["LNet"](inputs).float().sigmoid()
    mask = (prob >= 0.5).float()
    reconstructed, _, _ = reconstruct(
        suspect, mask, target, models["H"], models["RNet1"], models["RNet2"]
    )
    bits = (models["Dec"](suspect) > 0).float()
    ber = (bits != registered_message).float().mean(dim=1)
    return {
        "probability": prob,
        "mask": mask,
        "reconstruction": reconstructed,
        "ber": ber,
        "verified": ber < 0.15,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["cnn", "vitb"], required=True)
    p.add_argument("--weights", type=Path, required=True, help="Directory containing best_*.pth")
    p.add_argument(
        "--inventory",
        type=Path,
        default=None,
        help="Optional JSON checkpoint inventory with bytes and sha256",
    )
    p.add_argument("--image", type=Path, required=True, help="Input RGB image for a copy-move demo")
    p.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261108)
    if a.output.exists():
        p.error("Output directory already exists")
    models = load_family(a.weights, a.device, a.model, a.inventory)
    with Image.open(a.image) as im:
        image = to_tensor(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))[None].to(
            a.device
        )
    rng = torch.Generator().manual_seed(20261108)
    msg = torch.randint(0, 2, (1, 128), generator=rng).float().to(a.device)
    wm = protect(models, image, msg)
    suspect = wm.clone()
    suspect[:, :, 132:228, 132:228] = wm[:, :, 16:112, 16:112]
    gt = torch.zeros_like(wm[:, :1])
    gt[:, :, 132:228, 132:228] = 1
    result = analyze(models, suspect, msg)
    mask = result["mask"]
    outside = ((result["reconstruction"] - suspect) * (1 - mask)).abs().max()
    if outside.item() != 0:
        raise ValueError("Reconstruction changed pixels outside predicted support")
    report = {
        "model": a.model,
        "ber": result["ber"].item(),
        "verified": result["verified"].item(),
        "f1": (2 * (gt * mask).sum() / (gt.sum() + mask.sum()).clamp_min(1)).item(),
        "outside_mask_max_change": outside.item(),
    }
    a.output.mkdir(parents=True)
    for k, v in dict(protected=wm, simulated=suspect, ground_truth=gt, **result).items():
        if v.ndim == 4:
            to_pil_image(v[0].cpu().clamp(0, 1)).save(a.output / (k + ".png"))
    (a.output / "demo.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
