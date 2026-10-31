#!/usr/bin/env python3
"""PSNR / SSIM / LPIPS of a rendered split against its ground truth.

Reads <model-path>/<split>/ours_<iteration>/{renders,gt}/ and writes results.json and
per_view.json to <model-path>/<split>/. With --fisheye-circle, the metrics are computed
inside the centered circle of diameter 0.8 * min(H, W) (the region seen by the pinhole
training cameras) and written to results_fisheye_circle.json / per_view_fisheye_circle.json.
"""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as tf
from tqdm import tqdm

from lpipsPyTorch import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim

CIRCLE_RADIUS_RATIO = 0.4


def resolve_method_dir(split_dir: Path, iteration: int) -> Path:
    if iteration >= 0:
        method_dir = split_dir / f"ours_{iteration}"
        if not method_dir.is_dir():
            raise FileNotFoundError(f"iteration directory not found: {method_dir}")
        return method_dir
    candidates = [(int(p.name.removeprefix("ours_")), p) for p in split_dir.glob("ours_*")
                  if p.is_dir() and p.name.removeprefix("ours_").isdigit()]
    if not candidates:
        raise FileNotFoundError(f"no ours_<iteration> directory under {split_dir}")
    return max(candidates)[1]


def load_image_batch(directory: Path, names, device):
    images = []
    for name in names:
        with Image.open(directory / name) as image:
            images.append(tf.to_tensor(image.convert("RGB")))
    return torch.stack(images).to(device)


def circle_mask(height, width, device):
    y = torch.arange(height, device=device).view(height, 1)
    x = torch.arange(width, device=device).view(1, width)
    radius = min(width, height) * CIRCLE_RADIUS_RATIO
    mask = (x - width // 2).square() + (y - height // 2).square() <= radius ** 2
    return mask.float().view(1, 1, height, width)


def masked_psnr(render, gt, mask):
    denominator = mask.sum(dim=(1, 2, 3)) * render.shape[1]
    mse = ((render - gt).square() * mask).sum(dim=(1, 2, 3)) / denominator.clamp_min(1)
    return 20 * torch.log10(1.0 / torch.sqrt(mse.float()))


def lpips_per_image(model, render, gt, mask=None):
    """Per-image LPIPS; with a mask, each layer's distance map is averaged over the masked area only."""
    total = 0
    for render_feature, gt_feature, linear in zip(model.net(render), model.net(gt), model.lin):
        score_map = linear((render_feature - gt_feature).square())
        if mask is None:
            total = total + score_map.mean(dim=(2, 3)).squeeze(1)
        else:
            layer_mask = F.interpolate(mask, size=score_map.shape[-2:], mode="area")
            weighted = (score_map * layer_mask).sum(dim=(2, 3)).squeeze(1)
            total = total + weighted / layer_mask.sum(dim=(2, 3)).squeeze(1).clamp_min(1e-8)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--split", default="test", help="Rendered split folder, e.g. test, test_fisheye, test_dof, test_rolling_shutter.")
    parser.add_argument("--iteration", default=-1, type=int, help="Rendered iteration; -1 uses the latest.")
    parser.add_argument("--fisheye-circle", action="store_true", help="Evaluate only inside the fisheye circle.")
    parser.add_argument("--batch-size", default=16, type=int)
    args = parser.parse_args()

    split_dir = args.model_path.resolve() / args.split
    method_dir = resolve_method_dir(split_dir, args.iteration)
    renders_dir, gt_dir = method_dir / "renders", method_dir / "gt"
    names = sorted(p.name for p in renders_dir.glob("*.png"))
    if not names:
        raise RuntimeError(f"no PNG renders found under {renders_dir}")
    missing = [name for name in names if not (gt_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} renders have no matching GT in {gt_dir}, e.g. {missing[0]}")

    device = torch.device("cuda")
    lpips_models = {net: LPIPS(net, "0.1").to(device).eval() for net in ("alex", "vgg")}
    values = {"PSNR": [], "SSIM": [], "LPIPS-alex": [], "LPIPS-vgg": []}
    region = "fisheye circle" if args.fisheye_circle else "full frame"
    print(f"Evaluating {len(names)} images in {method_dir} ({region})")

    with torch.inference_mode():
        for offset in tqdm(range(0, len(names), args.batch_size), desc="Metric evaluation"):
            batch = names[offset:offset + args.batch_size]
            render = load_image_batch(renders_dir, batch, device)
            gt = load_image_batch(gt_dir, batch, device)
            mask = None
            if args.fisheye_circle:
                mask = circle_mask(render.shape[-2], render.shape[-1], device)
                batch_mask = mask.expand(render.shape[0], -1, -1, -1)
                values["PSNR"] += masked_psnr(render, gt, batch_mask).flatten().tolist()
                values["SSIM"] += ssim(render, gt, size_average=False, mask=batch_mask).flatten().tolist()
            else:
                values["PSNR"] += psnr(render, gt).flatten().tolist()
                values["SSIM"] += ssim(render, gt, size_average=False).flatten().tolist()
            for net, model in lpips_models.items():
                values[f"LPIPS-{net}"] += lpips_per_image(model, render, gt, mask).tolist()

    mean = {name: float(torch.tensor(v, dtype=torch.float64).mean()) for name, v in values.items()}
    suffix = "_fisheye_circle" if args.fisheye_circle else ""
    with open(split_dir / f"results{suffix}.json", "w") as f:
        json.dump({method_dir.name: mean}, f, indent=2)
    with open(split_dir / f"per_view{suffix}.json", "w") as f:
        json.dump({method_dir.name: {name: dict(zip(names, v)) for name, v in values.items()}}, f, indent=2)
    for name, value in mean.items():
        print(f"{name}: {value:.4f}")
    print(f"Saved {split_dir / f'results{suffix}.json'}")


if __name__ == "__main__":
    main()
