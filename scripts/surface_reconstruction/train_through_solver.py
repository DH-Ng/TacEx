# SPDX-License-Identifier: GPL-3.0-only
"""Trains the reconstruction through the surface solver, on the error of the reconstructed surface.

``train_model.py`` fits gradients pixel by pixel. Here whole images are integrated by a differentiable version of the
pipeline used afterwards (background correction, no-contact mask, Poisson solver, zero level), and the loss compares
the surface with the ball. Real calibration folders and sim datasets can be used and combined.

``--outside`` sets what the surface should be around the contact circle:

- ``zero`` (default): the untouched gel. The result is the object's shape and size, without the widening by the
  deformed gel; heights are relative to the untouched gel at the contact outline. ``--architecture context`` is needed
  for this to work well.
- ``no_rim``: anything not above the untouched gel. Only the shape inside the contact is fitted (any offset).
- ``free``: no constraint.

The training data only contains balls. In simulation, models trained with ``zero`` improved on balls but were worse
than the starting model on other shapes. Always check other shapes (``evaluate_model.py`` in simulation, or real
objects of known size).

Output (``--model_dir``): ``nnmodel.pth`` (best validation surface error), ``training.json``. ``--architecture mlp``
saves the same format as ``train_model.py``; ``context`` models are only loadable by ``common.load_model``.

Usage:
    python train_model.py --dataset_dir CALIB_DIR --model_dir CALIB_DIR/model
    python train_through_solver.py --dataset_dir CALIB_DIR --init_model CALIB_DIR/model/nnmodel.pth \\
        --model_dir CALIB_DIR/model_solver
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from torch.nn import functional as F
from types import SimpleNamespace

from common import (
    DEFAULT_ROOT,
    BGRXYMLPNet,
    ContextNet,
    PoissonSolver,
    gradients_from_height,
    image_features,
    load_model,
    no_contact_mask,
    save_model,
)
from compare_models import METRICS, compute_metrics, load_real, load_sim, make_predictor, read_image
from train_model import real_split

BORDER_PX = 12
"""Border used for the zero level, as in ``common.integrate_gradients``."""


def load_data(args: argparse.Namespace, rng: np.random.Generator) -> tuple[dict[str, list], list[dict]]:
    """Samples per split ("train", "val") and the sensors (camera, background, rest gel) they belong to."""
    samples, sensors = {"train": [], "val": []}, []
    for root in map(Path, args.dataset_dir):
        options = SimpleNamespace(split="train", margin_px=0, min_pixels=20, mm_per_pixel=args.mm_per_pixel)
        if (root / "catalog.csv").is_file():
            # the test samples are held out for compare_models.py, part of the training samples validates
            ids = real_split(np.random.default_rng(args.seed), root, args.test_fraction)["train"]
            camera, background, rest, loaded = load_real(root, options)
            val_ids = set(ids[: max(1, int(round(args.val_fraction * len(ids))))])
            parts = {
                "train": [s for s in loaded if s["id"] not in val_ids],
                "val": [s for s in loaded if s["id"] in val_ids],
            }
        else:
            parts = {}
            for name in samples:
                options.split = "train" if name == "train" else "test"
                camera, background, rest, parts[name] = load_sim(root, options)
        for name, part in parts.items():
            for sample in part:
                image = read_image(sample["image"])
                sample["bgr"] = image
                sample["sensor"] = len(sensors)
                sample["untouched"] = no_contact_mask(image, background, args.bg_threshold)
                samples[name].append(sample)
        sensors.append({"camera": camera, "background": background, "rest": rest})
        print(f"[solver] {root}: {len(parts['train'])} training, {len(parts['val'])} validation images")
    if not samples["train"] or not samples["val"]:
        raise RuntimeError("No training or validation samples.")
    if len({s["bgr"].shape for part in samples.values() for s in part}) != 1:
        raise ValueError("All datasets need images of the same size.")
    rng.shuffle(samples["train"])
    return samples, sensors


class Pipeline:
    """Network, solver and losses on batches of whole images."""

    def __init__(self, net: torch.nn.Module, sensors: list[dict], args: argparse.Namespace):
        self.net, self.args, device = net, args, args.device
        height, width = sensors[0]["background"].shape[:2]
        self.solver = PoissonSolver(height, width, device)
        self.border = torch.ones((height, width), dtype=torch.bool, device=device)
        self.border[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = False

        def stack(arrays) -> torch.Tensor:
            return torch.from_numpy(np.stack(arrays)).float().to(device)

        self.background = stack([image_features(s["background"]) for s in sensors])
        self.rest = stack([s["rest"] for s in sensors])
        self.rest_gradients = stack([gradients_from_height(s["camera"], s["rest"]) for s in sensors])
        self.pixel_mm = stack([np.array(s["camera"].pixel_size_mm) for s in sensors])

    def angles(self, features: torch.Tensor, sensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(self.net, ContextNet):
            return self.net(features, self.background[sensor][..., :3])
        return self.net(features), None

    def losses(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        """Losses (each averaged over the images of the batch)."""
        device, args = self.args.device, self.args

        def stack(key: str, dtype=torch.float32) -> torch.Tensor:
            return torch.from_numpy(np.stack([s[key] for s in batch])).to(device, dtype)

        sensor = torch.tensor([s["sensor"] for s in batch], device=device)
        features = torch.from_numpy(np.stack([image_features(s["bgr"]) for s in batch])).to(device)
        if args.noise > 0:
            features[..., :3] += args.noise / 255.0 * torch.randn_like(features[..., :3]) * self.net.training
        contact, untouched = stack("contact", torch.bool), stack("untouched", torch.bool)
        true_gradients, true_height = stack("gradients"), stack("height_mm")
        rest, rest_gradients = self.rest[sensor], self.rest_gradients[sensor]

        angles, gate = self.angles(features, sensor)
        # as in the evaluation: subtract the prediction on the background image
        unique, inverse = torch.unique(sensor, return_inverse=True)
        background_angles = self.angles(self.background[unique], unique)[0]
        bias = torch.tan(background_angles.clamp(-1.5, 1.5)) - self.rest_gradients[unique]
        gradients = torch.tan(angles.clamp(-1.5, 1.5)) - bias[inverse]
        integrated = torch.where(untouched[..., None], rest_gradients, gradients)
        pixel_mm = self.pixel_mm[sensor][:, None, None, :]
        steps = integrated * pixel_mm
        height = self.solver(steps[..., 0], steps[..., 1])
        # zero level from the untouched part of the image border
        reference = self.border & untouched
        offsets = []
        for i in range(len(batch)):
            region = reference[i] if reference[i].sum() >= 0.05 * self.border.sum() else self.border
            offsets.append((height[i] - rest[i])[region].median())
        height = height - torch.stack(offsets)[:, None, None]

        # the contact outline is uncertain: leave out a band of margin_px around it
        size = 2 * args.margin_px + 1
        grown = F.max_pool2d(contact[:, None].float(), size, 1, args.margin_px)[:, 0] > 0
        shrunk = F.max_pool2d((~contact)[:, None].float(), size, 1, args.margin_px)[:, 0] == 0
        outside = ~grown

        def mean(values: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
            weight = region.float()
            return ((values * weight).sum((1, 2)) / weight.sum((1, 2)).clamp(min=1.0)).mean()

        angle_error = (torch.atan(gradients) - torch.atan(true_gradients)).abs().mean(-1)
        error = height - true_height
        if args.outside != "zero":
            # only the shape: remove the offset inside the contact
            weight = shrunk.float()
            error = error - ((error * weight).sum((1, 2)) / weight.sum((1, 2)).clamp(min=1.0))[:, None, None]
        losses = {"gradient": mean(angle_error, shrunk), "height": mean(error.abs(), shrunk)}
        if args.outside == "zero":
            outside_angles = torch.atan(integrated) - torch.atan(rest_gradients)
            losses["gradient_outside"] = mean(outside_angles.abs().mean(-1), outside)
            losses["outside"] = mean((height - rest).abs(), outside)
            if gate is not None:
                bce = F.binary_cross_entropy_with_logits(gate, contact.float(), reduction="none")
                losses["gate"] = 0.5 * (mean(bce, shrunk) + mean(bce, outside))
        elif args.outside == "no_rim":
            # relative to the contact: rims and widening above the untouched gel
            losses["outside"] = mean(F.relu(height - rest), outside)
        return losses

    def total(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        weights = {
            "gradient": self.args.gradient_weight,
            "gradient_outside": self.args.gradient_weight,
            "height": self.args.height_weight,
            "outside": self.args.outside_weight,
            "gate": 0.1,
        }
        return sum(weights[name] * value for name, value in losses.items())


@torch.no_grad()
def validate(pipeline: Pipeline, samples: list[dict], batch_size: int) -> dict[str, float]:
    pipeline.net.eval()
    sums: dict[str, float] = {}
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        for name, value in pipeline.losses(batch).items():
            sums[name] = sums.get(name, 0.0) + value.item() * len(batch)
    return {name: value / len(samples) for name, value in sums.items()}


def surface_metrics(net: torch.nn.Module, samples: list[dict], sensors: list[dict], args) -> dict[str, float]:
    """The metrics of ``compare_models.py`` on the samples."""
    options = SimpleNamespace(device=args.device, no_bias_correction=False, no_bg_mask=False)
    options.bg_threshold = args.bg_threshold
    predictors = [make_predictor(net, s["camera"], s["background"], s["rest"], options) for s in sensors]
    rows = []
    for sample in samples:
        gradients, height = predictors[sample["sensor"]](sample["bgr"])
        margin = args.margin_px
        mask = F.max_pool2d(torch.from_numpy(~sample["contact"])[None, None].float(), 2 * margin + 1, 1, margin)
        scored = sample | {"mask": (mask[0, 0] == 0).numpy()}
        if scored["mask"].any():
            rest = sensors[sample["sensor"]]["rest"]
            rows.append(compute_metrics(scored, gradients, height, 0.4, rest, margin))
    names = [name for name in METRICS if name in rows[0]]
    return {name: float(np.nanmean([row[name] for row in rows])) for name in names}


def main():
    parser = argparse.ArgumentParser(description="Train the surface reconstruction through the Poisson solver.")
    parser.add_argument("--dataset_dir", type=str, nargs="+", default=[f"{DEFAULT_ROOT}/dataset"])
    parser.add_argument("--model_dir", type=str, default=f"{DEFAULT_ROOT}/model_solver")
    parser.add_argument("--init_model", type=str, help="model of train_model.py (recommended) or of this script")
    parser.add_argument("--architecture", choices=["context", "mlp"], default="context")
    parser.add_argument("--outside", choices=["zero", "no_rim", "free"], default="zero")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8, help="images per step")
    parser.add_argument("--lr", type=float, default=2e-3, help="context layers, or a network without --init_model")
    parser.add_argument("--base_lr", type=float, default=3e-4, help="per pixel network of --init_model")
    parser.add_argument("--gradient_weight", type=float, default=1.0, help="gradient angle error (rad)")
    parser.add_argument("--height_weight", type=float, default=2.0, help="height error in the contact (mm)")
    parser.add_argument("--outside_weight", type=float, default=2.0, help="height error outside the contact (mm)")
    parser.add_argument("--margin_px", type=int, default=3, help="ignored band around the contact outline")
    parser.add_argument("--noise", type=float, default=1.0, help="image noise added in training (8 bit levels)")
    parser.add_argument("--bg_threshold", type=float, default=8.0, help="as in compare_models.py")
    parser.add_argument("--mm_per_pixel", type=float, default=0.0634, help="real data without sensor.json")
    parser.add_argument("--test_fraction", type=float, default=0.2, help="real data: held out for compare_models.py")
    parser.add_argument("--val_fraction", type=float, default=0.15, help="real data: part of the training samples")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    samples, sensors = load_data(args, rng)

    net = ContextNet() if args.architecture == "context" else BGRXYMLPNet()
    lr_groups = [{"params": list(net.parameters()), "lr": args.lr}]
    if args.init_model:
        init = load_model(args.init_model, "cpu")
        if isinstance(init, type(net)):
            net.load_state_dict(init.state_dict())
        elif isinstance(net, ContextNet) and isinstance(init, BGRXYMLPNet):
            net.base.load_state_dict(init.state_dict())
        else:
            parser.error("--init_model has a context architecture, use --architecture context.")
        if isinstance(net, ContextNet):
            context = [p for name, p in net.named_parameters() if not name.startswith("base.")]
            lr_groups = [
                {"params": context, "lr": args.lr},
                {"params": list(net.base.parameters()), "lr": args.base_lr},
            ]
        else:
            lr_groups = [{"params": list(net.parameters()), "lr": args.base_lr}]
    net.to(args.device)
    pipeline = Pipeline(net, sensors, args)

    optimizer = torch.optim.Adam(lr_groups)
    steps = int(np.ceil(len(samples["train"]) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[group["lr"] for group in lr_groups], total_steps=args.epochs * steps, pct_start=0.1
    )

    initial = surface_metrics(net.eval(), samples["val"], sensors, args)
    history = {"args": vars(args), "epochs": []}
    # surface error: what the model is selected by
    score = lambda losses: losses["height"] + losses.get("outside", 0.0)  # noqa: E731
    best = float("inf")
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(samples["train"]))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            batch = [samples["train"][j] for j in order[i : i + args.batch_size]]
            loss = pipeline.total(pipeline.losses(batch))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
        val = validate(pipeline, samples["val"], args.batch_size)
        history["epochs"].append({"train_loss": total / len(order), "val": val})
        if score(val) < best:
            best = score(val)
            save_model(net, model_dir / "nnmodel.pth")
        print(
            f"[solver] epoch {epoch + 1}/{args.epochs}: loss {total / len(order):.4f}, val "
            + ", ".join(f"{name} {value:.4f}" for name, value in val.items()),
            flush=True,
        )

    final = surface_metrics(load_model(model_dir / "nnmodel.pth", args.device), samples["val"], sensors, args)
    history |= {"initial_metrics": initial, "best_metrics": final}
    (model_dir / "training.json").write_text(json.dumps(history, indent=2))
    print(f"\n[solver] validation metrics{'':<6}{'before':>10}{'after':>10}")
    for name, title in ((name, METRICS[name]) for name in final):
        print(f"[solver] {title:<28}{initial[name]:>10.3f}{final[name]:>10.3f}")
    print(f"[solver] DONE: model saved to {(model_dir / 'nnmodel.pth').resolve()}")


if __name__ == "__main__":
    main()
