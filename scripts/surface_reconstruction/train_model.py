# SPDX-License-Identifier: GPL-3.0-only
"""Trains the per pixel network (b, g, r, x, y) -> gradient angles on simulated or real ball presses.

Output (``--model_dir``): ``nnmodel.pth`` (best validation error, loadable by ``gs_sdk``'s ``Reconstructor``),
``training.json`` and ``training_curve.png``. Does not need Isaac Sim.

Datasets are folders of ``collect_data.py`` (simulation) or of ``calibrate_real_sensor.py`` (real sensor; also
labeled ``gs_sdk`` folders). Several can be combined. Pixels of the undeformed gel are labeled with the gradients of
each dataset's rest gel (zero for a flat gel and for real data).

Real folders get a ``train_test_split.json``; samples added later are assigned without moving the existing ones. The
test samples are not used here (see ``compare_models.py``), part of the training samples serves as validation.

Usage:
    python train_model.py --dataset_dir outputs/surface_reconstruction/dataset
    python train_model.py --dataset_dir CALIB_DIR --model_dir CALIB_DIR/model
"""

from __future__ import annotations

import argparse
import csv
import json
import numpy as np
import torch
from pathlib import Path

import cv2
from common import (
    DEFAULT_ROOT,
    BGRXYMLPNet,
    CameraModel,
    annotate_circle,
    gradients_from_height,
    image_features,
)


def load_split(dataset_dir: Path, sample_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Features (N, 5) and gradient angles (N, 2) of all labeled pixels of the samples."""
    features, targets = [], []
    for sample_id in sample_ids:
        image = cv2.imread(str(dataset_dir / "raw" / "images" / f"{sample_id}.png"))
        if image is None:
            raise FileNotFoundError(f"Missing image of sample {sample_id} in {dataset_dir}")
        label = np.load(dataset_dir / "annotated" / "labels" / f"{sample_id}.npz")
        features.append(image_features(image)[label["mask"]])
        targets.append(label["gxy_angles"])
    return np.concatenate(features), np.concatenate(targets)


def load_real_samples(
    dataset_dir: Path, sample_ids: list[str], mm_per_pixel: float | None, margin_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Features (N, 5) and gradient angles (N, 2) inside the contact circles of real ball presses."""
    with open(dataset_dir / "catalog.csv", newline="") as f:
        diameters = {row["experiment_reldir"]: float(row["diameter(mm)"]) for row in csv.DictReader(f)}
    features, targets = [np.zeros((0, 5), np.float32)], [np.zeros((0, 2), np.float32)]
    for sample_id in sample_ids:
        image = cv2.imread(str(dataset_dir / sample_id / "gelsight.png"))
        if image is None:
            raise FileNotFoundError(f"Missing image of sample {sample_id} in {dataset_dir}")
        label = np.load(dataset_dir / sample_id / "label.npz")
        scale = float(label["mm_per_pixel"]) if "mm_per_pixel" in label else mm_per_pixel
        if scale is None:
            raise ValueError(f"The label of {sample_id} has no mm_per_pixel, pass --mm_per_pixel.")
        gt = annotate_circle(
            image.shape[:2], label["center"], float(label["radius"]), diameters[sample_id], scale, margin_px
        )
        if not gt["valid"]:
            print(f"[train] skipping {sample_id}: contact circle larger than the ball")
        features.append(image_features(image)[gt["mask"]])
        targets.append(np.arctan(gt["gradients"][gt["mask"]]).astype(np.float32))
    return np.concatenate(features), np.concatenate(targets)


def real_split(rng: np.random.Generator, dataset_dir: Path, test_fraction: float) -> dict[str, list[str]]:
    """Train/test split of a real calibration folder, created or extended in ``train_test_split.json``."""
    with open(dataset_dir / "catalog.csv", newline="") as f:
        ids = [row["experiment_reldir"] for row in csv.DictReader(f)]
    ids = [i for i in ids if (dataset_dir / i / "label.npz").is_file()]
    path = dataset_dir / "train_test_split.json"
    old = json.loads(path.read_text()) if path.is_file() else {"train": [], "test": []}
    split = {name: [i for i in old[name] if i in ids] for name in ("train", "test")}
    new = [i for i in rng.permutation(ids).tolist() if i not in split["train"] + split["test"]]
    num_test = min(max(int(round(test_fraction * len(ids))) - len(split["test"]), 0), len(new))
    split["test"] += new[:num_test]
    split["train"] += new[num_test:]
    path.write_text(json.dumps(split, indent=2))
    return split


def add_background(
    rng: np.random.Generator, dataset_dir: Path, features: np.ndarray, targets: np.ndarray, fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Appends pixels of the no-contact image, ``fraction`` times the number of contact pixels."""
    raw = dataset_dir / "raw"
    if raw.is_dir():
        cam = CameraModel(**json.loads((raw / "meta.json").read_text())["camera"])
        bg = image_features(cv2.imread(str(raw / "background.png"))).reshape(-1, 5)
        angles = np.arctan(gradients_from_height(cam, np.load(raw / "rest_height.npy"))).reshape(-1, 2)
    else:
        bg = image_features(cv2.imread(str(dataset_dir / "background.png"))).reshape(-1, 5)
        angles = np.zeros((len(bg), 2), np.float32)
    num = int(fraction * len(features))
    idx = rng.choice(len(bg), num, replace=num > len(bg))
    return np.concatenate([features, bg[idx]]), np.concatenate([targets, angles[idx].astype(np.float32)])


@torch.no_grad()
def mean_abs_error(net, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1 << 18) -> float:
    net.eval()
    total = sum(
        (net(x[i : i + batch_size]) - y[i : i + batch_size]).abs().sum().item() for i in range(0, len(x), batch_size)
    )
    return total / y.numel()


def main():
    parser = argparse.ArgumentParser(description="Train the surface gradient network on simulated data.")
    parser.add_argument("--dataset_dir", type=str, nargs="+", default=[f"{DEFAULT_ROOT}/dataset"])
    parser.add_argument("--model_dir", type=str, default=f"{DEFAULT_ROOT}/model")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--background_fraction", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_fraction", type=float, default=0.2, help="real data: held out for compare_models.py")
    parser.add_argument("--val_fraction", type=float, default=0.15, help="real data: part of the training samples")
    parser.add_argument("--label_margin_px", type=float, default=2.0, help="real data: shrink the contact circles")
    parser.add_argument("--mm_per_pixel", type=float, help="real data without mm_per_pixel in the labels (gs_sdk)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    parts = {"train": [], "val": []}
    for dataset_dir in map(Path, args.dataset_dir):
        real = (dataset_dir / "catalog.csv").is_file()
        if real:
            split = real_split(np.random.default_rng(args.seed), dataset_dir, args.test_fraction)
            if len(split["train"]) < 2:
                parser.error(f"{dataset_dir} needs at least 2 training samples.")
            num_val = max(1, int(round(args.val_fraction * len(split["train"]))))
            split = {"train": split["train"][num_val:], "val": split["train"][:num_val]}
        else:
            split = json.loads((dataset_dir / "annotated" / "split.json").read_text())
        for name in parts:
            if real:
                features, targets = load_real_samples(dataset_dir, split[name], args.mm_per_pixel, args.label_margin_px)
            else:
                features, targets = load_split(dataset_dir, split[name])
            parts[name].append(add_background(rng, dataset_dir, features, targets, args.background_fraction))
            print(f"[train] {dataset_dir} {name}: {len(split[name])} images, {len(parts[name][-1][0])} pixels")
    data = {
        name: tuple(torch.from_numpy(np.concatenate(arrays)).float().to(args.device) for arrays in zip(*values))
        for name, values in parts.items()
    }
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    naive = (y_val - y_train.mean(0)).abs().mean().item()
    print(f"[train] naive MAE (predict the mean): {naive:.4f} rad")

    net = BGRXYMLPNet().to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps_per_epoch = int(np.ceil(len(x_train) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1
    )

    history = {"train_mae": [], "val_mae": [], "naive_mae": naive}
    best = float("inf")
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(len(x_train), device=args.device)
        total = torch.zeros((), device=args.device)
        for i in range(0, len(x_train), args.batch_size):
            idx = perm[i : i + args.batch_size]
            loss = torch.nn.functional.l1_loss(net(x_train[idx]), y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.detach() * len(idx)
        history["train_mae"].append(total.item() / len(x_train))
        history["val_mae"].append(mean_abs_error(net, x_val, y_val))
        if history["val_mae"][-1] < best:
            best = history["val_mae"][-1]
            torch.save(net.state_dict(), model_dir / "nnmodel.pth")
        print(
            f"[train] epoch {epoch + 1}/{args.epochs}: train MAE {history['train_mae'][-1]:.4f} rad,"
            f" val MAE {history['val_mae'][-1]:.4f} rad",
            flush=True,
        )

    history["best_val_mae"] = best
    history["args"] = vars(args)
    (model_dir / "training.json").write_text(json.dumps(history, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    plt.plot(history["train_mae"], label="train")
    plt.plot(history["val_mae"], label="validation")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("gradient angle MAE (rad)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(model_dir / "training_curve.png", dpi=120)
    print(f"[train] DONE: best val MAE {best:.4f} rad, model saved to {(model_dir / 'nnmodel.pth').resolve()}")


if __name__ == "__main__":
    main()
