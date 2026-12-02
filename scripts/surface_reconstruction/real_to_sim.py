# SPDX-License-Identifier: GPL-3.0-only
"""Real to sim: puts the object seen in a real tactile image into Taxim and compares sim and real.

Per image:

1. The real model reconstructs the gel surface and ``common.contact_mask`` estimates where the object touches.
2. The object for the sim is that surface inside the contact (``--shape reconstruction``), or for ball presses of a
   calibration folder the true ball inside the labeled circle (``--shape ball``, at the height of the reconstructed gel
   on the circle). Outside the contact the object is unknown and taken to be far away.
3. Taxim deforms a flat gel with this object and renders it, optionally for several deformation parameters.
4. Sim and real are compared, separately inside the contact and outside (changed pixels around it):

   - ``gel``: Taxim's deformed gel vs. the real reconstruction (mm),
   - ``image``: color change to the background, rendered vs. real (8 bit levels),
   - ``recon``: reconstruction of the rendered image by ``--sim_model`` vs. the real reconstruction (mm).

Inside the contact the gel comparison is close to zero by construction with ``--shape reconstruction``; outside tests
the deformation model. The image comparison also contains the difference between Taxim's color calibration and your
sensor. Does not need Isaac Sim.

Taxim's pixel size is set to ``--mm_per_pixel``, so that slopes are rendered correctly for the real images.

``--deform_model`` compares Taxim's deformation (``gaussian``; parameters ``--contact_scale``, ``--sigma_scale``) with
the experimental ``sheet`` (stretched sheet over the object; ``--sheet_length_mm``, ``--sheet_bending_mm``).

Output (``--output_dir``): ``metrics.csv`` (per image and parameters), ``<image>.png`` and ``<image>.npz`` (object,
sim gel, reconstructions and contact; for the best parameters).

Usage:
    # ball presses with known shape, search the deformation parameters
    python real_to_sim.py --calib_dir CALIB_DIR --shape ball --real_model CALIB_DIR/model/nnmodel.pth \\
        --contact_scale 0 0.2 0.4 --sigma_scale 0.5 1 1.5 2 \\
        --deform_model gaussian sheet --sheet_length_mm 0.5 1 2 --sheet_bending_mm 0 0.3
    # any object
    python real_to_sim.py --images a.png --background bg.png --mm_per_pixel 0.0634 --real_model nnmodel.pth \\
        --sim_model outputs/surface_reconstruction/model_full/nnmodel.pth
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import numpy as np
import sys
import tempfile
import torch
import types
from pathlib import Path

import cv2
from common import DEFAULT_ROOT, Reconstructor, contact_mask, load_model, no_contact_mask
from compare_models import flat_camera, load_real, read_image
from gel_shapes import make_calib_folder

REPOSITORY = Path(__file__).resolve().parents[2]
TAXIM_CODE = REPOSITORY / "source/tacex/tacex/simulation_approaches/gpu_taxim/sim"
TAXIM_CALIB = REPOSITORY / "source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/calibs/taxim/640x480"
FAR_MM = 10.0
"""Height of the unknown parts of the object, far above the gel."""


def load_taxim_class():
    """``TaximTorch`` loaded from its folder; importing the ``tacex`` package would require Isaac Sim."""
    package = types.ModuleType("taxim_standalone")
    package.__path__ = [str(TAXIM_CODE)]
    sys.modules[package.__name__] = package
    for name in ("calibration", "taxim_impl", "stretched_sheet", "taxim_torch"):
        full_name = f"{package.__name__}.{name}"
        spec = importlib.util.spec_from_file_location(full_name, TAXIM_CODE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package.__name__}.taxim_torch"].TaximTorch


class Simulator:
    """Taxim with a flat gel, the pixel size of the real images and the deformation ``parameters``."""

    def __init__(self, args, width: int, parameters: dict):
        calib = Path(args.taxim_calib)
        defaults = json.loads((calib / "params.json").read_text())
        simulator = dict(parameters)
        if "sigma_scale" in simulator:
            scale = simulator.pop("sigma_scale")
            sigmas = defaults["simulator"]["deform_pyramid_sigma_rel"]
            simulator["deform_pyramid_sigma_rel"] = [[scale * s for s in axis] for axis in sigmas]
        overrides = {"simulator": simulator, "sensor": {"pixmm": args.mm_per_pixel * width / defaults["sensor"]["w"]}}
        with tempfile.TemporaryDirectory(prefix="taxim_calib_") as folder:
            flat = Path(make_calib_folder(str(calib), "flat", 0.0, folder))
            self.taxim = load_taxim_class()(calib_folder=flat, params=overrides, device=args.device)
        self.with_shadow = args.with_shadow

    def __call__(self, object_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tactile image (H, W, 3; uint8 BGR) and deformed gel (H, W; mm) for an object height map (H, W; mm)."""
        height = torch.from_numpy(object_mm).float().to(self.taxim.device)[None]
        image = self.taxim.render(height, with_shadow=self.with_shadow)[0]
        with torch.no_grad():
            # Taxim has no public accessor for the deformed gel
            gel = self.taxim._TaximTorch__compute_gel_pad_deformation(height)[0][0]
        image = (image.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().flip(-1)
        return image.cpu().numpy(), gel.cpu().numpy()


def describe(parameters: dict) -> str:
    values = [f"{name}={value:g}" for name, value in parameters.items() if name != "deform_model"]
    return " ".join([parameters["deform_model"], *values])


def load_samples(args) -> tuple[np.ndarray, list[dict]]:
    """Background image and samples (name, image and for ball presses their ground truth)."""
    if args.calib_dir:
        root = Path(args.calib_dir)
        options = types.SimpleNamespace(split=args.split, margin_px=0, min_pixels=20, mm_per_pixel=args.mm_per_pixel)
        camera, background, _, samples = load_real(root, options)
        args.mm_per_pixel = camera.pixel_size_mm[0]
        for sample in samples:
            sample["name"] = sample["id"].replace("/", "_")
    else:
        background = read_image(Path(args.background))
        samples = [{"name": Path(p).stem, "image": Path(p)} for p in args.images]
    if args.max_samples and len(samples) > args.max_samples:
        keep = np.linspace(0, len(samples) - 1, args.max_samples).astype(int)
        samples = [samples[i] for i in keep]
    if not samples:
        raise RuntimeError("No usable samples (is the split empty?).")
    return background, samples


def prepare(sample: dict, real: Reconstructor, args) -> bool:
    """Adds the real reconstruction, the contact and the object for the sim to a sample."""
    image = read_image(sample["image"])
    if image.shape != real.background.shape:
        raise ValueError(f"{sample['image']} and the background have different sizes.")
    _, height = real(image)
    changed = ~no_contact_mask(image, real.background.cpu().numpy().astype(np.uint8), args.bg_threshold)
    if args.shape == "ball":
        contact = sample["contact"]
        # the labels are relative to the contact circle: place it at the height of the reconstructed gel there
        dilated = cv2.dilate(contact.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        eroded = cv2.erode(contact.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        object_mm = sample["height_mm"] + np.median(height[dilated & ~eroded])
    else:
        contact = contact_mask(height, np.zeros_like(height), changed, args.min_contact_depth_mm)
        object_mm = height
    object_mm = np.where(contact, object_mm + args.depth_offset_mm, FAR_MM).astype(np.float32)
    if not (object_mm < 0).any():
        print(f"[real2sim] skipping {sample['name']}: no contact found")
        return False
    kernel = np.ones((2 * args.margin_px + 1,) * 2, np.uint8)
    sample |= {
        "bgr": image,
        "real_height": height,
        "contact_mask": contact,
        "object": object_mm,
        "inside": cv2.erode(contact.astype(np.uint8), kernel).astype(bool),
        "outside": changed & ~cv2.dilate(contact.astype(np.uint8), kernel).astype(bool),
    }
    return True


def compare(sample: dict, simulator: Simulator, background: np.ndarray, sim_net, args) -> tuple[dict, dict]:
    """Metrics and sim results of one sample."""
    sim_image, gel = simulator(sample["object"])
    sim_background, _ = simulator(np.full_like(sample["object"], FAR_MM))
    real_change = sample["bgr"].astype(np.float32) - background
    sim_change = sim_image.astype(np.float32) - sim_background
    errors = {
        "gel_mm": np.abs(gel - sample["real_height"]),
        "image": np.abs(sim_change - real_change).mean(-1),
    }
    results = {"sim_image": sim_image, "sim_gel": gel, "composite": np.clip(background + sim_change, 0, 255)}
    if sim_net is not None:
        camera = flat_camera(background.shape[1], background.shape[0], args.mm_per_pixel)
        reconstructor = Reconstructor(
            sim_net, camera, sim_background, np.zeros(gel.shape), args.device, args.bg_threshold
        )
        results["sim_recon"] = reconstructor(sim_image)[1]
        errors["recon_mm"] = np.abs(results["sim_recon"] - sample["real_height"])
    metrics = {}
    for name, error in errors.items():
        for region in ("inside", "outside"):
            mask = sample[region]
            metrics[f"{region}_{name}"] = float(error[mask].mean()) if mask.any() else float("nan")
    return metrics, results


def save_figure(path: Path, title: str, sample: dict, background: np.ndarray, results: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real, gel = sample["real_height"], results["sim_gel"]
    heights = {"real reconstruction": real, "object put into sim": sample["object"], "sim gel (Taxim)": gel}
    if "sim_recon" in results:
        heights["sim reconstruction"] = results["sim_recon"]
    columns = max(4, len(heights) + 1)
    fig = plt.figure(figsize=(4.2 * columns, 10))
    grid = fig.add_gridspec(3, columns)

    change = np.abs((results["composite"] - background) - (sample["bgr"].astype(np.float32) - background)).mean(-1)
    images = {
        "real image (contact outline)": sample["bgr"],
        "sim image": results["sim_image"],
        "sim color change on real background": results["composite"].astype(np.uint8),
    }
    outline = cv2.findContours(sample["contact_mask"].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    for col, (name, image) in enumerate(images.items()):
        ax = fig.add_subplot(grid[0, col])
        if col == 0:
            image = cv2.drawContours(image.copy(), outline, -1, (0, 255, 0), 1)
        ax.imshow(image[..., ::-1])
        ax.set_title(name)
        ax.axis("off")
    ax = fig.add_subplot(grid[0, 3])
    fig.colorbar(ax.imshow(change, cmap="magma"), ax=ax, fraction=0.035)
    ax.set_title("color change difference (8 bit)")
    ax.axis("off")

    vmin, vmax = min(real.min(), gel.min()), max(real.max(), 0.05)
    for col, (name, height) in enumerate(heights.items()):
        ax = fig.add_subplot(grid[1, col])
        shown = np.where(height < FAR_MM / 2, height, np.nan)
        fig.colorbar(ax.imshow(shown, vmin=vmin, vmax=vmax), ax=ax, fraction=0.035)
        ax.set_title(f"{name} (mm)")
        ax.axis("off")

    row = int(np.unravel_index(np.argmin(np.where(sample["contact_mask"], real, np.inf)), real.shape)[0])
    ax = fig.add_subplot(grid[2, :])
    for name, height in heights.items():
        style = {"color": "black", "lw": 3} if name.startswith("object") else {"lw": 1.5}
        ax.plot(np.where(height[row] < FAR_MM / 2, height[row], np.nan), label=name, **style)
    ax.set_title(f"cross section along image row {row}")
    ax.set_xlabel("image column (px)")
    ax.set_ylabel("height (mm)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare real tactile images with Taxim renderings of their object.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calib_dir", type=str, help="calibration folder of calibrate_real_sensor.py")
    source.add_argument("--images", type=str, nargs="+", help="real images (needs --background)")
    parser.add_argument("--background", type=str, help="no-contact image belonging to --images")
    parser.add_argument("--real_model", type=str, required=True)
    parser.add_argument("--sim_model", type=str, help="also reconstruct the sim images with this model")
    parser.add_argument("--shape", choices=["reconstruction", "ball"], default="reconstruction")
    parser.add_argument("--deform_model", nargs="+", choices=["gaussian", "sheet"], default=["gaussian"])
    parser.add_argument("--contact_scale", type=float, nargs="+", default=[0.0], help="gaussian: Taxim, one or more")
    parser.add_argument("--sigma_scale", type=float, nargs="+", default=[1.0], help="gaussian: factors on blur widths")
    parser.add_argument("--sheet_length_mm", type=float, nargs="+", default=[0.6], help="sheet: decay length")
    parser.add_argument("--sheet_bending_mm", type=float, nargs="+", default=[0.0], help="sheet: bending stiffness")
    parser.add_argument("--depth_offset_mm", type=float, default=0.0, help="moves the object (negative: deeper)")
    parser.add_argument("--select_by", type=str, default="outside_image", help="metric choosing the best parameters")
    parser.add_argument("--mm_per_pixel", type=float, default=0.0634, help="for images without sensor.json")
    parser.add_argument("--split", choices=["test", "train", "all"], default="test", help="of --calib_dir")
    parser.add_argument("--max_samples", type=int, default=20, help="evenly chosen from the split, 0 for all")
    parser.add_argument("--min_contact_depth_mm", type=float, default=0.15, help="of the contact mask")
    parser.add_argument("--margin_px", type=int, default=3, help="band around the contact outline left out")
    parser.add_argument("--bg_threshold", type=float, default=8.0, help="color difference (8 bit) counting as changed")
    parser.add_argument("--with_shadow", action="store_true", help="simulate Taxim shadows")
    parser.add_argument("--taxim_calib", type=str, default=str(TAXIM_CALIB))
    parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_ROOT}/real_to_sim")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.images and not args.background:
        parser.error("--images needs --background")
    if args.shape == "ball" and not args.calib_dir:
        parser.error("--shape ball needs --calib_dir (known balls)")

    background, samples = load_samples(args)
    height, width = background.shape[:2]
    camera = flat_camera(width, height, args.mm_per_pixel)
    real = Reconstructor(
        load_model(args.real_model, args.device),
        camera,
        background,
        np.zeros((height, width)),
        args.device,
        args.bg_threshold,
    )
    sim_net = load_model(args.sim_model, args.device) if args.sim_model else None
    samples = [s for s in samples if prepare(s, real, args)]
    if not samples:
        raise RuntimeError("No sample has a contact.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = []
    if "gaussian" in args.deform_model:
        configs += [
            {"deform_model": "gaussian", "contact_scale": c, "sigma_scale": s}
            for c in args.contact_scale
            for s in args.sigma_scale
        ]
    if "sheet" in args.deform_model:
        configs += [
            {"deform_model": "sheet", "sheet_length_mm": length, "sheet_bending_mm": bending}
            for length in args.sheet_length_mm
            for bending in args.sheet_bending_mm
        ]
    rows, means = [], []
    for parameters in configs:
        simulator = Simulator(args, width, parameters)
        config_rows = []
        for sample in samples:
            metrics, _ = compare(sample, simulator, background, sim_net, args)
            config_rows.append(metrics)
            rows.append({"image": sample["name"], "parameters": describe(parameters)} | metrics)
        means.append({name: float(np.nanmean([r[name] for r in config_rows])) for name in config_rows[0]})

    if args.select_by not in means[0]:
        parser.error(f"--select_by must be one of {list(means[0])}")
    best = int(np.nanargmin([m[args.select_by] for m in means]))
    names = list(means[0])
    print(f"\n[real2sim] mean over {len(samples)} images (gel/recon in mm, image in 8 bit levels)")
    labels = [describe(parameters) for parameters in configs]
    length = max(map(len, labels)) + 2
    print(f"{'parameters':<{length}}" + "".join(f"{n:>18}" for n in names))
    for i, (label, mean) in enumerate(zip(labels, means)):
        line = f"{label:<{length}}" + "".join(f"{mean[n]:>18.4f}" for n in names)
        print(line + ("  <- best" if i == best and len(configs) > 1 else ""))
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    simulator = Simulator(args, width, configs[best])
    for sample in samples:
        _, results = compare(sample, simulator, background, sim_net, args)
        title = f"{sample['name']}: {describe(configs[best])}"
        save_figure(out / f"{sample['name']}.png", title, sample, background, results)
        np.savez_compressed(
            out / f"{sample['name']}.npz",
            object_mm=np.where(sample["contact_mask"], sample["object"], np.nan),
            contact=sample["contact_mask"],
            real_height_mm=sample["real_height"],
            mm_per_pixel=args.mm_per_pixel,
            **{name: value for name, value in results.items() if name in ("sim_gel", "sim_recon", "sim_image")},
        )
    print(f"\n[real2sim] DONE: results in {out.resolve()}")


if __name__ == "__main__":
    main()
