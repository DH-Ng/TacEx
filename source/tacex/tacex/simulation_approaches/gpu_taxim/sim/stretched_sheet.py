"""Gel deformation as a stretched sheet resting on a foundation, pushed down by the object (an obstacle problem).

The deformation ``w`` (<= 0 where pushed down) of the gel minimizes

    integral of  |grad w|^2 + (w / length)^2 + (bending * laplacian w)^2

subject to ``w <= upper``: the gel must not pass through the object. The first term stretches the sheet, the second pulls
it back to the rest shape (around a contact it decays over about ``length``), the third penalizes sharp bends. Where the
sheet touches the object follows from the solution; no contact threshold is needed. This is a simplified model of the
gel and no elasticity simulation.

Solved with ADMM; the linear step is diagonal in the DCT basis (zero slope at the image borders). Without bending the
step size grows during the iterations: small steps settle the wide slopes around a contact first, larger ones then
the edge of the contact, which needs about a quarter of the iterations of a constant step.
"""

from __future__ import annotations

import torch
from functools import lru_cache

ITERATIONS = 25
"""Default iterations of a pure membrane."""
ITERATIONS_BENDING = 100
"""Default iterations with bending stiffness (converges more slowly)."""
FIRST_STEP, LAST_STEP, RELAXATION = 0.1, 0.6, 1.9
"""Membrane: ADMM step size from ``FIRST_STEP`` times a scale given by the length to the absolute ``LAST_STEP`` (both
in pixel units), and over-relaxation. Tuned on spheres, bars, dots and textured balls with lengths of 5 to 50 px."""
BENDING_STEP, BENDING_RELAXATION = 0.1, 1.7
"""With bending: constant step size relative to the scale (the growing step converges worse there)."""


def _dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix (n, n)."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    matrix = torch.cos(torch.pi * k * (torch.arange(n, dtype=torch.float64) + 0.5) / n) * (2.0 / n) ** 0.5
    matrix[0] /= 2.0**0.5
    return matrix.float().to(device)


@lru_cache(maxsize=16)
def _operator(height: int, width: int, device: torch.device):
    """DCT matrices and eigenvalues (H, W) of the negative Laplacian."""
    angle_y = torch.pi * torch.arange(height, device=device) / height
    angle_x = torch.pi * torch.arange(width, device=device) / width
    laplacian = 4.0 - 2.0 * torch.cos(angle_x)[None, :] - 2.0 * torch.cos(angle_y)[:, None]
    return _dct_matrix(height, device), _dct_matrix(width, device), laplacian


def step_sizes(
    length_px: float | torch.Tensor, bending_px: float, iterations: int
) -> tuple[list[float] | list[torch.Tensor], float]:
    """ADMM step size of every iteration and the over-relaxation. Per image lengths give per image step sizes."""
    # geometric mean of the smallest and a typical large eigenvalue
    scale = (1.0 / length_px**2 * (4.0 + 16.0 * bending_px**2)) ** 0.5
    if bending_px > 0:
        return [BENDING_STEP * scale] * iterations, BENDING_RELAXATION
    first = FIRST_STEP * scale
    ratio = LAST_STEP / first
    ratio = ratio.clamp(min=1.0) if torch.is_tensor(ratio) else max(ratio, 1.0)
    return [first * ratio ** (i / max(iterations - 1, 1)) for i in range(iterations)], RELAXATION


def stretched_sheet(
    upper: torch.Tensor, length_px: float | torch.Tensor, bending_px: float = 0.0, iterations: int = 0
) -> torch.Tensor:
    """Deformation (..., H, W) of the sheet below the obstacle.

    Args:
        upper: (..., H, W) largest allowed deformation, i.e. object height minus rest gel height. Positive where the
            object does not push on the rest gel.
        length_px: Distance in pixels over which the deformation decays around a contact; a number, or one value per
            image as tensor (number of images,).
        bending_px: Bending stiffness as a length in pixels (0: pure membrane).
        iterations: ADMM iterations, 0 for the default (``ITERATIONS``, ``ITERATIONS_BENDING`` with bending).

    Returns:
        The deformation, nowhere above ``upper``. Images without an object below the rest gel are not solved: their
        deformation is zero.
    """
    per_image = torch.is_tensor(length_px)
    if bool((torch.as_tensor(length_px) <= 0).any()) or iterations < 0:
        raise ValueError("length_px must be positive and iterations not negative.")
    iterations = iterations or (ITERATIONS_BENDING if bending_px > 0 else ITERATIONS)
    images = upper.reshape(-1, *upper.shape[-2:])
    touched = (images < 0).flatten(1).any(dim=1)
    result = torch.zeros_like(images)
    if not touched.any():
        return result.reshape(upper.shape)
    obstacle = images if touched.all() else images[touched]
    if per_image:
        if length_px.shape != (len(images),):
            raise ValueError(f"length_px needs one value per image ({len(images)}), got {tuple(length_px.shape)}.")
        length_px = length_px.to(upper.device, upper.dtype)[touched][:, None, None]

    rows, cols, laplacian = _operator(upper.shape[-2], upper.shape[-1], upper.device)
    eigenvalues = laplacian + 1.0 / length_px**2 + bending_px**2 * laplacian**2
    steps, relaxation = step_sizes(length_px, bending_px, iterations)
    deformation = torch.clamp(obstacle, max=0.0)
    dual = torch.zeros_like(obstacle)
    previous = steps[0]
    for step in steps:
        # the scaled dual variable changes with the step size
        dual = dual * (previous / step)
        previous = step
        smooth = rows.T @ ((rows @ (deformation - dual) @ cols.T) * (step / (eigenvalues + step))) @ cols
        smooth = relaxation * smooth + (1.0 - relaxation) * deformation
        deformation = torch.minimum(smooth + dual, obstacle)
        dual = dual + smooth - deformation
    result[touched] = deformation
    return result.reshape(upper.shape)
