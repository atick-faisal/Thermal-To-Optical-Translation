"""The weight-free quality scorers on synthetic tensors (quality-ceiling plan, Q2)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from t2o.metrics.quality import QualityError, noise_sigma, sharpness, total_variation

SIZE = 128


def _checkerboard(cell: int = 8) -> Tensor:
    """A (1, SIZE, SIZE) high-edge-energy image."""
    idx = torch.arange(SIZE) // cell
    return ((idx[:, None] + idx[None, :]) % 2).float()[None]


def _box_blur(image: Tensor, k: int = 5) -> Tensor:
    kernel = torch.full((1, 1, k, k), 1.0 / (k * k))
    padded = F.pad(image[None], (k // 2,) * 4, mode="replicate")
    return F.conv2d(padded, kernel)[0]


def _ramp() -> Tensor:
    """A smooth (1, SIZE, SIZE) linear gradient kept in [0.3, 0.7], so added noise rarely clips."""
    ys, xs = torch.meshgrid(torch.linspace(0, 1, SIZE), torch.linspace(0, 1, SIZE), indexing="ij")
    return (0.3 + 0.2 * (xs + ys))[None]


def test_blurring_lowers_sharpness() -> None:
    sharp = _checkerboard()
    assert sharpness(_box_blur(sharp)) < 0.5 * sharpness(sharp)


def test_constant_image_scores_zero() -> None:
    flat = torch.full((3, SIZE, SIZE), 0.4)
    assert sharpness(flat) == pytest.approx(0.0, abs=1e-12)
    assert noise_sigma(flat) == pytest.approx(0.0, abs=1e-12)
    assert total_variation(flat) == 0.0


@pytest.mark.parametrize("sigma", [0.01, 0.03, 0.05])
def test_noise_sigma_recovers_known_gaussian_noise(sigma: float) -> None:
    # Tolerance: 10% relative. On a 128x128 image the HH subband has 4,096 coefficients, and
    # the MAD estimator's standard error there is about 1.3% of sigma, so 10% leaves room for
    # the ramp's float residue and the little clipping that remains.
    generator = torch.Generator().manual_seed(0)
    noisy = (_ramp() + sigma * torch.randn(_ramp().shape, generator=generator)).clamp(0, 1)
    assert noise_sigma(noisy) == pytest.approx(sigma, rel=0.10)


def test_noise_sigma_ignores_a_smooth_gradient() -> None:
    assert noise_sigma(_ramp()) == pytest.approx(0.0, abs=1e-6)


def test_gray_and_rgb_of_the_same_scene_agree() -> None:
    gray = _checkerboard()
    rgb = gray.expand(3, -1, -1)
    assert sharpness(rgb) == pytest.approx(sharpness(gray), rel=1e-5)
    assert noise_sigma(rgb) == pytest.approx(noise_sigma(gray), abs=1e-6)


def test_total_variation_matches_hand_count() -> None:
    # A 4x4 image with one vertical step: 4 rows x 1 horizontal jump of 1.0, no vertical jumps.
    image = torch.zeros(1, 4, 4)
    image[:, :, 2:] = 1.0
    assert total_variation(image) == pytest.approx(4.0)


@pytest.mark.parametrize("shape", [(2, 3, 16, 16), (2, 16, 16), (16, 16), (1, 2, 16)])
def test_rejects_anything_but_one_small_channel_image(shape: tuple[int, ...]) -> None:
    for scorer in (sharpness, noise_sigma, total_variation):
        with pytest.raises(QualityError):
            scorer(torch.zeros(shape))
