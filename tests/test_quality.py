"""The quality scorers on synthetic tensors, with CLIP-IQA's model stubbed (quality-ceiling Q2)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

import t2o.metrics.quality as quality
from t2o.metrics.quality import (
    ClipIqaWeightsError,
    QualityError,
    clip_iqa,
    noise_sigma,
    sharpness,
    total_variation,
)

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


# ----------------------------------------------------------------------------- CLIP-IQA
# The real model needs piq's weights, which this Mac does not have. Every test stubs
# `_build_clip_iqa`, the one function that loads them, so nothing is ever downloaded.


class _FakeClipIqa:
    """Records what it was fed. Scores an image as its mean, like a torchmetrics Metric would."""

    def __init__(self) -> None:
        self.state: list[Tensor] = []
        self.seen: list[Tensor] = []

    def to(self, _device: object) -> _FakeClipIqa:
        return self

    def update(self, images: Tensor) -> None:
        self.state.append(images)
        self.seen.append(images)

    def compute(self) -> Tensor:
        # A missing reset() would leave two images here, and .item() would then fail.
        return torch.cat(self.state).mean(dim=(1, 2, 3)).squeeze()

    def reset(self) -> None:
        self.state.clear()


@pytest.fixture(autouse=True)
def _fresh_clip_iqa_cache() -> object:
    quality._load_clip_iqa.cache_clear()
    yield
    quality._load_clip_iqa.cache_clear()


@pytest.fixture
def fake_clip_iqa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[_FakeClipIqa]:
    """Weights present on disk, and a builder that records every model it builds."""
    weights = tmp_path / "RN50.pt"
    weights.touch()
    monkeypatch.setattr(quality, "CLIP_IQA_WEIGHTS", weights)
    built: list[_FakeClipIqa] = []

    def _build() -> _FakeClipIqa:
        built.append(_FakeClipIqa())
        return built[-1]

    monkeypatch.setattr(quality, "_build_clip_iqa", _build)
    return built


def test_clip_iqa_refuses_missing_weights_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "clip" / "RN50.pt"
    monkeypatch.setattr(quality, "CLIP_IQA_WEIGHTS", missing)

    def _must_not_load() -> object:
        raise AssertionError("the model was built before the weights were checked")

    monkeypatch.setattr(quality, "_build_clip_iqa", _must_not_load)

    with pytest.raises(ClipIqaWeightsError, match=re.escape(str(missing))):
        clip_iqa(torch.zeros(3, 16, 16))


def test_clip_iqa_loads_the_model_once_and_lazily(fake_clip_iqa: list[_FakeClipIqa]) -> None:
    assert fake_clip_iqa == []
    first = clip_iqa(torch.full((3, 16, 16), 0.25))
    second = clip_iqa(torch.full((3, 16, 16), 0.75))
    assert len(fake_clip_iqa) == 1
    assert (first, second) == (pytest.approx(0.25), pytest.approx(0.75))


def test_clip_iqa_feeds_one_rgb_image(fake_clip_iqa: list[_FakeClipIqa]) -> None:
    score = clip_iqa(torch.full((1, 16, 24), 0.5))
    assert isinstance(score, float)
    assert fake_clip_iqa[0].seen[0].shape == (1, 3, 16, 24)


def test_clip_iqa_rejects_a_batch(fake_clip_iqa: list[_FakeClipIqa]) -> None:
    with pytest.raises(QualityError):
        clip_iqa(torch.zeros(2, 3, 16, 16))
    assert fake_clip_iqa == []
