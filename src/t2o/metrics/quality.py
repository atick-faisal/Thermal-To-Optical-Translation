"""No-reference, per-image quality scores for the ground-truth quality ceiling.

``docs/goal.md`` asks how good the visible targets themselves are, so the translations can be
set against them (``docs/features/quality-ceiling/plan.md``). Every scorer here takes **one**
``(C, H, W)`` float image in ``[0, 1]`` -- exactly what :func:`t2o.data.dataset.load_image_tensor`
returns -- and returns **one** float. One score per image is what the paired image bootstrap
resamples (quality-ceiling ADR-01). A batch-averaged score would leave it nothing to draw.

These three need no weights, so they run on CPU in the fast suite:

- :func:`sharpness` -- variance of the Laplacian (Pech-Pacheco et al., ICPR 2000), with OpenCV's
  default 3x3 kernel (``cv2.Laplacian`` with ``ksize=1``). Only the valid region is convolved,
  because a padded border would add edges that are not in the photo.
- :func:`noise_sigma` -- Donoho & Johnstone's (1994) MAD estimate,
  ``sigma = median(|HH|) / 0.6745``, on the finest diagonal Haar subband. The orthonormal Haar
  filter keeps i.i.d. noise at standard deviation sigma and sends any locally linear signal to
  exactly zero. The median ignores the few edge coefficients that remain.
- :func:`total_variation` -- ``torchmetrics.functional.image.total_variation`` on a batch of one,
  used unchanged. It is an un-normalised L1 sum, so it grows with ``H * W * C``. ADR-01 only reads
  ratios between same-size pools, where that factor cancels.

Sharpness and noise are computed on BT.601 luma (the weights ``cv2.cvtColor`` uses), so an RGB
and a grayscale export of the same scene score alike. Total variation keeps every channel,
because that is torchmetrics' definition.

The learned scorer is :func:`clip_iqa` (plan Q2, Q6): torchmetrics'
``CLIPImageQualityAssessment(model_name_or_path="clip_iqa")``, the CLIP-IQA paper's ResNet-50
CLIP loaded by ``piq``, scored with the default ``"quality"`` prompt pair only (ADR-01). It needs
two things already on disk, because the server is not trusted to download them mid-run:

- piq's weights at :data:`CLIP_IQA_WEIGHTS` (``~/.cache/clip/RN50.pt``), from
  :data:`CLIP_IQA_WEIGHTS_URL`. piq hard-codes that cache directory
  (``piq/feature_extractors/clip.py:82``, piq 0.8.0) and downloads silently into it, so this
  module checks for the file first and refuses to let piq fetch it.
- The Hugging Face tokenizer :data:`CLIP_IQA_TOKENIZER`, which torchmetrics uses to tokenise
  the prompts even for ``clip_iqa`` (``torchmetrics/functional/multimodal/clip_iqa.py:87``).
  It lives in the normal Hugging Face cache.

The model loads once, on the first call. torchmetrics is imported only at that point, so
importing this module never pulls in ``transformers``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torchmetrics.functional.image import total_variation as _tm_total_variation

if TYPE_CHECKING:
    from torchmetrics.multimodal.clip_iqa import CLIPImageQualityAssessment

# Where piq looks for, and otherwise downloads, its CLIP snapshot (piq/feature_extractors/
# clip.py:19 and :82). Copy the file here on the server before scoring.
CLIP_IQA_WEIGHTS = Path("~/.cache/clip/RN50.pt").expanduser()
CLIP_IQA_WEIGHTS_URL = "https://github.com/photosynthesis-team/piq/releases/download/v0.7.1/RN50.pt"
CLIP_IQA_TOKENIZER = "openai/clip-vit-base-patch16"

# ITU-R BT.601 luma, the weights OpenCV's RGB->GRAY uses.
_LUMA_WEIGHTS = (0.299, 0.587, 0.114)

# OpenCV's ksize=1 Laplacian aperture.
_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])

# Orthonormal Haar diagonal (HH) filter: (a - b - c + d) / 2. Its coefficients have unit L2
# norm, so it maps i.i.d. noise of std sigma to std sigma.
_HAAR_HH = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])

# median(|X|) / sigma for X ~ N(0, sigma^2), i.e. the normal's 0.75 quantile.
_MAD_TO_SIGMA = 0.6745


class QualityError(ValueError):
    """An image the scorers cannot read: wrong rank, channel count, or too small."""


class ClipIqaWeightsError(RuntimeError):
    """piq's CLIP-IQA weights are not in its cache, and this module will not download them."""


def sharpness(image: Tensor) -> float:
    """Variance of the Laplacian of ``image``'s luma. Higher means more edge energy.

    Args:
        image: ``(C, H, W)`` float in ``[0, 1]``, with C = 1 or 3.

    Returns:
        The population variance of the valid-region Laplacian response. It is 0 for a
        constant image.
    """
    response = F.conv2d(_luma(image), _LAPLACIAN.to(image)[None, None])
    return response.var(unbiased=False).item()


def noise_sigma(image: Tensor) -> float:
    """Gaussian noise sigma, estimated from the MAD of the finest diagonal Haar subband.

    Args:
        image: ``(C, H, W)`` float in ``[0, 1]``, with C = 1 or 3.

    Returns:
        The estimated noise standard deviation, in the image's ``[0, 1]`` units.
    """
    # stride=2 gives the non-overlapping 2x2 blocks of a one-level Haar transform. An odd last
    # row or column is dropped.
    detail = F.conv2d(_luma(image), _HAAR_HH.to(image)[None, None], stride=2)
    return (detail.abs().median() / _MAD_TO_SIGMA).item()


def total_variation(image: Tensor) -> float:
    """Anisotropic L1 total variation, summed over every channel and pixel pair.

    Args:
        image: ``(C, H, W)`` float in ``[0, 1]``, with C = 1 or 3.

    Returns:
        torchmetrics' total variation of the single image. It is 0 for a constant image.
    """
    _check_image(image)
    return _tm_total_variation(image[None], reduction="sum").item()


def clip_iqa(image: Tensor) -> float:
    """CLIP-IQA's "Good photo." vs "Bad photo." probability for one image. Higher is better.

    Args:
        image: ``(C, H, W)`` float in ``[0, 1]``, with C = 1 or 3. Grayscale is repeated to RGB.

    Returns:
        A probability in ``[0, 1]``.

    Raises:
        ClipIqaWeightsError: piq's weights are not at :data:`CLIP_IQA_WEIGHTS`.
    """
    _check_image(image)
    metric = _load_clip_iqa().to(image.device)
    metric.update(image.expand(3, -1, -1)[None])
    # One prompt pair -> compute() returns a Tensor, not a dict (multimodal/clip_iqa.py:219).
    score = cast(Tensor, metric.compute()).item()
    metric.reset()
    return score


@cache
def _load_clip_iqa() -> CLIPImageQualityAssessment:
    # Checked here, not left to piq: piq would download into its cache without asking.
    if not CLIP_IQA_WEIGHTS.is_file():
        raise ClipIqaWeightsError(
            f"CLIP-IQA weights not found at {CLIP_IQA_WEIGHTS}. "
            f"Copy {CLIP_IQA_WEIGHTS_URL} there before scoring."
        )
    return _build_clip_iqa()


def _build_clip_iqa() -> CLIPImageQualityAssessment:
    """The one place that imports torchmetrics' CLIP-IQA and loads weights. Tests stub it."""
    from torchmetrics.multimodal.clip_iqa import CLIPImageQualityAssessment

    return CLIPImageQualityAssessment(model_name_or_path="clip_iqa").eval()


def _luma(image: Tensor) -> Tensor:
    """``(C, H, W)`` -> ``(1, 1, H, W)`` luma, the shape ``F.conv2d`` takes."""
    _check_image(image)
    if image.shape[0] == 1:
        return image[None]
    weights = torch.tensor(_LUMA_WEIGHTS).to(image)
    return (image * weights[:, None, None]).sum(dim=0)[None, None]


def _check_image(image: Tensor) -> None:
    # Fail fast here: a (B, C, H, W) batch passed by mistake would otherwise come back as one
    # number blended over B images, with no error.
    if image.ndim != 3 or image.shape[0] not in (1, 3):
        raise QualityError(
            f"expected one (C, H, W) image with C = 1 or 3, got shape {tuple(image.shape)}"
        )
    if min(image.shape[1:]) < 3:
        raise QualityError(f"image must be at least 3x3, got shape {tuple(image.shape)}")
