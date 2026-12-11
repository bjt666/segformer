"""Native-pixel scale selection and training-only component scale targets.

For a 3x3 feature-space convolution, ``dilation * feature_stride`` is its
nominal input-grid sampling radius, not the encoder's full receptive field.
Only radii represented by a positive integer dilation are instantiated.
Connected components are used solely to prepare auxiliary training targets;
the model forward path uses PyTorch tensors and predicted routing only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


def _positive_integers(values: Sequence[int], name: str) -> tuple[int, ...]:
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{name} must be a nonempty sequence of positive integers.") from error
    if not result or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in result
    ):
        raise ValueError(f"{name} must be a nonempty sequence of positive integers.")
    return tuple(int(value) for value in result)


def _radii_for_stride(radii: tuple[int, ...], stride: int) -> tuple[int, ...]:
    valid = tuple(radius for radius in radii if radius >= stride and radius % stride == 0)
    if not valid:
        raise ValueError(
            f"No native radius in {radii} is representable at feature stride {stride}. "
            "A 3x3 branch needs a positive integer dilation radius/stride."
        )
    return valid


def _checked_radii(radii: Sequence[int]) -> tuple[int, ...]:
    radii = _positive_integers(radii, "radii")
    if radii != tuple(sorted(set(radii))):
        raise ValueError("radii must contain strictly increasing, unique native-pixel radii.")
    return radii


class _ScaleSelectionStage(nn.Module):
    """Softly select local depthwise branches and predict a small residual."""

    def __init__(self, channels: int, stride: int, radii: tuple[int, ...]) -> None:
        super().__init__()
        self.channels, self.stride = channels, stride
        self.radii = _radii_for_stride(radii, stride)
        self.dilations = tuple(radius // stride for radius in self.radii)
        self.input_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=dilation,
                          dilation=dilation, groups=channels, bias=False),
                nn.GELU(),
            )
            for dilation in self.dilations
        ])
        self.routing = nn.Conv2d(channels, len(self.radii), kernel_size=1)
        self.residual_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        # Begin with equal routing and a small, nonzero correction. Using a
        # nonzero projection lets segmentation gradients reach every branch
        # and the router immediately, without a second zero residual factor.
        nn.init.zeros_(self.routing.weight)
        nn.init.zeros_(self.routing.bias)
        nn.init.normal_(self.residual_projection.weight, std=0.001)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.input_projection(features)
        logits = self.routing(projected)
        probabilities = logits.float().softmax(dim=1).to(features.dtype)
        mixed = torch.zeros_like(features)
        for index, branch in enumerate(self.branches):
            mixed = mixed + branch(projected) * probabilities[:, index:index + 1]
        return features + self.residual_projection(mixed), logits


class NativeScaleSelection(nn.Module):
    """Apply native-radius branches to each supplied encoder feature level.

    Args:
        hidden_sizes: Channels of the feature maps, in shallow-to-deep order.
        strides: Their nominal spatial strides relative to the input image.
        radii: Sorted native-input-pixel radii. For example radii
            ``(4, 8, 16, 32, 64)`` and strides ``(4, 8, 16, 32)`` create
            respectively five, four, three and two branches. Invalid fractional
            dilations are omitted, never rounded to another physical radius.

    Returns:
        ``(tuple(refined_features), routing_logits)``. When ``return_routing``
        is true, ``routing_logits`` contains the first (at most) two levels;
        otherwise it is empty. Each logits tensor is B,K,H_level,W_level, with
        K and channel order given by ``valid_radii[level]``. The method never
        reads labels, computes connected components, or transfers to CPU.
    """

    def __init__(self, hidden_sizes: Sequence[int], strides: Sequence[int],
                 radii: Sequence[int]) -> None:
        super().__init__()
        self.hidden_sizes = _positive_integers(hidden_sizes, "hidden_sizes")
        self.strides = _positive_integers(strides, "strides")
        self.radii = _checked_radii(radii)
        if len(self.hidden_sizes) != len(self.strides):
            raise ValueError("hidden_sizes and strides must describe the same number of feature levels.")
        self.stages = nn.ModuleList([
            _ScaleSelectionStage(channels, stride, self.radii)
            for channels, stride in zip(self.hidden_sizes, self.strides)
        ])
        self.valid_radii = tuple(stage.radii for stage in self.stages)
        self.dilations = tuple(stage.dilations for stage in self.stages)

    def forward(self, features: Sequence[torch.Tensor], *, return_routing: bool = False
                ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        if len(features) != len(self.stages):
            raise ValueError(f"Expected {len(self.stages)} feature levels, got {len(features)}.")
        refined, routing = [], []
        for index, (feature, stage) in enumerate(zip(features, self.stages)):
            if feature.ndim != 4 or feature.shape[1] != self.hidden_sizes[index]:
                raise ValueError(
                    f"Feature level {index + 1} must be B,{self.hidden_sizes[index]},H,W."
                )
            output, logits = stage(feature)
            refined.append(output)
            if return_routing and index < 2:
                routing.append(logits)
        return tuple(refined), tuple(routing)


def scale_targets(mask_numpy: np.ndarray, radii: Sequence[int], strides: Sequence[int] = (4, 8),
                  *, ignore_label: int | None = None
                  ) -> tuple[np.ndarray, ...]:
    """Prepare soft scale supervision from complete 8-connected components.

    ``mask_numpy`` is a nonempty H,W binary mask; positive values (including
    white=255) denote foreground unless specified as the ignore label.
    Components touching the image border or an ignored pixel are excluded.
    Area A gives equivalent *radius* sqrt(A/pi), matching the radius
    units of the branches (equivalent diameter would be twice this value).

    At each requested stride, components below that level's smallest valid
    radius are ignored. Others vote between adjacent valid radii in log2 space;
    radii above the largest center are assigned to the last bin. Within a
    feature cell, every eligible foreground pixel casts its component's vote.
    Thus several components are combined in proportion to their areas inside
    that cell. The accumulated votes are normalized over valid foreground
    pixels only; background/truncated/too-small components provide no vote.

    Outputs are float32 K,ceil(H/stride),ceil(W/stride), in the same bin order
    as ``NativeScaleSelection.valid_radii``. Cells with no eligible pixels are
    all-zero (ignored by auxiliary loss), rather than labelled as small scale.
    Partial edge cells count only actual image pixels. This CPU preprocessing
    function must be called outside the network forward, on training masks.
    """
    radii = _checked_radii(radii)
    strides = _positive_integers(strides, "strides")
    stage_radii = tuple(_radii_for_stride(radii, stride) for stride in strides)
    mask = np.asarray(mask_numpy)
    if mask.ndim != 2 or any(size < 1 for size in mask.shape):
        raise ValueError("mask_numpy must be a nonempty H,W binary mask.")
    if not np.issubdtype(mask.dtype, np.number) and mask.dtype != np.bool_:
        raise ValueError("mask_numpy must contain numeric or boolean mask values.")
    if not np.isfinite(mask).all() or (mask < 0).any():
        raise ValueError("mask_numpy must contain finite, nonnegative mask values.")
    try:
        from scipy import ndimage
    except ImportError as error:
        raise ImportError("Scale target preparation requires scipy; install the project's requirements.") from error

    neighbors = np.ones((3, 3), dtype=np.uint8)
    foreground = mask > 0
    ignored = None if ignore_label is None else mask == ignore_label
    if ignored is not None:
        foreground &= ~ignored
    labels, count = ndimage.label(foreground, structure=neighbors)
    height, width = mask.shape
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    complete = np.ones(count + 1, dtype=bool)
    complete[0] = False
    border_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    complete[border_ids] = False
    if ignored is not None and ignored.any():
        adjoining_ignore = ndimage.binary_dilation(ignored, structure=neighbors)
        complete[labels[adjoining_ignore]] = False
    component_radii = np.sqrt(areas.astype(np.float64) / np.pi)
    results = []
    for stride, centers in zip(strides, stage_radii):
        rows, columns = (height + stride - 1) // stride, (width + stride - 1) // stride
        target = np.zeros((len(centers), rows, columns), dtype=np.float32)
        eligible = np.flatnonzero(complete & (component_radii >= centers[0]))
        if eligible.size == 0:
            results.append(target)
            continue

        log_centers = np.log2(np.asarray(centers, dtype=np.float64))
        position = np.minimum(np.log2(component_radii[eligible]), log_centers[-1])
        lower = np.searchsorted(log_centers, position, side="right") - 1
        lower = np.clip(lower, 0, len(centers) - 1)
        upper = np.minimum(lower + 1, len(centers) - 1)
        span = log_centers[upper] - log_centers[lower]
        upper_weight = np.divide(position - log_centers[lower], span,
                                 out=np.zeros_like(position), where=span > 0)
        votes = np.zeros((count + 1, len(centers)), dtype=np.float32)
        votes[eligible, lower] += (1.0 - upper_weight).astype(np.float32)
        votes[eligible, upper] += upper_weight.astype(np.float32)
        for index in range(len(centers)):
            pixels = votes[:, index][labels]
            if rows * stride != height or columns * stride != width:
                pixels = np.pad(pixels, ((0, rows * stride - height), (0, columns * stride - width)))
            target[index] = pixels.reshape(rows, stride, columns, stride).sum(axis=(1, 3))
        total_votes = target.sum(axis=0, keepdims=True)
        np.divide(target, total_votes, out=target, where=total_votes > 0)
        results.append(target)
    return tuple(results)
