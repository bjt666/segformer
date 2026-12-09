"""Presence/conditional-occupancy cues for synchronous adjacent-scale transfer.

The two logits at each level predict target presence and occupied fraction
conditional on presence, respectively. Their product estimates the expected
occupied fraction; presence minus that product is a sparse-presence cue, not a
calibrated probability of correctness. No mask is read by the forward path.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


_CUE_MODES = ("features", "presence", "presence_occupancy")
_POOLING_MODES = ("legacy", "uniform", "adaptive")
_CUE_CHANNELS = 6


def _upsample_to_fine(values: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Upsample on the nominal 2x grid, cropping only the partial border.

    A ceil-sized coarse level can have one extra column/row after 2x
    interpolation. Cropping that border keeps the scale factor and cell
    alignment, instead of stretching the whole coarse grid to an odd size.
    The operation also supports a 1x1 coarse map and a 1-pixel fine dimension.
    """
    values = F.interpolate(values, scale_factor=2.0, mode="bilinear", align_corners=False)
    return values[..., :size[0], :size[1]]


class _PredictionHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        width = max(8, channels // 4)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, width, 1), nn.GELU(), nn.Conv2d(width, 2, 1),
        )

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.layers(feature)


class _AdaptiveFinePooling(nn.Module):
    """Score fine pixels before merging a 2x2 cell, retaining the mean fallback.

    Only F1->F2 uses this block. Uniform and adaptive controls instantiate the
    same scorer; uniform bypasses its contribution exactly. The final scoring
    layer starts at zero, so adaptive also begins with the ordinary mean.
    """

    def __init__(self, fine_channels: int, coarse_channels: int) -> None:
        super().__init__()
        width = max(8, min(32, fine_channels // 4))
        self.fine_projection = nn.Conv2d(fine_channels, width, 1, bias=False)
        self.context_projection = nn.Conv2d(coarse_channels, width, 1, bias=False)
        self.scorer = nn.Sequential(
            nn.Conv2d(2 * width + 2, width, 3, padding=1),
            nn.GELU(), nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor,
                presence: torch.Tensor, occupied: torch.Tensor, *,
                cues: str, adaptive: bool) -> torch.Tensor:
        mean = F.avg_pool2d(fine, 2, 2, ceil_mode=True, count_include_pad=False)
        if not adaptive:
            # A true mean-pooling control: no attention-dependent residual or
            # gradient reaches the scorer, while its checkpoint layout is kept.
            return mean

        zero = torch.zeros_like(presence)
        p = presence if cues != "features" else zero
        u = occupied if cues == "presence_occupancy" else zero
        context = _upsample_to_fine(self.context_projection(coarse), fine.shape[-2:])
        scores = self.scorer(torch.cat((self.fine_projection(fine), context,
                                        p.to(fine.dtype), u.to(fine.dtype)), dim=1))

        # Right/bottom padding only fills the incomplete 2x2 cell. Mask it out
        # before normalization, including the 1x1 and one-pixel-wide cases.
        pad = (0, fine.shape[-1] % 2, 0, fine.shape[-2] % 2)
        scores = F.pad(scores.float(), pad)
        valid = F.pad(torch.ones_like(presence, dtype=torch.float32), pad)
        score_cells = torch.stack(
            tuple(scores[..., row::2, column::2] for row in range(2) for column in range(2)), dim=2,
        )
        valid_cells = torch.stack(
            tuple(valid[..., row::2, column::2] for row in range(2) for column in range(2)), dim=2,
        )
        weights = score_cells.masked_fill(valid_cells == 0, -torch.inf).softmax(dim=2)
        uniform = valid_cells / valid_cells.sum(dim=2, keepdim=True)

        # Centering weights, rather than subtracting two pooled feature maps,
        # makes the initial zero-score residual exactly zero for valid cells.
        # Before evidence scaling this is a normalized weighted mean.
        padded = F.pad(fine, pad)
        residual = torch.zeros_like(mean, dtype=torch.float32)
        for index, (row, column) in enumerate((
            (0, 0), (0, 1), (1, 0), (1, 1),
        )):
            residual = residual + (weights[:, :, index] - uniform[:, :, index]) * padded[..., row::2, column::2]
        if cues != "features":
            # Weak fine-level evidence continuously recovers the mean fallback.
            # Feature-only controls must not leak presence through this scale.
            residual = residual * F.max_pool2d(presence, 2, 2, ceil_mode=True)
        return mean + residual.to(dtype=fine.dtype)


class _DirectedTransfer(nn.Module):
    """Independent source projection and spatial gate for one directed edge."""

    def __init__(self, source_channels: int, receiver_channels: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(source_channels, receiver_channels, 1, bias=False)
        width = max(8, receiver_channels // 4)
        self.gate = nn.Sequential(
            nn.Conv2d(3 * receiver_channels + _CUE_CHANNELS, width, 1),
            nn.GELU(), nn.Conv2d(width, 1, 3, padding=1),
        )
        # Every cue mode has both identical parameterization and the same
        # initial function. Nonzero source projections allow immediate message
        # learning; the auxiliary losses train the heads from the first step.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, source: torch.Tensor, receiver: torch.Tensor,
                cues: torch.Tensor, *, downsample: bool,
                pooled_source: torch.Tensor | None = None) -> torch.Tensor:
        if pooled_source is not None:
            source = pooled_source
        elif downsample:
            source = F.avg_pool2d(source, kernel_size=2, stride=2,
                                  ceil_mode=True, count_include_pad=False)
        else:
            source = _upsample_to_fine(source, receiver.shape[-2:])
        source = self.projection(source)
        gate_input = torch.cat((receiver, source, (receiver - source).abs(),
                                cues.to(dtype=receiver.dtype)), dim=1)
        return source * self.gate(gate_input).sigmoid()


def _edge_cues(receiver_presence: torch.Tensor, receiver_occupancy: torch.Tensor,
               source_presence: torch.Tensor, source_occupancy: torch.Tensor,
               mode: str) -> torch.Tensor:
    """Use a fixed six-channel gate interface, zeroing withheld information.

    The source occupancy is the aligned *unconditional* fraction p*r. For a
    fine-to-coarse edge, source_presence is max-pooled whereas source_occupancy
    is mean-pooled. Consequently their difference retains the distinction
    between existence and dilution over a larger receiving cell.
    """
    zero = torch.zeros_like(receiver_presence)
    if mode == "features":
        return torch.cat((zero,) * _CUE_CHANNELS, dim=1)
    gap = (source_presence - receiver_presence).clamp_min(0)
    if mode == "presence":
        return torch.cat((receiver_presence, zero, source_presence, zero, gap, zero), dim=1)
    return torch.cat((
        receiver_presence,
        (receiver_presence - receiver_occupancy).clamp_min(0),
        source_presence,
        source_occupancy,
        gap,
        (source_presence - source_occupancy).clamp_min(0),
    ), dim=1)


class OccupancyTransfer(nn.Module):
    """One residual exchange over adjacent levels, without cascading updates.

    Inputs must be BCHW feature maps ordered fine to coarse. Each adjacent
    coarse size must be ceil(fine_size / 2), as in native MiT features. Pooling
    excludes padded entries in partial border cells; interpolation uses the
    nominal 2x grid and crops the border to the actual fine-level size.
    All heads and all directional gates exist in every cue mode, including the
    feature-only auxiliary-supervision control. Construction does not consume
    a mode-dependent number of random draws.

    Gate cues, in order: receiver p; receiver p*(1-r); aligned source p;
    aligned source p*r; positive source/receiver p gap; source sparse cue.
    These cues are learned forward predictions, never ground-truth routing.
    They are inputs to a learned gate, not mandatory multiplicative masks;
    in particular, low receiver presence does not veto incoming information.

    pooling='legacy' keeps the old state dictionary and computation exactly.
    'uniform' and 'adaptive' add an identical fine-pixel scorer, used only for
    the F1->F2 message. All other edges, p/r heads and edge cues are unchanged.
    """

    def __init__(self, hidden_sizes: Sequence[int], *, cues: str,
                 pooling: str = "legacy") -> None:
        super().__init__()
        self.hidden_sizes = tuple(hidden_sizes)
        if len(self.hidden_sizes) < 2 or any(
            type(channels) is not int or channels < 1 for channels in self.hidden_sizes
        ):
            raise ValueError("OccupancyTransfer requires at least two positive channel sizes.")
        if cues not in _CUE_MODES:
            raise ValueError(f"OccupancyTransfer cues must be one of {_CUE_MODES}.")
        if pooling not in _POOLING_MODES:
            raise ValueError(f"OccupancyTransfer pooling must be one of {_POOLING_MODES}.")
        self.cues = cues
        self.pooling = pooling
        self.prediction_heads = nn.ModuleList(
            _PredictionHead(channels) for channels in self.hidden_sizes
        )
        self.fine_to_coarse = nn.ModuleList(
            _DirectedTransfer(fine, coarse)
            for fine, coarse in zip(self.hidden_sizes[:-1], self.hidden_sizes[1:])
        )
        self.coarse_to_fine = nn.ModuleList(
            _DirectedTransfer(coarse, fine)
            for fine, coarse in zip(self.hidden_sizes[:-1], self.hidden_sizes[1:])
        )
        if pooling != "legacy":
            # Keep legacy initialization/RNG and all unchanged edge weights
            # identical. Both new controls build the same additional layers.
            with torch.random.fork_rng(devices=[]):
                self.adaptive_pool = _AdaptiveFinePooling(self.hidden_sizes[0], self.hidden_sizes[1])

    def forward(self, features: Sequence[torch.Tensor], *,
                return_predictions: bool = False
                ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        features = tuple(features)
        if len(features) != len(self.hidden_sizes):
            raise ValueError("OccupancyTransfer feature count does not match hidden_sizes.")
        batch = features[0].shape[0] if features[0].ndim == 4 else None
        for index, (feature, channels) in enumerate(zip(features, self.hidden_sizes)):
            if (feature.ndim != 4 or feature.shape[:2] != (batch, channels)
                    or min(feature.shape[-2:]) < 1):
                raise ValueError(f"OccupancyTransfer level {index + 1} must be matching BCHW features.")
            if index and feature.shape[-2:] != tuple(
                (size + 1) // 2 for size in features[index - 1].shape[-2:]
            ):
                raise ValueError("OccupancyTransfer requires adjacent coarse sizes ceil(fine_size / 2).")

        predictions = tuple(head(feature) for head, feature in zip(self.prediction_heads, features))
        # FP32 sigmoid/product avoid unnecessary precision loss when occupancy
        # is small under autocast. Cues are cast to the feature dtype at the gate.
        probabilities = tuple(prediction.float().sigmoid() for prediction in predictions)
        presence = tuple(probability[:, :1] for probability in probabilities)
        occupied = tuple(probability[:, :1] * probability[:, 1:2]
                         for probability in probabilities)
        updates = [torch.zeros_like(feature) for feature in features]

        for index, (down, up) in enumerate(zip(self.fine_to_coarse, self.coarse_to_fine)):
            # Read only pre-exchange features and predictions. Do not let the
            # first edge update become the sender on a later edge in this pass.
            fine, coarse = features[index], features[index + 1]
            fine_presence = F.max_pool2d(presence[index], 2, 2, ceil_mode=True)
            fine_occupied = F.avg_pool2d(occupied[index], 2, 2, ceil_mode=True,
                                        count_include_pad=False)
            down_cues = _edge_cues(
                presence[index + 1], occupied[index + 1], fine_presence, fine_occupied, self.cues,
            )
            pooled = None
            if index == 0 and self.pooling != "legacy":
                pooled = self.adaptive_pool(
                    fine, coarse, presence[index], occupied[index], cues=self.cues,
                    adaptive=self.pooling == "adaptive",
                )
            updates[index + 1] = updates[index + 1] + down(
                fine, coarse, down_cues, downsample=True, pooled_source=pooled,
            )

            target_size = fine.shape[-2:]
            coarse_presence = _upsample_to_fine(presence[index + 1], target_size)
            coarse_occupied = _upsample_to_fine(occupied[index + 1], target_size)
            up_cues = _edge_cues(
                presence[index], occupied[index], coarse_presence, coarse_occupied, self.cues,
            )
            updates[index] = updates[index] + up(
                coarse, fine, up_cues, downsample=False,
            )

        updated = tuple(feature + update for feature, update in zip(features, updates))
        return updated, predictions if return_predictions else ()


def occupancy_losses(predictions: Sequence[torch.Tensor], masks: torch.Tensor,
                     strides: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return equally level-averaged presence and conditional-fraction BCE.

    Masks are binary BHW (or B1HW); labels other than 0/1 are ignored. Targets
    use fixed, non-overlapping nominal-stride cells, not adaptive resizing.
    Partial border cells average only valid pixels. A level's fraction loss
    uses only cells containing foreground, and is differentiably zero for an
    all-background batch. Empty/fully ignored cells cannot introduce NaNs.
    The caller chooses the weights of these auxiliary losses.
    """
    predictions, strides = tuple(predictions), tuple(strides)
    if not predictions or len(predictions) != len(strides):
        raise ValueError("occupancy_losses requires matching nonempty predictions and strides.")
    if any(type(stride) is not int or stride < 1 for stride in strides):
        raise ValueError("Occupancy strides must be positive integers.")
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or min(masks.shape[-2:]) < 1:
        raise ValueError("Occupancy masks must have shape BHW or B1HW.")

    presence_losses, fraction_losses = [], []
    for prediction, stride in zip(predictions, strides):
        expected_size = tuple((size + stride - 1) // stride for size in masks.shape[-2:])
        if (prediction.ndim != 4 or prediction.shape[:2] != (masks.shape[0], 2)
                or prediction.shape[-2:] != expected_size):
            raise ValueError(
                "Occupancy prediction shape must match the mask's ceil-sized nominal-stride grid."
            )
        with torch.no_grad():
            labels = masks.to(device=prediction.device)
            valid = ((labels == 0) | (labels == 1)).unsqueeze(1).float()
            foreground = (labels == 1).unsqueeze(1).float()
            valid_fraction = F.avg_pool2d(valid, stride, stride, ceil_mode=True,
                                           count_include_pad=False)
            foreground_fraction = F.avg_pool2d(foreground, stride, stride, ceil_mode=True,
                                                count_include_pad=False)
            target_fraction = foreground_fraction / valid_fraction.clamp_min(1e-12)
            target_presence = F.max_pool2d(foreground, stride, stride, ceil_mode=True)
            valid_cells = valid_fraction > 0
            positive_cells = (target_presence > 0) & valid_cells

        logits = prediction.float()
        presence_bce = F.binary_cross_entropy_with_logits(
            logits[:, :1], target_presence, reduction="none",
        )
        fraction_bce = F.binary_cross_entropy_with_logits(
            logits[:, 1:2], target_fraction, reduction="none",
        )
        presence_losses.append(
            (presence_bce * valid_cells).sum() / valid_cells.sum().clamp_min(1)
        )
        fraction_losses.append(
            (fraction_bce * positive_cells).sum() / positive_cells.sum().clamp_min(1)
        )
    return torch.stack(presence_losses).mean(), torch.stack(fraction_losses).mean()
