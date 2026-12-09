"""Pixel-count diagnostics stratified by native-grid foreground occupancy.

These diagnostics use ground truth only to define evaluation strata. They do
not influence model predictions, routing, thresholds, training, or selection.
The reference grid stays in native image coordinates even when the network
internally resizes its input, so models are assessed on the same regions.
"""

from __future__ import annotations

import math

import numpy as np


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


class OccupancyDiagnostics:
    """Accumulate sparse-target recall and empty-region false-positive rates.

    A native stride of 16 is the F3 reference grid for an unscaled MiT input.
    Cells begin at the image's upper-left corner. For odd image dimensions,
    occupancy divides by the number of actual pixels in a partial edge cell;
    padding is never counted as background. All rates aggregate pixel counts,
    rather than averaging per-cell or per-image scores.
    """

    def __init__(self, stride: int = 16, occupancy_threshold: float = 0.25) -> None:
        if type(stride) is not int or stride < 1:
            raise ValueError("Occupancy stride must be a positive integer.")
        if not isinstance(occupancy_threshold, (int, float)) or isinstance(occupancy_threshold, bool):
            raise ValueError("Occupancy threshold must be a number in (0, 1].")
        if not math.isfinite(occupancy_threshold) or not 0 < occupancy_threshold <= 1:
            raise ValueError("Occupancy threshold must be finite and in (0, 1].")
        self.stride, self.occupancy_threshold = stride, float(occupancy_threshold)
        self._images = self._cells = self._pixels = self._foreground_pixels = 0
        self._positive_cells = 0
        self._sparse_images = self._sparse_cells = self._sparse_fg = self._sparse_tp = 0
        self._empty_images = self._empty_cells = self._empty_bg = self._empty_fp = 0
        self._background_images = self._background_bg = self._background_fp = 0

    def _cell_sums(self, pixels: np.ndarray, rows: int, columns: int) -> np.ndarray:
        height, width = pixels.shape
        if rows * self.stride != height or columns * self.stride != width:
            pixels = np.pad(pixels, ((0, rows * self.stride - height),
                                    (0, columns * self.stride - width)))
        return pixels.reshape(rows, self.stride, columns, self.stride).sum(axis=(1, 3), dtype=np.int64)

    def update(self, predicted: np.ndarray, target: np.ndarray) -> None:
        """Add one H,W prediction/target pair or a batch B,H,W of pairs.

        Values greater than zero denote foreground, including white=255 masks.
        Arrays must already have matching native pixel dimensions; logits and
        probability maps must be converted to class predictions beforehand.
        """
        predicted, target = np.asarray(predicted), np.asarray(target)
        if predicted.shape != target.shape or target.ndim not in (2, 3):
            raise ValueError("Occupancy predictions/targets must have equal H,W or B,H,W shapes.")
        if any(size < 1 for size in target.shape[-2:]):
            raise ValueError("Occupancy predictions/targets must have positive image dimensions.")
        for values in (predicted, target):
            if values.dtype.kind not in "buif" or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Occupancy predictions/targets must contain finite, nonnegative mask values.")
        if target.ndim == 2:
            predicted, target = predicted[None], target[None]
        for prediction, truth in zip(predicted, target):
            prediction, truth = prediction > 0, truth > 0
            height, width = truth.shape
            rows = (height + self.stride - 1) // self.stride
            columns = (width + self.stride - 1) // self.stride
            row_lengths = np.minimum(self.stride, height - np.arange(rows) * self.stride)
            column_lengths = np.minimum(self.stride, width - np.arange(columns) * self.stride)
            areas = row_lengths[:, None] * column_lengths[None, :]
            foreground = self._cell_sums(truth, rows, columns)
            true_positive = self._cell_sums(truth & prediction, rows, columns)
            false_positive = self._cell_sums(~truth & prediction, rows, columns)
            sparse = (foreground > 0) & (foreground <= self.occupancy_threshold * areas)
            empty = foreground == 0
            total_fg = int(foreground.sum())

            self._images += 1
            self._cells += rows * columns
            self._pixels += height * width
            self._foreground_pixels += total_fg
            self._positive_cells += int((foreground > 0).sum())
            self._sparse_images += int(sparse.any())
            self._sparse_cells += int(sparse.sum())
            self._sparse_fg += int(foreground[sparse].sum())
            self._sparse_tp += int(true_positive[sparse].sum())
            self._empty_images += int(empty.any())
            self._empty_cells += int(empty.sum())
            self._empty_bg += int(areas[empty].sum())
            self._empty_fp += int(false_positive[empty].sum())
            if total_fg == 0:
                self._background_images += 1
                self._background_bg += height * width
                self._background_fp += int(false_positive.sum())

    def report(self) -> dict:
        """Return JSON-safe counters and rates; zero denominators become None."""
        return {
            "native_stride": self.stride,
            "low_occupancy_upper_bound": self.occupancy_threshold,
            "rate_unit": "fraction",
            "num_images": self._images,
            "num_reference_cells": self._cells,
            "num_positive_reference_cells": self._positive_cells,
            "num_native_pixels": self._pixels,
            "num_foreground_pixels": self._foreground_pixels,
            "policy": (
                "Ground truth defines native-grid evaluation strata only. The fixed reference grid begins at "
                "the upper-left image corner; partial edge cells use actual valid pixel area. Rates aggregate "
                "pixel counts, not per-image/cell means. Empty-cell and all-background-tile strata overlap. "
                "Predictions are the same native-resolution class predictions used for ordinary metrics."
            ),
            "low_occupancy_positive_cells": {
                "condition": "0 < ground-truth foreground pixels / valid cell pixels <= upper bound",
                "num_images": self._sparse_images,
                "num_cells": self._sparse_cells,
                "target_foreground_pixels": self._sparse_fg,
                "true_positive_pixels": self._sparse_tp,
                "false_negative_pixels": self._sparse_fg - self._sparse_tp,
                "foreground_recall": _ratio(self._sparse_tp, self._sparse_fg),
            },
            "ground_truth_empty_cells": {
                "condition": "ground-truth foreground pixels in cell == 0",
                "num_images": self._empty_images,
                "num_cells": self._empty_cells,
                "background_pixels": self._empty_bg,
                "false_positive_pixels": self._empty_fp,
                "true_negative_pixels": self._empty_bg - self._empty_fp,
                "false_positive_rate": _ratio(self._empty_fp, self._empty_bg),
            },
            "all_background_tiles": {
                "condition": "ground-truth foreground pixels in whole image == 0",
                "num_images": self._background_images,
                "background_pixels": self._background_bg,
                "false_positive_pixels": self._background_fp,
                "true_negative_pixels": self._background_bg - self._background_fp,
                "false_positive_rate": _ratio(self._background_fp, self._background_bg),
            },
        }
