"""Overlap-weighted raster inference shared by the GF16 segmentation projects."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.enums import MaskFlags
from rasterio.windows import Window
import torch
from tqdm import tqdm


MASK_NODATA = 127
PROBABILITY_NODATA = -9999.0


def mosaic_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict a four-band GeoTIFF with overlapping windows.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Four-band B/G/R/NIR TIFF")
    parser.add_argument("--output", type=Path, required=True, help="Output mask TIFF")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser


def window_starts(length: int, tile_size: int, stride: int) -> list[int]:
    last = max(0, length - tile_size)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def output_profile(source, dtype: str, nodata: float) -> dict:
    return {
        "driver": "GTiff", "width": source.width, "height": source.height, "count": 1,
        "dtype": dtype, "nodata": nodata, "crs": source.crs, "transform": source.transform,
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
        "bigtiff": "IF_SAFER",
    }


def copy_spatial_tags(source, destination) -> None:
    gcps, gcp_crs = source.gcps
    if gcps:
        destination.gcps = (gcps, gcp_crs)
    if source.rpcs is not None:
        destination.rpcs = source.rpcs
    area_or_point = source.tags().get("AREA_OR_POINT")
    if area_or_point is not None:
        destination.update_tags(AREA_OR_POINT=area_or_point)


@torch.inference_mode()
def predict_raster(args, channels, mean, std, device, forward) -> list[Path]:
    """Blend foreground probabilities and flush completed rows as they become final."""
    channels = tuple(channels)
    if not channels or any(not isinstance(ch, int) or not 0 <= ch < 4 for ch in channels):
        raise ValueError("Expected zero-based checkpoint band indices from a four-band input.")
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if (
        mean.shape != (len(channels),) or std.shape != mean.shape
        or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()
    ):
        raise ValueError("Invalid normalization statistics in the run metadata.")
    mean = mean[:, None, None]
    std = np.maximum(std[:, None, None], 1e-6)

    tile_size, stride = args.tile_size, args.stride
    if not 1 <= stride <= tile_size or args.batch_size < 1 or not 0 < args.threshold < 1:
        raise ValueError("Require 1 <= stride <= tile-size, batch-size >= 1 and 0 < threshold < 1.")
    if args.output.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("--output must be a .tif or .tiff file.")

    mask_path = args.output.resolve()
    targets = [mask_path]
    if args.save_probabilities:
        targets.append(mask_path.with_name(f"{mask_path.stem}_probability{mask_path.suffix}"))
    for path in targets:
        if path == args.input.resolve():
            raise ValueError("The input raster cannot be an output.")
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mosaic-", dir=mask_path.parent) as staging:
        staged = [Path(staging) / target.name for target in targets]
        with rasterio.open(args.input) as source:
            if source.count != 4:
                raise ValueError(f"Expected B/G/R/NIR (four bands), found {source.count}.")
            if source.crs is None and not source.gcps[0] and source.rpcs is None:
                tqdm.write("Input has no CRS, GCPs or RPCs. The output keeps its pixel grid.")
            with rasterio.open(staged[0], "w", **output_profile(source, "uint8", MASK_NODATA)) as mask:
                copy_spatial_tags(source, mask)
                mask.set_band_description(1, "Sargassum mask: 0=background, 255=foreground")
                if len(staged) == 2:
                    with rasterio.open(
                        staged[1], "w", **output_profile(source, "float32", PROBABILITY_NODATA)
                    ) as probability:
                        copy_spatial_tags(source, probability)
                        probability.set_band_description(1, "Sargassum foreground probability")
                        blend_rows(source, mask, probability, args, channels, mean, std, device, forward)
                else:
                    blend_rows(source, mask, None, args, channels, mean, std, device, forward)
        # Publish the mask last so it marks a completed run.
        for temporary, final in reversed(list(zip(staged, targets))):
            if final.exists():
                raise FileExistsError(f"Output already exists: {final}")
            temporary.replace(final)
    return targets


def blend_rows(source, mask, probability, args, channels, mean, std, device, forward) -> None:
    tile_size = args.tile_size
    row_starts = window_starts(source.height, tile_size, args.stride)
    col_starts = window_starts(source.width, tile_size, args.stride)
    height = min(source.height, tile_size)
    width = min(source.width, tile_size)
    scores = np.zeros((height, source.width), dtype=np.float32)
    weights = np.zeros_like(scores)
    # Hamming weights stay positive, including at the outer edges of the scene.
    taper = np.outer(np.hamming(tile_size), np.hamming(tile_size)).astype(np.float32)
    taper = taper[:height, :width]
    bands = [band + 1 for band in channels]
    # Some four-band TIFFs tag NIR as alpha. It is a spectral band here.
    masks = [band for band in bands if not any(
        flag in source.mask_flag_enums[band - 1] for flag in (MaskFlags.alpha, MaskFlags.all_valid)
    )]

    with tqdm(total=len(row_starts) * len(col_starts), desc="Predict windows", unit="tile") as progress:
        for row, stop in zip(row_starts, row_starts[1:] + [source.height]):
            for start in range(0, len(col_starts), args.batch_size):
                columns = col_starts[start:start + args.batch_size]
                batch, valid_tiles = [], []
                for col in columns:
                    window = Window(col, row, width, height)
                    pixels = source.read(bands, window=window, out_dtype="float32")
                    valid = np.isfinite(pixels).all(axis=0)
                    if masks:
                        valid &= (source.read_masks(masks, window=window) > 0).all(axis=0)
                    if not valid.any():
                        continue
                    values = (np.where(valid[None], pixels, mean) - mean) / std
                    if (height, width) != (tile_size, tile_size):
                        values = np.pad(values, ((0, 0), (0, tile_size - height),
                                                 (0, tile_size - width)), mode="edge")
                    batch.append(values)
                    valid_tiles.append((col, valid))

                if batch:
                    images = torch.from_numpy(np.stack(batch)).to(device)
                    logits = forward(images)
                    if logits.shape != (len(batch), 2, tile_size, tile_size):
                        raise ValueError(f"Expected two class scores on the input grid, got {logits.shape}.")
                    predictions = logits.float().softmax(dim=1)[:, 1, :height, :width].cpu().numpy()
                    if not np.isfinite(predictions).all():
                        raise FloatingPointError("Model returned non-finite foreground probabilities.")
                    for prediction, (col, valid) in zip(predictions, valid_tiles):
                        local_weights = taper * valid
                        scores[:, col:col + width] += prediction * local_weights
                        weights[:, col:col + width] += local_weights
                progress.update(len(columns))

            flushed = stop - row
            section = slice(0, flushed)
            valid = weights[section] > 0
            blended = np.full(valid.shape, PROBABILITY_NODATA, dtype=np.float32)
            np.divide(scores[section], weights[section], out=blended, where=valid)
            result = np.full(valid.shape, MASK_NODATA, dtype=np.uint8)
            result[valid] = (blended[valid] > args.threshold).astype(np.uint8) * 255
            window = Window(0, row, source.width, flushed)
            mask.write(result, 1, window=window)
            if probability is not None:
                probability.write(blended, 1, window=window)

            # Future windows can overlap only the rows from stop onward.
            remaining = height - flushed
            for accumulator in (scores, weights):
                accumulator[:remaining] = accumulator[flushed:]
                accumulator[remaining:] = 0.0
