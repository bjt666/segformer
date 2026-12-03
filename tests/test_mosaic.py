import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

try:
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin
except ModuleNotFoundError as error:
    if error.name != "rasterio":
        raise
    rasterio = None

if rasterio is not None:
    from mosaic import MASK_NODATA, PROBABILITY_NODATA, mosaic_parser, predict_raster


@unittest.skipIf(rasterio is None, "Install requirements-mosaic.txt for raster inference tests.")
class MosaicTest(unittest.TestCase):
    def test_weighted_blend_and_nodata_preserve_georeferencing(self):
        transform = from_origin(420000, 3700000, 16, 16)
        tile = 8
        values = np.tile(np.linspace(-1, 0.5, 13, dtype=np.float32), (15, 1))
        valid = np.ones(values.shape, dtype=bool)
        valid[1:3, 3:6] = False
        offsets = np.arange(tile, dtype=np.float32)[None, :] * 0.15
        weights = np.outer(np.hamming(tile), np.hamming(tile))
        summed = np.zeros_like(values, dtype=np.float64)
        total_weight = np.zeros_like(summed)

        def forward(images):
            foreground = images[:, 0] + torch.from_numpy(offsets)
            return torch.stack((torch.zeros_like(foreground), foreground), dim=1)

        for y in (0, 5, 7):
            for x in (0, 5):
                region = np.s_[y:y + tile, x:x + tile]
                probability = 1 / (1 + np.exp(-(values[region] + offsets)))
                summed[region] += probability * weights
                total_weight[region] += weights
        expected = summed / total_weight
        expected[~valid] = PROBABILITY_NODATA

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "scene.tif", root / "mask.tif"
            bands = np.stack([np.full_like(values, band) for band in (11, 21, 31)] + [values + 4])
            bands[3, ~valid] = -9999
            with rasterio.open(source, "w", driver="GTiff", width=13, height=15, count=4,
                               dtype="float32", nodata=-9999, crs="EPSG:32651", transform=transform) as out:
                out.write(bands)
            args = mosaic_parser().parse_args([
                "--checkpoint", "unused", "--input", str(source), "--output", str(target),
                "--tile-size", str(tile), "--stride", "5", "--batch-size", "2", "--save-probabilities",
            ])
            mask, probabilities = predict_raster(args, (3, 2, 1), [4, 31, 21], [1, 1, 1],
                                                 torch.device("cpu"), forward)
            with rasterio.open(mask) as output:
                self.assertEqual(output.transform, transform)
                self.assertEqual(output.crs.to_epsg(), 32651)
                self.assertEqual(output.nodata, MASK_NODATA)
                expected_mask = np.where(valid, (expected > 0.5) * 255, MASK_NODATA)
                np.testing.assert_array_equal(output.read(1), expected_mask)
            with rasterio.open(probabilities) as output:
                self.assertEqual(output.crs.to_epsg(), 32651)
                self.assertEqual(output.nodata, PROBABILITY_NODATA)
                np.testing.assert_allclose(output.read(1), expected, rtol=0, atol=1e-6)


    def test_nir_alpha_tag_does_not_hide_valid_zero_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "tagged.tif", root / "mask.tif"
            with rasterio.open(source, "w", driver="GTiff", width=5, height=3, count=4,
                               dtype="uint8", photometric="RGB", crs="EPSG:32651",
                               transform=from_origin(420000, 3700000, 16, 16)) as out:
                out.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
                data = np.ones((4, 3, 5), dtype=np.uint8)
                data[3] = 0
                out.write(data)
            with rasterio.open(source) as original:
                self.assertFalse(original.read_masks(2).any())

            def forward(images):
                self.assertEqual(images.shape[-2:], (8, 8))
                foreground = images[:, 0] + 1
                return torch.stack((torch.zeros_like(foreground), foreground), dim=1)

            args = mosaic_parser().parse_args([
                "--checkpoint", "unused", "--input", str(source), "--output", str(target),
                "--tile-size", "8", "--stride", "8",
            ])
            predict_raster(args, (3, 2, 1), [0, 0, 0], [1, 1, 1], torch.device("cpu"), forward)
            with rasterio.open(target) as output:
                np.testing.assert_array_equal(output.read(1), np.full((3, 5), 255, dtype=np.uint8))

if __name__ == "__main__":
    unittest.main()
