"""Predict a full GF scene with a trained SegFormer checkpoint."""

from mosaic import mosaic_parser, predict_raster
from segformer_baseline.checkpoint import load_checkpoint, preprocessing_from_checkpoint
from segformer_baseline.engine import resized_logits
from segformer_baseline.model import model_from_checkpoint
from segformer_baseline.utils import resolve_device


def main() -> None:
    args = mosaic_parser().parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    channels, mean, std = preprocessing_from_checkpoint(checkpoint)
    device = resolve_device(args.device)
    model = model_from_checkpoint(checkpoint).to(device).eval()
    del checkpoint

    def forward(images):
        return resized_logits(model, images, images.shape[-2:])

    for path in predict_raster(args, channels, mean, std, device, forward):
        print(path)


if __name__ == "__main__":
    main()
