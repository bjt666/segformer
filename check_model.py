"""Check one training batch for shapes, gradients and GPU memory; no run is saved.

Random initialization is used unless --load-pretrained is requested. This
checks execution/memory only, not convergence or segmentation accuracy.
"""
from __future__ import annotations

import argparse
import json

import torch

from segformer_baseline.config import (
    MASK_ENCODINGS, TRAINING_LOSSES, add_pyramid_arguments, default_config, read_config, validate_config,
)
from segformer_baseline.contrastive import HardAlgaeContrastiveLoss
from segformer_baseline.dataset import IGNORE_LABEL
from segformer_baseline.engine import training_losses
from segformer_baseline.model import build_model, model_parameter_counts, optimizer_parameter_groups
from segformer_baseline.input_scale import input_scale_policy, scaled_size
from segformer_baseline.utils import resolve_device, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--input-scale", type=float)
    parser.add_argument("--device")
    parser.add_argument("--load-pretrained", action="store_true")
    parser.add_argument("--pretrained-model")
    parser.add_argument("--cnn-pretrained-model")
    parser.add_argument("--loss", choices=TRAINING_LOSSES)
    parser.add_argument("--mask-encoding", choices=MASK_ENCODINGS)
    add_pyramid_arguments(parser)
    args = parser.parse_args()
    config = dict(default_config(), **read_config(args.config))
    config["pretrained"] = args.load_pretrained
    config.update({key: value for key, value in vars(args).items() if key in config and value is not None})
    validate_config(config)
    if args.size < 32:
        parser.error("size must be at least 32 for the four-stage encoder")
    device = resolve_device(config["device"])
    set_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_model(config).to(device).train()
        optimizer = torch.optim.AdamW(optimizer_parameter_groups(model, config), weight_decay=config["weight_decay"])
        images = torch.randn(config["batch_size"], len(config["input_channels"]), args.size, args.size, device=device)
        masks = torch.randint(0, 2, (config["batch_size"], args.size, args.size), device=device)
        if config["native_scale_selection"] and config["native_scale_weight"] > 0:
            # A complete foreground component exercises the F1/F2 routing labels.
            masks.zero_()
            low, high = args.size // 4, 3 * args.size // 4
            masks[:, low:high, low:high] = 1
        if config["mask_encoding"] == "ignore255":
            masks[:, 0, 0] = IGNORE_LABEL
        contrastive = HardAlgaeContrastiveLoss(config) if config["loss"] == "cross_entropy_contrastive" else None
        lovasz_weight = config["lovasz_weight"] if config["loss"] == "cross_entropy_lovasz" else 0.0
        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)
        losses = training_losses(model, images, masks, criterion,
                                 contrastive=contrastive, contrastive_weight=config["contrastive_weight"],
                                 lovasz_weight=lovasz_weight)
        if contrastive is not None and losses["contrastive_loss"] is None:
            raise RuntimeError("The synthetic batch did not exercise the contrastive loss.")
        if lovasz_weight and losses["lovasz_loss"] is None:
            raise RuntimeError("The synthetic batch did not exercise the Lovasz loss.")
        if not torch.isfinite(losses["loss"]):
            raise FloatingPointError("Nonfinite preflight loss")
        losses["loss"].backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report = {"status": "passed", "batch_size": config["batch_size"], "image_size": args.size,
                  "input_scale": config["input_scale"], "model_input_size": list(scaled_size((args.size, args.size), config["input_scale"])),
                  "context_input_size": [args.size, args.size] if config["shared_scale"] != "off" else None,
                  "input_scale_policy": input_scale_policy(config),
                  "patch_strides": list(model.config.strides),
                  "device": str(device), "loss": losses["loss"].item(),
            "contrastive_loss": losses["contrastive_loss"].item() if contrastive is not None else None,
                  "parameters": model_parameter_counts(model),
                  "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                  "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else None}
        if lovasz_weight:
            report["lovasz_loss"] = losses["lovasz_loss"].item()
        for key in ("native_scale_loss", "presence_loss", "occupancy_loss"):
            if losses[key] is not None:
                report[key] = losses[key].item()
        if config["native_scale_selection"]:
            report["native_scale_radii_by_stage"] = model.native_scale_selection.valid_radii
        if config["error_refinement"]:
            report.update({"error_mode": config["error_refinement_mode"],
                           "error_risk_loss": losses["error_risk_loss"].item(),
                           "error_coarse_ce": losses["error_coarse_loss"].item(),
                           "error_fp_fn_targets": losses["error_counts"].tolist()})
        print(json.dumps(report, indent=2))
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("CUDA memory insufficient for this batch. Try a smaller --batch-size in this check; "
                         "use the same setting for the corresponding comparison experiment.")


if __name__ == "__main__":
    main()
