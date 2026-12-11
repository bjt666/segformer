"""Configuration loading and validation; all paths are relative to the cwd."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import yaml

from .input_scale import validate_input_scale


SPECTRAL_REFINEMENT_MODES = ("off", "concat", "local")
TRAINING_LOSSES = ("cross_entropy", "cross_entropy_contrastive", "cross_entropy_lovasz")
MASK_ENCODINGS = ("legacy", "ignore255")
PYRAMID_STRIDES = (4, 8, 16, 32)
OCCUPANCY_GATE_CUES = ("features", "presence", "presence_occupancy")
OCCUPANCY_POOLING = ("legacy", "uniform", "adaptive")

DEFAULTS: dict[str, Any] = {
    "data_root": "dataset", "mask_encoding": "legacy", "output_dir": None, "epochs": 100,
    "batch_size": 8, "num_workers": 4, "seed": 42, "device": "cuda",
    "pretrained": True, "pretrained_model": "nvidia/mit-b0",
    "input_channels": [3, 2, 1], "input_bands": ["NIR", "R", "G"],
    "input_scale": 1.0,
    "dense_encoder": False,
    "shared_scale": "off", "shared_scale_stages": [2, 3], "shared_scale_width": 32,
    "encoder_lr": 6e-5, "decoder_lr": 6e-4, "weight_decay": 0.01,
    "loss": "cross_entropy", "log_every": 20, "visualization_samples": 8,
    "lovasz_weight": 0.1,
    "contrastive_weight": 0.1, "contrastive_temperature": 0.1,
    "contrastive_samples": 128, "contrastive_warmup_epochs": 5,
    "module_a": False, "module_b": False,
    "native_scale_selection": False, "native_scale_radii": [4, 8, 16, 32, 64],
    "native_scale_weight": 0.05,
    "occupancy_transfer": False, "occupancy_gate_cues": "presence_occupancy", "occupancy_pooling": "legacy",
    "presence_loss_weight": 0.1, "occupancy_loss_weight": 0.1,
    "progressive_decoder": False,
    "local_kernels": [3, 5, 7], "refinement_stages": [1, 2],
    "gate_mode": "deep_shallow", "gate_reduction": 4,
    "gate_init_probability": 1 / 3, "residual_init_std": 0.001,
    "decoder_fusion": "mlp", "decoder_upsampling": "bilinear",
    "upsample_channels": [64, 32],
    "freqfusion": False, "freqfusion_compressed_channels": 64,
    "freqfusion_lowpass_kernel": 5, "freqfusion_highpass_kernel": 3,
    "freqfusion_resample_groups": 4, "freqfusion_checkpoint": True,
    "freqfusion_chunk_size": 32,
    "spectral_refinement": "off",
    "error_refinement": False, "error_refinement_mode": "gated", "error_refinement_channels": 32,
    "error_max_correction": 4.0, "error_risk_weight": 0.1, "error_coarse_weight": 0.2,
    "encoder_unravel": False, "unravel_channels": 128, "unravel_kernel": 7,
    "unravel_quality_channels": 64, "unravel_residual_scale": 0.1,
    "encoder_discrimination": False, "discrimination_mode": "feedback",
    "discrimination_channels": 32, "discrimination_temperature": 0.2,
    "discrimination_aux_weight": 0.2,
    "dual_encoder": False, "dual_interaction": True, "dual_highres": True,
    "dual_highres_channels": 64, "dual_highres_blocks": 3,
    "dual_residual_scale": 0.1, "cnn_pretrained_model": "imagenet1k_v2",
}


def read_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with Path(path).open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    unknown = set(values) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    return values


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULTS)


def add_pyramid_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dense-encoder", action=argparse.BooleanOptionalAction, default=None,
                        help="Use stride 2 instead of stride 4 in the first MiT patch embedding")
    parser.add_argument("--native-scale-selection", action=argparse.BooleanOptionalAction, default=None,
                        help="Module A: native-scale receptive-field selection")
    parser.add_argument("--occupancy-transfer", action=argparse.BooleanOptionalAction, default=None,
                        help="Module B: bidirectional transfer between adjacent pyramid levels")
    parser.add_argument("--progressive-decoder", action=argparse.BooleanOptionalAction, default=None,
                        help="Module C: progressive fusion and learned feature upsampling")
    parser.add_argument("--occupancy-gate-cues", choices=OCCUPANCY_GATE_CUES)
    parser.add_argument("--occupancy-pooling", choices=OCCUPANCY_POOLING,
                        help="Fine-to-coarse F1 to F2 pooling when occupancy transfer is enabled")
    for weight in ("native_scale_weight", "presence_loss_weight", "occupancy_loss_weight"):
        parser.add_argument("--" + weight.replace("_", "-"), type=float)


def decoder_options(config: dict[str, Any]) -> tuple[str, str]:
    if config.get("progressive_decoder", False):
        return "progressive", "learned"
    return config["decoder_fusion"], config["decoder_upsampling"]


def pyramid_strides(config: dict[str, Any]) -> tuple[int, ...]:
    return tuple(stride // 2 for stride in PYRAMID_STRIDES) if config.get("dense_encoder") else PYRAMID_STRIDES


def validate_mask_encoding(encoding: str) -> str:
    if encoding not in MASK_ENCODINGS:
        raise ValueError(f"mask_encoding must be one of {', '.join(MASK_ENCODINGS)}.")
    return encoding


def validate_config(config: dict[str, Any]) -> None:
    validate_input_scale(config["input_scale"])
    validate_mask_encoding(config.get("mask_encoding", "legacy"))
    for key in ("dense_encoder", "native_scale_selection", "occupancy_transfer", "progressive_decoder"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be true or false.")
    if config["decoder_fusion"] not in ("mlp", "progressive"):
        raise ValueError("decoder_fusion must be mlp or progressive.")
    if config["decoder_upsampling"] not in ("bilinear", "learned"):
        raise ValueError("decoder_upsampling must be bilinear or learned.")
    fusion, upsampling = decoder_options(config)
    config = dict(config, decoder_fusion=fusion, decoder_upsampling=upsampling)
    if config["native_scale_selection"] or config["occupancy_transfer"]:
        if config["input_scale"] != 1.0:
            raise ValueError("Native-scale A/B require input_scale: 1.0 so features align with native mask cells.")
        if config["shared_scale"] != "off" or any(config[key] for key in (
            "dual_encoder", "encoder_discrimination", "error_refinement",
        )):
            raise ValueError("Native-scale A/B require the single-pyramid SegFormer forward path.")
    radii = config["native_scale_radii"]
    if (not isinstance(radii, list) or not radii
            or any(type(radius) is not int or radius < 1 for radius in radii)
            or radii != sorted(set(radii))
            or not all(any(radius % stride == 0 for radius in radii) for stride in pyramid_strides(config))):
        raise ValueError("native_scale_radii must be increasing positive integers with a valid bin at each MiT stride.")
    if config["occupancy_gate_cues"] not in OCCUPANCY_GATE_CUES:
        raise ValueError(f"occupancy_gate_cues must be one of {', '.join(OCCUPANCY_GATE_CUES)}.")
    if config["occupancy_pooling"] not in OCCUPANCY_POOLING:
        raise ValueError(f"occupancy_pooling must be one of {', '.join(OCCUPANCY_POOLING)}.")
    for key in ("native_scale_weight", "presence_loss_weight", "occupancy_loss_weight"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    if config["shared_scale"] not in ("off", "plain", "interaction"):
        raise ValueError("shared_scale must be off, plain or interaction.")
    stages = config["shared_scale_stages"]
    if (not isinstance(stages, list) or not stages
            or any(type(stage) is not int or stage not in (2, 3) for stage in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError("shared_scale_stages must contain unique stage numbers from 2 and 3.")
    width = config["shared_scale_width"]
    if type(width) is not int or width < 4 or width % 4:
        raise ValueError("shared_scale_width must be at least four and divisible by four.")
    if config["shared_scale"] != "off":
        if config["input_scale"] != 2.0:
            raise ValueError("Shared-scale experiments require input_scale: 2.0 and native context input.")
        if any(config[key] for key in ("module_a", "module_b", "encoder_unravel",
                                      "encoder_discrimination", "dual_encoder", "error_refinement")):
            raise ValueError("Shared-scale experiments require the other encoder/refinement branches OFF.")
        if config["spectral_refinement"] != "off" or config["loss"] == "cross_entropy_contrastive":
            raise ValueError("Shared-scale experiments require spectral/contrastive refinement OFF.")
        if config["decoder_fusion"] != "progressive" or config["decoder_upsampling"] != "learned":
            raise ValueError("Shared-scale experiments require progressive fusion and learned upsampling.")
    for key in ("epochs", "batch_size", "log_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("num_workers", "visualization_samples", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    for key in ("encoder_lr", "decoder_lr"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if type(config["weight_decay"]) not in (int, float) or not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative.")
    if type(config["pretrained"]) is not bool:
        raise ValueError("pretrained must be true or false.")
    for key in ("module_a", "module_b", "freqfusion", "freqfusion_checkpoint", "encoder_discrimination",
                "dual_encoder", "dual_interaction", "dual_highres", "encoder_unravel", "error_refinement"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be true or false.")
    if config["module_b"] and not config["module_a"]:
        raise ValueError("module_b selects module_a branches and requires module_a: true.")
    if config["error_refinement_mode"] not in ("gated", "auxiliary", "plain"):
        raise ValueError("error_refinement_mode must be gated, auxiliary or plain.")
    error_width = config["error_refinement_channels"]
    if type(error_width) is not int or error_width < 4 or error_width % 4:
        raise ValueError("error_refinement_channels must be positive, at least four and divisible by four.")
    for key in ("error_max_correction", "error_risk_weight"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    weight = config["error_coarse_weight"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight < 1:
        raise ValueError("error_coarse_weight must be finite and in [0, 1).")
    if config["error_refinement"]:
        if any(config[key] for key in ("module_a", "module_b", "encoder_unravel", "encoder_discrimination", "dual_encoder")):
            raise ValueError("Error refinement experiments require legacy A/B, Unravel, discrimination and dual encoder OFF.")
        if config["spectral_refinement"] != "off" or config["loss"] == "cross_entropy_contrastive":
            raise ValueError("Error refinement experiments require spectral refinement and contrastive training OFF.")
    width = config["unravel_channels"]
    if type(width) is not int or width < 16 or width % 4:
        raise ValueError("unravel_channels must be at least 16 and divisible by four.")
    quality_width = config["unravel_quality_channels"]
    if type(quality_width) is not int or quality_width < 16 or quality_width % 2:
        raise ValueError("unravel_quality_channels must be even and at least 16.")
    kernel = config["unravel_kernel"]
    if type(kernel) is not int or not 3 <= kernel <= 15 or kernel % 2 != 1:
        raise ValueError("unravel_kernel must be an odd integer from 3 to 15.")
    scale = config["unravel_residual_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("unravel_residual_scale must be finite and in (0, 1].")
    if config["encoder_unravel"] and any(config[key] for key in (
        "module_a", "module_b", "encoder_discrimination", "dual_encoder"
    )):
        raise ValueError("F2 Unravel experiments require legacy A/B, encoder_discrimination and dual_encoder OFF.")
    for key in ("dual_highres_channels", "dual_highres_blocks"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    scale = config["dual_residual_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("dual_residual_scale must be finite and in (0, 1].")
    if config["dual_encoder"]:
        if config["module_a"] or config["module_b"] or config["encoder_discrimination"]:
            raise ValueError("Dual encoder experiments require legacy A/B and encoder_discrimination OFF.")
        if config["decoder_fusion"] != "progressive" or config["decoder_upsampling"] != "learned":
            raise ValueError("Dual encoder requires progressive fusion and learned upsampling.")
    if config["discrimination_mode"] not in ("feedback", "auxiliary"):
        raise ValueError("discrimination_mode must be feedback or auxiliary.")
    if type(config["discrimination_channels"]) is not int or config["discrimination_channels"] < 2:
        raise ValueError("discrimination_channels must be an integer of at least two.")
    temperature = config["discrimination_temperature"]
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("discrimination_temperature must be finite and positive.")
    auxiliary_weight = config["discrimination_aux_weight"]
    if type(auxiliary_weight) not in (int, float) or not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
        raise ValueError("discrimination_aux_weight must be finite and nonnegative.")
    if config["encoder_discrimination"] and config["discrimination_mode"] == "auxiliary" and auxiliary_weight == 0:
        raise ValueError("Auxiliary-only discrimination requires discrimination_aux_weight > 0.")
    if config["spectral_refinement"] not in SPECTRAL_REFINEMENT_MODES:
        raise ValueError("spectral_refinement must be off, concat or local.")
    if config["spectral_refinement"] != "off":
        if config["decoder_upsampling"] != "learned":
            raise ValueError("Spectral refinement requires decoder_upsampling: learned.")
        if config["input_channels"] != [3, 2, 1]:
            raise ValueError("Spectral refinement requires NIR/R/G input_channels: [3, 2, 1].")
    upsample_channels = config["upsample_channels"]
    if not isinstance(upsample_channels, list) or len(upsample_channels) != 2 or any(
        type(channels) is not int or channels < 1 for channels in upsample_channels
    ):
        raise ValueError("upsample_channels must contain two positive integer channel counts.")
    if (config["module_a"] or config["module_b"]) and (
        config["decoder_fusion"] != "mlp" or config["decoder_upsampling"] != "bilinear"
        or config["freqfusion"]
    ):
        raise ValueError(
            "Decoder redesign/FreqFusion experiments require module_a: false and module_b: false. "
            "Use the original mlp/bilinear decoder for the earlier A/B experiments."
        )
    for key in ("freqfusion_compressed_channels", "freqfusion_resample_groups", "freqfusion_chunk_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if config["freqfusion_compressed_channels"] < 8:
        raise ValueError("freqfusion_compressed_channels must be at least eight.")
    for key in ("freqfusion_lowpass_kernel", "freqfusion_highpass_kernel"):
        kernel = config[key]
        if type(kernel) is not int or not 3 <= kernel <= 15 or kernel % 2 != 1:
            raise ValueError(f"{key} must be an odd integer from 3 to 15.")
    kernels = config["local_kernels"]
    if not isinstance(kernels, list) or not kernels or any(
        type(kernel) is not int or not 3 <= kernel <= 31 or kernel % 2 != 1
        for kernel in kernels
    ):
        raise ValueError("local_kernels must be a nonempty list of odd integers from 3 to 31.")
    stages = config["refinement_stages"]
    if not isinstance(stages, list) or not stages or any(
        type(stage) is not int or stage not in (1, 2) for stage in stages
    ) or len(set(stages)) != len(stages):
        raise ValueError("refinement_stages must contain unique stage numbers from 1 and 2.")
    if config["gate_mode"] not in ("shallow", "deep_shallow"):
        raise ValueError("gate_mode must be shallow or deep_shallow.")
    if type(config["gate_reduction"]) is not int or config["gate_reduction"] < 1:
        raise ValueError("gate_reduction must be a positive integer.")
    probability = config["gate_init_probability"]
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 < probability < 1:
        raise ValueError("gate_init_probability must be finite and strictly between 0 and 1.")
    initial_std = config["residual_init_std"]
    if type(initial_std) not in (int, float) or not math.isfinite(initial_std) or initial_std < 0:
        raise ValueError("residual_init_std must be finite and nonnegative.")
    for key in ("data_root", "device", "pretrained_model", "cnn_pretrained_model"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} must be a nonempty string.")
    if config["output_dir"] is not None and (not isinstance(config["output_dir"], str) or not config["output_dir"]):
        raise ValueError("output_dir must be null or a nonempty string.")
    channels = config["input_channels"]
    if not isinstance(channels, list) or not channels or any(
        type(channel) is not int or channel not in range(4) for channel in channels
    ) or len(set(channels)) != len(channels):
        raise ValueError("input_channels must contain unique indices from 0 to 3.")
    bands = config["input_bands"]
    if not isinstance(bands, list) or len(bands) != len(channels) or any(
        not isinstance(band, str) or not band for band in bands
    ):
        raise ValueError("input_bands must name each selected channel.")
    if config["loss"] not in TRAINING_LOSSES:
        raise ValueError(f"loss must be one of {', '.join(TRAINING_LOSSES)}.")
    if config["loss"] == "cross_entropy_lovasz":
        weight = config["lovasz_weight"]
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("lovasz_weight must be finite and positive.")
    if config["loss"] == "cross_entropy_contrastive":
        if config["decoder_upsampling"] != "learned" or config["dual_encoder"] or config["encoder_discrimination"]:
            raise ValueError("Contrastive training requires learned upsampling and the single MiT encoder.")
        if 3 not in channels:
            raise ValueError("Contrastive training requires the NIR source band (input channel index 3).")
        for key in ("contrastive_weight", "contrastive_temperature"):
            value = config[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive.")
        if type(config["contrastive_samples"]) is not int or config["contrastive_samples"] < 1:
            raise ValueError("contrastive_samples must be a positive integer.")
        warmup = config["contrastive_warmup_epochs"]
        if type(warmup) is not int or not 0 <= warmup < config["epochs"]:
            raise ValueError("contrastive_warmup_epochs must be nonnegative and less than epochs.")


def save_config(config: dict[str, Any], path: Path) -> None:
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
