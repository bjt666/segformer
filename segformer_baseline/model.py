"""MiT encoder initialization and offline checkpoint reconstruction."""

from __future__ import annotations

import copy
import logging
from itertools import accumulate
from operator import mul

import torch
from transformers import SegformerConfig, SegformerForImageClassification, SegformerForSemanticSegmentation

from .config import DEFAULTS, decoder_options, default_config, pyramid_strides, validate_config
from .decoder import DecoderHead, DecoderSegformerForSemanticSegmentation
from .discrimination import DiscriminativeEncoder, DiscriminationSegformerForSemanticSegmentation
from .error_refinement import ErrorRefinement, ErrorRefinementSegformer
from .hybrid import DualEncoder, DualSegformerForSemanticSegmentation, HighResolutionFusion
from .input_scale import checkpoint_input_scale, validate_input_scale
from .native_scale import NativeScaleSelection
from .occupancy_transfer import OccupancyTransfer
from .refinement import RefinedDecodeHead
from .shared_scale import SharedScaleFusion, SharedScaleSegformer
from .unravel import UnravelEncoder


ARCHITECTURE_FIELDS = (
    "dense_encoder",
    "shared_scale", "shared_scale_stages", "shared_scale_width",
    "module_a", "module_b", "local_kernels", "refinement_stages", "gate_mode",
    "native_scale_selection", "native_scale_radii", "native_scale_weight",
    "occupancy_transfer", "occupancy_gate_cues", "occupancy_pooling", "presence_loss_weight", "occupancy_loss_weight",
    "progressive_decoder",
    "gate_reduction", "gate_init_probability", "residual_init_std",
    "decoder_fusion", "decoder_upsampling", "upsample_channels",
    "freqfusion", "freqfusion_compressed_channels", "freqfusion_lowpass_kernel",
    "freqfusion_highpass_kernel", "freqfusion_resample_groups", "freqfusion_checkpoint",
    "freqfusion_chunk_size", "spectral_refinement",
    "encoder_discrimination", "discrimination_mode", "discrimination_channels",
    "discrimination_temperature", "discrimination_aux_weight",
    "dual_encoder", "dual_interaction", "dual_highres", "dual_highres_channels",
    "dual_highres_blocks", "dual_residual_scale",
    "encoder_unravel", "unravel_channels", "unravel_kernel",
    "unravel_quality_channels", "unravel_residual_scale",
    "error_refinement", "error_refinement_mode", "error_refinement_channels",
    "error_max_correction", "error_risk_weight", "error_coarse_weight",
)


def architecture_from_config(config: dict) -> dict:
    """Canonical, serializable switches; absent fields describe the original model."""
    if not isinstance(config, dict):
        raise ValueError("Model architecture metadata must be a mapping.")
    architecture = {key: copy.deepcopy(config.get(key, DEFAULTS[key])) for key in ARCHITECTURE_FIELDS}
    validation = default_config()
    validation.update(architecture)
    if architecture["shared_scale"] != "off":
        validation["input_scale"] = 2.0
    if architecture["spectral_refinement"] != "off":
        validation["input_channels"] = config.get("input_channels", validation["input_channels"])
    if "input_scale" in config:
        validation["input_scale"] = config["input_scale"]
    validate_config(validation)
    architecture["decoder_fusion"], architecture["decoder_upsampling"] = decoder_options(architecture)
    # Stage order does not change the computation or state-dict layout.
    architecture["refinement_stages"] = sorted(architecture["refinement_stages"])
    architecture["shared_scale_stages"] = sorted(architecture["shared_scale_stages"])
    return architecture


def checkpoint_architecture(checkpoint: dict) -> dict:
    """Check all saved architecture descriptions rather than guessing from weights."""
    descriptions = []
    if "architecture" in checkpoint:
        descriptions.append(("architecture", checkpoint["architecture"]))
    model_config = checkpoint["model_config"]
    if "local_refinement" in model_config:
        descriptions.append(("model_config.local_refinement", model_config["local_refinement"]))
    saved_config = checkpoint.get("config", {})
    if any(key in saved_config for key in ARCHITECTURE_FIELDS):
        descriptions.append(("config", saved_config))
    if not descriptions:
        return architecture_from_config({})
    name, raw = descriptions[0]
    architecture = architecture_from_config(raw)
    for other_name, other_raw in descriptions[1:]:
        if architecture_from_config(other_raw) != architecture:
            raise ValueError(f"Checkpoint architecture metadata disagree: {name} vs {other_name}.")
    return architecture


def model_architecture(model) -> dict:
    return architecture_from_config(getattr(model.config, "local_refinement", {}))


def checkpoint_model_signature(checkpoint: dict) -> dict:
    """Compare model settings while allowing optional metadata added to old runs."""
    settings = SegformerConfig.from_dict(checkpoint["model_config"]).to_dict()
    settings["input_scale"] = checkpoint_input_scale(checkpoint)
    for key in ("local_refinement", "architectures", "transformers_version", "_name_or_path"):
        settings.pop(key, None)
    return settings


def model_parameter_counts(model) -> dict:
    """Parameter counts only; no FLOPs or timing estimates are inferred."""
    count = lambda module: sum(parameter.numel() for parameter in module.parameters())
    encoder = count(model.segformer)
    dual = model.segformer.encoder if isinstance(model.segformer.encoder, DualEncoder) else None
    cnn = count(dual.cnn) if dual is not None else 0
    exchange = count(dual.exchanges) if dual is not None else 0
    highres = count(dual.high_resolution_branch) if dual is not None and hasattr(dual, "high_resolution_branch") else 0
    recovery = getattr(model.decode_head, "learned_upsampling", None)
    highres_fusion = count(recovery.high_resolution_fusion) if (
        recovery is not None and hasattr(recovery, "high_resolution_fusion")
    ) else 0
    discrimination = count(model.segformer.encoder.discrimination) if (
        isinstance(model.segformer.encoder, DiscriminativeEncoder)
    ) else 0
    unravel = count(model.segformer.encoder.unravel) if isinstance(model.segformer.encoder, UnravelEncoder) else 0
    decoder = count(model.decode_head)
    freqfusion = count(model.decode_head.freqfusion_blocks) if (
        isinstance(model.decode_head, DecoderHead) and model.decode_head.freqfusion
    ) else 0
    spectral_refinement = count(model.decode_head.spectral_refinement) if (
        hasattr(model.decode_head, "spectral_refinement")
    ) else 0
    if isinstance(model.decode_head, RefinedDecodeHead):
        original_decoder = count(model.decode_head.original_head)
        refinement, redesign = decoder - original_decoder, 0
    elif isinstance(model.decode_head, DecoderHead):
        refinement = 0
        if model.decode_head.fusion == "mlp" and model.decode_head.upsampling == "bilinear":
            original_decoder, redesign = decoder - freqfusion, 0
        else:
            # Replacement head, excluding the separately reported FF modules.
            original_decoder, redesign = 0, decoder - freqfusion - highres_fusion - spectral_refinement
    else:
        original_decoder, refinement, redesign = decoder, 0, 0
    return {"total": count(model), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "encoder": encoder, "encoder_backbone": encoder - discrimination - exchange - highres - unravel,
            "mit_encoder": encoder - discrimination - cnn - exchange - highres - unravel,
            "cnn_encoder": cnn, "cross_interaction": exchange,
            "high_resolution_branch": highres, "high_resolution_fusion": highres_fusion,
            "encoder_discrimination": discrimination,
            "encoder_unravel": unravel,
            "native_scale_selection": count(model.native_scale_selection) if hasattr(model, "native_scale_selection") else 0,
            "occupancy_transfer": count(model.occupancy_transfer) if hasattr(model, "occupancy_transfer") else 0,
            "shared_scale_fusion": count(model.shared_scale_fusion) if hasattr(model, "shared_scale_fusion") else 0,
            "error_refinement": count(model.error_refinement) if hasattr(model, "error_refinement") else 0,
            "decoder": decoder, "original_decoder": original_decoder,
            "refinement": refinement, "decoder_redesign": redesign, "freqfusion": freqfusion,
            "spectral_refinement": spectral_refinement}


def optimizer_parameter_groups(model, config: dict) -> list[dict]:
    """Keep the two legacy groups; new random branch uses the decoder rate.

    With the branch disabled these lists preserve the original parameter order,
    so schema-2 optimizer checkpoints remain loadable without migration.
    """
    branch = (model.segformer.encoder.discrimination
              if isinstance(model.segformer.encoder, DiscriminativeEncoder) else None)
    new_parameters = list(branch.parameters()) if branch is not None else []
    if isinstance(model.segformer.encoder, UnravelEncoder):
        new_parameters.extend(model.segformer.encoder.unravel.parameters())
    if isinstance(model.segformer.encoder, DualEncoder):
        new_parameters.extend(model.segformer.encoder.new_parameters())
    if hasattr(model, "error_refinement"):
        new_parameters.extend(model.error_refinement.parameters())
    if hasattr(model, "shared_scale_fusion"):
        new_parameters.extend(model.shared_scale_fusion.parameters())
    if hasattr(model, "native_scale_selection"):
        new_parameters.extend(model.native_scale_selection.parameters())
    if hasattr(model, "occupancy_transfer"):
        new_parameters.extend(model.occupancy_transfer.parameters())
    new_ids = {id(parameter) for parameter in new_parameters}
    backbone = [parameter for parameter in model.segformer.parameters() if id(parameter) not in new_ids]
    decoder_and_branch = list(model.decode_head.parameters()) + new_parameters
    return [{"params": backbone, "lr": config["encoder_lr"]},
            {"params": decoder_and_branch, "lr": config["decoder_lr"]}]


def _uses_decoder_redesign(architecture: dict) -> bool:
    return architecture["decoder_fusion"] != "mlp" or architecture["decoder_upsampling"] != "bilinear"


def _uses_custom_decoder(architecture: dict) -> bool:
    return _uses_decoder_redesign(architecture) or architecture["freqfusion"]


def _attach_architecture(model, architecture: dict) -> None:
    # Retain the schema-2 metadata key so old A/B checkpoints remain readable.
    # It now describes optional encoder, decoder and refinement switches.
    model.config.local_refinement = copy.deepcopy(architecture)
    if architecture["shared_scale"] != "off" and getattr(model.config, "input_scale", 1.0) != 2.0:
        raise ValueError("Shared-scale models require input_scale: 2.0.")
    strides = pyramid_strides(architecture)
    if architecture["dense_encoder"] and tuple(model.config.strides) != (2, 2, 2, 2):
        raise ValueError("Dense encoder metadata requires MiT patch strides [2, 2, 2, 2].")
    if architecture["native_scale_selection"] or architecture["occupancy_transfer"]:
        if getattr(model.config, "input_scale", 1.0) != 1.0:
            raise ValueError("Native-scale A/B require input_scale: 1.0.")
        if not model.config.reshape_last_stage or tuple(accumulate(model.config.strides, mul)) != strides:
            raise ValueError(f"Native-scale A/B require four spatial MiT stages at strides {strides}.")
    if architecture["native_scale_selection"]:
        with torch.random.fork_rng(devices=[]):
            model.native_scale_selection = NativeScaleSelection(
                model.config.hidden_sizes, strides, architecture["native_scale_radii"],
            )
    if architecture["occupancy_transfer"]:
        with torch.random.fork_rng(devices=[]):
            model.occupancy_transfer = OccupancyTransfer(
                model.config.hidden_sizes, cues=architecture["occupancy_gate_cues"],
                pooling=architecture["occupancy_pooling"],
            )
    if _uses_custom_decoder(architecture):
        with torch.random.fork_rng(devices=[]):
            model.decode_head = DecoderHead(model.decode_head, model.config, architecture)
    elif architecture["module_a"]:
        # Only new CPU modules consume this forked RNG. The original encoder/head
        # initialization and the outer CPU/CUDA training RNG are retained.
        with torch.random.fork_rng(devices=[]):
            model.decode_head = RefinedDecodeHead(model.decode_head, model.config, architecture)
    if architecture["encoder_discrimination"]:
        with torch.random.fork_rng(devices=[]):
            model.segformer.encoder = DiscriminativeEncoder(model.segformer.encoder, model.config, architecture)
    if architecture["encoder_unravel"]:
        with torch.random.fork_rng(devices=[]):
            model.segformer.encoder = UnravelEncoder(model.segformer.encoder, model.config, architecture)
    if architecture["dual_encoder"]:
        with torch.random.fork_rng(devices=[]):
            model.segformer.encoder = DualEncoder(model.segformer.encoder, model.config, architecture)
        if architecture["dual_highres"]:
            with torch.random.fork_rng(devices=[]):
                model.decode_head.learned_upsampling.high_resolution_fusion = HighResolutionFusion(
                    architecture["upsample_channels"][0], architecture["dual_highres_channels"],
                    architecture["dual_residual_scale"],
                )
    if architecture["error_refinement"]:
        if model.config.num_labels != 2 or not model.config.reshape_last_stage:
            raise ValueError("Error refinement requires binary segmentation and four native spatial encoder stages.")
        with torch.random.fork_rng(devices=[]):
            model.error_refinement = ErrorRefinement(
                model.config.hidden_sizes, architecture["error_refinement_channels"],
                architecture["error_refinement_mode"], architecture["error_max_correction"],
            )
    if architecture["shared_scale"] != "off":
        if not model.config.reshape_last_stage:
            raise ValueError("Shared-scale fusion requires four spatial encoder features.")
        with torch.random.fork_rng(devices=[]):
            model.shared_scale_fusion = SharedScaleFusion(model.config.hidden_sizes, architecture)


def _new_model(model_config: SegformerConfig, architecture: dict) -> SegformerForSemanticSegmentation:
    model_class = (SharedScaleSegformer if architecture["shared_scale"] != "off"
                   else ErrorRefinementSegformer if architecture["error_refinement"]
                   else DualSegformerForSemanticSegmentation if architecture["dual_encoder"]
                   else DiscriminationSegformerForSemanticSegmentation if architecture["encoder_discrimination"]
                   else DecoderSegformerForSemanticSegmentation if _uses_custom_decoder(architecture)
                   or architecture["native_scale_selection"] or architecture["occupancy_transfer"]
                   else SegformerForSemanticSegmentation)
    return model_class(model_config)


def build_model(config: dict) -> SegformerForSemanticSegmentation:
    architecture = architecture_from_config(config)
    channels = config["input_channels"]
    if config["pretrained"]:
        source = SegformerForImageClassification.from_pretrained(config["pretrained_model"])
        model_config = SegformerConfig.from_dict(source.config.to_dict())
    else:
        source = None
        model_config = SegformerConfig()  # Default MiT-B0 architecture.
    model_config.num_channels = len(channels)
    if architecture["dense_encoder"]:
        if tuple(model_config.strides) != (4, 2, 2, 2):
            raise ValueError("Dense encoder expects the standard MiT patch layout before changing the first stride.")
        model_config.strides = [2, 2, 2, 2]
    model_config.input_scale = validate_input_scale(config.get("input_scale", 1.0))
    model_config.num_labels = 2
    model_config.id2label = {0: "background", 1: "target"}
    model_config.label2id = {"background": 0, "target": 1}
    model_config.architectures = ["SegformerForSemanticSegmentation"]
    model = _new_model(model_config, architecture)
    model.config.architectures = [type(model).__name__]
    if source is None:
        _attach_architecture(model, architecture)
        return model

    source_state, target_state = source.state_dict(), model.state_dict()
    copied = set()
    for key, target in target_state.items():
        if not key.startswith("segformer.") or key not in source_state:
            continue
        value = source_state[key]
        if key.endswith("patch_embeddings.0.proj.weight"):
            if value.ndim != 4 or value.shape[1] != 3:
                raise ValueError("The pretrained encoder must have a three-channel RGB input.")
            # GF B,G,R,NIR -> ImageNet B,G,R,mean(RGB) filters.
            filters = {0: value[:, 2], 1: value[:, 1], 2: value[:, 0], 3: value.mean(dim=1)}
            value = torch.stack([filters[channel] for channel in channels], dim=1)
        if target.shape != value.shape:
            raise ValueError(f"Incompatible encoder tensor {key}: {value.shape} vs {target.shape}")
        target.copy_(value)
        copied.add(key)
    missing = {key for key in target_state if key.startswith("segformer.")} - copied
    if missing:
        raise ValueError(f"Incomplete pretrained encoder: {sorted(missing)[:5]}")
    model.load_state_dict(target_state)
    _attach_architecture(model, architecture)
    if architecture["dual_encoder"]:
        model.segformer.encoder.cnn.load_pretrained(config["cnn_pretrained_model"], channels)
    logging.getLogger("segformer").info(
        "Loaded %s encoder tensors from %s; input=%s; decoder=%s/%s; freqfusion=%s; "
        "encoder_discrimination=%s/%s. Decoder and optional new branch initialized randomly.",
        len(copied), config["pretrained_model"], config["input_bands"],
        architecture["decoder_fusion"], architecture["decoder_upsampling"], architecture["freqfusion"],
        architecture["encoder_discrimination"], architecture["discrimination_mode"],
    )
    return model


def model_from_checkpoint(checkpoint: dict) -> SegformerForSemanticSegmentation:
    architecture = checkpoint_architecture(checkpoint)
    model_config = SegformerConfig.from_dict(checkpoint["model_config"])
    model_config.input_scale = checkpoint_input_scale(checkpoint)
    model = _new_model(model_config, architecture)
    _attach_architecture(model, architecture)
    model.load_state_dict(checkpoint["model"])
    return model
