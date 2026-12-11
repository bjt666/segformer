"""Training and evaluation loops, with terminal bars and periodic log messages."""

from __future__ import annotations

import logging
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import pyramid_strides
from .contrastive import HardAlgaeContrastiveLoss
from .dataset import IGNORE_LABEL
from .error_diagnostics import ErrorDiagnostics
from .error_refinement import balanced_error_loss
from .input_scale import forward_with_input_scale, logits_on_grid
from .lovasz import foreground_lovasz_loss
from .metrics import confusion_matrix, metrics_from_confusion
from .native_scale import scale_targets
from .occupancy_diagnostics import OccupancyDiagnostics
from .occupancy_transfer import occupancy_losses


def resized_logits(model, images: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return logits_on_grid(forward_with_input_scale(model, images).logits, size)


def _scale_routing_loss(logits, targets) -> torch.Tensor:
    if len(logits) != len(targets):
        raise ValueError("Scale supervision requires one target for each supervised pyramid level.")
    losses, active = [], []
    for prediction, target in zip(logits, targets):
        if prediction.shape != target.shape:
            raise ValueError(f"Scale target shape {target.shape} does not match logits {prediction.shape}.")
        target = target.to(prediction.device, dtype=torch.float32, non_blocking=True)
        count = (target.sum(dim=1) > 0).sum()
        cross_entropy = -(target * F.log_softmax(prediction.float(), dim=1)).sum()
        losses.append(cross_entropy / count.clamp_min(1))
        active.append(count > 0)
    return torch.stack(losses).sum() / torch.stack(active).sum().clamp_min(1)


def _segmentation_loss(criterion, logits, masks, has_labels) -> torch.Tensor:
    # Mean CE is NaN when every label is ignored. Its CE gradients are zero
    # in that case, so use a finite zero without hiding failures on valid data.
    return torch.where(has_labels, criterion(logits, masks), 0.0)


def training_losses(model, images: torch.Tensor, masks: torch.Tensor, criterion, *,
                    contrastive: HardAlgaeContrastiveLoss | None = None,
                    contrastive_weight: float = 0.0, lovasz_weight: float = 0.0,
                    native_scale_targets=None) -> dict:
    """Combine segmentation CE and any active training-only supervision."""
    use_contrastive = contrastive is not None and contrastive_weight > 0
    settings = getattr(getattr(model, "config", None), "local_refinement", {})
    scale_weight = settings.get("native_scale_weight", 0) if settings.get("native_scale_selection") else 0
    use_occupancy = settings.get("occupancy_transfer", False) and (
        settings["presence_loss_weight"] > 0 or settings["occupancy_loss_weight"] > 0
    )
    forward_options = {}
    if use_contrastive:
        forward_options.update(return_dict=True, return_decoder_features=True)
    if scale_weight > 0 or use_occupancy:
        forward_options.update(return_dict=True, return_pyramid_aux=True)
    outputs = forward_with_input_scale(model, images, **forward_options)
    logits = outputs.logits
    if logits.shape[-2:] != masks.shape[-2:]:
        logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
    has_labels = (masks != IGNORE_LABEL).any()
    main_loss = _segmentation_loss(criterion, logits, masks, has_labels)
    auxiliary_logits = getattr(outputs, "auxiliary_logits", None)
    auxiliary_loss = main_loss.new_zeros(())
    weight = 0.0
    if auxiliary_logits is not None:
        auxiliary_logits = F.interpolate(auxiliary_logits, size=masks.shape[-2:],
                                         mode="bilinear", align_corners=False)
        auxiliary_loss = _segmentation_loss(criterion, auxiliary_logits, masks, has_labels)
        weight = model.config.local_refinement["discrimination_aux_weight"]
    loss = main_loss + weight * auxiliary_loss
    native_scale_loss, presence_loss, occupancy_loss = None, None, None
    if scale_weight > 0:
        if native_scale_targets is None:
            # Direct callers such as check_model do not use the training dataset.
            strides = pyramid_strides(settings)[:2]
            per_image = [scale_targets(mask, settings["native_scale_radii"], strides, ignore_label=IGNORE_LABEL)
                         for mask in masks.detach().cpu().numpy()]
            native_scale_targets = [torch.from_numpy(np.stack(level)) for level in zip(*per_image)]
        native_scale_loss = _scale_routing_loss(outputs.scale_logits, native_scale_targets)
        loss = loss + scale_weight * native_scale_loss
    if use_occupancy:
        presence_loss, occupancy_loss = occupancy_losses(outputs.occupancy_logits, masks, pyramid_strides(settings))
        loss = loss + settings["presence_loss_weight"] * presence_loss + settings["occupancy_loss_weight"] * occupancy_loss
    contrastive_loss = None
    if use_contrastive:
        contrastive_loss = contrastive(outputs.decoder_features, images, masks, logits)
        if contrastive_loss is not None:
            loss = loss + contrastive_weight * contrastive_loss
    lovasz_loss = None
    if lovasz_weight > 0:
        lovasz_loss = foreground_lovasz_loss(logits, masks)
        if lovasz_loss is not None:
            loss = loss + lovasz_weight * lovasz_loss
    error_risk_loss, error_coarse_loss = None, None
    error_counts = None
    coarse_logits = getattr(outputs, "coarse_logits", None)
    if coarse_logits is not None:
        settings = model.config.local_refinement
        if coarse_logits.shape[-2:] != masks.shape[-2:]:
            coarse_logits = F.interpolate(coarse_logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        error_coarse_loss = _segmentation_loss(criterion, coarse_logits, masks, has_labels)
        error_risk_loss, error_counts = balanced_error_loss(outputs.error_logits, coarse_logits, masks)
        # Preserve total CE coefficient=1; in auxiliary-only mode coarse and
        # final logits coincide, so this mix is exactly the original CE.
        loss = loss + settings["error_coarse_weight"] * (error_coarse_loss - main_loss)
        loss = loss + settings["error_risk_weight"] * error_risk_loss
    return {"loss": loss, "main_loss": main_loss, "auxiliary_loss": auxiliary_loss,
            "auxiliary_weight": weight, "contrastive_loss": contrastive_loss, "lovasz_loss": lovasz_loss,
            "native_scale_loss": native_scale_loss, "presence_loss": presence_loss, "occupancy_loss": occupancy_loss,
            "error_risk_loss": error_risk_loss, "error_coarse_loss": error_coarse_loss,
            "error_counts": error_counts}


def train_epoch(model, loader, optimizer, criterion, device: torch.device,
                epoch: int, total_epochs: int, log_every: int, *,
                contrastive: HardAlgaeContrastiveLoss | None = None,
                contrastive_weight: float = 0.0, lovasz_weight: float = 0.0) -> dict:
    logger = logging.getLogger("segformer")
    model.train()
    started = time.monotonic()
    total_loss = 0.0
    total_main_loss, total_auxiliary_loss = 0.0, 0.0
    total_contrastive_loss, contrastive_batches = 0.0, 0
    total_lovasz_loss, lovasz_batches = 0.0, 0
    total_error_risk, total_error_coarse = 0.0, 0.0
    error_counts = np.zeros(2, dtype=np.int64)
    pyramid_loss_totals = {}
    num_images = 0
    bar = tqdm(loader, desc=f"Train {epoch}/{total_epochs}", disable=not sys.stderr.isatty())
    for step, batch in enumerate(bar, start=1):
        if not (batch["mask"] != IGNORE_LABEL).any():
            continue
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        losses = training_losses(model, images, masks, criterion, contrastive=contrastive,
                                 contrastive_weight=contrastive_weight, lovasz_weight=lovasz_weight,
                                 native_scale_targets=batch.get("native_scale_targets"))
        loss = losses["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, batch {step}.")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_main_loss += losses["main_loss"].item() * images.size(0)
        total_auxiliary_loss += losses["auxiliary_loss"].item() * images.size(0)
        for key in ("native_scale_loss", "presence_loss", "occupancy_loss"):
            if losses[key] is not None:
                pyramid_loss_totals[key] = pyramid_loss_totals.get(key, 0.0) + losses[key].item() * images.size(0)
        if losses["contrastive_loss"] is not None:
            total_contrastive_loss += losses["contrastive_loss"].item() * images.size(0)
            contrastive_batches += 1
        if losses["lovasz_loss"] is not None:
            total_lovasz_loss += losses["lovasz_loss"].item() * images.size(0)
            lovasz_batches += 1
        if losses["error_risk_loss"] is not None:
            total_error_risk += losses["error_risk_loss"].item() * images.size(0)
            total_error_coarse += losses["error_coarse_loss"].item() * images.size(0)
            error_counts += losses["error_counts"].detach().cpu().numpy()
        num_images += images.size(0)
        bar.set_postfix(loss=f"{total_loss / num_images:.5f}", lr=f"{optimizer.param_groups[0]['lr']:.2g}")
        if step == 1 or step % log_every == 0 or step == len(loader):
            logger.info(
                "Train epoch %s/%s batch %s/%s | loss %.6f | encoder lr %.3g | decoder lr %.3g | %.1fs",
                epoch, total_epochs, step, len(loader), total_loss / num_images,
                optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"], time.monotonic() - started,
            )
            if losses["auxiliary_weight"]:
                logger.info("Loss components | main CE %.6f | coarse CE %.6f | coarse weight %.3g",
                            total_main_loss / num_images, total_auxiliary_loss / num_images,
                            losses["auxiliary_weight"])
            if contrastive_weight > 0:
                logger.info("Loss components | main CE %.6f | contrastive %.6f | weight %.3g | active batches %s/%s",
                            total_main_loss / num_images, total_contrastive_loss / num_images,
                            contrastive_weight, contrastive_batches, step)
            if lovasz_weight > 0:
                logger.info("Loss components | main CE %.6f | foreground Lovasz %.6f | weight %.3g | active batches %s/%s",
                            total_main_loss / num_images, total_lovasz_loss / num_images,
                            lovasz_weight, lovasz_batches, step)
            if losses["error_risk_loss"] is not None:
                logger.info("Error refinement | final CE %.6f | initial CE %.6f | risk BCE %.6f | FP/FN targets %s/%s",
                            total_main_loss / num_images, total_error_coarse / num_images,
                            total_error_risk / num_images, int(error_counts[0]), int(error_counts[1]))
            if pyramid_loss_totals:
                logger.info("Pyramid supervision | %s", " | ".join(
                    f"{key} {value / num_images:.6f}" for key, value in pyramid_loss_totals.items()
                ))
    if not num_images:
        raise ValueError("The training split has no valid labeled pixels.")
    return {"loss": total_loss / num_images, "main_loss": total_main_loss / num_images,
            "auxiliary_loss": total_auxiliary_loss / num_images,
            "contrastive_loss": total_contrastive_loss / num_images,
            "contrastive_batches": contrastive_batches,
            "lovasz_loss": total_lovasz_loss / num_images, "lovasz_batches": lovasz_batches,
            "error_risk_loss": total_error_risk / num_images,
            "error_coarse_loss": total_error_coarse / num_images,
            "error_fp_targets": int(error_counts[0]), "error_fn_targets": int(error_counts[1]),
            **{key: value / num_images for key, value in pyramid_loss_totals.items()},
            "seconds": time.monotonic() - started}


@torch.inference_mode()
def evaluate_model(model, loader, device: torch.device, criterion=None,
                   description: str = "Evaluate", log_every: int = 20,
                   collect_per_image: bool = True, sample_limit: int = 0,
                   occupancy_diagnostics: bool = False) -> dict:
    logger = logging.getLogger("segformer")
    model.eval()
    started = time.monotonic()
    confusion = np.zeros((2, 2), dtype=np.int64)
    per_image, samples = [], []
    total_loss, loss_weight, num_images = 0.0, 0.0, 0
    error_diagnostics = None
    occupancy_report = OccupancyDiagnostics() if occupancy_diagnostics else None
    bar = tqdm(loader, desc=description, disable=not sys.stderr.isatty())
    for step, batch in enumerate(bar, start=1):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        outputs = forward_with_input_scale(model, images)
        logits = outputs.logits
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        if getattr(outputs, "coarse_logits", None) is not None:
            if error_diagnostics is None:
                error_diagnostics = ErrorDiagnostics()
            coarse = F.interpolate(outputs.coarse_logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            risk = F.interpolate(outputs.error_logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            error_diagnostics.update(coarse, logits, risk, masks)
        if criterion is not None:
            # For fully labeled images this is the original image-count
            # weight. For a fixed tile size it weights CE by valid pixels.
            weight = (batch["mask"] != IGNORE_LABEL).sum().item() / masks[0].numel()
            if weight:
                loss_value = criterion(logits, masks).item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"Nonfinite loss in {description}, batch {step}.")
                total_loss += loss_value * weight
                loss_weight += weight
        prediction = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        target = masks.cpu().numpy()
        if occupancy_report is not None:
            occupancy_report.update(prediction, target)
        for index, name in enumerate(batch["name"]):
            matrix = confusion_matrix(target[index], prediction[index])
            confusion += matrix
            if collect_per_image:
                per_image.append({"name": name, **metrics_from_confusion(matrix)})
            if len(samples) < sample_limit:
                samples.append({"name": name, "image_path": batch["image_path"][index],
                                "prediction": prediction[index], "target": target[index]})
        num_images += images.size(0)
        if loss_weight:
            bar.set_postfix(loss=f"{total_loss / loss_weight:.5f}")
        if step == 1 or step % log_every == 0 or step == len(loader):
            logger.info("%s batch %s/%s | %s images | %.1fs", description, step, len(loader),
                        num_images, time.monotonic() - started)
    return {"metrics": metrics_from_confusion(confusion), "confusion": confusion,
            "per_image": per_image, "samples": samples, "num_images": num_images,
            "loss": total_loss / loss_weight if loss_weight else None,
            "error_diagnostics": error_diagnostics.report() if error_diagnostics is not None else None,
            "occupancy_diagnostics": occupancy_report.report() if occupancy_report is not None else None,
            "seconds": time.monotonic() - started}
