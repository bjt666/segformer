"""Regression checks for independent native-scale A, occupancy B and decoder C.

Run with: python -m unittest discover -s tests -p test_scale_occupancy.py -v
All models and labels are synthetic; no data or pretrained weights are downloaded.
"""

from __future__ import annotations

import copy
import itertools
import math
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    SegformerConfig, SegformerForImageClassification, SegformerForSemanticSegmentation,
)

from segformer_baseline.config import default_config, validate_config
from segformer_baseline.decoder import DecoderHead
from segformer_baseline.engine import evaluate_model, resized_logits, training_losses
from segformer_baseline.model import (
    build_model, model_architecture, model_from_checkpoint, model_parameter_counts,
    optimizer_parameter_groups,
)
from segformer_baseline.native_scale import NativeScaleSelection, scale_targets
from segformer_baseline.occupancy_transfer import OccupancyTransfer, occupancy_losses


NEW_FIELDS = (
    'native_scale_selection', 'native_scale_radii', 'native_scale_weight',
    'occupancy_transfer', 'occupancy_gate_cues', 'presence_loss_weight',
    'occupancy_loss_weight', 'progressive_decoder',
)


def tiny_config():
    return SegformerConfig(
        num_channels=3, num_labels=2, hidden_sizes=[8, 16, 20, 32],
        depths=[1, 1, 1, 1], num_attention_heads=[1, 2, 4, 4],
        strides=[4, 2, 2, 2], sr_ratios=[4, 2, 2, 1], decoder_hidden_size=16,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        classifier_dropout_prob=0.0, drop_path_rate=0.0, reshape_last_stage=True,
    )


def settings(**updates):
    config = default_config()
    config.update(pretrained=False, upsample_channels=[8, 4])
    config.update(updates)
    validate_config(config)
    return config


def tiny_model(**updates):
    config = settings(**updates)
    torch.manual_seed(42)
    # Exercise the public constructor, substituting only the default B0 size.
    with mock.patch('segformer_baseline.model.SegformerConfig', return_value=tiny_config()):
        model = build_model(config)
    return model, config


def payload(model, config):
    return {
        'model': copy.deepcopy(model.state_dict()),
        'model_config': copy.deepcopy(model.config.to_dict()),
        'architecture': copy.deepcopy(model_architecture(model)),
        'config': copy.deepcopy(config),
        'normalization_mean': [0.0] * 3, 'normalization_std': [1.0] * 3,
    }


def synthetic_batch():
    images = torch.randn(2, 3, 64, 64)
    masks = torch.zeros(2, 64, 64, dtype=torch.long)
    # A complete object is large enough to supervise both F1 and F2 radii.
    masks[0, 24:40, 24:40] = 1
    return images, masks


class SwitchAndCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_eight_switch_topologies_and_public_forward_contract(self):
        images, masks = synthetic_batch()
        for a, b, c in itertools.product((False, True), repeat=3):
            with self.subTest(A=a, B=b, C=c):
                model, _ = tiny_model(native_scale_selection=a, occupancy_transfer=b,
                                      progressive_decoder=c)
                model.eval()
                self.assertEqual(hasattr(model, 'native_scale_selection'), a)
                self.assertEqual(hasattr(model, 'occupancy_transfer'), b)
                self.assertEqual(sum(isinstance(m, NativeScaleSelection) for m in model.modules()), int(a))
                self.assertEqual(sum(isinstance(m, OccupancyTransfer) for m in model.modules()), int(b))
                self.assertEqual(isinstance(model.decode_head, DecoderHead), c)
                if c:
                    self.assertEqual(model.decode_head.fusion, 'progressive')
                    self.assertEqual(model.decode_head.upsampling, 'learned')
                with torch.inference_mode():
                    output = model(images, labels=masks, output_hidden_states=True)
                    self.assertEqual(output.logits.shape, (2, 2, 64, 64) if c else (2, 2, 16, 16))
                    self.assertEqual(len(output.hidden_states), 4)
                    self.assertTrue(torch.isfinite(output.loss))
                    if a or b:
                        auxiliary = model(images, return_pyramid_aux=True)
                        self.assertEqual(len(auxiliary.scale_logits or ()), 2 if a else 0)
                        self.assertEqual(len(auxiliary.occupancy_logits or ()), 4 if b else 0)
                counts = model_parameter_counts(model)
                self.assertEqual(counts['native_scale_selection'] > 0, a)
                self.assertEqual(counts['occupancy_transfer'] > 0, b)

    def test_all_disabled_preserves_original_weights_rng_and_predictions_exactly(self):
        torch.manual_seed(42)
        reference = SegformerForSemanticSegmentation(tiny_config()).eval()
        expected_rng = torch.get_rng_state().clone()
        model, _ = tiny_model()
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertEqual(list(reference.state_dict()), list(model.state_dict()))
        for name, tensor in reference.state_dict().items():
            torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)
        with torch.inference_mode():
            images = synthetic_batch()[0]
            torch.testing.assert_close(reference(images).logits, model.eval()(images).logits, rtol=0, atol=0)

    def test_legacy_checkpoint_missing_every_new_field_restores_without_new_modules(self):
        model, config = tiny_model()
        checkpoint = payload(model, config)
        for description in (checkpoint['config'], checkpoint['architecture'],
                            checkpoint['model_config']['local_refinement']):
            for field in NEW_FIELDS:
                description.pop(field, None)
        with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
            restored = model_from_checkpoint(checkpoint).eval()
        self.assertFalse(hasattr(restored, 'native_scale_selection'))
        self.assertFalse(hasattr(restored, 'occupancy_transfer'))
        self.assertEqual(list(model.state_dict()), list(restored.state_dict()))
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, restored.state_dict()[name], rtol=0, atol=0)
        images = synthetic_batch()[0]
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(images).logits, restored(images).logits, rtol=0, atol=0)

    def test_new_checkpoint_roundtrip_is_offline_exact_and_rejects_conflicting_metadata(self):
        model, config = tiny_model(native_scale_selection=True, occupancy_transfer=True,
                                   progressive_decoder=True)
        checkpoint = payload(model, config)
        with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
            restored = model_from_checkpoint(checkpoint).eval()
        images = synthetic_batch()[0]
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(images).logits, restored(images).logits, rtol=0, atol=0)
        for field in ('native_scale_selection', 'occupancy_transfer', 'progressive_decoder'):
            corrupt = copy.deepcopy(checkpoint)
            corrupt['config'][field] = False
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'metadata disagree'):
                model_from_checkpoint(corrupt)

    def test_local_pretrained_build_preserves_and_remaps_every_backbone_tensor(self):
        torch.manual_seed(17)
        source = SegformerForImageClassification(tiny_config())
        first = 'segformer.encoder.patch_embeddings.0.proj.weight'
        with torch.no_grad():
            for index, value in enumerate((1.0, 3.0, 8.0)):
                source.segformer.encoder.patch_embeddings[0].proj.weight[:, index].fill_(value)
        expected = copy.deepcopy(source.state_dict())
        with tempfile.TemporaryDirectory(prefix='segformer-native-scale-pretrained-') as directory:
            source.save_pretrained(directory)
            config = settings(pretrained=True, pretrained_model=directory,
                              native_scale_selection=True, occupancy_transfer=True,
                              progressive_decoder=True)
            with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
                model = build_model(config)
        for name, tensor in expected.items():
            if name.startswith('segformer.'):
                wanted = torch.stack((tensor.mean(1), tensor[:, 0], tensor[:, 1]), 1) if name == first else tensor
                torch.testing.assert_close(model.state_dict()[name], wanted, rtol=0, atol=0)

    def test_all_random_modules_have_decoder_lr_and_parameters_are_not_duplicated(self):
        model, config = tiny_model(native_scale_selection=True, occupancy_transfer=True,
                                   progressive_decoder=True)
        groups = optimizer_parameter_groups(model, config)
        ids = [id(p) for group in groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        self.assertEqual({id(p) for p in groups[0]['params']}, {id(p) for p in model.segformer.parameters()})
        decoder_ids = {id(p) for p in groups[1]['params']}
        for module in (model.native_scale_selection, model.occupancy_transfer, model.decode_head):
            self.assertTrue({id(p) for p in module.parameters()}.issubset(decoder_ids))
        self.assertEqual(groups[1]['lr'], config['decoder_lr'])


class AuxiliaryAndAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_every_branch_receives_finite_segmentation_and_auxiliary_gradients(self):
        model, _ = tiny_model(native_scale_selection=True, occupancy_transfer=True,
                              progressive_decoder=True)
        images, masks = synthetic_batch()
        images.requires_grad_()
        result = training_losses(model, images, masks, nn.CrossEntropyLoss())
        for field in ('native_scale_loss', 'presence_loss', 'occupancy_loss'):
            self.assertIsNotNone(result[field])
            self.assertTrue(torch.isfinite(result[field]))
        result['loss'].backward()
        self.assertGreater(images.grad.abs().sum().item(), 0)
        for module in (model.native_scale_selection, model.occupancy_transfer, model.decode_head):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None), 0)
            for name, parameter in module.named_parameters():
                with self.subTest(module=type(module).__name__, parameter=name):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.occupancy_transfer.prediction_heads.parameters()), 0)
        self.assertGreater(model.native_scale_selection.stages[0].routing.weight.grad.abs().sum().item(), 0)

    def test_all_background_batch_has_zero_scale_and_fraction_loss_but_trains_presence(self):
        model, _ = tiny_model(native_scale_selection=True, occupancy_transfer=True)
        images, masks = synthetic_batch()
        masks.zero_()
        result = training_losses(model, images, masks, nn.CrossEntropyLoss())
        self.assertEqual(result['native_scale_loss'].item(), 0.0)
        self.assertEqual(result['occupancy_loss'].item(), 0.0)
        self.assertGreater(result['presence_loss'].item(), 0)
        self.assertTrue(result['native_scale_loss'].requires_grad)
        self.assertTrue(result['occupancy_loss'].requires_grad)
        result['loss'].backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_zero_auxiliary_weights_leave_main_ce_exactly(self):
        model, _ = tiny_model(native_scale_selection=True, occupancy_transfer=True,
                              native_scale_weight=0.0, presence_loss_weight=0.0,
                              occupancy_loss_weight=0.0)
        images, masks = synthetic_batch()
        model.eval()
        expected = F.cross_entropy(resized_logits(model, images, masks.shape[-2:]), masks)
        result = training_losses(model, images, masks, nn.CrossEntropyLoss())
        torch.testing.assert_close(result['loss'], expected, rtol=0, atol=0)
        torch.testing.assert_close(result['loss'], result['main_loss'], rtol=0, atol=0)

    def test_precomputed_scale_targets_and_fallback_have_identical_losses_and_gradients(self):
        model, _ = tiny_model(native_scale_selection=True, occupancy_transfer=True)
        model.eval()
        images, masks = synthetic_batch()
        targets = [scale_targets(mask.numpy(), model.native_scale_selection.radii) for mask in masks]
        batched = tuple(torch.from_numpy(np.stack([item[level] for item in targets])) for level in range(2))
        a = training_losses(model, images, masks, nn.CrossEntropyLoss())
        first = torch.autograd.grad(a['loss'], model.native_scale_selection.stages[0].routing.weight)[0]
        b = training_losses(model, images, masks, nn.CrossEntropyLoss(), native_scale_targets=batched)
        second = torch.autograd.grad(b['loss'], model.native_scale_selection.stages[0].routing.weight)[0]
        torch.testing.assert_close(a['native_scale_loss'], b['native_scale_loss'], rtol=0, atol=0)
        torch.testing.assert_close(a['loss'], b['loss'], rtol=0, atol=0)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_cue_ablation_modes_keep_parameters_initialization_and_auxiliary_weights_matched(self):
        versions = {}
        for mode in ('features', 'presence', 'presence_occupancy'):
            model, config = tiny_model(occupancy_transfer=True, occupancy_gate_cues=mode)
            versions[mode] = (model.eval(), config, torch.get_rng_state().clone())
        reference, config, rng = versions['features']
        images, masks = synthetic_batch()
        for mode, (model, other, state) in versions.items():
            with self.subTest(mode=mode):
                self.assertTrue(torch.equal(rng, state))
                self.assertEqual(model_parameter_counts(reference), model_parameter_counts(model))
                self.assertEqual(config['presence_loss_weight'], other['presence_loss_weight'])
                self.assertEqual(config['occupancy_loss_weight'], other['occupancy_loss_weight'])
                for name, tensor in reference.state_dict().items():
                    torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)
                with torch.inference_mode():
                    torch.testing.assert_close(reference(images).logits, model(images).logits, rtol=0, atol=0)
                loss = training_losses(model, images, masks, nn.CrossEntropyLoss())
                loss['loss'].backward()
                self.assertGreater(sum(p.grad.abs().sum().item() for p in model.occupancy_transfer.prediction_heads.parameters()), 0)

    def test_fixed_cell_presence_and_conditional_occupancy_targets(self):
        mask = torch.zeros(1, 4, 4, dtype=torch.long)
        mask[0, 0, 0] = 1
        prediction = torch.zeros(1, 2, 2, 2, requires_grad=True)
        with torch.no_grad():
            prediction[:, 1].fill_(2.0)
        presence, occupancy = occupancy_losses((prediction,), mask, (2,))
        torch.testing.assert_close(presence, torch.tensor(math.log(2)), rtol=1e-6, atol=1e-6)
        expected = F.binary_cross_entropy_with_logits(torch.tensor(2.0), torch.tensor(0.25))
        torch.testing.assert_close(occupancy, expected)
        (presence + occupancy).backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(prediction.grad[0, 1, 0, 0].abs().item(), 0)
        self.assertEqual(torch.count_nonzero(prediction.grad[0, 1]).item(), 1)

    def test_scale_targets_ignore_background_truncation_and_objects_below_valid_radius(self):
        for mask in (np.zeros((64, 64), dtype=np.uint8),
                     np.pad(np.ones((8, 8), dtype=np.uint8), ((0, 56), (20, 36))),
                     np.pad(np.ones((1, 1), dtype=np.uint8), ((30, 33), (30, 33)))):
            for target in scale_targets(mask, (4, 8, 16, 32, 64)):
                self.assertFalse(target.any())
                self.assertTrue(np.isfinite(target).all())
        complete = np.zeros((64, 64), dtype=np.uint8)
        complete[24:40, 24:40] = 255
        for target in scale_targets(complete, (4, 8, 16, 32, 64)):
            active = target.sum(0) > 0
            self.assertTrue(active.any())
            np.testing.assert_allclose(target[:, active].sum(0), 1.0, rtol=1e-6)

    def test_evaluation_counts_native_test_pixels_and_uses_only_final_logits(self):
        model, _ = tiny_model(native_scale_selection=True, occupancy_transfer=True,
                              progressive_decoder=True)
        images, masks = synthetic_batch()
        loader = [dict(image=images, mask=masks, name=['a.tif', 'b.tif'],
                       image_path=['a.tif', 'b.tif'])]
        result = evaluate_model(model, loader, torch.device('cpu'), nn.CrossEntropyLoss(), sample_limit=2)
        self.assertEqual(int(result['confusion'].sum()), masks.numel())
        self.assertEqual(result['num_images'], 2)
        self.assertEqual(len(result['per_image']), 2)
        self.assertEqual(result['samples'][0]['prediction'].shape, (64, 64))


if __name__ == '__main__':
    unittest.main()
