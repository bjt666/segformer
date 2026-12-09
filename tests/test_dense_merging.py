"""Synthetic regressions for dense MiT sampling and matched 2x2 merging.

Run: python -m unittest discover -s tests -p test_dense_merging.py -v
No dataset files, network access or external pretrained weights are required.
"""

from __future__ import annotations

import copy
import itertools
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from transformers import SegformerForImageClassification

from segformer_baseline.config import pyramid_strides
from segformer_baseline.decoder import DecoderHead
from segformer_baseline.engine import evaluate_model, training_losses
from segformer_baseline.input_scale import forward_with_input_scale, logits_on_grid
from segformer_baseline.model import (
    build_model, model_from_checkpoint, model_parameter_counts, optimizer_parameter_groups,
)
from segformer_baseline.native_scale import scale_targets
from segformer_baseline.occupancy_transfer import occupancy_losses
from test_scale_occupancy import payload, settings, synthetic_batch, tiny_config, tiny_model


class DenseSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_interpolated_and_dense_controls_have_the_expected_pyramid_grids(self):
        # 64/128 is a smaller exact equivalent of native256/interpolated512.
        images, _ = synthetic_batch()
        cases = (
            ('native_stride4', {}, (16, 8, 4, 2)),
            ('interpolated_stride4', {'input_scale': 2.0}, (32, 16, 8, 4)),
            ('native_stride2', {'dense_encoder': True}, (32, 16, 8, 4)),
        )
        for name, options, grids in cases:
            with self.subTest(control=name):
                model, _ = tiny_model(**options)
                encoder_inputs = []
                handle = model.segformer.register_forward_pre_hook(
                    lambda _module, args: encoder_inputs.append(tuple(args[0].shape[-2:])))
                with torch.inference_mode():
                    output = forward_with_input_scale(model.eval(), images, output_hidden_states=True)
                handle.remove()
                self.assertEqual(tuple(feature.shape[-1] for feature in output.hidden_states), grids)
                self.assertEqual(tuple(feature.shape[-2] for feature in output.hidden_states), grids)
                self.assertEqual(encoder_inputs, [(128, 128)] if options.get('input_scale') == 2 else [(64, 64)])
                self.assertEqual(logits_on_grid(output.logits, (64, 64)).shape, (2, 2, 64, 64))

    def test_changing_first_stride_preserves_capacity_initial_weights_and_rng(self):
        baseline, _ = tiny_model()
        expected_rng = torch.get_rng_state().clone()
        dense, _ = tiny_model(dense_encoder=True)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertEqual(model_parameter_counts(baseline), model_parameter_counts(dense))
        self.assertEqual(list(baseline.state_dict()), list(dense.state_dict()))
        for name, tensor in baseline.state_dict().items():
            torch.testing.assert_close(tensor, dense.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(tuple(baseline.config.strides), (4, 2, 2, 2))
        self.assertEqual(tuple(dense.config.strides), (2, 2, 2, 2))
        self.assertEqual(baseline.segformer.encoder.patch_embeddings[0].proj.stride, (4, 4))
        self.assertEqual(dense.segformer.encoder.patch_embeddings[0].proj.stride, (2, 2))

    def test_dense_transfer_and_decoder_have_eight_independent_switch_topologies(self):
        images, _ = synthetic_batch()
        for dense, transfer, decoder in itertools.product((False, True), repeat=3):
            with self.subTest(dense=dense, transfer=transfer, decoder=decoder):
                model, config = tiny_model(dense_encoder=dense, occupancy_transfer=transfer,
                                          occupancy_pooling='adaptive', progressive_decoder=decoder)
                self.assertEqual(hasattr(model, 'occupancy_transfer'), transfer)
                self.assertEqual(isinstance(model.decode_head, DecoderHead), decoder)
                strides = (2, 4, 8, 16) if dense else (4, 8, 16, 32)
                self.assertEqual(pyramid_strides(config), strides)
                with torch.inference_mode():
                    options = {'return_pyramid_aux': True} if transfer else {}
                    output = model.eval()(images, **options)
                expected = 64 if decoder else 32 if dense else 16
                self.assertEqual(output.logits.shape, (2, 2, expected, expected))
                if transfer:
                    self.assertEqual(len(output.occupancy_logits), 4)
                    for prediction, stride in zip(output.occupancy_logits, strides):
                        self.assertEqual(prediction.shape, (2, 2, 64 // stride, 64 // stride))

    def test_dense_pretrained_initialization_preserves_all_encoder_tensors(self):
        torch.manual_seed(17)
        source = SegformerForImageClassification(tiny_config())
        first = 'segformer.encoder.patch_embeddings.0.proj.weight'
        with torch.no_grad():
            for index, value in enumerate((1.0, 3.0, 8.0)):
                source.segformer.encoder.patch_embeddings[0].proj.weight[:, index].fill_(value)
        expected = copy.deepcopy(source.state_dict())
        with tempfile.TemporaryDirectory(prefix='segformer-dense-pretrained-') as directory:
            source.save_pretrained(directory)
            config = settings(pretrained=True, pretrained_model=directory, dense_encoder=True,
                              occupancy_transfer=True, occupancy_pooling='adaptive', progressive_decoder=True)
            with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
                model = build_model(config)
        self.assertEqual(model.segformer.encoder.patch_embeddings[0].proj.stride, (2, 2))
        for name, tensor in expected.items():
            if name.startswith('segformer.'):
                wanted = torch.stack((tensor.mean(1), tensor[:, 0], tensor[:, 1]), 1) if name == first else tensor
                torch.testing.assert_close(model.state_dict()[name], wanted, rtol=0, atol=0)

    def test_old_missing_fields_restore_baseline_and_legacy_transfer_strictly(self):
        images, _ = synthetic_batch()
        for transfer in (False, True):
            with self.subTest(legacy_transfer=transfer):
                model, config = tiny_model(occupancy_transfer=transfer, progressive_decoder=transfer)
                checkpoint = payload(model, config)
                for description in (checkpoint['config'], checkpoint['architecture'],
                                    checkpoint['model_config']['local_refinement']):
                    description.pop('dense_encoder', None)
                    description.pop('occupancy_pooling', None)
                with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
                    restored = model_from_checkpoint(checkpoint).eval()
                self.assertEqual(tuple(restored.config.strides), (4, 2, 2, 2))
                self.assertEqual(list(model.state_dict()), list(restored.state_dict()))
                self.assertFalse(any('adaptive_pool' in name for name in restored.state_dict()))
                for name, tensor in model.state_dict().items():
                    torch.testing.assert_close(tensor, restored.state_dict()[name], rtol=0, atol=0)
                with torch.inference_mode():
                    torch.testing.assert_close(model.eval()(images).logits, restored(images).logits, rtol=0, atol=0)

    def test_dense_adaptive_checkpoint_restores_weights_stride_and_scorer_offline(self):
        model, config = tiny_model(dense_encoder=True, occupancy_transfer=True,
                                   occupancy_pooling='adaptive', progressive_decoder=True)
        with torch.no_grad():
            for parameter in model.occupancy_transfer.adaptive_pool.scorer.parameters():
                parameter.normal_(0, 0.05)
        checkpoint = payload(model, config)
        with mock.patch('requests.sessions.Session.request', side_effect=AssertionError('network access')):
            restored = model_from_checkpoint(checkpoint).eval()
        self.assertEqual(tuple(restored.config.strides), (2, 2, 2, 2))
        self.assertTrue(any('adaptive_pool.scorer' in name for name in checkpoint['model']))
        images, _ = synthetic_batch()
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(images).logits, restored(images).logits, rtol=0, atol=0)
        for field, value in (('dense_encoder', False), ('occupancy_pooling', 'uniform')):
            corrupt = copy.deepcopy(checkpoint)
            corrupt['config'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'metadata disagree'):
                model_from_checkpoint(corrupt)


class MergingAndSupervisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_uniform_adaptive_controls_have_identical_capacity_initialization_and_function(self):
        uniform, _ = tiny_model(dense_encoder=True, occupancy_transfer=True, occupancy_pooling='uniform')
        expected_rng = torch.get_rng_state().clone()
        adaptive, _ = tiny_model(dense_encoder=True, occupancy_transfer=True, occupancy_pooling='adaptive')
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertEqual(model_parameter_counts(uniform), model_parameter_counts(adaptive))
        self.assertEqual(list(uniform.state_dict()), list(adaptive.state_dict()))
        for name, tensor in uniform.state_dict().items():
            torch.testing.assert_close(tensor, adaptive.state_dict()[name], rtol=0, atol=0)
        images, _ = synthetic_batch()
        with torch.inference_mode():
            torch.testing.assert_close(uniform.eval()(images).logits, adaptive.eval()(images).logits, rtol=0, atol=0)

    def test_only_adaptive_mode_trains_the_matching_scorer(self):
        images, masks = synthetic_batch()
        for mode in ('uniform', 'adaptive'):
            with self.subTest(pooling=mode):
                model, _ = tiny_model(dense_encoder=True, occupancy_transfer=True,
                                      occupancy_pooling=mode, progressive_decoder=True)
                result = training_losses(model, images, masks, nn.CrossEntropyLoss())
                self.assertTrue(torch.isfinite(result['loss']))
                result['loss'].backward()
                scorer = model.occupancy_transfer.adaptive_pool.scorer
                gradients = [p.grad for p in scorer.parameters()]
                if mode == 'uniform':
                    self.assertTrue(all(gradient is None for gradient in gradients))
                else:
                    self.assertTrue(all(gradient is not None for gradient in gradients))
                    self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                    self.assertGreater(sum(gradient.abs().sum().item() for gradient in gradients), 0)

    def test_engine_supervises_presence_and_fraction_on_actual_dense_or_legacy_strides(self):
        images, masks = synthetic_batch()
        for dense in (False, True):
            with self.subTest(dense=dense):
                model, config = tiny_model(dense_encoder=dense, occupancy_transfer=True,
                                          occupancy_pooling='adaptive', progressive_decoder=True)
                with mock.patch('segformer_baseline.engine.occupancy_losses', wraps=occupancy_losses) as observed:
                    result = training_losses(model, images, masks, nn.CrossEntropyLoss())
                self.assertEqual(observed.call_count, 1)
                self.assertEqual(tuple(observed.call_args.args[2]), pyramid_strides(config))
                predictions, targets, strides = observed.call_args.args
                self.assertIs(targets, masks)
                for prediction, stride in zip(predictions, strides):
                    self.assertEqual(prediction.shape[-2:], (64 // stride, 64 // stride))
                for name in ('loss', 'presence_loss', 'occupancy_loss'):
                    self.assertTrue(torch.isfinite(result[name]))

    def test_previous_scale_selector_uses_dense_native_grids_and_cached_targets(self):
        images, masks = synthetic_batch()
        model, config = tiny_model(dense_encoder=True, native_scale_selection=True,
                                   occupancy_transfer=True, occupancy_pooling='adaptive',
                                   progressive_decoder=True)
        self.assertEqual(model.native_scale_selection.strides, (2, 4, 8, 16))
        strides = pyramid_strides(config)[:2]
        targets = [scale_targets(mask.numpy(), config['native_scale_radii'], strides) for mask in masks]
        batched = tuple(torch.from_numpy(np.stack([sample[level] for sample in targets])) for level in range(2))
        self.assertEqual(batched[0].shape[-2:], (32, 32))
        self.assertEqual(batched[1].shape[-2:], (16, 16))
        model.eval()
        fallback = training_losses(model, images, masks, nn.CrossEntropyLoss())
        cached = training_losses(model, images, masks, nn.CrossEntropyLoss(), native_scale_targets=batched)
        torch.testing.assert_close(fallback['native_scale_loss'], cached['native_scale_loss'], rtol=0, atol=0)
        torch.testing.assert_close(fallback['loss'], cached['loss'], rtol=0, atol=0)
        cached['loss'].backward()
        self.assertGreater(model.native_scale_selection.stages[0].routing.weight.grad.abs().sum().item(), 0)

    def test_combined_training_optimizer_covers_encoder_decoder_and_scorer_once(self):
        model, config = tiny_model(dense_encoder=True, occupancy_transfer=True,
                                   occupancy_pooling='adaptive', progressive_decoder=True)
        groups = optimizer_parameter_groups(model, config)
        ids = [id(parameter) for group in groups for parameter in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(parameter) for parameter in model.parameters()})
        scorer_ids = {id(parameter) for parameter in model.occupancy_transfer.adaptive_pool.scorer.parameters()}
        self.assertTrue(scorer_ids.issubset({id(parameter) for parameter in groups[1]['params']}))
        images, masks = synthetic_batch()
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        before = [parameter.detach().clone() for parameter in model.occupancy_transfer.adaptive_pool.scorer.parameters()]
        loss = training_losses(model, images, masks, nn.CrossEntropyLoss())['loss']
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(
            before, model.occupancy_transfer.adaptive_pool.scorer.parameters())))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))

    def test_odd_native_image_edges_and_all_background_batches_remain_finite(self):
        for dense, mode in itertools.product((False, True), ('uniform', 'adaptive')):
            with self.subTest(dense=dense, pooling=mode):
                model, config = tiny_model(dense_encoder=dense, occupancy_transfer=True,
                                          occupancy_pooling=mode, progressive_decoder=True)
                images = torch.randn(2, 3, 65, 67, requires_grad=True)
                masks = torch.zeros(2, 65, 67, dtype=torch.long)
                result = training_losses(model, images, masks, nn.CrossEntropyLoss())
                self.assertEqual(result['occupancy_loss'].item(), 0.0)
                self.assertGreater(result['presence_loss'].item(), 0)
                result['loss'].backward()
                self.assertTrue(torch.isfinite(images.grad).all())
                with torch.inference_mode():
                    output = model.eval()(images.detach(), return_pyramid_aux=True)
                self.assertEqual(output.logits.shape[-2:], (65, 67))
                for prediction, stride in zip(output.occupancy_logits, pyramid_strides(config)):
                    self.assertEqual(prediction.shape[-2:], ((65 + stride - 1) // stride,
                                                           (67 + stride - 1) // stride))

    def test_test_pixel_counts_and_predictions_stay_on_original_label_grid(self):
        for options in ({}, {'input_scale': 2.0},
                        {'dense_encoder': True, 'occupancy_transfer': True,
                         'occupancy_pooling': 'adaptive', 'progressive_decoder': True}):
            with self.subTest(options=options):
                model, _ = tiny_model(**options)
                images, masks = synthetic_batch()
                loader = [dict(image=images, mask=masks, name=['a.tif', 'b.tif'],
                               image_path=['a.tif', 'b.tif'])]
                result = evaluate_model(model, loader, torch.device('cpu'), nn.CrossEntropyLoss(), sample_limit=2)
                self.assertEqual(int(result['confusion'].sum()), masks.numel())
                self.assertEqual(result['samples'][0]['prediction'].shape, (64, 64))


if __name__ == '__main__':
    unittest.main()
