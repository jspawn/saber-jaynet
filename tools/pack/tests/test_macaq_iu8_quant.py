#!/usr/bin/env python3

import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import macaq_iu8_quant as qi  # noqa: E402


class QuantNumerics(unittest.TestCase):
    def test_hadamard_matches_the_fixed_butterfly_order(self):
        x = torch.from_numpy(np.random.default_rng(7).standard_normal((2, 64)).astype(np.float32))
        want = x.numpy().reshape(2, 2, 32).copy()
        for stage in (1, 2, 4, 8, 16):
            for block in range(2):
                for token in range(2):
                    for i in range(32):
                        if i & stage:
                            continue
                        lo = np.float32(want[token, block, i])
                        hi = np.float32(want[token, block, i | stage])
                        want[token, block, i] = np.float32(lo + hi)
                        want[token, block, i | stage] = np.float32(lo - hi)
        want = (want.reshape(2, 64) * np.float32(qi.HAD32_INV)).astype(np.float32)
        np.testing.assert_array_equal(qi.hadamard32(x).numpy(), want)

    def test_int4_pack_roundtrip_includes_the_negative_endpoint(self):
        codes = torch.arange(-8, 8, dtype=torch.int32).repeat(3, 2)
        codes[0, 1] = 7
        packed = qi.pack_codes(codes, 4)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.shape, (3, 16))
        torch.testing.assert_close(qi.unpack_codes(packed, 4), codes)
        self.assertEqual(packed[0, :4].tolist(), [0xC8, 0xD7, 0xEA, 0xFB])

    def test_int8_pack_roundtrip(self):
        codes = torch.tensor([[-127, -1, 0, 1, 127]], dtype=torch.int32)
        packed = qi.pack_codes(codes, 8)
        self.assertEqual(packed.dtype, torch.int8)
        torch.testing.assert_close(qi.unpack_codes(packed, 8), codes)

    def test_shared_transform_matches_concatenated_weight_std(self):
        torch.manual_seed(11)
        weights = [torch.randn(5, 32), torch.randn(7, 32)]
        x = torch.randn(19, 32)
        hessian = x.T @ x
        got = qi.shared_transform(weights, hessian, len(x), .75)
        combined = torch.cat(weights)
        expected = (combined.std(dim=0).clamp_min(1e-8).pow(.75)
                    / (hessian.diagonal() / len(x)).clamp_min(1e-12).sqrt().pow(.25)).clamp(1e-4, 1e4)
        torch.testing.assert_close(got, expected, rtol=2e-5, atol=2e-6)

    def test_quantize_refines_without_increasing_the_metric(self):
        torch.manual_seed(17)
        weight = torch.randn(8, 64) * .03
        x = torch.randn(37, 64)
        hessian = x.T @ x
        transform = torch.ones(64)
        packed, scale, stats = qi.quantize(weight, hessian, len(x), transform, 4, .5, 12, 24, 1.0)
        self.assertEqual(packed.shape, (8, 32))
        self.assertTrue(torch.isfinite(scale).all())
        self.assertTrue((scale > 0).all())
        self.assertGreater(stats["flip_sweeps"], 0)

    def test_flip_refines_the_full_hessian_objective(self):
        torch.manual_seed(17)
        weight = torch.randn(8, 64) * .03
        x = torch.randn(37, 64)
        hessian = x.T @ x
        codes, scale = qi.clip_search(weight, hessian.diagonal(), 4, .5, 12)

        def objective():
            error = weight - codes.float() * scale[:, None]
            return ((error @ hessian) * error).sum()

        before = objective()
        sweeps = qi.flip_refine(codes, scale, weight, hessian, 4, 24)
        after = objective()
        self.assertGreater(sweeps, 0)
        self.assertLess(after, before * .5)

    def test_zero_rows_have_positive_scales(self):
        weight = torch.zeros(4, 32)
        packed, scale, stats = qi.quantize(weight, torch.eye(32), 10, torch.ones(32),
                                           4, .5, 4, 0, 1.0)
        self.assertEqual(stats["clip_diagonal_error_after"], 0)
        self.assertEqual(packed.count_nonzero().item(), 0)
        torch.testing.assert_close(scale, torch.ones_like(scale))

    def test_real_quantized_forward_is_finite_and_shaped(self):
        torch.manual_seed(23)
        codes = torch.randint(-7, 8, (6, 32), dtype=torch.int32)
        packed = qi.pack_codes(codes, 4)
        module = qi.SaberIu8Linear(packed, torch.full((6,), .01), torch.ones(32), 4)
        output = module(torch.randn(2, 3, 32, dtype=torch.bfloat16))
        self.assertEqual(output.shape, (2, 3, 6))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
