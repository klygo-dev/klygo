"""Unit tests for runtime compatibility fixes and audit harness logic."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from benchmarks.runtime_audit.candidates import build_candidates_for_model
from benchmarks.runtime_audit.classifier import (
    AUDIT_STATUSES,
    classify_case,
    compute_coverage,
    validate_output_sanity,
)
from benchmarks.runtime_audit.inventory import (
    REPRESENTATIVE_18_MODELS,
    discover_registry_inventory,
)
from benchmarks.runtime_audit.reporting import write_audit_reports, write_inventory_reports
from klygo.models.detection._hooks_inputs import (
    HuggingFaceTensorInput,
    _torch_model_device_dtype,
)


class TestRuntimeCompatibility(unittest.TestCase):
    def test_hf_tensor_input_preserves_cpu_bfloat16_and_float64(self):
        hook = HuggingFaceTensorInput()
        for target_dtype in (torch.bfloat16, torch.float64):
            batch = {
                "pixel_values": torch.zeros((1, 3, 4, 4), dtype=torch.float32),
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            }
            out = hook(batch, device="cpu", dtype=target_dtype)
            self.assertEqual(out["pixel_values"].dtype, target_dtype)
            self.assertEqual(out["input_ids"].dtype, torch.long)

    def test_native_probe_requires_one_result_for_one_image(self):
        self.assertTrue(validate_output_sanity([object()], "native")[0])
        for invalid in (None, [], [None], [1, 2]):
            self.assertFalse(validate_output_sanity(invalid, "native")[0])

    def test_torch_model_device_dtype_handles_sharded_hf_device_map(self):
        meta_param = torch.empty((2, 2), device="meta", dtype=torch.float16)
        real_param = torch.zeros((2, 2), device="cpu", dtype=torch.bfloat16)
        fake_model = SimpleNamespace(
            hf_device_map={"embed": "disk", "encoder": "cpu"},
            dtype=torch.bfloat16,
            parameters=lambda: iter([meta_param, real_param]),
        )
        dev, dt = _torch_model_device_dtype(fake_model)
        self.assertEqual(dev.type, "cpu")
        self.assertEqual(dt, torch.bfloat16)

    def test_registry_inventory_discovers_all_18_classes(self):
        inv = discover_registry_inventory()
        self.assertGreaterEqual(len(inv), 70)
        classes = {item["detector_class"] for item in inv}
        self.assertEqual(len(classes), 18)
        ids = {item["model_id"] for item in inv}
        for rep in REPRESENTATIVE_18_MODELS:
            self.assertIn(rep, ids)

    def test_candidate_generation_and_11_state_classifier(self):
        inv = {item["model_id"]: item for item in discover_registry_inventory()}
        cases = build_candidates_for_model(inv["keras-cv/yolo-v8-m-pascalvoc"], cuda_available=True)
        case_ids = {c["case_id"] for c in cases}
        self.assertEqual({k for k in case_ids if k.startswith("mode:")},
                         {"mode:managed", "mode:native"})
        self.assertIn("runtime:default", case_ids)
        self.assertIn("runtime:cuda+float16", case_ids)
        self.assertIn("policy:cuda+mixed_float16", case_ids)
        self.assertIn("hw:mps", case_ids)

        self.assertEqual(classify_case(origin_status="SUPPORTED", klygo_status="OK"), "PASS")
        self.assertEqual(classify_case(origin_status="SUPPORTED", klygo_status="OK", runtime_match=False), "MISMATCH")
        self.assertEqual(classify_case(origin_status="SUPPORTED", klygo_status="UNSUPPORTED", klygo_error_kind="UNSUPPORTED"), "MISSING")
        self.assertEqual(classify_case(origin_status="UNSUPPORTED", klygo_status="OK"), "REVIEW")
        self.assertEqual(classify_case(origin_status="UNSUPPORTED", klygo_status="ERROR"), "UNSUPPORTED")
        self.assertEqual(classify_case(origin_status="SUPPORTED", klygo_status="OK", pre_skip_reason="no GPU"), "SKIP")

    def test_coverage_and_markdown_reporting(self):
        records = [
            {"model_id": "m/a", "detector": "DetA", "backend": "PyTorch", "case_id": "runtime:default", "axis": "runtime", "requested_runtime": {}, "effective_runtime": {}, "mode": "managed", "execution": "single", "origin_status": "SUPPORTED", "klygo_status": "OK", "status": "PASS", "tested_at": "2026-01-01T00:00:00Z"},
            {"model_id": "m/a", "detector": "DetA", "backend": "PyTorch", "case_id": "runtime:cuda+float16", "axis": "runtime", "requested_runtime": {}, "effective_runtime": {}, "mode": "managed", "execution": "single", "origin_status": "SUPPORTED", "klygo_status": "ERROR", "status": "FAIL", "error": "boom", "tested_at": "2026-01-01T00:00:00Z"},
            {"model_id": "m/a", "detector": "DetA", "backend": "PyTorch", "case_id": "hw:mps", "axis": "hardware", "requested_runtime": {}, "effective_runtime": {}, "mode": "managed", "execution": "single", "origin_status": "SKIP", "klygo_status": "SKIP", "status": "SKIP", "tested_at": "2026-01-01T00:00:00Z"},
        ]
        cov = compute_coverage(records)
        self.assertEqual(cov["native_supported_verified"], 2)
        self.assertEqual(cov["klygo_pass"], 1)
        self.assertEqual(cov["coverage_pct"], 50.0)
        for st in AUDIT_STATUSES:
            self.assertIn(st, cov["counts"])

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_inventory_reports(out, discover_registry_inventory())
            write_audit_reports(out, records)
            self.assertTrue((out / "inventory.md").is_file())
            self.assertTrue((out / "compatibility_matrix.md").is_file())
            self.assertTrue((out / "audit_results.csv").is_file())
            self.assertIn("50.0%", (out / "compatibility_matrix.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
