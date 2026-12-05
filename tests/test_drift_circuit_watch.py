"""M4 drift_circuit_watch 单元测试：PSI 漂移熔断、温度缩放降 ECE 与 OOD 拒识。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from insure_rec_features.actuarial_schema_map import ActuarialSchemaMapService
from insure_rec_features.binning_compat_bridge import BinningCompatBridgeService
from insure_rec_features.core.feature_wal_db import FeatureWalStore, load_policy_config
from insure_rec_features.drift_circuit_watch import (
    CircuitState,
    DriftCircuitWatchService,
)
from insure_rec_features.policy_wire_parser import PolicyWireParserService


class TestDriftCircuitWatch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = FeatureWalStore(Path(self._tmp.name) / "drift_test.db")
        self.policy = load_policy_config()
        self.schema_svc = ActuarialSchemaMapService(self.store)
        self.schema_svc.bootstrap_from_policy(self.policy)
        self.edition = self.schema_svc.get_edition("ed_v2_2026")
        self.bridge = BinningCompatBridgeService()
        self.parser = PolicyWireParserService()
        self.drift_svc = DriftCircuitWatchService.from_policy(self.policy)

        root = Path(__file__).resolve().parents[1]
        self.normal_data = json.loads(
            (root / "sample_data" / "renewal_realtime_normal.json").read_text(encoding="utf-8")
        )
        self.degraded_data = json.loads(
            (root / "sample_data" / "renewal_degraded_anomalies.json").read_text(encoding="utf-8")
        )
        self.artifact = self.bridge.fit_historical(
            self.edition,
            self.normal_data["historical_training_folds"],
            self.normal_data["train_cutoff_utc"],
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        """对过自信 Logits 执行温度缩放校准，显著降低 ECE 与 NLL。"""
        # 故意构造过度自信 logits（实际胜率约 65%-75%，但未校准 logits 给到 ±5）
        logits = [5.0, 4.5, 4.2, 3.8, 3.5, 3.0, -3.5, -4.0, -4.5, -5.0, 4.0, -4.2]
        labels = [1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0]
        summary = self.drift_svc.calibrate_temperature(logits, labels)
        self.assertGreater(summary.temperature, 1.2)
        self.assertLess(summary.calibrated_ece, summary.raw_ece)
        self.assertLess(summary.calibrated_nll, summary.raw_nll)

    def test_synthetic_ood_sample_explicitly_rejected(self) -> None:
        """物理越界与极端 Z-Score 的合成 OOD 报文触发显式 OOD 拒识与熔断开启。"""
        ood_env = self.degraded_data["live_envelopes"][1]  # vehicle_age=42, mileage=880000, claims=31
        aligned = self.bridge.align_record(
            self.parser.parse_single(ood_env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=2.0)
        self.assertTrue(verdict.ood_rejected)
        self.assertEqual(verdict.circuit_state, CircuitState.OPEN_FALLBACK)
        self.assertGreater(verdict.max_abs_z, 4.5)
        self.assertTrue(any("physical_out_of_bounds" in r for r in verdict.ood_reasons))
        # 校准后置信度显著低于未校准的高置信度（防止盲目放行）
        self.assertLess(verdict.calibrated_confidence or 1.0, verdict.raw_confidence or 0.0)

    def test_negative_vehicle_age_triggers_physical_ood(self) -> None:
        neg_env = self.degraded_data["live_envelopes"][3]
        aligned = self.bridge.align_record(
            self.parser.parse_single(neg_env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.5)
        self.assertTrue(verdict.ood_rejected)
        self.assertIn("vehicle_age_years", verdict.flagged_features)

    def test_in_distribution_normal_frame_passes_closed_circuit(self) -> None:
        normal_env = self.normal_data["live_envelopes"][0]
        aligned = self.bridge.align_record(
            self.parser.parse_single(normal_env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        self.assertFalse(verdict.ood_rejected)
        self.assertEqual(verdict.circuit_state, CircuitState.CLOSED)
        self.assertEqual(verdict.flagged_features, ())

    def test_missing_only_frame_enters_half_open_degraded(self) -> None:
        missing_env = self.degraded_data["live_envelopes"][0]
        aligned = self.bridge.align_record(
            self.parser.parse_single(missing_env), self.edition, self.artifact
        )
        verdict = self.drift_svc.inspect_single_frame(aligned, temperature=1.2)
        self.assertFalse(verdict.ood_rejected)
        self.assertEqual(verdict.circuit_state, CircuitState.HALF_OPEN_DEGRADED)
        self.assertIn("vehicle_age_years", verdict.flagged_features)

    def test_severe_distribution_shift_trips_batch_psi_circuit(self) -> None:
        # 构造全量落入高龄极端分箱的漂移批次，必然拉爆 PSI
        # 样本量需 >= min_sample_size(30)，否则小样本护栏会抑制 PSI 熔断结论
        shifted_envs = [
            {
                "policy_id": f"SHIFT-{i}",
                "wire_version": "v2",
                "event_ts": "2026-06-15T10:00:00Z",
                "payload": {
                    "vehicle": {"vehicle_age_years": 22.0, "annual_km_wan": 12.0},
                    "risk": {"prior_claims_3y": 10.0, "ncd_factor": 2.0},
                    "policy": {"insured_amount_cny": 180000.0},
                },
            }
            for i in range(40)
        ]
        parsed = self.parser.parse_batch(shifted_envs)
        aligned = self.bridge.align_batch(parsed.records, self.edition, self.artifact)
        report = self.drift_svc.inspect_batch(aligned, self.artifact, temperature=1.2)
        self.assertEqual(report.overall_state, CircuitState.OPEN_FALLBACK)
        self.assertGreaterEqual(report.max_psi, 0.25)
        self.assertTrue(len(report.tripped_features) >= 1)
        self.assertEqual(report.sample_guard, "OK")
        self.assertEqual(report.sample_count, 40)

    def _build_shifted_in_bounds_envs(self, count: int) -> list[dict]:
        """构造分箱显著偏移但物理/标准化距离均未越界的批次（隔离 PSI 单变量）。"""
        return [
            {
                "policy_id": f"GUARD-{i}",
                "wire_version": "v2",
                "event_ts": "2026-06-15T10:00:00Z",
                "region_tier": "T1_METRO",
                "vehicle_class": "SEDAN_ICE",
                "coverage_plan": "FULL_COMPREHENSIVE",
                "raw_logit": 0.4,
                "payload": {
                    "vehicle": {"vehicle_age_years": 12.0, "annual_km_wan": 3.8},
                    "risk": {"prior_claims_3y": 3, "ncd_factor": 0.9},
                    "policy": {"insured_amount_cny": 180000.0},
                },
            }
            for i in range(count)
        ]

    def test_small_sample_guard_suppresses_noisy_psi_trip(self) -> None:
        """单版拆版后样本变少：PSI 越阈但样本量不足时熔断结论被护栏抑制，防止抖动。"""
        parsed = self.parser.parse_batch(self._build_shifted_in_bounds_envs(6))
        aligned = self.bridge.align_batch(parsed.records, self.edition, self.artifact)
        report = self.drift_svc.inspect_batch(aligned, self.artifact, temperature=1.2)

        self.assertEqual(report.sample_count, 6)
        self.assertEqual(report.min_sample_size, 30)
        self.assertEqual(report.sample_guard, "INSUFFICIENT_SAMPLE")
        # PSI 熔断结论被抑制：不进入 tripped_features，整体回路不因分布噪声硬熔断
        self.assertEqual(report.tripped_features, ())
        self.assertEqual(report.overall_state, CircuitState.CLOSED)
        # 被抑制的熔断特征留痕审计，且原始 PSI 指标仍可观测
        self.assertIn("vehicle_age_years", report.suppressed_tripped_features)
        self.assertIn("annual_mileage_km", report.suppressed_tripped_features)
        self.assertGreaterEqual(
            report.feature_metrics["vehicle_age_years"].psi, 0.25
        )
        self.assertEqual(
            report.feature_metrics["vehicle_age_years"].status,
            CircuitState.OPEN_FALLBACK,
        )
        # 逐样本 OOD 与样本量无关：本批无 OOD、无缺失
        for verdict in report.frame_verdicts.values():
            self.assertFalse(verdict.ood_rejected)

    def test_adequate_sample_psi_trip_without_ood_confound(self) -> None:
        """样本量达标时，纯分布漂移（无 OOD 混杂）仍正常触发 PSI 熔断。"""
        parsed = self.parser.parse_batch(self._build_shifted_in_bounds_envs(40))
        aligned = self.bridge.align_batch(parsed.records, self.edition, self.artifact)
        report = self.drift_svc.inspect_batch(aligned, self.artifact, temperature=1.2)

        self.assertEqual(report.sample_guard, "OK")
        self.assertIn("vehicle_age_years", report.tripped_features)
        self.assertIn("annual_mileage_km", report.tripped_features)
        self.assertEqual(report.suppressed_tripped_features, ())
        self.assertEqual(report.overall_state, CircuitState.OPEN_FALLBACK)
        # 确认熔断完全由 PSI 驱动而非逐样本 OOD
        for verdict in report.frame_verdicts.values():
            self.assertFalse(verdict.ood_rejected)

    def test_empty_batch_drift_safe(self) -> None:
        report = self.drift_svc.inspect_batch([], self.artifact, temperature=1.0)
        self.assertEqual(report.overall_state, CircuitState.CLOSED)
        self.assertEqual(report.max_psi, 0.0)
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.sample_guard, "INSUFFICIENT_SAMPLE")


if __name__ == "__main__":
    unittest.main()
