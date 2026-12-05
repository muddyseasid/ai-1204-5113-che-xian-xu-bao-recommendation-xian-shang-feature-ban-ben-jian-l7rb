"""跨新旧契约生效窗混合报文的逐单定版、分版本漂移评估与逐单版本血缘集成测试。"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from insure_rec_features.cli import RenewalFeatureOrchestrator, main as cli_main
from insure_rec_features.server import create_server


class TestCrossWindowMaterialize(unittest.TestCase):
    """续保特征物化入口收到跨生效窗混合报文时必须逐单匹配投保时点的特征版本。"""

    EXPECTED_EDITIONS = {
        "MIX-2026-2001": "ed_v2_2026",
        "MIX-2025-1001": "ed_v1_2025",
        "MIX-2025-1002": "ed_v1_2025",
        "MIX-2026-2002": "ed_v2_2026",
    }

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "cross_window.db"
        root = Path(__file__).resolve().parents[1]
        self.mixed_file = root / "sample_data" / "renewal_cross_window_mixed.json"
        self.envelopes = json.loads(self.mixed_file.read_text(encoding="utf-8"))[
            "live_envelopes"
        ]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_per_policy_edition_resolution_across_windows(self) -> None:
        """混合批次不再共用首单版本：每单命中各自投保时点的契约版本。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        out = orch.materialize_envelopes(self.envelopes)

        # 首单为 2026 窗，旧逻辑会把 2025 保单错定为 ed_v2_2026
        self.assertTrue(out["mixed_edition_batch"])
        self.assertIsNone(out["edition"])
        self.assertIsNone(out["binning_digest"])
        self.assertEqual(len(out["materialized_frames"]), 4)

        frames = {item["policy_id"]: item for item in out["materialized_frames"]}
        for policy_id, expected_edition in self.EXPECTED_EDITIONS.items():
            self.assertEqual(frames[policy_id]["edition_id"], expected_edition)
            self.assertEqual(
                frames[policy_id]["frame"]["edition_id"], expected_edition
            )

        # 逐单命中版本清单与帧内版本一致
        assignments = {a["policy_id"]: a for a in out["edition_assignments"]}
        self.assertEqual(len(assignments), 4)
        for policy_id, expected_edition in self.EXPECTED_EDITIONS.items():
            self.assertEqual(assignments[policy_id]["edition_id"], expected_edition)
            snap = orch.schema_map.get_edition(expected_edition)
            self.assertEqual(
                assignments[policy_id]["config_digest"], snap.config_digest
            )

    def test_identical_physical_values_binned_by_own_edition(self) -> None:
        """同物理量对照对：跨版本分箱按各自生效窗切点执行，不再错位。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        out = orch.materialize_envelopes(self.envelopes)
        frames = {item["policy_id"]: item["frame"] for item in out["materialized_frames"]}
        f_old = frames["MIX-2025-1001"]  # ed_v1_2025 切点
        f_new = frames["MIX-2026-2001"]  # ed_v2_2026 切点

        # 物理量完全一致（车龄 4 年 / 1.4 万公里 / 1 次出险 / NCD 0.85 / 保额 16 万）
        self.assertEqual(f_old["canonical_values"], f_new["canonical_values"])
        self.assertEqual(f_old["standardized_values"], f_new["standardized_values"])
        # 但分箱必须按各自版本切点：v1 车龄 [0,2,5,8,12] -> B_01；v2 [0,1,3,6,10,15] -> B_02
        self.assertEqual(f_old["bin_indices"]["vehicle_age_years"], "B_01")
        self.assertEqual(f_new["bin_indices"]["vehicle_age_years"], "B_02")
        # v1 里程 [0,8000,15000,...] -> B_01；v2 [0,6000,12000,20000,...] -> B_02
        self.assertEqual(f_old["bin_indices"]["annual_mileage_km"], "B_01")
        self.assertEqual(f_new["bin_indices"]["annual_mileage_km"], "B_02")
        self.assertNotEqual(f_old["bin_indices"], f_new["bin_indices"])

    def test_drift_evaluated_separately_per_edition(self) -> None:
        """不同版本的分箱漂移分开评估：各自独立分布、独立护栏，绝不混算。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        out = orch.materialize_envelopes(self.envelopes)

        self.assertIsNone(out["drift_report"])
        reports = out["drift_reports"]
        self.assertEqual(sorted(reports.keys()), ["ed_v1_2025", "ed_v2_2026"])

        v1_report = reports["ed_v1_2025"]
        v2_report = reports["ed_v2_2026"]
        self.assertEqual(v1_report["sample_count"], 2)
        self.assertEqual(v2_report["sample_count"], 2)
        self.assertEqual(v1_report["edition_id"], "ed_v1_2025")
        self.assertEqual(v2_report["edition_id"], "ed_v2_2026")

        # 单版样本变少 -> 小样本护栏生效，PSI 噪声不硬熔断
        self.assertEqual(v1_report["sample_guard"], "INSUFFICIENT_SAMPLE")
        self.assertEqual(v2_report["sample_guard"], "INSUFFICIENT_SAMPLE")

        # 各版本实时分布仅由本组保单计算：v1 窗车龄 4/8 年 -> B_01/B_03；
        # v2 窗车龄 4/8 年 -> B_02/B_03。分布不同即证明未混算。
        v1_age_dist = v1_report["feature_metrics"]["vehicle_age_years"][
            "live_distribution"
        ]
        v2_age_dist = v2_report["feature_metrics"]["vehicle_age_years"][
            "live_distribution"
        ]
        self.assertEqual(v1_age_dist.get("B_01"), 0.5)
        self.assertEqual(v1_age_dist.get("B_03"), 0.5)
        self.assertEqual(v2_age_dist.get("B_02"), 0.5)
        self.assertEqual(v2_age_dist.get("B_03"), 0.5)
        self.assertNotEqual(v1_age_dist, v2_age_dist)

        # 每单的熔断裁决来自其所属版本的报告
        for policy_id in self.EXPECTED_EDITIONS:
            edition_id = self.EXPECTED_EDITIONS[policy_id]
            self.assertIn(policy_id, reports[edition_id]["frame_verdicts"])

    def test_lineage_records_actual_hit_edition_per_policy(self) -> None:
        """血缘台账逐单记录实际命中版本，汇总计数与版本分布严格守恒。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        out = orch.materialize_envelopes(self.envelopes)

        for policy_id, expected_edition in self.EXPECTED_EDITIONS.items():
            records = orch.lineage_db.query_records(policy_id=policy_id)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].edition_id, expected_edition)
            snap = orch.schema_map.get_edition(expected_edition)
            self.assertEqual(records[0].config_digest, snap.config_digest)
            self.assertEqual(records[0].schema_version, snap.schema_version)

        summary = out["lineage_summary"]
        self.assertEqual(
            summary["edition_counts"], {"ed_v1_2025": 2, "ed_v2_2026": 2}
        )
        self.assertEqual(summary["total_records"], 4)

    def test_cli_materialize_entry_with_mixed_batch(self) -> None:
        """CLI 物化入口直接交付跨窗混合批次，血缘审计报告逐单带出版本。"""
        report_path = Path(self._tmp.name) / "mixed_audit.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "materialize",
                    "--input",
                    str(self.mixed_file),
                    "--db",
                    str(self.db_path),
                    "--report-out",
                    str(report_path),
                ]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["mixed_edition_batch"])
        self.assertEqual(len(parsed["materialized_frames"]), 4)
        editions_hit = {item["edition_id"] for item in parsed["materialized_frames"]}
        self.assertEqual(editions_hit, {"ed_v1_2025", "ed_v2_2026"})

        audit = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            audit["report"]["edition_counts"], {"ed_v1_2025": 2, "ed_v2_2026": 2}
        )
        recent = {r["policy_id"]: r for r in audit["report"]["recent_records"]}
        for policy_id, expected_edition in self.EXPECTED_EDITIONS.items():
            self.assertEqual(recent[policy_id]["edition_id"], expected_edition)

    def test_http_materialize_entry_with_mixed_batch(self) -> None:
        """HTTP 物化入口（/api/features/materialize）同一入口交付混合批次。"""
        server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            req = Request(
                f"{base}/api/features/materialize",
                data=json.dumps({"envelopes": self.envelopes}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                mat = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(mat["mixed_edition_batch"])
            frames = {item["policy_id"]: item for item in mat["materialized_frames"]}
            for policy_id, expected_edition in self.EXPECTED_EDITIONS.items():
                self.assertEqual(frames[policy_id]["edition_id"], expected_edition)
            self.assertEqual(
                sorted(mat["drift_reports"].keys()), ["ed_v1_2025", "ed_v2_2026"]
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_single_window_batch_keeps_legacy_top_level_fields(self) -> None:
        """单窗批次保持旧版顶层字段与缓存命中行为，入口响应向后兼容。"""
        orch = RenewalFeatureOrchestrator(db_path=self.db_path)
        same_window = [e for e in self.envelopes if e["event_ts"] >= "2026-01-01"]
        out1 = orch.materialize_envelopes(same_window)
        self.assertFalse(out1["mixed_edition_batch"])
        self.assertEqual(out1["edition"]["edition_id"], "ed_v2_2026")
        self.assertIsNotNone(out1["drift_report"])
        self.assertEqual(
            sorted(out1["drift_reports"].keys()), ["ed_v2_2026"]
        )

        out2 = orch.materialize_envelopes(same_window)
        self.assertTrue(
            all(
                item["cache_disposition"] == "HIT"
                for item in out2["materialized_frames"]
            )
        )


if __name__ == "__main__":
    unittest.main()
