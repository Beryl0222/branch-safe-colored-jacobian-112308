"""Acceptance tests for sparse branch-safe Jacobians and correction."""

import copy
import json
import math
from pathlib import Path
import unittest

import numpy as np

from assimilator import (
    BUDGET_EXHAUSTED,
    BRANCH_CROSSED,
    VERIFIED,
    CloudAssimilator,
    EvaluationLedger,
    SparseJacobianBuilder,
    SupportPattern,
    decode_probe,
)
from physics import outcomes


ROOT = Path(__file__).resolve().parents[1]


def exchange():
    return json.loads((ROOT / "data" / "exchange.json").read_text(encoding="utf-8"))


class SparsePatternTests(unittest.TestCase):
    def test_disjoint_locked_column_is_merged_with_q2(self):
        data = exchange()
        pattern = SupportPattern.from_exchange(data)
        batches = pattern.make_batches(
            ["q0", "q1", "q2", "drift"],
            extra_columns=["cap"],
            priority=["balance", "cond0", "cond1", "vap2"],
        )
        merged = [set(b["columns"]) for b in batches if "q2" in b["columns"]]
        self.assertTrue(merged)
        self.assertIn("cap", merged[0])
        # Orthogonal coloring guarantee.
        for batch in batches:
            cols = batch["columns"]
            for i, a in enumerate(cols):
                for b in cols[i + 1 :]:
                    self.assertNotIn(b, pattern.conflicts[a])

    def test_decode_separates_branch_change_from_clean_rows(self):
        data = exchange()
        pattern = SupportPattern.from_exchange(data)
        initial = {row[0]: row[1] for row in data["variables"]}
        baseline = outcomes(data["rows"], initial)
        crossed_state = dict(initial)
        crossed_state["q0"] += 0.01
        probe = outcomes(data["rows"], crossed_state)
        decoded = decode_probe(pattern, baseline, probe, {"q0": 0.01})
        self.assertIn("cond0", decoded["branch_changed_rows"])
        self.assertIn("balance", decoded["interpreted_rows"])
        clean_balance = next(r for r in decoded["clean"] if r["row"] == "balance")
        self.assertAlmostEqual(clean_balance["value"], 1.0, places=10)


class EndToEndRequestTests(unittest.TestCase):
    def setUp(self):
        self.data = exchange()
        self.asm = CloudAssimilator(self.data)
        self.initial = {row[0]: row[1] for row in self.data["variables"]}

    def test_generous_request_reports_evidence_and_accepts_callback_candidate(self):
        req = self.data["requests"][0]
        report = self.asm.run_request(req)

        self.assertLessEqual(report["evaluation_ledger"]["used"], req["budget"])
        self.assertEqual(report["jacobian"]["format"], "sparse_verified_rows/v1")
        self.assertEqual(
            set(report["jacobian"]["rows"]),
            {"cond0", "cond1", "vap2", "balance"},
        )
        # q0 is exactly on the inactive/active threshold.  The usable evidence
        # must come from the negative/backward side.
        q0 = next(e for e in report["jacobian"]["evidence"] if e["row"] == "cond0" and e["column"] == "q0")
        self.assertEqual(q0["status"], VERIFIED)
        self.assertEqual(q0["side"], -1)
        self.assertLess(q0["evaluation_index"], report["evaluation_ledger"]["used"])

        corr = report["correction"]
        self.assertTrue(corr["accepted"])
        self.assertEqual(corr["increment"]["cap"], 0.0)
        for con in self.data["constraints"]:
            residual = sum(w * corr["increment"][c] for c, w in con["terms"].items())
            self.assertAlmostEqual(residual, 0.0, places=8)

        support = report["effective_support"]
        self.assertEqual(support["format"], "sparse_verified_rows/v1")
        self.assertIn("balance", support["rows"])
        self.assertTrue(support["pairs"])
        self.assertFalse(corr["jacobian_valid_for_next_iteration"])
        self.assertTrue(corr["requires_jacobian_rebuild"])

        counts = report["evaluation_ledger"]["by_kind"]
        self.assertEqual(counts.get("baseline"), 1)
        self.assertGreaterEqual(counts.get("group_probe"), 1)
        self.assertEqual(counts.get("candidate_validation"), 1)

    def test_supplied_baseline_allows_tight_budget_to_validate_candidate(self):
        req = self.data["requests"][1]
        baseline = outcomes(self.data["rows"], self.initial)
        report = self.asm.run_request(req, baseline=baseline)
        self.assertLessEqual(report["evaluation_ledger"]["used"], req["budget"])
        self.assertEqual(report["evaluation_ledger"]["by_kind"].get("baseline", 0), 0)
        self.assertTrue(report["correction"]["accepted"])

    def test_total_budget_five_is_discriminating_but_does_not_fabricate_correction(self):
        req = copy.deepcopy(self.data["requests"][1])
        report = self.asm.run_request(req)
        self.assertEqual(report["evaluation_ledger"]["used"], 5)
        self.assertLessEqual(report["evaluation_ledger"]["used"], req["budget"])
        self.assertFalse(report["correction"]["accepted"])
        self.assertTrue(report["correction"]["returned_to_current"])
        self.assertEqual(set(report["correction"]["increment"].values()), {0.0})
        self.assertIn("budget_exhausted_before_candidate_validation", report["correction"]["reasons"])

    def test_exhausted_probe_budget_marks_missing_derivative_not_zero(self):
        req = {
            "budget": 4,  # baseline + first three priority-driven batches
            "step": 0.003,
            "locked": ["cap"],
            "priority": ["vap2", "balance", "cond0", "cond1"],
        }
        report = self.asm.run_request(req)
        self.assertLessEqual(report["evaluation_ledger"]["used"], 4)
        jac_payload = report["jacobian"]
        statuses = {(e["row"], e["column"]): e["status"] for e in jac_payload["evidence"]}
        self.assertEqual(statuses[("balance", "q0")], BUDGET_EXHAUSTED)
        self.assertNotEqual(report["jacobian"]["row_status"]["balance"]["status"], VERIFIED)

        jac = self._reconstruct_jacobian(report)
        dense = jac.to_dense(rows=["balance"], columns=["q0"], missing=np.nan)
        self.assertTrue(np.isnan(dense[0, 0]))
        self.assertFalse(report["correction"]["accepted"])
        self.assertTrue(any("balance" in r for r in report["rejection_reasons"]))

    def _reconstruct_jacobian(self, report):
        # Tests can also build directly; this tiny adapter verifies payload is
        # sufficient for reporting.
        pattern = SupportPattern.from_exchange(self.data)
        evidence = {}
        row_status = report["jacobian"]["row_status"]
        for ev in report["jacobian"]["evidence"]:
            evidence[(ev["row"], ev["column"])] = ev
        from assimilator import SparseJacobian

        baseline = {
            rid: (item["value"], item["branch"])
            for rid, item in report["jacobian"]["baseline"].items()
        }
        return SparseJacobian(
            pattern,
            state=report["initial_state"],
            baseline=baseline,
            evidence=evidence,
            row_status=row_status,
        )


class CorrectionSafetyTests(unittest.TestCase):
    def test_candidate_that_crosses_branch_is_not_accepted(self):
        data = exchange()
        data["rows"][0]["observed"] = 100.0
        asm = CloudAssimilator(data)
        report = asm.run_request(
            {
                "budget": 30,
                "step": 0.01,
                "locked": ["cap"],
                "priority": ["cond0", "balance", "cond1", "vap2"],
            }
        )
        self.assertLessEqual(report["evaluation_ledger"]["used"], 30)
        self.assertFalse(report["correction"]["accepted"])
        self.assertTrue(report["correction"]["returned_to_current"])
        self.assertEqual(report["correction"]["increment"]["q0"], 0.0)
        self.assertTrue(
            any(any(b["row"] == "cond0" for b in rec.get("branch_changes", []))
                for rec in report["correction"]["line_search"])
        )
        self.assertFalse(report["correction"]["jacobian_valid_for_next_iteration"])


if __name__ == "__main__":
    unittest.main()
