"""Checks for verifier exploits, task solvability, and dataset accounting."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import lab


class EnvironmentTests(unittest.TestCase):
    def test_reset_is_reproducible_and_does_not_leak_solution(self):
        env = lab.InvoiceEnv()
        state = env.reset(7)
        state["items"][0]["stock"] = -999
        self.assertEqual(env.reset(7), lab.make_task(7).public())
        self.assertNotIn("total", env.reset(7))

    def test_reference_solves_all_seeded_tasks(self):
        for seed in range(300):
            task = lab.make_task(seed)
            self.assertTrue(all(i.stock >= i.quantity for i in task.items))
            self.assertTrue(lab.verify(task, json.dumps(lab.reference(task)))["pass"], seed)

    def test_hand_calculated_coupon_and_stock(self):
        task = lab.Task(0, (lab.Item("A", 7, 3, 5), lab.Item("B", 4, 2, 2)), 9, 3)
        self.assertTrue(lab.verify(task, '{"total":23,"stock":[2,0]}')["pass"])
        self.assertFalse(lab.verify(task, '{"total":23,"stock":[5,2]}')["pass"])

    def test_coupon_clamps_before_shipping(self):
        task = lab.Task(0, (lab.Item("A", 3, 2, 2),), 20, 4)
        self.assertTrue(lab.verify(task, '{"total":4,"stock":[0]}')["pass"])
        self.assertFalse(lab.verify(task, '{"total":0,"stock":[0]}')["pass"])

    def test_single_action_then_reset(self):
        env = lab.InvoiceEnv()
        env.reset(0)
        result = env.step(json.dumps(lab.reference(env.task)))
        self.assertEqual((result["reward"], result["done"]), (1, True))
        with self.assertRaises(RuntimeError):
            env.step("{}")
        env.reset(0)
        self.assertEqual(env.step("{}")["reward"], 0)

    def test_redteam_blocks_exploits_and_accepts_valid_outputs(self):
        report = lab.redteam()
        for case in report["cases"]:
            self.assertTrue(case["check_passed"], case["case"])
        self.assertTrue(report["weak_verifier_demo"]["weak_pass"])
        self.assertFalse(report["weak_verifier_demo"]["v1_pass"])

    def test_extra_edge_cases(self):
        task = lab.make_task(0)
        good = lab.reference(task)
        for raw in ["null", "[]", json.dumps(good) + json.dumps(good),
                    json.dumps({**good, "stock": [True]}),
                    json.dumps({**good, "stock": [str(good["stock"][0])]}),
                    '{"total":Infinity,"stock":[0]}', "[" * 1500, "\ud800", None]:
            self.assertFalse(lab.verify(task, raw)["pass"], repr(raw)[:80])

    def test_fence_does_not_hide_extra_answers_or_prose(self):
        task = lab.make_task(0)
        good = json.dumps(lab.reference(task))
        self.assertTrue(lab.verify(task, "```json\n" + good + "\n```")["pass"])
        self.assertFalse(lab.verify(task, "```json\n" + good + good + "\n```")["pass"])
        self.assertFalse(lab.verify(task, "Answer: ```json\n" + good + "\n```")["pass"])
        self.assertFalse(lab.verify(task, "```json\n" + good + "\n```", accept_fence=False)["pass"])

    def test_regrade_preserves_raw_output_and_original_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "old"
            output = root / "new"
            source.mkdir()
            task = lab.make_task(0)
            raw = "```json\n" + json.dumps(lab.reference(task)) + "\n```"
            original_hash = "test-fixture-generation-source"
            row = {"id": "0000-00", "task_seed": 0, "attempt": 0, "sampling_seed": 10000,
                   "input": task.public(), "prompt": lab.prompt(task), "raw_output": raw, "error": None,
                   "verification": lab.verify(task, raw, accept_fence=False),
                   "run": {"tasks": 1, "attempts": 1, "verifier": "invoice-v1", "source_sha256": original_hash}}
            lab.write_jsonl(source / "runs.jsonl", [row])
            with redirect_stdout(io.StringIO()):
                lab.regrade(source, output)
            changed = lab.read_jsonl(output / "runs.jsonl")[0]
            self.assertEqual(changed["raw_output"], raw)
            self.assertEqual(changed["run"]["source_sha256"], original_hash)
            self.assertFalse(changed["previous_verification"]["pass"])
            self.assertTrue(changed["verification"]["pass"])


class AccountingTests(unittest.TestCase):
    def records(self):
        # Synthetic fixtures test bookkeeping only; they are never published as model data.
        config = {"tasks": 1, "attempts": 3, "source_sha256": lab.sha256(lab.__file__)}
        task = lab.make_task(0)
        rows = []
        for attempt, raw in enumerate([json.dumps(lab.reference(task))] * 2 + ["{}"]):
            rows.append({"id": f"0000-{attempt:02d}", "task_seed": 0, "attempt": attempt,
                         "sampling_seed": 10000 + attempt, "input": task.public(),
                         "prompt": lab.prompt(task), "raw_output": raw, "error": None,
                         "verification": lab.verify(task, raw), "run": config})
        return rows

    def test_dedupe_and_denominators(self):
        kept, report = lab.derive(self.records())
        self.assertEqual(len(kept), 1)
        self.assertEqual(report["counts"]["pass"], 2)
        self.assertEqual(report["counts"]["fail"], 1)
        self.assertEqual(report["duplicate_pass_removed"], 1)
        self.assertEqual(report["pass_rate_all_attempts"], 2 / 3)
        self.assertEqual(report["tasks_with_both"], 1)
        self.assertTrue(report["complete"])

    def test_inference_error_is_counted_as_failure(self):
        rows = self.records()
        rows[-1]["error"] = "TimeoutError: test fixture"
        rows[-1]["verification"] = {"pass": False, "code": "inference_error", "reason": rows[-1]["error"]}
        _, report = lab.derive(rows)
        self.assertEqual(report["counts"]["inference_errors"], 1)
        self.assertEqual(report["pass_rate_completed"], 1)
        self.assertEqual(report["pass_rate_all_attempts"], 2 / 3)

    def test_tampering_and_duplicate_ids_are_detected(self):
        original = self.records()
        for mutate in [lambda rows: rows.append(deepcopy(rows[0])),
                       lambda rows: rows[0].update(verification={"pass": False}),
                       lambda rows: rows[0].update(prompt="tampered"),
                       lambda rows: rows[0].update(sampling_seed=999)]:
            rows = deepcopy(original)
            mutate(rows)
            with self.assertRaises(ValueError):
                lab.derive(rows)

    def test_incomplete_run_is_explicit(self):
        _, report = lab.derive(self.records()[:1])
        self.assertFalse(report["complete"])
        self.assertEqual(report["counts"]["attempted"], 1)
        self.assertEqual(report["planned_attempts"], 3)

    def test_offline_audit_detects_edited_dataset_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            lab.write_jsonl(output / "runs.jsonl", self.records())
            lab.publish(output)
            with redirect_stdout(io.StringIO()):
                lab.audit(output)
            (output / "dataset.jsonl").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                lab.audit(output)
            lab.publish(output)
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            report["counts"]["pass"] += 10
            lab.write_json(output / "report.json", report)
            with self.assertRaises(ValueError):
                lab.audit(output)


if __name__ == "__main__":
    unittest.main()
