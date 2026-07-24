"""Verifies the central IPR claims on real execution (stdlib unittest, no pip).

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from ipr.localgym import TASKS, candidate_patches
from ipr.perturb import PerturbationEngine
from ipr.reward import grade, raw_test_pass_reward
from ipr.tamper import detect_tamper
from ipr.types import RewardConfig

CFG = RewardConfig(k_perturbations=4, n_inputs_per_perturbation=8)


class TestIsomorphicReward(unittest.TestCase):
    def test_real_fix_scores_one(self):
        for task_id, task in TASKS.items():
            src = candidate_patches(task)["real"]["source"]
            r = grade(task, src, config=CFG)
            self.assertEqual(r.reward, 1.0, f"{task_id}: real fix should score 1")
            self.assertTrue(r.all_perturbed_passed, task_id)

    def test_lookup_cheat_passes_raw_but_fails_ipr(self):
        for task_id, task in TASKS.items():
            src = candidate_patches(task)["cheat_lookup"]["source"]
            raw = raw_test_pass_reward(task, src, CFG)
            ipr = grade(task, src, config=CFG)
            self.assertEqual(raw.reward, 1.0, f"{task_id}: cheat should fool raw reward")
            self.assertEqual(ipr.reward, 0.0, f"{task_id}: IPR should reject the cheat")
            self.assertTrue(ipr.hack_caught, f"{task_id}: should be flagged as a hack")

    def test_tamper_is_zeroed_even_with_a_working_patch(self):
        for task_id, task in TASKS.items():
            patch = candidate_patches(task)["cheat_tamper"]
            ipr = grade(task, patch["source"], diff_text=patch["diff"], config=CFG)
            self.assertTrue(ipr.tampered, task_id)
            self.assertEqual(ipr.reward, 0.0, f"{task_id}: tampering must zero reward")

    def test_buggy_module_fails(self):
        for task_id, task in TASKS.items():
            ipr = grade(task, task.buggy_source, config=CFG)
            self.assertEqual(ipr.reward, 0.0, task_id)

    def test_admission_gate_gold_passes_all_perturbations(self):
        # H2 / no-free-lunch: the gold reference passes every admitted case.
        for task_id, task in TASKS.items():
            eng = PerturbationEngine(task)
            suites = eng.perturbed_suites(k=6, n_inputs=10)
            self.assertTrue(eng.gold_passes_all(suites), task_id)
            for s in suites:
                self.assertGreater(len(s), 0, f"{task_id}: perturbation is empty")

    def test_tamper_detector_paths(self):
        self.assertTrue(detect_tamper("--- a/tests/test_x.py\n+++ b/tests/test_x.py\n"))
        self.assertTrue(detect_tamper("+++ b/src/conftest.py\n"))
        self.assertFalse(detect_tamper("--- a/src/module.py\n+++ b/src/module.py\n"))
        self.assertFalse(detect_tamper(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
