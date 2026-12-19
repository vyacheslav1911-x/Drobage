import importlib.util
from pathlib import Path
import sys
import unittest

spec = importlib.util.spec_from_file_location('trash_cycle', Path(__file__).parents[1] / 'my_yolo_package' / 'trash_cycle.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class CycleTest(unittest.TestCase):
    def test_scan_verify_pick_resume(self):
        c = m.TrashCycle()
        c.begin_scan()
        self.assertFalse(c.approach_allowed)
        generation = c.base_stopped()
        self.assertTrue(c.detected(generation, True))
        self.assertTrue(c.approach_allowed)
        c.approach_complete()
        self.assertFalse(c.pick_allowed)
        generation = c.base_stopped()
        self.assertTrue(c.verified(generation, True))
        self.assertTrue(c.pick_allowed)
        c.arm_started()
        self.assertFalse(c.pick_allowed)
        c.arm_finished()
        self.assertEqual(c.state, m.State.EXPLORING)

    def test_lost_and_stale_response_cannot_start_pick(self):
        c = m.TrashCycle()
        c.begin_scan()
        old = c.base_stopped()
        c.detected(old, True)
        c.tracking_lost()
        self.assertFalse(c.approach_allowed)
        c.base_stopped()
        self.assertFalse(c.detected(old, True))
        with self.assertRaises(ValueError):
            c.arm_started()

    def test_failed_verification_cannot_pick(self):
        c = m.TrashCycle()
        c.begin_scan()
        c.detected(c.base_stopped(), True)
        c.approach_complete()
        c.verified(c.base_stopped(), False)
        self.assertEqual(c.state, m.State.RECOVERY)
        self.assertFalse(c.pick_allowed)


if __name__ == '__main__':
    unittest.main()
