"""Small, deterministic checks. Run with python tools/test_frame_capture.py."""
import unittest

from frame_capture import memory, summary, trips


class CaptureTest(unittest.TestCase):
    def test_nearest_rank_and_inclusive_hitch_threshold(self):
        rows = [dict(interval_ms=i, frame=i + 10, sync_ms=1) for i in range(100, 0, -1)]
        line = summary(rows)
        self.assertIn("50.00/95.00/99.00/100.00", line)
        self.assertIn(">=25ms=76", line)
        self.assertIn("worst frame=110", line)
        self.assertIn("n=1 ", summary(rows[:1]))

    def test_bad_intervals(self):
        for v in ("NaN", "inf", "-1"):
            with self.assertRaises(ValueError):
                summary([dict(interval_ms=v)])
        with self.assertRaises(ValueError):
            summary([])

    def test_return_and_rest_belong_to_finished_lap(self):
        rows = [dict(x=-5, z=z) for z in [0, 1, 2, 5, 6, 1, 0, 3, 0, 5, 1, 6]]
        groups = list(trips(rows, (-5, 0), 1, 5))
        self.assertEqual([(label, len(group)) for label, group in groups],
                         [("first visit", 2), ("lap 1", 5), ("short trip", 2),
                          ("lap 2", 2), ("incomplete", 1)])
        self.assertEqual([r for _, group in groups for r in group], rows)
        with self.assertRaises(ValueError):
            list(trips(rows, (100, 0), 1, 5))

    def test_only_real_memory_samples_count(self):
        rows = [dict(vram_mib=v, geometry_mib=v) for v in ["", "122", "", "70", ""]]
        self.assertEqual(memory(rows, "vram_mib"), "122/70")
        self.assertEqual(memory(rows[:1], "vram_mib"), "n/a")
        rows = [dict(vram_mib="0", geometry_mib="0")]
        self.assertEqual(memory(rows, "vram_mib"), "n/a")
        self.assertEqual(memory(rows, "geometry_mib"), "0/0")


if __name__ == "__main__":
    unittest.main()
