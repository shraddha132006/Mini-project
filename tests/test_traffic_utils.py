import unittest

from traffic_utils import (
    get_traffic_density,
    get_vehicle_count_and_confidence,
    get_frame_interval,
    should_log_emergency_verification,
)


class TrafficUtilsTests(unittest.TestCase):
    def test_vehicle_only_confidence(self):
        count, confidence = get_vehicle_count_and_confidence(
            [2, 0, 7, 3], [0.9, 0.99, 0.8, 0.7]
        )
        self.assertEqual(count, 3)
        self.assertAlmostEqual(confidence, 0.8)

    def test_empty_vehicle_detection(self):
        count, confidence = get_vehicle_count_and_confidence([], [])
        self.assertEqual(count, 0)
        self.assertEqual(confidence, 0.0)

    def test_density_thresholds(self):
        self.assertEqual(get_traffic_density(2), "LOW")
        self.assertEqual(get_traffic_density(5), "MEDIUM")
        self.assertEqual(get_traffic_density(8), "HIGH")

    def test_frame_interval(self):
        self.assertEqual(get_frame_interval(30, 1), 30)
        self.assertEqual(get_frame_interval(30, 5), 150)
        self.assertEqual(get_frame_interval(0, 1), 25)

    def test_verification_logging_guard(self):
        self.assertTrue(should_log_emergency_verification("a", None))
        self.assertFalse(should_log_emergency_verification("a", "a"))
        self.assertFalse(should_log_emergency_verification(None, None))


if __name__ == "__main__":
    unittest.main()
