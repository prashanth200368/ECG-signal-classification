import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import app as app_module


class ParsePredictTests(unittest.TestCase):
    def test_fallback_prediction_when_model_is_unavailable(self):
        result = app_module.parse_and_predict([0.12, 0.24, 0.38, 0.55, 0.72, 0.81])
        self.assertNotIn('error', result)
        self.assertIn('prediction', result)
        self.assertIn('confidences', result)


if __name__ == '__main__':
    unittest.main()
