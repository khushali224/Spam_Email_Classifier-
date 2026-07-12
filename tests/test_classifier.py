import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_model


class SpamClassifierTests(unittest.TestCase):
    def test_training_creates_artifacts_and_detects_spam(self):
        model, vectorizer, accuracy = train_model.train_model()

        self.assertTrue(os.path.exists(train_model.MODEL_PATH))
        self.assertTrue(os.path.exists(train_model.VECTORIZER_PATH))
        self.assertGreaterEqual(accuracy, 0.8)

        label, confidence = train_model.predict_message(
            "Win a free iPhone right now! Click the link.",
            model=model,
            vectorizer=vectorizer,
        )
        self.assertEqual(label, "spam")
        self.assertGreaterEqual(confidence, 0.5)


if __name__ == "__main__":
    unittest.main()
