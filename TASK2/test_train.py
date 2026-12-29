import importlib
from pathlib import Path
import unittest

import torch

from fashion_model import CLASS_NAMES, FashionCNN


class TrainingEntryPointTests(unittest.TestCase):
    def test_import_does_not_start_training(self) -> None:
        log_path = Path(__file__).with_name("training_log.csv")
        previous_log = log_path.read_bytes()

        training_module = importlib.import_module("TASK2.train")

        self.assertTrue(callable(training_module.main))
        self.assertEqual(log_path.read_bytes(), previous_log)

    def test_model_includes_reject_class(self) -> None:
        model = FashionCNN()
        outputs = model(torch.zeros(1, 1, 28, 28))

        self.assertEqual(outputs.shape, (1, len(CLASS_NAMES)))
        self.assertEqual(CLASS_NAMES[-1], "Not clothing")


if __name__ == "__main__":
    unittest.main()
