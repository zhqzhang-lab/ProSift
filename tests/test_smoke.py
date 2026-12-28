"""Portable smoke tests for the model, metrics, protein windows, and CLIs."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from prosift.metrics import compute_bedroc, compute_enrichment_factor, evaluate_screening_dataframe
from prosift.model import MultiModalBioCLIP, ProSiftModel
from prosift.protein_encoder import LONG_PROTEIN_WINDOW_RESIDUES, encode_esm_sequence, window_ranges

ROOT = Path(__file__).resolve().parents[1]


class ModelSmokeTests(unittest.TestCase):
    def test_forward_shapes(self):
        self.assertIs(ProSiftModel, MultiModalBioCLIP)
        model = MultiModalBioCLIP().eval()
        with torch.inference_mode():
            protein, ligand, bits = torch.randn(2, 1280), torch.randn(3, 768), torch.rand(3, 1024)
            self.assertEqual(model(protein, ligand, bits).shape, (2, 3))
            projected = model(protein, ligand[:2], bits[:2], torch.randn(2, 4, 768), torch.rand(2, 4, 1024))
            self.assertEqual([tensor.shape for tensor in projected], [(2, 256), (2, 256), (2, 4, 256), ()])
            for embedding in projected[:3]:
                torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(embedding.shape[:-1]))

    def test_strict_checkpoint_load(self):
        setting = os.environ.get("PROSIFT_TEST_CHECKPOINT")
        if not setting or not Path(setting).is_file():
            self.skipTest("Set PROSIFT_TEST_CHECKPOINT to an existing ProSift checkpoint")
        state = torch.load(setting, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state)
        model = MultiModalBioCLIP()
        model.load_state_dict(state, strict=True)
        self.assertEqual(
            {name: tensor.shape for name, tensor in model.state_dict().items()},
            {name: tensor.shape for name, tensor in state.items()},
        )


class FakeInputs(dict):
    def to(self, device):
        return FakeInputs({key: value.to(device) for key, value in self.items()})


class WindowTests(unittest.TestCase):
    def test_window_ranges_and_coverage(self):
        expected = {
            50: [(0, 50)],
            1022: [(0, 1022)],
            1023: [(0, 1023)],
            1024: [(0, 1024)],
            1500: [(0, 1024), (476, 1500)],
            2048: [(0, 1024), (1024, 2048)],
            2549: [(0, 1024), (1024, 2048), (1525, 2549)],
        }
        for length, windows in expected.items():
            with self.subTest(length=length):
                self.assertEqual(window_ranges(length, LONG_PROTEIN_WINDOW_RESIDUES), windows)
                coverage = np.zeros(length, dtype=int)
                for start, stop in windows:
                    coverage[start:stop] += 1
                self.assertTrue(coverage.min() >= 1)
                self.assertLessEqual(coverage.max(), 2)

    def test_pooling_and_truncation(self):
        calls = []

        def tokenize(sequences, **options):
            length = len(sequences[0])
            if options["truncation"]:
                length = min(length, options["max_length"] - 2)
            calls.append(length)
            values = torch.cat((torch.tensor([1e5]), torch.arange(length), torch.tensor([1e5])))
            return FakeInputs(input_ids=values[None], attention_mask=torch.ones_like(values)[None])

        def backbone(input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))

        for length, truncate, expected_calls, expected_value in (
            (1022, False, [1022], (sum(range(1022)) + 2e5) / 1024),
            (1023, False, [1023], 511.0),
            (1024, False, [1024], 511.5),
            (1500, False, [1024, 1024], 511.5),
            (1500, True, [1022], (sum(range(1022)) + 2e5) / 1024),
        ):
            with self.subTest(length=length, truncate=truncate):
                calls.clear()
                hidden = encode_esm_sequence("A" * length, tokenize, backbone, "cpu", truncate)
                self.assertEqual(calls, expected_calls)
                torch.testing.assert_close(hidden, torch.tensor([[expected_value]]))

        calls.clear()
        hidden = encode_esm_sequence("A" * 2549, tokenize, backbone, "cpu")
        residues = np.zeros(2549)
        coverage = np.zeros(2549)
        for start, stop in [(0, 1024), (1024, 2048), (1525, 2549)]:
            residues[start:stop] += np.arange(stop - start)
            coverage[start:stop] += 1
        self.assertEqual(calls, [1024, 1024, 1024])
        torch.testing.assert_close(hidden, torch.tensor([[(residues / coverage).mean()]], dtype=torch.float32))


class MetricTests(unittest.TestCase):
    def test_ranked_data(self):
        labels = np.arange(400) < 4
        scores = np.arange(400, 0, -1)
        best = pd.DataFrame({"Target_ID": "best", "Score": scores, "Is_Active": labels})
        worst = pd.DataFrame({"Target_ID": "worst", "Score": -scores, "Is_Active": labels.astype(int)})
        skipped = pd.DataFrame({"Target_ID": "skipped", "Score": [0.1, np.nan], "Is_Active": [True, False]})
        results = evaluate_screening_dataframe(pd.concat([best, skipped, worst], ignore_index=True))
        self.assertEqual(results["n_targets"], 2)
        self.assertEqual(results["per_target"]["best"]["AUROC"], 1)
        self.assertEqual(results["per_target"]["worst"]["AUROC"], 0)
        self.assertAlmostEqual(results["per_target"]["best"]["BEDROC"], 1)
        self.assertAlmostEqual(results["per_target"]["worst"]["BEDROC"], 0)
        self.assertEqual(results["mean"]["AUROC"], 0.5)
        self.assertAlmostEqual(results["median"]["BEDROC"], 0.5)
        for cutoff, ef in ((0.5, 100), (1, 100), (5, 20)):
            key = f"EF_{cutoff:g}%"
            self.assertAlmostEqual(compute_enrichment_factor(labels, cutoff), ef)
            self.assertAlmostEqual(results["per_target"]["best"][key], ef)
            self.assertAlmostEqual(results["mean"][key], ef / 2)

    def test_undefined_metrics_are_nan(self):
        self.assertTrue(np.isnan(compute_bedroc([True, True], [0.2, 0.1])))
        self.assertTrue(np.isnan(compute_enrichment_factor([False, False], 0.5)))
        results = evaluate_screening_dataframe(pd.DataFrame({
            "Target_ID": ["only"], "Score": [0.2], "Is_Active": [False],
        }))
        self.assertEqual(results["n_targets"], 0)
        self.assertTrue(np.isnan(results["mean"]["AUROC"]))


class CommandLineTests(unittest.TestCase):
    def test_all_scripts_support_help(self):
        scripts = sorted((ROOT / "scripts").rglob("*.py"))
        self.assertEqual(len(scripts), 12)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        environment.pop("PYTHONPATH", None)
        for script in scripts:
            with self.subTest(script=script.relative_to(ROOT)):
                result = subprocess.run(
                    [sys.executable, str(script.relative_to(ROOT)), "--help"],
                    cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
