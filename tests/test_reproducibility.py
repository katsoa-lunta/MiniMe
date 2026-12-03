"""可复现性测试：train_report.json 四要素齐全、缺要素拒绝启动。"""

import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.dataset import dataset_hash
from minime.train import REQUIRED_REPORT_FIELDS, TrainConfigError, train

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "persona_synthetic.jsonl"
LORA = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}


def _kwargs(**overrides):
    base = {
        "dataset_path": DATASET,
        "seed": 42,
        "base_model_version": "toy-base-v0",
        "lora_config": LORA,
    }
    base.update(overrides)
    return base


class TestReproducibility(unittest.TestCase):
    def test_report_contains_all_four_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = train(**_kwargs(out_dir=tmp))
            for field in REQUIRED_REPORT_FIELDS:
                self.assertIn(field, report)
            saved = json.loads((Path(tmp) / "train_report.json").read_text(encoding="utf-8"))
            for field in REQUIRED_REPORT_FIELDS:
                self.assertIn(field, saved)
            self.assertEqual(saved["seed"], 42)
            self.assertEqual(saved["base_model_version"], "toy-base-v0")
            self.assertEqual(saved["lora_config"], LORA)
            self.assertEqual(saved["dataset_hash"], dataset_hash(DATASET))

    def test_missing_seed_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrainConfigError) as ctx:
                train(**_kwargs(seed=None, out_dir=tmp))
            self.assertIn("seed", str(ctx.exception))
            # 拒绝启动时不许产出权重文件。
            self.assertFalse((Path(tmp) / "weights.json").exists())

    def test_missing_base_model_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrainConfigError):
                train(**_kwargs(base_model_version=None, out_dir=tmp))

    def test_missing_lora_config_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrainConfigError):
                train(**_kwargs(lora_config=None, out_dir=tmp))

    def test_empty_dataset_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(TrainConfigError):
                train(**_kwargs(dataset_path=empty, out_dir=Path(tmp) / "out"))

    def test_deterministic_weights(self):
        # 同样的数据 + 同样的种子 → 完全相同的玩具权重。
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "r1"
            out2 = Path(tmp) / "r2"
            train(**_kwargs(out_dir=out1))
            train(**_kwargs(out_dir=out2))
            self.assertEqual(
                (out1 / "weights.json").read_bytes(), (out2 / "weights.json").read_bytes()
            )


if __name__ == "__main__":
    unittest.main()
