"""可选真实训练冒烟：双开关 + 本地 0.5B 基座，默认发现测试时跳过。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _bootstrap  # noqa: F401  默认禁网/禁真实训练；子进程另设离线变量

from minime.dataset import load_jsonl, write_jsonl
from minime.train import train

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "persona_synthetic.jsonl"
BASE_MODEL = os.environ.get("MINIME_SMOKE_BASE_MODEL")
RUN_SMOKE = (
    os.environ.get("MINIME_RUN_REAL_SMOKE") == "1"
    and os.environ.get("MINIME_TESTS_ALLOW_TRAIN") == "1"
    and bool(BASE_MODEL)
    and Path(BASE_MODEL).is_dir()
)


class TestRealTrainingSmoke(unittest.TestCase):
    @unittest.skipUnless(
        RUN_SMOKE,
        "真实冒烟需 MINIME_RUN_REAL_SMOKE=1、MINIME_TESTS_ALLOW_TRAIN=1 "
        "及本地目录 MINIME_SMOKE_BASE_MODEL",
    )
    def test_one_step_cpu_compatible_training(self):
        # 两条合成数据、rank 2、一步、180 秒硬上限，只验证真实框架链路，不评估效果。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "synthetic_smoke.jsonl"
            write_jsonl(load_jsonl(DATASET)[:2], dataset)
            offline_env = {
                "MINIME_TESTS_ALLOW_TRAIN": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            }
            with mock.patch.dict(os.environ, offline_env):
                report = train(
                    dataset_path=dataset,
                    seed=42,
                    base_model_version=BASE_MODEL,
                    lora_config={"rank": 2, "alpha": 4, "target_modules": ["q_proj", "v_proj"]},
                    out_dir=root / "run",
                    backend="llamafactory",
                    max_steps=1,
                    cutoff_len=128,
                    template=os.environ.get("MINIME_SMOKE_TEMPLATE", "qwen"),
                    timeout_seconds=180,
                )
            self.assertTrue((Path(report["adapter_dir"]) / "adapter_config.json").is_file())


if __name__ == "__main__":
    unittest.main()
