"""LLaMA-Factory 数据转换、配置生成、GPU 检测与硬闸接线（全部离线）。"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.dataset import load_jsonl
from minime.llamafactory import (
    RealBackendError,
    build_training_config,
    convert_sharegpt_dataset,
    detect_hardware,
    repository_root,
)
from minime.train import (
    REQUIRED_REPORT_FIELDS,
    LeakGuardError,
    TrainConfigError,
    train,
)

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "persona_synthetic.jsonl"
LORA = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}
CPU_HARDWARE = {
    "cuda_available": False,
    "bf16_supported": False,
    "gpu_name": None,
    "device": "cpu",
    "message": "只能玩具规模冒烟",
}


class _FakeCuda:
    def __init__(self, available: bool):
        self.available = available

    def is_available(self):
        return self.available

    def get_device_name(self, _index):
        return "Synthetic CUDA GPU"

    def is_bf16_supported(self):
        return False


class TestDataConversion(unittest.TestCase):
    def test_sharegpt_jsonl_to_llamafactory_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = convert_sharegpt_dataset(DATASET, Path(tmp) / "converted")
            converted = json.loads(Path(result["train_file"]).read_text(encoding="utf-8"))
            self.assertEqual(converted, load_jsonl(DATASET))
            info = json.loads(Path(result["dataset_info"]).read_text(encoding="utf-8"))
            entry = info["minime_train"]
            self.assertEqual(entry["file_name"], "train.json")
            self.assertEqual(entry["formatting"], "sharegpt")
            self.assertEqual(entry["columns"], {"messages": "messages"})
            self.assertEqual(entry["tags"]["role_tag"], "role")
            self.assertEqual(entry["tags"]["assistant_tag"], "assistant")


class TestHardwareAndConfig(unittest.TestCase):
    def test_cpu_detection_has_explicit_smoke_warning(self):
        fake_torch = SimpleNamespace(cuda=_FakeCuda(False))
        hardware = detect_hardware(fake_torch, which=lambda _name: None)
        self.assertFalse(hardware["cuda_available"])
        self.assertEqual(hardware["device"], "cpu")
        self.assertIn("只能玩具规模冒烟", hardware["message"])

    def test_cuda_detection_uses_torch_not_only_driver(self):
        fake_torch = SimpleNamespace(cuda=_FakeCuda(True))
        hardware = detect_hardware(fake_torch, which=lambda _name: None)
        self.assertTrue(hardware["cuda_available"])
        self.assertEqual(hardware["gpu_name"], "Synthetic CUDA GPU")

    def test_gpu_config_is_four_bit_qlora(self):
        hardware = dict(CPU_HARDWARE, cuda_available=True, device="cuda")
        with tempfile.TemporaryDirectory() as tmp:
            config = build_training_config(
                base_model_version="synthetic-base",
                lora_config=LORA,
                seed=42,
                dataset_dir=Path(tmp) / "data",
                out_dir=Path(tmp) / "run",
                hardware=hardware,
                max_steps=7,
            )
        self.assertEqual(config["quantization_bit"], 4)
        self.assertEqual(config["lora_rank"], 8)
        self.assertEqual(config["lora_alpha"], 16)
        self.assertEqual(config["lora_target"], "q_proj,v_proj")
        self.assertEqual(config["max_steps"], 7)
        self.assertEqual(config["report_to"], "none")
        self.assertTrue(config["fp16"])

    def test_cpu_config_drops_quantization_and_caps_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = build_training_config(
                base_model_version="synthetic-base",
                lora_config=LORA,
                seed=42,
                dataset_dir=Path(tmp) / "data",
                out_dir=Path(tmp) / "run",
                hardware=CPU_HARDWARE,
                max_steps=999,
            )
        self.assertNotIn("quantization_bit", config)
        self.assertEqual(config["max_steps"], 2)
        self.assertFalse(config["fp16"])
        self.assertFalse(config["bf16"])


def _real_kwargs(out_dir: Path, **overrides):
    kwargs = {
        "dataset_path": DATASET,
        "seed": 42,
        "base_model_version": "synthetic-local-base",
        "lora_config": LORA,
        "out_dir": out_dir,
        "backend": "llamafactory",
        "timeout_seconds": 5,
    }
    kwargs.update(overrides)
    return kwargs


class TestRealBackendHardGates(unittest.TestCase):
    def test_default_guard_blocks_before_external_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"MINIME_TESTS_ALLOW_TRAIN": "0"}):
                with mock.patch("minime.llamafactory.run_llamafactory_training") as run:
                    with self.assertRaises(PermissionError):
                        train(**_real_kwargs(Path(tmp) / "run"))
            run.assert_not_called()
            self.assertFalse((Path(tmp) / "run" / "train_config.yaml").exists())

    def test_missing_each_required_field_refuses_real_backend(self):
        overrides = [
            {"seed": None},
            {"base_model_version": None},
            {"lora_config": None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, override in enumerate(overrides):
                with self.subTest(override=override):
                    with mock.patch.dict(os.environ, {"MINIME_TESTS_ALLOW_TRAIN": "1"}):
                        with self.assertRaises(TrainConfigError):
                            train(**_real_kwargs(Path(tmp) / f"run{index}", **override))
                    self.assertFalse((Path(tmp) / f"run{index}" / "train_config.yaml").exists())

    def test_eval_leak_refuses_real_backend_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            (eval_dir / "leaked.jsonl").write_bytes(DATASET.read_bytes())
            run_dir = Path(tmp) / "run"
            with mock.patch.dict(os.environ, {"MINIME_TESTS_ALLOW_TRAIN": "1"}):
                with self.assertRaises(LeakGuardError):
                    train(**_real_kwargs(run_dir, eval_dir=eval_dir))
            self.assertFalse((run_dir / "llamafactory_data" / "train.json").exists())

    def test_real_output_cannot_be_inside_repository(self):
        with mock.patch.dict(os.environ, {"MINIME_TESTS_ALLOW_TRAIN": "1"}):
            with self.assertRaises(RealBackendError):
                train(**_real_kwargs(repository_root() / "runs" / "must-not-exist"))

    def test_mocked_real_training_reuses_gates_and_writes_four_fields(self):
        def fake_run(command, *, check, env, timeout):
            self.assertFalse(check)
            self.assertEqual(env["MINIME_TESTS_ALLOW_TRAIN"], "1")
            self.assertEqual(timeout, 5)
            config = json.loads(Path(command[2]).read_text(encoding="utf-8"))
            adapter = Path(config["output_dir"])
            adapter.mkdir(parents=True, exist_ok=True)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with mock.patch.dict(os.environ, {"MINIME_TESTS_ALLOW_TRAIN": "1"}):
                with (
                    mock.patch("minime.llamafactory.require_llamafactory_cli", return_value="lf"),
                    mock.patch("minime.llamafactory.detect_hardware", return_value=CPU_HARDWARE),
                    mock.patch("minime.llamafactory.subprocess.run", side_effect=fake_run) as run,
                ):
                    report = train(**_real_kwargs(run_dir, max_steps=1))
            for field in REQUIRED_REPORT_FIELDS:
                self.assertIn(field, report)
            self.assertEqual(report["eval_conversations_checked"], 0)
            self.assertEqual(report["backend"], "llamafactory-lora-cpu-smoke")
            self.assertTrue((run_dir / "train_report.json").is_file())
            self.assertTrue((run_dir / "llamafactory_data" / "dataset_info.json").is_file())
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
