"""GGUF 导出与 llama.cpp 推理命令测试；外部进程全部使用合成假产物。"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.gguf import (
    build_convert_command,
    build_merge_config,
    build_quantize_command,
    export_gguf,
    find_converter,
)
from minime.infer import run_gguf_inference
from minime.llamafactory import RealBackendError, repository_root


class TestGgufCommandBuilders(unittest.TestCase):
    def test_merge_config_contains_adapter_and_private_export_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = build_merge_config(
                adapter_path=Path(tmp) / "adapter",
                base_model_version="synthetic-base",
                merge_dir=Path(tmp) / "merged",
                template="qwen",
            )
            self.assertEqual(config["finetuning_type"], "lora")
            self.assertEqual(config["export_device"], "cpu")
            self.assertEqual(config["export_dir"], str((Path(tmp) / "merged").resolve()))

    def test_convert_and_quantize_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            convert = build_convert_command(
                python_executable="python",
                converter=root / "convert_hf_to_gguf.py",
                merge_dir=root / "merged",
                outfile=root / "persona_f16.gguf",
            )
            self.assertEqual(convert[:2], ["python", str(root / "convert_hf_to_gguf.py")])
            self.assertIn("--outtype", convert)
            quantize = build_quantize_command(
                quantizer=root / "llama-quantize",
                source=root / "persona_f16.gguf",
                outfile=root / "persona.gguf",
                quantization="q4_k_m",
            )
            self.assertEqual(quantize[-1], "Q4_K_M")

    def test_export_orchestrates_merge_convert_quantize_without_real_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            llama = root / "llama.cpp"
            converter = llama / "convert_hf_to_gguf.py"
            converter.parent.mkdir(parents=True)
            converter.write_text("# synthetic converter", encoding="utf-8")
            quantizer = llama / "build" / "bin" / "llama-quantize"
            quantizer.parent.mkdir(parents=True)
            quantizer.write_text("synthetic", encoding="utf-8")
            self.assertEqual(find_converter(llama), converter)

            def fake_run(command, *, check, env, timeout):
                self.assertFalse(check)
                self.assertEqual(timeout, 5)
                if command[1] == "export":
                    config = json.loads(Path(command[2]).read_text(encoding="utf-8"))
                    merged = Path(config["export_dir"])
                    merged.mkdir(parents=True, exist_ok=True)
                    (merged / "config.json").write_text("{}", encoding="utf-8")
                elif len(command) > 1 and Path(command[1]) == converter:
                    outfile = Path(command[command.index("--outfile") + 1])
                    outfile.write_bytes(b"synthetic-f16")
                elif Path(command[0]) == quantizer:
                    Path(command[2]).write_bytes(b"synthetic-q4")
                else:
                    self.fail(f"意外命令：{command}")
                return SimpleNamespace(returncode=0)

            output = root / "persona.gguf"
            with (
                mock.patch("minime.gguf.require_llamafactory_cli", return_value="lf"),
                mock.patch("minime.llamafactory.subprocess.run", side_effect=fake_run) as run,
            ):
                report = export_gguf(
                    adapter_path=adapter,
                    base_model_version="synthetic-base",
                    out_path=output,
                    llama_cpp_dir=llama,
                    merge_dir=root / "merged",
                    timeout_seconds=5,
                )
            self.assertEqual(run.call_count, 3)
            self.assertEqual(output.read_bytes(), b"synthetic-q4")
            self.assertEqual(report["quantization"], "Q4_K_M")
            self.assertTrue((root / "persona_export_report.json").is_file())

    def test_export_rejects_weight_path_inside_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(RealBackendError):
                export_gguf(
                    adapter_path=adapter,
                    base_model_version="synthetic-base",
                    out_path=repository_root() / "private.gguf",
                    llama_cpp_dir=Path(tmp) / "llama.cpp",
                )


class TestRealInferenceInterface(unittest.TestCase):
    def test_gguf_inference_uses_single_turn_llama_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "persona.gguf"
            model.write_bytes(b"synthetic")
            llama_cli = root / "llama.cpp" / "build" / "bin" / "llama-cli"
            llama_cli.parent.mkdir(parents=True)
            llama_cli.write_text("synthetic", encoding="utf-8")
            with mock.patch(
                "minime.infer.subprocess.run", return_value=SimpleNamespace(returncode=0)
            ) as run:
                command = run_gguf_inference(
                    model_path=model,
                    prompt="周末干嘛去",
                    llama_cpp_dir=root / "llama.cpp",
                    timeout_seconds=5,
                )
            self.assertIn("--single-turn", command)
            self.assertIn("周末干嘛去", command)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
