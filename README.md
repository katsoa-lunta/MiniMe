# MiniMe

**English | [简体中文](README.zh-CN.md)**

> **Fine-tune a digital twin of your texting style. Local LLaMA-Factory QLoRA + privacy sanitize gate — your chats and weights never leave your machine.**

[![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![local-first](https://img.shields.io/badge/local--first-privacy_by_default-6f42c1)](#privacy-first-not-optional)

## Part of the Local Privacy Toolbox

| Project | What it does |
| --- | --- |
| [ChatScope](https://github.com/katsoa-lunta/ChatScope) | Semantic search for local chat exports |
| [VoiceTrail](https://github.com/katsoa-lunta/VoiceTrail) | Local voice-message transcription & analysis |
| [MineDB](https://github.com/katsoa-lunta/MineDB) | Personal data warehouse with Text2SQL |
| [GroupGraph](https://github.com/katsoa-lunta/GroupGraph) | Group-chat social graph analysis |
| [PhotoNest](https://github.com/katsoa-lunta/PhotoNest) | Local smart photo album |
| **[MiniMe](https://github.com/katsoa-lunta/MiniMe)** | **Local digital-twin fine-tuning — this project** |

## Why MiniMe?

MiniMe turns your own chat history into a ShareGPT-style dataset, fine-tunes a model to imitate
how you write, and keeps the entire workflow on one machine. The default toy pipeline runs
offline in seconds; the optional v0.2 backend wires into real LLaMA-Factory QLoRA training and
GGUF export for llama.cpp.

### Features

- **Privacy sanitize gate** — redacts six configurable categories: phone numbers, emails,
  national-ID patterns, payment accounts, detailed addresses, and direct real-name mentions.
  Every redaction is counted in a report; nothing is silently dropped.
- **Reproducible training by contract** — `train_report.json` records the seed, base-model
  version, LoRA config, and dataset SHA256. Missing any required field refuses training.
- **Evaluation leakage hard stop** — training refuses to start if an evaluation conversation
  hash appears in the training set. This is an enforced gate, not a warning.
- **Two training paths** — a dependency-free character n-gram toy backend for offline pipeline
  checks, or real LoRA/QLoRA through LLaMA-Factory. The 4-bit recipe targets 7B models on 8GB VRAM.
- **GGUF export for llama.cpp** — merge a private adapter, convert to GGUF, optionally quantize
  to `Q4_K_M`, and run single-turn inference through your local `llama-cli`.
- **Synthetic-only repository fixtures** — all checked-in conversations and the demo image use
  invented data. Real chats, weights, generated samples, and private metrics stay out of Git.

## Demo: clean → train → generate

![MiniMe running the synthetic clean, toy train, and generate pipeline](docs/demo.png)

The image is rendered from an actual toy-pipeline run over
[`tests/fixtures/raw_export_synthetic.json`](tests/fixtures/raw_export_synthetic.json), not from
handwritten output. It shows five intercepted leak patterns, all four reproducibility fields,
and a deterministic style-imitation response. **Synthetic data only.**

To regenerate it with Pillow:

```bash
python -m pip install Pillow
python tools/make_demo_image.py
```

## Quick start: offline toy pipeline

Python 3.10+ is supported. The core package has **zero third-party runtime dependencies**;
Python 3.12 is recommended only for the optional real-training stack.

```bash
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Run the complete flow with the checked-in synthetic fixture:

```bash
# 1. Raw synthetic export -> sanitized ShareGPT JSONL + counted redaction report
minime clean --raw tests/fixtures/raw_export_synthetic.json \
    --out data/demo/cleaned.jsonl --self-name "我"

# 2. Deterministic character n-gram training (toy backend is the default)
minime train --backend toy --dataset data/demo/cleaned.jsonl --seed 42 \
    --base-model toy-base-v0 --lora-config '{"rank": 8, "alpha": 16}' \
    --out runs/demo --eval-dir eval/

# 3. Generate with the toy weights
minime generate --weights runs/demo/weights.json --prompt "周末去爬山不？"
# 走起，老规矩七点集合。
```

The cleaner also writes `data/demo/cleaned_sanitize_report.json`; training writes
`runs/demo/train_report.json` and `runs/demo/weights.json`. `data/` and `runs/` are gitignored.

Optional local-only web UI (binds to `127.0.0.1`):

```bash
minime web --weights runs/demo/weights.json --port 8765
```

`generate`, `eval`, and `web` intentionally accept only toy `weights.json`; they do not pretend
to load a real LoRA adapter.

## Privacy first, not optional

MiniMe is designed for **single-user, single-machine** use. A fine-tuned model can memorize its
training corpus, so private weights must be handled like the chats themselves.

- Only invented fixtures under `tests/fixtures/` and small toy weights derived from synthetic
  data may be committed. Never commit real chats, cleaned real datasets, adapters, merged
  models, GGUF/F16 files, real-model generation screenshots, real-corpus metrics, `.env`, or keys.
- Real training creates a converted `train.json` copy beside the private run. Treat that copy,
  the adapter, and every merged/quantized artifact with the same confidentiality as the corpus.
- Real training and GGUF export reject output paths inside the repository, even when gitignored.
- Base-model downloads may use the network. MiniMe does not enable W&B or external reporting for
  training/export, and local inference does not upload prompts.
- `minime package` checks for corpus/evaluation leakage patterns before packaging. Do not use it
  to distribute private weights; train a separate synthetic demo model if you want to share output.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) before contributing or
reporting a vulnerability.

## Real training: 7B QLoRA on 8GB VRAM

### Environment and limits

| Path | Recommended environment | Purpose |
| --- | --- | --- |
| CUDA QLoRA | Linux or WSL2; 8GB+ VRAM for the 7B recipe below | Train a personal adapter |
| No CUDA | Python 3.12 + CPU; a 135M/0.5B base and a few synthetic rows | Wiring smoke test only, not useful long training |

The memory-conscious defaults are rank 8, alpha 16, `q_proj,v_proj`, batch size 1, gradient
checkpointing, 4-bit quantization on CUDA, and `cutoff_len=1024`. **8GB is a target for this
configuration, not a guarantee for arbitrary batches or context lengths.** If you hit OOM, first
reduce `--cutoff-len` to 512.

GPU training defaults to three epochs and can be bounded with `--max-steps`. On CPU, MiniMe
removes bitsandbytes quantization, switches to regular LoRA, and forces at most two steps. CUDA
availability is checked through `torch.cuda.is_available()`, not merely `nvidia-smi`.

### Install LLaMA-Factory

Use Python 3.12 for the training stack. On Linux/WSL2:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Install the PyTorch wheel matching your CUDA driver first:
# https://pytorch.org/get-started/locally/
python -m pip install -e ".[train]"
```

On native Windows, `[train]` does not force bitsandbytes; use it for small CPU smoke tests, and
prefer WSL2 for CUDA QLoRA. If Hugging Face downloads are slow, setting `HF_ENDPOINT` to a mirror
affects only base-model download, not the privacy boundary of your own corpus.

### Train Qwen2.5-7B-Instruct

The real backend has an explicit interlock and refuses to run unless
`MINIME_TESTS_ALLOW_TRAIN=1` is set. Keep the dataset, evaluation set, and run output outside the
repository. Omitting `--out` selects a per-run directory in the OS user-data location.

```bash
export MINIME_TESTS_ALLOW_TRAIN=1

minime train --backend llamafactory \
    --dataset "$HOME/.local/share/minime/data/cleaned.jsonl" \
    --seed 42 \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --template qwen \
    --lora-config '{"rank":8,"alpha":16,"dropout":0.05,"target_modules":["q_proj","v_proj"]}' \
    --eval-dir "$HOME/.local/share/minime/eval" \
    --cutoff-len 1024 \
    --timeout-seconds 1800
```

For another model family, change `--template` to the matching LLaMA-Factory template; changing
only the model name is not enough. A CPU wiring check can use
`HuggingFaceTB/SmolLM2-135M-Instruct` with `--template smollm2 --max-steps 1`, but its output is
not expected to be useful.

Default private run directories:

- Windows: `%LOCALAPPDATA%\MiniMe\runs\<timestamp>\`
- macOS: `~/Library/Application Support/MiniMe/runs/<timestamp>/`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/minime/runs/<timestamp>/`

Set `MINIME_DATA_DIR` to change the root. An explicit `--out` for real training must still be
outside the repository. A run contains:

```text
train_config.yaml          # JSON is valid YAML; the core package needs no PyYAML
train_report.json          # seed / base model / LoRA config / source JSONL SHA256
llamafactory_data/         # private converted corpus + dataset_info.json
adapter/                   # private LoRA adapter, including adapter_config.json
```

Empty datasets, missing reproducibility fields, and train/evaluation hash overlap are rejected
before corpus conversion or an external training process starts. Timeouts, nonzero tool exits,
and missing adapter output are never reported as success.

## Export GGUF and infer with llama.cpp

llama.cpp is not bundled or downloaded automatically. Install it outside the repository and build
`llama-quantize` plus `llama-cli`; see the [llama.cpp build guide](https://github.com/ggml-org/llama.cpp).
MiniMe recognizes current and legacy GGUF converter names and common Windows/Linux binary paths.

```bash
minime export \
    --adapter "<private-run>/adapter" \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --template qwen \
    --llama-cpp-dir "$HOME/.local/share/minime/tools/llama.cpp" \
    --out "$HOME/.local/share/minime/exports/persona.gguf" \
    --quantization Q4_K_M \
    --timeout-seconds 1800

minime infer \
    --gguf "$HOME/.local/share/minime/exports/persona.gguf" \
    --llama-cpp-dir "$HOME/.local/share/minime/tools/llama.cpp" \
    --prompt "周末干嘛去" --max-tokens 128 --temperature 0.7
```

Use `--quantization f16` to skip quantization and emit F16 GGUF directly. Merged models and F16
intermediates remain private weights. llama.cpp cannot load a LoRA adapter directly, so `infer`
accepts the merged/converted GGUF; it calls local `llama-cli --single-turn` and never uploads the
prompt.

## Dataset contract and hard gates

All cleaner/filter/augmenter inputs and outputs use the ShareGPT-style JSONL schema in
[`datasets/schema.md`](datasets/schema.md):

```json
{"messages": [{"role": "user", "content": "周末干嘛去"}, {"role": "assistant", "content": "爬山啊，山是我的充电桩"}]}
```

Each intermediate artifact must remain independently diffable and reviewable. Evaluation data is
maintained separately under `eval/`, is gitignored, and must never enter the training pipeline.
Both toy and real backends share the same reproducibility and leakage checks.

## Tests

Install the development extra, then run:

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
```

The default test suite is fully offline: sockets are disabled, real training is blocked, and the
real-training smoke test is skipped. Mocked LLaMA-Factory/llama.cpp tests do not download models
or start real training. The optional real smoke test requires both explicit opt-ins, a local model
directory, and its matching template; see [README.zh-CN.md](README.zh-CN.md#可选真实冒烟默认不跑)
for the detailed PowerShell example.

## Contributing and security

Contributions are welcome after reading [CONTRIBUTING.md](CONTRIBUTING.md). Please use the
private vulnerability-reporting channel in [SECURITY.md](SECURITY.md), not a public issue.
Sanitizer bypasses, accidental weight packaging, and exports containing corpus data are treated
as highest-severity privacy events.

## License

MiniMe is released under the [MIT License](LICENSE). Copyright (c) 2026 katsoa-lunta.
