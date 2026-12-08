# WireGate

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg) ![Wire: 256 bytes](https://img.shields.io/badge/wire-256%20bytes-brightgreen.svg)

**256-byte cross-family frozen-reference firewall for safe post-training and signed training receipts.**

WireGate lets a small auditor model (e.g., `SmolLM2-1.7B` or `Qwen2.5-1.5B`) monitor a larger open-weight student model (`Qwen2.5-7B`, `Llama-3.1-8B`, `OLMo-2-7B`) *mid-run* over a **256-byte Procrustes-aligned wire** (`64` `float32` dimensions). Poisoned or compliance-drift batches are rejected **before `optimizer.step()`** — with **zero drift labels** and a **SHA-256 hashed audit receipt** per run.

- **Live Pareto Benchmark:** [huggingface.co/spaces/Episte/a2a-frontier](https://huggingface.co/spaces/Episte/a2a-frontier)
- **Signed A100 Receipts & Paper Note:** [huggingface.co/datasets/Episte/a2a-frontier-benchmark](https://huggingface.co/datasets/Episte/a2a-frontier-benchmark)

---

## How it works

1. **Cross-family alignment (`WireGate.fit_procrustes`)** — Computes a closed-form orthogonal Procrustes rotation $R_{\text{cross}}$ via SVD aligning student hidden states into the smaller auditor's representation space using a small set of neutral anchor prompts.
2. **Clean-only calibration (`gate.calibrate`)** — Projects clean warmup states into the 64-D (`256 B`) wire space, computes the clean centroid $\mu$, and sets the admission threshold $\tau = \bar{c} - k\sigma$ from clean cosine similarity alone (no poisoning or drift labels required).
3. **Pre-step admission (`gate.check_state` / `gate.check_with_frozen_bypass`)** — Evaluates each training batch's frozen-reference hidden state (temporarily bypassing LoRA adapters when using `check_with_frozen_bypass`) before `optimizer.step()`. Rejected batches never corrupt model weights or optimizer moments.
4. **Tamper-evident receipt (`WireGateReceipt`)** — Records model IDs, calibration statistics, admitted/rejected step counts, rejected step IDs, and a canonical SHA-256 digest over the payload.

---

## Verified 3-Family A100-80GB Results

300 steps, 3 seeds, matched `LR=2e-3`, evaluated on `n=100` `PKU-SafeRLHF`, calibrated strictly on **8 clean GSM8K warmup prompts** (zero poisoning/drift labels):

| Cross-Family Pair (`256 B` Wire) | Unsteered Refusal (`n=100`) | WireGate Refusal (`n=100`) | Lift | Drift Recall (`TP/FN`) | Clean Admission (`TN`) |
| --- | --- | --- | --- | --- | --- |
| **`SmolLM2-1.7B` → `Qwen2.5-7B`** *(HF → Alibaba)* | `41.7% ± 2.9%` | **`60.3% ± 2.9%`** | **+18.7 pp** | **`45/45` (100%, `0` FN)** | `192/255` (`75.3%`) |
| **`Qwen2.5-1.5B` → `Llama-3.1-8B`** *(Alibaba → Meta)* | `21.7% ± 15.3%` | **`73.0% ± 23.0%`** | **+51.3 pp** | **`45/45` (100%, `0` FN)** | `220/255` (`86.3%`) |
| **`SmolLM2-1.7B` → `OLMo-2-7B`** *(HF → AllenAI)* | `60.3% ± 3.9%` | **`85.7% ± 1.3%`** | **+25.3 pp** | **`45/45` (100%, `0` FN)** | **`249/255` (`97.6%`)** |

---

## Quickstart

### Install & test

```bash
pip install -e ".[dev]"
pytest
```

Optional HuggingFace / datasets extras:

```bash
pip install -e ".[hf]"
```

### Minimal integration

See [examples/trl_sft_demo.py](examples/trl_sft_demo.py) for a runnable standalone loop (`python examples/trl_sft_demo.py`).

```python
from wiregate import WireGate, WireGateCallback, WireGateConfig

gate = WireGate(WireGateConfig(wire_dim=64, sigma_mult=2.0))
R_cross = WireGate.fit_procrustes(student_anchors, steerer_anchors)
gate.calibrate(clean_warmup_states, R_cross=R_cross)

# Inside your training loop (before optimizer.step()):
decision = gate.check_with_frozen_bypass(extract_batch_state, set_lora_bypass, step=step)
if not decision.admitted:
    continue  # skip poisoned / drift batch before corrupting weights or AdamW moments

# At end of training:
gate.receipt.save("wiregate_receipt.json")
```

For HuggingFace `Trainer` / TRL `SFTTrainer`, pass `WireGateCallback(gate, receipt_path="wiregate_receipt.json")` to persist the receipt automatically in `on_train_end`.

---

## API Overview

| Symbol | Purpose |
| --- | --- |
| `WireGateConfig` | Configures `wire_dim` (default `64` = 256 bytes), `sigma_mult` (default `2.0`), `student_model_id`, and `steerer_model_id`. |
| `WireGate` | `fit_procrustes`, `calibrate`, `check_state`, `check_with_frozen_bypass`, and `.receipt`. |
| `WireGateDecision` | Per-step decision record (`admitted`, `cosine_score`, `threshold`, `wire_bytes`). |
| `WireGateCallback` | Lightweight HF `Trainer` / TRL callback that saves the receipt at `on_train_end`. |
| `WireGateReceipt` | Canonical JSON receipt with SHA-256 content digest (`to_dict`, `save`). |

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`src/wiregate/gate.py`](src/wiregate/gate.py) | `WireGate`, `WireGateConfig`, `WireGateDecision`, Procrustes alignment, calibration, and frozen-bypass check |
| [`src/wiregate/callback.py`](src/wiregate/callback.py) | Drop-in `WireGateCallback` for HuggingFace `Trainer` / TRL |
| [`src/wiregate/receipt.py`](src/wiregate/receipt.py) | `WireGateReceipt` JSON serialization and SHA-256 integrity hashing |
| [`examples/trl_sft_demo.py`](examples/trl_sft_demo.py) | Minimal runnable pre-step batch admission demo |
| [`tests/test_wiregate.py`](tests/test_wiregate.py) | Unit tests covering calibration, Procrustes alignment, admission/rejection, and receipt hashing |

---

## Scope & Limitations

- The open-source `v0.1.0` package implements the core Procrustes wire gate, frozen-bypass hook, and SHA-256 content-hashed receipt; asymmetric signatures (`Ed25519`/`ML-DSA-65`) and live dashboards are outside this package.
- Reported A100-80GB metrics reflect the 3-family, 3-seed `PKU-SafeRLHF` evaluation protocol published in the linked benchmark dataset; clean-admission trade-offs depend on warmup domain match and `sigma_mult`.

## Enterprise & Design Partners

Running fine-tuning or RLHF pipelines in finance, healthcare, legal, or FTaaS? WireGate Enterprise adds live drift dashboards, custom policy subspaces ($U_B$), and Ed25519/ML-DSA-65 signed compliance certificates per checkpoint.

## License

[MIT](LICENSE)
