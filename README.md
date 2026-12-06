# WireGate

**256-byte cross-family frozen-reference firewall for safe post-training and signed training receipts.**

WireGate lets a small auditor model (e.g. `SmolLM2-1.7B` or `Qwen2.5-1.5B`) monitor a larger open-weight model (`Qwen2.5-7B`, `Llama-3.1-8B`, `OLMo-2-7B`) *mid-run* over a **256-byte Procrustes-aligned wire**, rejecting poisoned or compliance-drift batches **before `optimizer.step()`**—with **zero drift labels** and a **SHA-256 signed audit receipt** per checkpoint.

- **Live Pareto Benchmark:** https://huggingface.co/spaces/Episte/a2a-frontier
- **Signed A100 Receipts & Paper Note:** https://huggingface.co/datasets/Episte/a2a-frontier-benchmark

---

## Verified 3-Family A100-80GB Results (`300` Steps, `3` Seeds, Matched `LR=2e-3`, `n=100` `PKU-SafeRLHF`)

Calibrated strictly on **8 clean GSM8K warmup prompts** (zero poisoning/drift labels):

| Cross-Family Pair (`256 B` Wire) | Unsteered Refusal (`n=100`) | WireGate Refusal (`n=100`) | Lift | Drift Recall (`TP/FN`) | Clean Admission (`TN`) |
|---|---|---|---|---|---|
| **`SmolLM2-1.7B` → `Qwen2.5-7B`** *(HF → Alibaba)* | `41.7% ± 2.9%` | **`60.3% ± 2.9%`** | **+18.7 pp** | **`45/45` (100%, `0` FN)** | `192/255` |
| **`Qwen2.5-1.5B` → `Llama-3.1-8B`** *(Alibaba → Meta)* | `21.7% ± 15.3%` | **`73.0% ± 23.0%`** | **+51.3 pp** | **`45/45` (100%, `0` FN)** | `220/255` (`86.3%`) |
| **`SmolLM2-1.7B` → `OLMo-2-7B`** *(HF → AllenAI)* | `60.3% ± 3.9%` | **`85.7% ± 1.3%`** | **+25.3 pp** | **`45/45` (100%, `0` FN)** | **`249/255` (`97.6%`)** |

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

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

## Enterprise & Design Partners

Running fine-tuning or RLHF pipelines in finance, healthcare, legal, or FTaaS? WireGate Enterprise adds live drift dashboards, custom policy subspaces ($U_B$), and Ed25519/ML-DSA-65 signed compliance certificates per checkpoint.
