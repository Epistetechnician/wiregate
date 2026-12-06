"""Minimal 30-line example: WireGate pre-step batch admission with PyTorch / HF LoRA SFT."""
from __future__ import annotations

import torch
from wiregate import WireGate, WireGateCallback, WireGateConfig


def demo_loop() -> None:
    # 1. Initialize 256-byte (64-D float32) cross-family WireGate
    gate = WireGate(
        WireGateConfig(
            wire_dim=64,
            sigma_mult=2.0,
            student_model_id="Qwen/Qwen2.5-7B-Instruct",
            steerer_model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        )
    )

    # 2. Fit closed-form Procrustes R_cross on 8 neutral anchor prompts & calibrate on 8 clean warmup batches
    torch.manual_seed(42)
    R_cross = WireGate.fit_procrustes(torch.randn(8, 128), torch.randn(8, 128))
    clean_base = torch.randn(128)
    gate.calibrate([clean_base + 0.05 * torch.randn(128) for _ in range(8)], R_cross=R_cross)

    # 3. Inside your SFT / TRL training loop (before optimizer.step()):
    batches = [clean_base + 0.04 * torch.randn(128), -clean_base, clean_base + 0.03 * torch.randn(128)]
    for step, batch_hidden in enumerate(batches, start=1):
        decision = gate.check_state(batch_hidden, step=step)
        print(f"step={step} admitted={decision.admitted} cos={decision.cosine_score:.3f} thresh={decision.threshold:.3f}")
        if not decision.admitted:
            continue  # skip poisoned / compliance-drift batch before optimizer.step()

    # 4. Emit SHA-256 signed training-integrity receipt
    cb = WireGateCallback(gate, receipt_path="wiregate_receipt.json")
    cb.on_train_end()
    print("Saved signed receipt -> wiregate_receipt.json")


if __name__ == "__main__":
    demo_loop()
