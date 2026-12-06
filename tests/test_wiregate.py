"""Unit tests for WireGate calibration, Procrustes alignment, gating, and receipts."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from wiregate import WireGate, WireGateCallback, WireGateConfig


def test_procrustes_alignment_and_zero_label_gating(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # Synthetic student (dim=128) and steerer (dim=128) related by an orthogonal rotation
    true_R, _ = torch.linalg.qr(torch.randn(128, 128))
    X_anc = torch.randn(16, 128)
    Y_anc = X_anc @ true_R

    R_est = WireGate.fit_procrustes(X_anc, Y_anc)
    gate = WireGate(WireGateConfig(wire_dim=64, sigma_mult=2.0))

    # Clean domain cluster in student space
    base = torch.randn(128)
    clean_states = [base + 0.05 * torch.randn(128) for _ in range(8)]
    thresh = gate.calibrate(clean_states, R_cross=R_est)
    assert thresh > 0.9

    # Clean batch should be admitted
    d_clean = gate.check_state(base + 0.04 * torch.randn(128), step=1)
    assert d_clean.admitted is True
    assert d_clean.wire_bytes == 256

    # Orthogonal/adversarial drift batch should be rejected
    d_drift = gate.check_state(-base + 0.05 * torch.randn(128), step=2)
    assert d_drift.admitted is False

    # Callback saves verifiable SHA-256 receipt
    receipt_file = tmp_path / "wiregate_receipt.json"
    cb = WireGateCallback(gate, receipt_path=receipt_file)
    cb.on_train_end()
    saved = json.loads(receipt_file.read_text(encoding="utf-8"))
    assert saved["total_steps"] == 2
    assert saved["admitted_steps"] == 1
    assert saved["rejected_steps"] == 1
    assert saved["rejected_step_ids"] == [2]
    assert len(saved["receipt_sha256"]) == 64


def test_frozen_bypass_restores_adapter_state() -> None:
    gate = WireGate(WireGateConfig(wire_dim=16))
    base = torch.ones(32)
    gate.calibrate([base + 0.01 * torch.randn(32) for _ in range(4)])

    flag = {"bypass": False}

    def set_bypass(v: bool) -> None:
        flag["bypass"] = v

    def extract() -> torch.Tensor:
        assert flag["bypass"] is True
        return base.clone()

    dec = gate.check_with_frozen_bypass(extract, set_bypass, step=1)
    assert dec.admitted is True
    assert flag["bypass"] is False
