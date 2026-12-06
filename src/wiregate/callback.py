"""Drop-in HuggingFace Trainer / TRL callback for WireGate."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .gate import WireGate


class WireGateCallback:
    """Lightweight callback compatible with HuggingFace Trainer / TRL SFTTrainer.

    Saves a SHA-256 signed WireGateReceipt at training end (`on_train_end`).
    For pre-step batch admission, call `gate.check_state(...)` inside your custom
    `training_step` before `optimizer.step()`.
    """

    def __init__(self, gate: WireGate, receipt_path: str | Path = "wiregate_receipt.json") -> None:
        self.gate = gate
        self.receipt_path = Path(receipt_path)

    def on_train_end(self, args: Any = None, state: Any = None, control: Any = None, **kwargs: Any) -> None:
        self.gate.receipt.save(self.receipt_path)
