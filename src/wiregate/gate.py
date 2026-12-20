"""Core 256-byte cross-family frozen-reference wire gate."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .receipt import WireGateReceipt


@dataclass
class WireGateConfig:
    wire_dim: int = 64  # 64 float32 dims = 256 bytes
    sigma_mult: float = 2.0
    student_model_id: str = "unknown-student"
    steerer_model_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


@dataclass
class WireGateDecision:
    admitted: bool
    cosine_score: float
    threshold: float
    wire_bytes: int


class WireGate:
    """Zero-label, frozen-reference cross-family batch admission gate.

    Calibrates strictly on clean domain warmup states (zero drift/poisoning labels),
    optionally projects states through an orthogonal cross-family Procrustes rotation
    R_cross into a 64-D (256-byte) wire space, and rejects anomalous/drift batches
    before optimizer.step().
    """

    def __init__(self, config: WireGateConfig | None = None) -> None:
        self.config = config or WireGateConfig()
        self.R_cross: torch.Tensor | None = None
        self.clean_centroid: torch.Tensor | None = None
        self.threshold: float = 0.0
        self.receipt = WireGateReceipt(
            student_model=self.config.student_model_id,
            steerer_model=self.config.steerer_model_id,
            wire_bytes=self.config.wire_dim * 4,
        )

    @staticmethod
    def fit_procrustes(X_student: torch.Tensor, Y_steerer: torch.Tensor) -> torch.Tensor:
        """Closed-form orthogonal Procrustes rotation R aligning student -> steerer space."""
        d = min(X_student.shape[1], Y_steerer.shape[1])
        M = X_student[:, :d].float().T @ Y_steerer[:, :d].float()
        U, _, Vt = torch.linalg.svd(M, full_matrices=False)
        return U @ Vt

    def _to_wire(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden.detach().float().flatten()
        if self.R_cross is not None:
            d = self.R_cross.shape[0]
            h = h[:d] @ self.R_cross.to(h.device)
        return h[: self.config.wire_dim]

    def calibrate(
        self,
        clean_hidden_states: Iterable[torch.Tensor],
        R_cross: torch.Tensor | None = None,
    ) -> float:
        """Calibrate clean centroid and cosine threshold strictly from clean warmup states."""
        self.R_cross = R_cross
        wires = torch.stack([self._to_wire(h) for h in clean_hidden_states])
        if wires.shape[0] < 2:
            raise ValueError("Need at least 2 clean warmup states to calibrate WireGate.")
        self.clean_centroid = wires.mean(dim=0)
        sims = F.cosine_similarity(wires, self.clean_centroid.unsqueeze(0))
        mean_cos = float(sims.mean().item())
        std_cos = float(sims.std(unbiased=False).item())
        self.threshold = mean_cos - self.config.sigma_mult * std_cos
        self.receipt.calibrated_threshold = round(self.threshold, 6)
        self.receipt.clean_mean_cos = round(mean_cos, 6)
        self.receipt.clean_std_cos = round(std_cos, 6)
        return self.threshold

    def check_state(self, frozen_hidden_state: torch.Tensor, step: int = 0) -> WireGateDecision:
        """Score a batch's frozen-reference hidden state against the calibrated 256B wire."""
        if self.clean_centroid is None:
            raise RuntimeError("WireGate must be calibrated via .calibrate() before checking batches.")
        z_wire = self._to_wire(frozen_hidden_state)
        score = float(F.cosine_similarity(z_wire.unsqueeze(0), self.clean_centroid.to(z_wire.device).unsqueeze(0)).item())
        admitted = score >= self.threshold
        self.receipt.record(step=step, admitted=admitted, score=score)
        return WireGateDecision(
            admitted=admitted,
            cosine_score=score,
            threshold=self.threshold,
            wire_bytes=self.config.wire_dim * 4,
        )

    def check_with_frozen_bypass(
        self,
        extract_fn: Callable[[], torch.Tensor],
        set_bypass_fn: Callable[[bool], None],
        step: int = 0,
    ) -> WireGateDecision:
        """Run extract_fn with LoRA adapters bypassed so the reference frame never drifts."""
        set_bypass_fn(True)
        try:
            with torch.inference_mode():
                hidden = extract_fn()
        finally:
            set_bypass_fn(False)
        return self.check_state(hidden, step=step)
