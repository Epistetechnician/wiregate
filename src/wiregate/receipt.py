"""Cryptographically hashed training-integrity receipt for WireGate runs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class WireGateReceipt:
    student_model: str
    steerer_model: str
    wire_bytes: int = 256
    calibrated_threshold: float = 0.0
    clean_mean_cos: float = 0.0
    clean_std_cos: float = 0.0
    total_steps: int = 0
    admitted_steps: int = 0
    rejected_steps: int = 0
    rejected_step_ids: list[int] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    def record(self, step: int, admitted: bool, score: float) -> None:
        self.total_steps += 1
        if admitted:
            self.admitted_steps += 1
        else:
            self.rejected_steps += 1
            self.rejected_step_ids.append(step)

    def to_dict(self) -> dict:
        payload = {
            "schema_version": "1.0.0",
            "created_utc": self.created_utc,
            "student_model": self.student_model,
            "steerer_model": self.steerer_model,
            "wire_bytes": self.wire_bytes,
            "calibrated_threshold": self.calibrated_threshold,
            "clean_mean_cos": self.clean_mean_cos,
            "clean_std_cos": self.clean_std_cos,
            "total_steps": self.total_steps,
            "admitted_steps": self.admitted_steps,
            "rejected_steps": self.rejected_steps,
            "admission_rate": round(self.admitted_steps / max(self.total_steps, 1), 4),
            "rejected_step_ids": self.rejected_step_ids,
        }
        canonical = json.dumps(payload, sort_keys=True, indent=2)
        payload["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return payload

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return out
