"""WireGate: 256-byte cross-family frozen-reference post-training firewall."""
from .callback import WireGateCallback
from .gate import WireGate, WireGateConfig, WireGateDecision
from .receipt import WireGateReceipt

__all__ = [
    "WireGate",
    "WireGateConfig",
    "WireGateDecision",
    "WireGateCallback",
    "WireGateReceipt",
]
__version__ = "0.1.0"
