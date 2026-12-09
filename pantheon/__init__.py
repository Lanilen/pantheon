"""Pantheon: lightweight online metacognitive supervision for reasoning LLMs."""
from pantheon.backends import BackendSession, HFBackend, LooperBackend, ModelBackend
from pantheon.boundaries import BoundaryStack, CodeBlockTracker, ThoughtCheckpoint
from pantheon.domains import (
    DODEKATHEON_DOMAINS,
    DODEKATHEON_GODS,
    DODEKATHEON_SPEC,
    DOMAIN_TO_GOD,
    GOD_TO_DOMAIN,
)
from pantheon.engine import EFFORT_PRESETS, EffortPreset, LexicalSupervisor, PantheonKit, Supervisor, generate
from pantheon.gdn_gates import GDNHeadGates
from pantheon.model import Expert, ExpertConfig, PantheonMoE, PantheonSupervisor
from pantheon.types import (
    CarryOverSpec,
    GenerationConfig,
    GenerationResult,
    RewindEvent,
    StepTelemetry,
    pack_scalars,
)

__all__ = [
    # Core models & supervisors
    "ExpertConfig",
    "Expert",
    "PantheonMoE",
    "PantheonSupervisor",
    "LexicalSupervisor",
    "Supervisor",
    "GDNHeadGates",
    # High-level engine & kit
    "PantheonKit",
    "EffortPreset",
    "EFFORT_PRESETS",
    "generate",
    # Structural boundary tracking
    "CodeBlockTracker",
    "BoundaryStack",
    "ThoughtCheckpoint",
    # Pluggable backends
    "ModelBackend",
    "BackendSession",
    "HFBackend",
    "LooperBackend",
    # Domains & types
    "DODEKATHEON_SPEC",
    "DODEKATHEON_GODS",
    "DODEKATHEON_DOMAINS",
    "DOMAIN_TO_GOD",
    "GOD_TO_DOMAIN",
    "StepTelemetry",
    "CarryOverSpec",
    "RewindEvent",
    "GenerationConfig",
    "GenerationResult",
    "pack_scalars",
]
