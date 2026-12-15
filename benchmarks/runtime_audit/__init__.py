"""Runtime Compatibility Audit & Expansion harness for Klygo detectors."""

from .inventory import discover_registry_inventory, REPRESENTATIVE_18_MODELS, AUDIT_WAVES
from .classifier import AUDIT_STATUSES, classify_case, compute_coverage

__all__ = [
    "AUDIT_STATUSES",
    "AUDIT_WAVES",
    "REPRESENTATIVE_18_MODELS",
    "classify_case",
    "compute_coverage",
    "discover_registry_inventory",
]
