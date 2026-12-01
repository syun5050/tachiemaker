"""Exact module-boundary matching for planned DiT target layers."""

from __future__ import annotations


def target_matches(planned: str, applied: str) -> bool:
    """True only for the module itself or a dotted child: blocks.1.attn, not blocks.10."""
    return applied == planned or applied.startswith(planned + ".")
