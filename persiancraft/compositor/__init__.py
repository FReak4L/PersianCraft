"""Composable overlay graph builder and 15+ rule deterministic linter."""

from persiancraft.compositor.graph import (
    DEFAULT_LAYER_DIMENSIONS,
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    check_safe_zone,
    load_safe_zones,
    resolve_effective_spec,
    resolve_layer_rect,
)
from persiancraft.compositor.linter import ProjectLinter

__all__ = [
    "CompositionGraphBuilder",
    "DEFAULT_LAYER_DIMENSIONS",
    "DEFAULT_SAFE_ZONES",
    "ProjectLinter",
    "check_safe_zone",
    "load_safe_zones",
    "resolve_effective_spec",
    "resolve_layer_rect",
]
