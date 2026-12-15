"""Shared, serializable contracts for independently testable modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_BOUNDS = (-5.0, 5.0, -5.0, 5.0, -5.0, 5.0)


class GeometryError(ValueError):
    """A mathematical definition cannot be interpreted or rendered safely."""


class MissingParameterValues(GeometryError):
    def __init__(self,names, message=None):
        self.names=tuple(sorted(map(str,names)))
        super().__init__(message or '\u7f3a\u5c11\u53c2\u6570\u503c\uff1a'+'\u3001'.join(self.names))


@dataclass
class GeometrySpec:
    kind: str
    title: str = "几何对象"
    equations: list[str] = field(default_factory=list)  # each expression equals zero
    inequalities: list[str] = field(default_factory=list)  # relational expressions
    parametric: dict[str, str] = field(default_factory=dict)  # x, y, z expressions
    parameter_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    parameters: dict[str, float] = field(default_factory=dict)
    display_bounds: tuple[float, float, float, float, float, float] = DEFAULT_BOUNDS
    original: str = ""
    normalized: str = ""
    explanation: str = ""
    warnings: list[str] = field(default_factory=list)
    bounded: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SurfaceMesh:
    vertices: Any
    faces: Any
    label: str = "曲面"
    color: tuple[float, float, float] = (0.36, 0.69, 0.81)


@dataclass
class Polyline:
    points: Any
    label: str = "曲线"
    color: tuple[float, float, float] = (0.75, 0.17, 0.13)
    dashed: bool = False
    surface_guide: bool = False  # Mesh guide rather than an independent curve.


@dataclass
class GeometryResult:
    surfaces: list[SurfaceMesh] = field(default_factory=list)
    lines: list[Polyline] = field(default_factory=list)
    points: Any = None
    warnings: list[str] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

