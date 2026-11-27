"""Read and resolve versioned mixture presets."""

import importlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from .settings import GeneratorConfig


@dataclass(frozen=True)
class Geometry:
    context: int
    horizon: int
    windows: int
    stride: int | None

    @property
    def effective_stride(self) -> int:
        return self.horizon // 2 if self.stride is None else self.stride

    @property
    def width(self) -> int:
        return self.context + self.horizon + (self.windows - 1) * self.effective_stride


@dataclass(frozen=True)
class Component:
    name: str
    weight: float
    config: GeneratorConfig
    sampler: Callable | None


def default_preset() -> str:
    return files(__package__).joinpath("default.json").read_text(encoding="utf-8")


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Preset contains duplicate JSON keys")
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number {value}")


def _load_sampler(reference: str) -> Callable:
    if not isinstance(reference, str) or reference.count(":") != 1:
        raise ValueError("sampler must be an importable 'module:function' reference")
    module, name = reference.split(":")
    sampler = getattr(importlib.import_module(module), name)
    if not callable(sampler):
        raise ValueError(f"{reference!r} is not callable")
    return sampler


def load_preset(path: Path | None, geometry: Geometry) -> tuple[dict, list[Component]]:
    raw = default_preset() if path is None else path.read_text(encoding="utf-8-sig")
    preset = _object(
        json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant),
        "Preset",
    )
    if preset.get("version") != 1 or set(preset) - {"version", "name", "base", "components"}:
        raise ValueError("Expected a version 1 preset with name, base and components")
    if not isinstance(preset.get("name"), str) or not preset["name"].strip():
        raise ValueError("Preset name must be a nonempty string")
    base = _object(preset.get("base", {}), "base")
    entries = preset.get("components")
    if not isinstance(entries, list) or not entries:
        raise ValueError("components must be a nonempty list")

    runtime_geometry = dict(C=geometry.context, H=geometry.horizon,
                            N_samples=geometry.windows, stride=geometry.stride)
    components = []
    names = set()
    for value in entries:
        entry = _object(value, "Component")
        if set(entry) - {"name", "weight", "config", "sampler"}:
            raise ValueError(f"Unknown component keys in {entry.get('name', value)!r}")
        name, weight = entry.get("name"), entry.get("weight")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Component name must be nonempty and unique: {name!r}")
        if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{name}: weight must be finite and nonnegative")
        names.add(name)
        settings = base | _object(entry.get("config", {}), f"{name}.config")
        if settings.keys() & runtime_geometry.keys():
            raise ValueError(f"{name}: set C, H, N_samples and stride with the CLI geometry options")
        try:
            # Restore integer keys that JSON object syntax encodes as strings.
            for key in ("seasonal_component_count_weights", "schedule_typed_n_types_weights"):
                if key in settings:
                    original = _object(settings[key], key)
                    settings[key] = {int(k): v for k, v in original.items()}
                    if len(settings[key]) != len(original):
                        raise ValueError(f"Duplicate integer key in {key}")
            config = GeneratorConfig(**(settings | runtime_geometry))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if weight:
            sampler = _load_sampler(entry["sampler"]) if "sampler" in entry else None
            components.append(Component(name, float(weight), config, sampler))
    if not components:
        raise ValueError("At least one component must have positive weight")
    return preset, components
