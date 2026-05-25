from __future__ import annotations

import configparser
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Profile:
    name: str = "default"
    description: str = "Default profile"
    compute_backend: str = "gpu"
    max_preview_size: int = 500
    max_resolution: int = 1200
    max_threads: int = 0  # 0 = auto (os.cpu_count())
    alpha_values: list[int] = field(default_factory=lambda: [128])
    detail_phases: bool = False
    detail_boost: float = 0.0
    layer_ordering: str = "none"
    local_refine_samples: int = 0
    mutated_samples: int = 200
    overpaint_penalty: float = 1.0
    edge_purity_penalty: float = 0.0
    posterize_levels: int = 256
    preview_every: int = 1
    random_samples: int = 1000
    redundant_check_every: int = 500
    save_at: list[int] = field(default_factory=lambda: [500, 1000, 1500, 2000, 2500, 3000])
    save_every: int = 100
    stop_at: int = 3000
    shape_types: list[str] = field(default_factory=lambda: ["rotated_ellipse"])

    def to_ini(self) -> str:
        cp = configparser.ConfigParser()
        cp["profile"] = {
            "description": self.description,
            "computeBackend": self.compute_backend,
            "maxPreviewSize": str(self.max_preview_size),
            "maxResolution": str(self.max_resolution),
            "maxThreads": str(self.max_threads),
            "alphaValues": ",".join(str(s) for s in self.alpha_values),
            "detailPhases": str(self.detail_phases).lower(),
            "detailBoost": str(self.detail_boost),
            "layerOrdering": self.layer_ordering,
            "localRefineSamples": str(self.local_refine_samples),
            "mutatedSamples": str(self.mutated_samples),
            "overpaintPenalty": str(self.overpaint_penalty),
            "edgePurityPenalty": str(self.edge_purity_penalty),
            "posterizeLevels": str(self.posterize_levels),
            "previewEvery": str(self.preview_every),
            "randomSamples": str(self.random_samples),
            "redundantCheckEvery": str(self.redundant_check_every),
            "saveAt": ",".join(str(s) for s in self.save_at),
            "saveEvery": str(self.save_every),
            "stopAt": str(self.stop_at),
            "shapeTypes": ",".join(self.shape_types),
        }
        from io import StringIO
        buf = StringIO()
        cp.write(buf)
        return buf.getvalue()


def _parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_alpha_values(s: str) -> list[int]:
    values = _parse_int_list(s)
    if any(value <= 0 or value > 255 for value in values):
        raise ValueError("alphaValues must contain integers from 1 to 255")
    return values or [128]


def _parse_str_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_backend(s: str) -> str:
    value = s.strip().lower()
    if value == "auto":
        return "cpu"
    if value not in {"cpu", "gpu"}:
        raise ValueError(f"unsupported compute backend '{s}'")
    return value


def _parse_layer_ordering(s: str) -> str:
    value = s.strip().lower()
    if value not in {"none", "anime"}:
        raise ValueError(f"unsupported layer ordering '{s}'")
    return value


def load_profile(name: str, text: str) -> Profile:
    cp = configparser.ConfigParser()
    # forza-painter .ini files don't use a section header. Try parsing as-is first;
    # on MissingSectionHeaderError, prepend a synthetic [profile] header and retry.
    try:
        cp.read_string(text)
    except configparser.MissingSectionHeaderError:
        cp = configparser.ConfigParser()
        cp.read_string("[profile]\n" + text)
    if cp.has_section("profile"):
        section = cp["profile"]
    else:
        cp = configparser.ConfigParser()
        cp.read_string("[profile]\n" + text)
        section = cp["profile"]

    p = Profile(name=name)
    getstr = lambda k, d: section.get(k, str(d))
    getint = lambda k, d: int(section.get(k, str(d)))
    getfloat = lambda k, d: float(section.get(k, str(d)))
    getbool = lambda k, d: section.getboolean(k, fallback=d)

    p.description = getstr("description", p.description)
    if "computeBackend" in section:
        p.compute_backend = _parse_backend(section["computeBackend"])
    p.max_preview_size = getint("maxPreviewSize", p.max_preview_size)
    p.max_resolution = getint("maxResolution", p.max_resolution)
    p.max_threads = getint("maxThreads", p.max_threads)
    if "alphaValues" in section:
        p.alpha_values = _parse_alpha_values(section["alphaValues"])
    p.detail_phases = getbool("detailPhases", p.detail_phases)
    p.detail_boost = max(0.0, getfloat("detailBoost", p.detail_boost))
    if "layerOrdering" in section:
        p.layer_ordering = _parse_layer_ordering(section["layerOrdering"])
    p.local_refine_samples = getint("localRefineSamples", p.local_refine_samples)
    p.mutated_samples = getint("mutatedSamples", p.mutated_samples)
    p.overpaint_penalty = max(1.0, getfloat("overpaintPenalty", p.overpaint_penalty))
    p.edge_purity_penalty = max(0.0, getfloat("edgePurityPenalty", p.edge_purity_penalty))
    p.posterize_levels = getint("posterizeLevels", p.posterize_levels)
    p.preview_every = getint("previewEvery", p.preview_every)
    p.random_samples = getint("randomSamples", p.random_samples)
    p.redundant_check_every = getint("redundantCheckEvery", p.redundant_check_every)
    if "saveAt" in section:
        p.save_at = _parse_int_list(section["saveAt"])
    p.save_every = getint("saveEvery", p.save_every)
    p.stop_at = getint("stopAt", p.stop_at)
    if "shapeTypes" in section:
        p.shape_types = _parse_str_list(section["shapeTypes"])
    return p


def load_profile_from_file(path: str | Path) -> Profile:
    path = Path(path)
    return load_profile(path.stem, path.read_text(encoding="utf-8"))


def list_bundled_profiles() -> list[Path]:
    base = Path(__file__).resolve().parent.parent / "settings" / "profiles"
    if not base.exists():
        return []
    return sorted(base.glob("*.ini"))
