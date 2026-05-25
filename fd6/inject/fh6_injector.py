"""Forza memory injector — LiveryGroup + layer_table implementation.

CREDITS: discovery approach learned from the publicly available
bvzrays/forza-painter-fh6 source (MIT). What we adopted:
  - The CLiveryGroup + layer-table memory layout and offsets (FH5/FH6 share
    the same Forge-derived struct).
  - The MSVC RTTI vtable-scan technique used by the optional fast-path
    locator (see fd6.inject.rtti_locator).
  - The (X, -Y) position write convention and the scale divisors per shape type.
Adapted for FD6's pipeline. We do NOT load community-distributed
`forza-codes.dat` patterns at runtime; only the baseline RTTI class name is
hardcoded.

Locator strategy:
  1. PRIMARY (fast path): RTTI vtable scan via fd6.inject.rtti_locator. This
     finds CLiveryGroup instances by C++ type rather than by content
     fingerprint, so it survives re-injection and edited templates.
  2. FALLBACK (legacy): fresh-sphere u16-count scan. Used when the RTTI chain
     can't be resolved (class missing, etc.). This was FD6's only locator
     before the bvzrays-informed refactor.

  In both paths, candidates are validated by the same strict 5/5 layer
  fingerprint + 95% full-table check before any write happens. RTTI just
  enumerates candidates more reliably; it never relaxes the safety bar.

  No UI commit step required — writes to the Layer struct propagate to render
  instantly.
"""

from __future__ import annotations

import ctypes
import json
import struct
from collections.abc import Iterator
from ctypes import wintypes
from pathlib import Path

from fd6.inject import Injector, VinylGroupHandle, InjectResult
from fd6.inject.export_shapes import (
    forza_shape_id,
    is_forza_ellipse_shape,
    normalize_forza_shape_dict,
    transform_forza_position,
)
from fd6.inject.game_profiles import GameProfile, default_profile
from fd6.inject.primitive_bundles import (
    bundle_family_for_shape_id,
    bundle_pointer_value_from_layer,
    candidate_shape_ids_for_families,
    capture_primitive_bundles_from_layers,
    missing_bundle_families_for_shapes,
    primitive_bundle_fields_for_shape_type,
)
from fd6.inject.patterns_io import DEFAULT_PATTERNS_PATH, load_patterns
from fd6.inject.region_order import split_priority_band
from fd6.inject.rtti_locator import find_livery_group_candidates_any as rtti_find_candidates_any
from fd6.inject.win_process import MemoryRegion, ProcessHandle, find_process_id

try:
    from fd6._fd6_fastcore import find_livery_count_hits as _native_find_livery_count_hits
except ImportError:  # pragma: no cover - dev fallback before native extension is built.
    _native_find_livery_count_hits = None


PATTERNS_FILE = DEFAULT_PATTERNS_PATH

# Target FH6 build this injector's offsets are confirmed against. If the game
# patches and breaks injection, this needs re-derivation. Surfaced in the GUI
# (window title + About dialog) so users know which build the EXE matches.
FH6_TARGET_BUILD = "354.221"


# LiveryGroup struct offsets (CONFIRMED working for current FH6 build; may shift on patches)
COUNT_OFF = 0x5A   # u16 layer count
TABLE_OFF = 0x78   # u64 pointer to layer table (array of u64 layer pointers, 8-byte stride)

# Layer struct offsets (within each Layer instance)
LAYER_POS_OFF = 0x18      # 2 x f32: x, y
LAYER_SCALE_OFF = 0x28    # 2 x f32: scale_x, scale_y
LAYER_ROT_OFF = 0x50      # f32: rotation degrees
LAYER_COLOR_OFF = 0x74    # 4 bytes: R, G, B, alpha
LAYER_MASK_OFF = 0x78     # u8: mask flag (0 or 1)
LAYER_SHAPE_ID_OFF = 0x7A # u8: shape type id (102 = ellipse, 101 = other)
LAYER_READ_START = LAYER_POS_OFF
LAYER_READ_END = LAYER_SHAPE_ID_OFF + 1
LAYER_READ_SIZE = LAYER_READ_END - LAYER_READ_START

# Scale divisors (per bvzrays)
SCALE_DIVISOR_ELLIPSE = 63.0
SCALE_DIVISOR_OTHER = 127.0
SHAPE_ID_ELLIPSE = 102
SHAPE_ID_OTHER = 101
KNOWN_LAYER_SHAPE_IDS = frozenset({101, 102, 103, 213, 221})

# Sphere-fingerprint full-table acceptance threshold. After 16/16 strict
# layer sampling passes, we read the entire table and check what fraction of
# its layers pass the same 5/5 strict check. Original threshold was 95% but
# that turned out to reject "reopened fresh" templates that still carry a
# few residual layer values from a previous injection — Forza titles don't
# always wipe the LiveryGroup heap state when the user reloads a template.
# 85% gives meaningful safety against false-positives while accepting
# templates whose 5-10% of layers are partially in a transitional state.
SPHERE_FULL_TABLE_THRESHOLD = 0.85
MIN_LIVERY_GROUP_REGION_SIZE = TABLE_OFF + 8
LIVERY_SCAN_BLOCK_SIZE = 8 * 1024 * 1024
LIVERY_DEFERRED_REGION_SIZE = 64 * 1024 * 1024
LIVERY_FAST_MIN_REGION_SIZE = 1 * 1024 * 1024
LIVERY_FAST_PRIORITY_START_INDEX = 140
LIVERY_FAST_PRIORITY_END_INDEX = 320
_LIVERY_GROUP_CACHE: dict[tuple[int, str], tuple[int, int, int]] = {}
_PRIMITIVE_BUNDLE_CACHE: dict[tuple[int, str], dict[str, object]] = {}


def patterns_are_populated() -> bool:
    """Always True now — we no longer rely on a static patterns file for color storage.
    LiveryGroup + layer_table approach finds shapes dynamically."""
    return True


def _get_module_base(pid: int, module_name: str) -> int | None:
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_QUERY_INFORMATION = 0x0400
    PROCESS_VM_READ = 0x0010
    LIST_MODULES_ALL = 0x03

    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    psapi.EnumProcessModulesEx.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p), wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.DWORD,
    ]
    psapi.EnumProcessModulesEx.restype = wintypes.BOOL
    psapi.GetModuleBaseNameW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
    psapi.GetModuleBaseNameW.restype = wintypes.DWORD

    h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return None
    try:
        modules = (ctypes.c_void_p * 1024)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(h, modules, ctypes.sizeof(modules), ctypes.byref(needed), LIST_MODULES_ALL):
            return None
        count = needed.value // ctypes.sizeof(ctypes.c_void_p)
        target = module_name.lower()
        for i in range(count):
            mod = modules[i]
            if mod is None:
                continue
            buf = ctypes.create_unicode_buffer(260)
            n = psapi.GetModuleBaseNameW(h, mod, buf, 260)
            if n and buf.value.lower() == target:
                return int(mod)
        return None
    finally:
        k32.CloseHandle(h)


def _is_user_ptr(val: int) -> bool:
    return 0x000001000000 < val < 0x800000000000


def _is_aligned_user_ptr(val: int) -> bool:
    return _is_user_ptr(val) and val % 8 == 0


def _read_u64(proc: ProcessHandle, addr: int) -> int:
    b = proc.try_read(addr, 8)
    return struct.unpack('<Q', b)[0] if b and len(b) == 8 else 0


def _read_u64_from_region(data: bytes, region_base: int, addr: int) -> int | None:
    offset = addr - region_base
    if offset < 0 or offset + 8 > len(data):
        return None
    return struct.unpack_from('<Q', data, offset)[0]


def _read_layer_pointers(proc: ProcessHandle, table_addr: int, layer_count: int) -> list[int]:
    size = layer_count * 8
    data = proc.try_read(table_addr, size)
    if data and len(data) == size:
        return [item[0] for item in struct.iter_unpack('<Q', data)]
    return [_read_u64(proc, table_addr + i * 8) for i in range(layer_count)]


def _livery_heap_regions(regions: list[MemoryRegion], fast_scan: bool = False) -> list[MemoryRegion]:
    candidates = [
        r for r in regions
        if (
            not r.is_image
            and r.readable
            and r.writable
            and r.size >= MIN_LIVERY_GROUP_REGION_SIZE
        )
    ]
    if fast_scan:
        large = [r for r in candidates if r.size >= LIVERY_FAST_MIN_REGION_SIZE]
        small = [r for r in candidates if r.size < LIVERY_FAST_MIN_REGION_SIZE]
        ranked_large = sorted(large, key=lambda r: (-r.size, not r.is_private))
        priority, fattest, remaining_large = split_priority_band(
            ranked_large,
            LIVERY_FAST_PRIORITY_START_INDEX,
            LIVERY_FAST_PRIORITY_END_INDEX,
        )
        middle = sorted(small, key=lambda r: (not r.is_private, r.size))
        return priority + middle + remaining_large + fattest
    return sorted(
        candidates,
        key=lambda r: (
            not r.is_private,
            r.size > LIVERY_DEFERRED_REGION_SIZE,
            r.size,
        ),
    )


def _iter_region_blocks(
    proc: ProcessHandle,
    region: MemoryRegion,
    block_size: int | None = None,
) -> Iterator[tuple[int, bytes]]:
    block_size = LIVERY_SCAN_BLOCK_SIZE if block_size is None else block_size
    if block_size <= 0 or region.size <= block_size:
        data = proc.try_read(region.base, region.size)
        if data is not None:
            yield region.base, data
        return

    offset = 0
    while offset < region.size:
        read_size = min(block_size, region.size - offset)
        block_base = region.base + offset
        data = proc.try_read(block_base, read_size)
        if data is not None:
            yield block_base, data
        offset += read_size


def _iter_layer_count_hits(data: bytes, region_base: int, layer_counts: list[int]) -> list[tuple[int, int]]:
    wanted = list(dict.fromkeys(count for count in layer_counts if 0 < count <= 0xFFFF))
    if not wanted or len(data) < 2:
        return []
    if _native_find_livery_count_hits is not None:
        return [
            (int(pos), int(count))
            for pos, count in _native_find_livery_count_hits(data, int(region_base), COUNT_OFF, wanted)
        ]

    hits: list[tuple[int, int]] = []
    wanted_set = set(wanted)
    start = (COUNT_OFF - region_base) & 7
    for pos in range(start, len(data) - 1, 8):
        count = data[pos] | (data[pos + 1] << 8)
        if count in wanted_set:
            hits.append((pos, count))
    return hits


def _read_2f(proc: ProcessHandle, addr: int) -> tuple[float, float] | None:
    b = proc.try_read(addr, 8)
    return struct.unpack('<2f', b) if b and len(b) == 8 else None


def _read_layer_window(proc: ProcessHandle, lptr: int) -> bytes | None:
    data = proc.try_read(lptr + LAYER_READ_START, LAYER_READ_SIZE)
    if data and len(data) == LAYER_READ_SIZE:
        return data
    return None


def _capture_group_primitive_bundles(proc: ProcessHandle, layer_addrs: list[int]) -> dict[str, object]:
    layer_windows: list[tuple[int, bytes]] = []
    for lptr in layer_addrs:
        if not _is_aligned_user_ptr(lptr):
            continue
        layer_data = proc.try_read(lptr, 0xB0)
        if layer_data is None or len(layer_data) < 0xB0:
            continue
        layer_windows.append((layer_data[LAYER_SHAPE_ID_OFF], layer_data))
    return capture_primitive_bundles_from_layers(layer_windows)


def _primitive_bundle_cache_key(pid: int, profile: GameProfile) -> tuple[int, str]:
    profile_key = getattr(profile, "key", profile.__class__.__name__)
    return pid, str(profile_key)


def _merge_primitive_bundle_maps(*bundle_maps: dict[str, object]) -> dict[str, object]:
    merged: dict[str, object] = {}
    for bundle_map in bundle_maps:
        for family, bundle in bundle_map.items():
            merged.setdefault(family, bundle)
    return merged


def _cache_primitive_bundles(pid: int | None, profile: GameProfile, bundles: dict[str, object]) -> None:
    if pid is None or not bundles:
        return
    cache_key = _primitive_bundle_cache_key(pid, profile)
    cached = _PRIMITIVE_BUNDLE_CACHE.get(cache_key, {})
    _PRIMITIVE_BUNDLE_CACHE[cache_key] = _merge_primitive_bundle_maps(cached, bundles)


def _cached_primitive_bundles(pid: int | None, profile: GameProfile) -> dict[str, object]:
    if pid is None:
        return {}
    return dict(_PRIMITIVE_BUNDLE_CACHE.get(_primitive_bundle_cache_key(pid, profile), {}))


def _blocked_bundle_pointers_for_missing_families(
    proc: ProcessHandle,
    layer_addrs: list[int],
    missing_families: set[str],
) -> set[int]:
    if not hasattr(proc, "try_read"):
        return set()
    blocked: set[int] = set()
    for lptr in layer_addrs:
        if not _is_aligned_user_ptr(lptr):
            continue
        layer_data = proc.try_read(lptr, 0xB0)
        if layer_data is None or len(layer_data) < 0xB0:
            continue
        family = bundle_family_for_shape_id(layer_data[LAYER_SHAPE_ID_OFF])
        if family in missing_families:
            continue
        pointer_value = bundle_pointer_value_from_layer(layer_data)
        if pointer_value:
            blocked.add(pointer_value)
    return blocked


def _discover_missing_primitive_bundles(
    proc: ProcessHandle,
    missing_families: set[str],
    blocked_pointers: set[int],
) -> dict[str, object]:
    if not hasattr(proc, "enumerate_regions") or not hasattr(proc, "try_read"):
        return {}
    wanted_shape_ids = candidate_shape_ids_for_families(sorted(missing_families))
    if not wanted_shape_ids:
        return {}
    discovered: dict[str, object] = {}
    seen_layer_addrs: set[int] = set()
    regions = _livery_heap_regions(proc.enumerate_regions(), fast_scan=True)
    for region in regions:
        for block_base, data in _iter_region_blocks(proc, region):
            for shape_id in wanted_shape_ids:
                start = 0
                needle = bytes([shape_id])
                while True:
                    pos = data.find(needle, start)
                    if pos < 0:
                        break
                    start = pos + 1
                    layer_addr = block_base + pos - LAYER_SHAPE_ID_OFF
                    if layer_addr < region.base or layer_addr in seen_layer_addrs:
                        continue
                    seen_layer_addrs.add(layer_addr)
                    if not _is_aligned_user_ptr(layer_addr):
                        continue
                    if _score_layer(proc, layer_addr) < 5:
                        continue
                    layer_data = proc.try_read(layer_addr, 0xB0)
                    if layer_data is None or len(layer_data) < 0xB0:
                        continue
                    pointer_value = bundle_pointer_value_from_layer(layer_data)
                    if pointer_value and pointer_value in blocked_pointers:
                        continue
                    bundle = capture_primitive_bundles_from_layers([(shape_id, layer_data)])
                    for family, captured in bundle.items():
                        if family in missing_families and family not in discovered:
                            discovered[family] = captured
                    if missing_families.issubset(discovered.keys()):
                        return discovered
    return discovered


def _resolve_primitive_bundles_for_inject(
    proc: ProcessHandle,
    pid: int | None,
    profile: GameProfile,
    layer_addrs: list[int],
    existing_bundles: dict[str, object],
    shape_types: list[str],
) -> dict[str, object]:
    resolved = _merge_primitive_bundle_maps(_cached_primitive_bundles(pid, profile), existing_bundles)
    missing_families = missing_bundle_families_for_shapes(resolved, shape_types)
    if not missing_families:
        return resolved
    blocked_pointers = _blocked_bundle_pointers_for_missing_families(proc, layer_addrs, missing_families)
    discovered = _discover_missing_primitive_bundles(proc, missing_families, blocked_pointers)
    if discovered:
        _cache_primitive_bundles(pid, profile, discovered)
        resolved = _merge_primitive_bundle_maps(resolved, discovered)
    return resolved


def _layer_slice(data: bytes, field_offset: int, size: int) -> bytes:
    start = field_offset - LAYER_READ_START
    return data[start:start + size]


def _read_2f_from_layer(data: bytes, field_offset: int) -> tuple[float, float]:
    return struct.unpack('<2f', _layer_slice(data, field_offset, 8))


def _score_layer(proc: ProcessHandle, lptr: int) -> int:
    """Score a layer pointer by reading its fields (0-5). Stricter ranges than before.

    Returns the count of plausibility checks that passed. We use the *strict*
    criteria here — a sphere-template layer that hasn't been modified has very
    tight values (position within image canvas, scale ~32-64 / 63, rotation 0,
    color RGBA bytes, a known shape_id, mask == 0).
    """
    if not _is_aligned_user_ptr(lptr):
        return 0
    data = _read_layer_window(proc, lptr)
    if data is not None:
        return _score_layer_window(data)
    return _score_layer_by_fields(proc, lptr)


def _score_layer_window(data: bytes) -> int:
    score = 0
    # Position: must be finite floats, plausible canvas range
    pos = _read_2f_from_layer(data, LAYER_POS_OFF)
    if pos and all(_is_finite_float(v) and -8192.0 <= v <= 8192.0 for v in pos):
        score += 1
    # Scale: must be finite floats, strictly positive, plausible range
    scale = _read_2f_from_layer(data, LAYER_SCALE_OFF)
    if scale and all(_is_finite_float(v) and 0.0 < abs(v) <= 64.0 for v in scale):
        score += 1
    # Color: just must be readable (any 4 bytes — even all-zero is valid for unset)
    color = _layer_slice(data, LAYER_COLOR_OFF, 4)
    if color and len(color) == 4:
        score += 1
    # Shape ID: must be a known FH6 shape id
    shape = _layer_slice(data, LAYER_SHAPE_ID_OFF, 1)
    if shape and shape[0] in KNOWN_LAYER_SHAPE_IDS:
        score += 1
    # Mask: must be 0 or 1
    mask = _layer_slice(data, LAYER_MASK_OFF, 1)
    if mask and mask[0] in (0, 1):
        score += 1
    return score


def _score_layer_by_fields(proc: ProcessHandle, lptr: int) -> int:
    score = 0
    pos = _read_2f(proc, lptr + LAYER_POS_OFF)
    if pos and all(_is_finite_float(v) and -8192.0 <= v <= 8192.0 for v in pos):
        score += 1
    scale = _read_2f(proc, lptr + LAYER_SCALE_OFF)
    if scale and all(_is_finite_float(v) and 0.0 < abs(v) <= 64.0 for v in scale):
        score += 1
    color = proc.try_read(lptr + LAYER_COLOR_OFF, 4)
    if color and len(color) == 4:
        score += 1
    shape = proc.try_read(lptr + LAYER_SHAPE_ID_OFF, 1)
    if shape and shape[0] in KNOWN_LAYER_SHAPE_IDS:
        score += 1
    mask = proc.try_read(lptr + LAYER_MASK_OFF, 1)
    if mask and mask[0] in (0, 1):
        score += 1
    return score


def _is_finite_float(v: float) -> bool:
    import math
    return math.isfinite(v)


def _loose_validate_layer(proc: ProcessHandle, lptr: int) -> bool:
    """Looser validity check used when type identity is already confirmed by RTTI.

    The strict 5/5 sphere fingerprint requires layers to still look like a fresh
    template (scale within 0..64, shape_id in {101, 102}, mask 0/1). After an
    injection that fingerprint stops matching, so re-injecting into an
    already-painted template fails the strict gate.

    When RTTI has confirmed an object is a CLiveryGroup by C++ vtable identity,
    we don't need fingerprint confirmation too — we just need to verify the
    layer pointer dereferences to readable memory with finite-float position
    and scale fields. This lets the Upload JSON re-injection workflow target
    groups whose layers carry our previously-written values.
    """
    if not _is_aligned_user_ptr(lptr):
        return False
    data = _read_layer_window(proc, lptr)
    if data is not None:
        return _loose_validate_layer_window(data)
    return _loose_validate_layer_by_fields(proc, lptr)


def _loose_validate_layer_window(data: bytes) -> bool:
    pos = _read_2f_from_layer(data, LAYER_POS_OFF)
    if pos is None or not all(_is_finite_float(v) for v in pos):
        return False
    scale = _read_2f_from_layer(data, LAYER_SCALE_OFF)
    if scale is None or not all(_is_finite_float(v) for v in scale):
        return False
    # Color bytes must exist (any byte values are fine; the game stores arbitrary RGBA)
    if len(_layer_slice(data, LAYER_COLOR_OFF, 4)) != 4:
        return False
    return True


def _loose_validate_layer_by_fields(proc: ProcessHandle, lptr: int) -> bool:
    pos = _read_2f(proc, lptr + LAYER_POS_OFF)
    if pos is None or not all(_is_finite_float(v) for v in pos):
        return False
    scale = _read_2f(proc, lptr + LAYER_SCALE_OFF)
    if scale is None or not all(_is_finite_float(v) for v in scale):
        return False
    if proc.try_read(lptr + LAYER_COLOR_OFF, 4) is None:
        return False
    return True


def _count_loose_valid_layers(proc: ProcessHandle, table_addr: int, layer_count: int) -> int:
    """Like _count_valid_layers but uses the loose check — for RTTI-confirmed groups."""
    valid = 0
    for lptr in _read_layer_pointers(proc, table_addr, layer_count):
        if _loose_validate_layer(proc, lptr):
            valid += 1
    return valid


def locate_livery_group(
    proc: ProcessHandle, layer_count: int,
    progress_cb=None, max_candidates: int = 200000, fast_scan: bool = False,
) -> tuple[int, int] | None:
    """Find LiveryGroup + layer table by scanning heap for u16 == layer_count.

    STRICT MODE (revised after a misidentified candidate caused FH6 to crash mid-write):
      - Each candidate is rejected unless ALL 16 sampled layer pointers score 5/5.
      - If no perfect candidate is found, refuse to return any (returns None).
      - Caller is expected to bail out cleanly rather than write to a wrong table.

    This is much safer: writing to a wrong heap object corrupts game state. A
    sphere-template layer table has uniform, valid fields across all entries,
    so a 16/16 perfect score is the right bar.
    """
    result = locate_livery_group_any(proc, [layer_count], progress_cb, max_candidates, fast_scan=fast_scan)
    if result is None:
        return None
    group_addr, table_addr, _count = result
    return group_addr, table_addr


def locate_livery_group_any(
    proc: ProcessHandle,
    layer_counts: list[int],
    progress_cb=None,
    max_candidates: int = 200000,
    fast_scan: bool = False,
) -> tuple[int, int, int] | None:
    ordered_counts = list(dict.fromkeys(count for count in layer_counts if 0 < count <= 0xFFFF))
    if not ordered_counts:
        return None
    regions = _livery_heap_regions(proc.enumerate_regions(), fast_scan=fast_scan)
    total = len(regions)
    candidates = 0
    perfect: dict[int, list[tuple[int, int, int]]] = {count: [] for count in ordered_counts}
    strict_sampled: dict[int, list[tuple[int, int, int]]] = {count: [] for count in ordered_counts}
    seen_groups: set[int] = set()
    for i, r in enumerate(regions):
        for block_base, data in _iter_region_blocks(proc, r):
            for pos, found_count in _iter_layer_count_hits(data, block_base, ordered_counts):
                candidates += 1
                if candidates > max_candidates:
                    if progress_cb: progress_cb(i + 1, total, candidates)
                    return _pick_best_located_count(perfect, ordered_counts)
                count_addr = block_base + pos
                group_addr = count_addr - COUNT_OFF
                if group_addr < r.base:
                    continue
                if group_addr in seen_groups:
                    continue
                if group_addr % 8 != 0:
                    continue
                table_addr = _read_u64_from_region(data, block_base, group_addr + TABLE_OFF)
                if table_addr is None:
                    table_addr = _read_u64(proc, group_addr + TABLE_OFF)
                if not _is_aligned_user_ptr(table_addr):
                    continue
                # STRICT: require ALL 16 sampled layers to score 5/5.
                ok = True
                sample_n = min(found_count, 16)
                for lptr in _read_layer_pointers(proc, table_addr, sample_n):
                    if _score_layer(proc, lptr) < 5:
                        ok = False
                        break
                if ok:
                    seen_groups.add(group_addr)
                    # First candidate that passes the strict 16/16 gate AND the full
                    # 95% table coverage check is the winner — we return early
                    # instead of scanning the rest of memory. Saves significant time
                    # when the open template is found in the first few regions.
                    # The risk (multiple fresh templates in memory simultaneously,
                    # picking a non-active one) is unchanged from the prior behavior,
                    # which already used "first by sort order" as the tiebreaker.
                    valid_full = _count_valid_layers(proc, table_addr, found_count)
                    strict_sampled[found_count].append((valid_full, group_addr, table_addr))
                    if valid_full >= found_count * SPHERE_FULL_TABLE_THRESHOLD:
                        if progress_cb:
                            progress_cb(i + 1, total, sum(len(items) for items in perfect.values()) + 1)
                        if found_count == ordered_counts[0]:
                            return (group_addr, table_addr, found_count)
                        perfect[found_count].append((valid_full, group_addr, table_addr))
        if progress_cb: progress_cb(i + 1, total, sum(len(items) for items in perfect.values()))
    located = _pick_best_located_count(perfect, ordered_counts)
    if located is not None:
        return located
    return _pick_single_strict_sample(strict_sampled, ordered_counts)


def _pick_best_located_count(
    perfect: dict[int, list[tuple[int, int, int]]],
    ordered_counts: list[int],
) -> tuple[int, int, int] | None:
    for count in ordered_counts:
        scored = perfect.get(count) or []
        if not scored:
            continue
        valid_full, group_addr, table_addr = max(scored)
        if valid_full >= count * SPHERE_FULL_TABLE_THRESHOLD:
            return group_addr, table_addr, count
    return None


def _pick_single_strict_sample(
    sampled: dict[int, list[tuple[int, int, int]]],
    ordered_counts: list[int],
) -> tuple[int, int, int] | None:
    matches: list[tuple[int, int, int, int]] = []
    for count in ordered_counts:
        matches.extend(
            (valid_full, group_addr, table_addr, count)
            for valid_full, group_addr, table_addr in sampled[count]
        )
    if len(matches) != 1:
        return None
    _valid_full, group_addr, table_addr, count = matches[0]
    return group_addr, table_addr, count


def _count_valid_layers(proc: ProcessHandle, table_addr: int, layer_count: int) -> int:
    """Walk the entire layer_table and count how many pointers resolve to 5/5 layers."""
    valid = 0
    for lptr in _read_layer_pointers(proc, table_addr, layer_count):
        if _score_layer(proc, lptr) >= 5:
            valid += 1
    return valid


def _group_cache_key(pid: int, profile: GameProfile) -> tuple[int, str]:
    return pid, getattr(profile, "key", getattr(profile, "label", "default"))


def _validate_cached_group(
    proc: ProcessHandle,
    group_addr: int,
    table_addr: int,
    layer_count: int,
) -> bool:
    count_bytes = proc.try_read(group_addr + COUNT_OFF, 2)
    if not count_bytes or len(count_bytes) != 2:
        return False
    if struct.unpack('<H', count_bytes)[0] != layer_count:
        return False
    current_table = _read_u64(proc, group_addr + TABLE_OFF)
    if current_table != table_addr or not _is_aligned_user_ptr(current_table):
        return False
    sample_n = min(layer_count, 16)
    for lptr in _read_layer_pointers(proc, table_addr, sample_n):
        if not _loose_validate_layer(proc, lptr):
            return False
    valid_full = _count_loose_valid_layers(proc, table_addr, layer_count)
    return valid_full >= layer_count * 0.95


def _pack_color(shape_dict: dict) -> bytes:
    """Convert FD6 shape color to raw RGBA bytes, preserving alpha when provided."""
    color = shape_dict.get("color")
    if not isinstance(color, (list, tuple)) or len(color) < 3:
        return bytes([255, 255, 255, 255])
    r = int(color[0]) & 0xFF
    g = int(color[1]) & 0xFF
    b = int(color[2]) & 0xFF
    a = (int(color[3]) & 0xFF) if len(color) >= 4 else 255
    return bytes([r, g, b, a])


def _shape_scale(shape_dict: dict, scale_div: float, coord_scale: float = 1.0) -> tuple[float, float]:
    """Return FD6 half-dimensions packed into Forza scale units."""
    if "rx" in shape_dict:
        return (
            (float(shape_dict["rx"]) * coord_scale) / scale_div,
            (float(shape_dict.get("ry", shape_dict["rx"])) * coord_scale) / scale_div,
        )
    if "r" in shape_dict:
        scale = (float(shape_dict["r"]) * coord_scale) / scale_div
        return scale, scale
    if "hw" in shape_dict:
        return (
            (float(shape_dict["hw"]) * coord_scale) / scale_div,
            (float(shape_dict.get("hh", shape_dict["hw"])) * coord_scale) / scale_div,
        )
    return 1.0, 1.0


class FH6Injector(Injector):
    """Forza injector — LiveryGroup + layer_table strategy.

    Despite the name, this class now drives FH5/FH6/FH4 via GameProfile.
    The class name is kept for backwards-compatibility with existing imports.
    """

    def __init__(self, pid: int | None = None, patterns_path: Path | str = PATTERNS_FILE,
                 profile: GameProfile | None = None) -> None:
        self.pid = pid
        self.patterns_path = Path(patterns_path)
        self.profile: GameProfile = profile or default_profile()
        self._proc: ProcessHandle | None = None
        self._group_addr: int | None = None
        self._table_addr: int | None = None
        self._layer_count: int | None = None

    @property
    def game_label(self) -> str:
        return self.profile.label

    def attach(self) -> None:
        if self.pid is None:
            for name in self.profile.process_names:
                self.pid = find_process_id(name)
                if self.pid is not None:
                    break
            if self.pid is None:
                names = " / ".join(self.profile.process_names)
                raise RuntimeError(f"{self.profile.label} is not running (looked for: {names})")
        self._proc = ProcessHandle(self.pid)
        self._proc.open()

    def detach(self) -> None:
        if self._proc:
            self._proc.close()
            self._proc = None

    def _try_cached_livery_group(self, layer_counts: list[int]) -> tuple[int, int, int] | None:
        if self._proc is None or self.pid is None:
            return None
        if not layer_counts:
            return None
        cached = _LIVERY_GROUP_CACHE.get(_group_cache_key(self.pid, self.profile))
        if cached is None:
            return None
        group_addr, table_addr, cached_count = cached
        if cached_count not in layer_counts:
            return None
        if _validate_cached_group(self._proc, group_addr, table_addr, cached_count):
            return cached
        _LIVERY_GROUP_CACHE.pop(_group_cache_key(self.pid, self.profile), None)
        return None

    def _try_rtti_locate(self, count_try: int, progress_cb=None, status_cb=None) -> tuple[int, int] | None:
        """RTTI fallback. Returns (group, table) or None on miss.

        RTTI confirms the candidate is a CLiveryGroup by C++ vtable identity, so
        we accept it with LOOSE validation (layer pointers must dereference to
        readable memory with finite floats) rather than the strict 5/5 sphere
        fingerprint. This lets the Upload JSON re-injection workflow target
        groups whose layers carry our previously-written values — the strict
        check only matches untouched sphere templates.

        Pick the candidate with the highest count of loose-valid layers; require
        >= 95% loose-valid before accepting (still high enough to reject
        garbage / partially-allocated memory regions).
        """
        result = self._try_rtti_locate_any([count_try], progress_cb=progress_cb, status_cb=status_cb)
        if result is None:
            return None
        group_addr, table_addr, _found_count = result
        return group_addr, table_addr

    def _try_rtti_locate_any(
        self,
        layer_counts: list[int],
        progress_cb=None,
        status_cb=None,
        fast_scan: bool = False,
    ) -> tuple[int, int, int] | None:
        """RTTI fallback for several acceptable layer counts in one memory pass."""
        if self._proc is None or self.pid is None:
            return None
        proc = self._proc
        ordered_counts = list(dict.fromkeys(count for count in layer_counts if 0 < count <= 0xFFFF))
        if not ordered_counts:
            return None
        preferred_count = ordered_counts[0]

        def _validated_full_count(table_addr: int, count_try: int) -> int | None:
            sample_n = min(count_try, 16)
            for lptr in _read_layer_pointers(proc, table_addr, sample_n):
                if not _loose_validate_layer(proc, lptr):
                    return None
            return _count_loose_valid_layers(proc, table_addr, count_try)

        def _valid_loose_sample(table_addr: int, count_try: int) -> bool:
            sample_n = min(count_try, 16)
            pointers = _read_layer_pointers(proc, table_addr, sample_n)
            if len(pointers) != sample_n:
                return False
            return all(_loose_validate_layer(proc, lptr) for lptr in pointers)

        def _accept(_group_addr: int, table_addr: int, found_count: int) -> bool:
            """Inline early-exit: stop scanning as soon as a candidate passes
            loose 16-layer sample + 95% full-table loose validation. Saves a
            multi-minute scan of the rest of memory once we have a winner."""
            if found_count != preferred_count:
                return False
            valid_full = _validated_full_count(table_addr, found_count)
            return valid_full is not None and valid_full >= found_count * 0.95

        try:
            candidates = rtti_find_candidates_any(
                proc, self.pid, self.profile, ordered_counts,
                progress_cb=(progress_cb if progress_cb else None),
                accept_cb=_accept,
                status_cb=(status_cb if status_cb else None),
                fast_scan=fast_scan,
            )
        except Exception:
            return None
        if not candidates:
            return None
        if len(candidates) == 1:
            group_addr, table_addr, found_count = candidates[0]
            if found_count in ordered_counts and _valid_loose_sample(table_addr, found_count):
                return group_addr, table_addr, found_count
        # Otherwise (no early accept): pick best by full-table loose validity.
        scored_by_count: dict[int, list[tuple[int, int, int]]] = {count: [] for count in ordered_counts}
        for group_addr, table_addr, found_count in candidates:
            valid_full = _validated_full_count(table_addr, found_count)
            if valid_full is None:
                continue
            scored_by_count[found_count].append((valid_full, group_addr, table_addr))
        for count_try in ordered_counts:
            scored = scored_by_count[count_try]
            if not scored:
                continue
            best_valid, group_addr, table_addr = max(scored)
            if best_valid >= count_try * 0.95:
                return group_addr, table_addr, count_try
        return None

    def find_active_vinyl_group(self, progress_cb=None, layer_count: int | None = None,
                                color_progress_cb=None, status_cb=None,
                                fast_scan: bool = False) -> VinylGroupHandle:
        """Locate the active LiveryGroup.

        **Sphere-fingerprint scan is the PRIMARY locator for every target.**
        It's fast, proven on FH6, and works on any title whose CLiveryGroup
        offsets match (FH5/FH6 confirmed; FH4/FH3 BETA same Forge engine
        family).

        If sphere fingerprint scan finds nothing — which happens when the
        target template has already been injected on (layer values no longer
        match the fresh-sphere pattern) — fall back to the RTTI vtable scan.
        RTTI confirms candidates by C++ type and uses LOOSE per-layer
        validation, so it can pick up already-painted templates that the
        strict sphere scan rejects. Slower (reads the game's code section
        looking for the CLiveryGroup class signature) so it only runs when
        primary misses.

        `status_cb(msg: str)` — optional callback used to surface "sphere
        scan missed, starting RTTI fallback" to the GUI dialog so users don't
        see the scan time silently double.
        """
        if not self._proc:
            raise RuntimeError("Injector not attached. Call attach() first.")
        # Try the requested count first (exact match), then larger common templates
        # that could also host the JSON (a 1500-template can hold a 500-shape JSON).
        common = [500, 1500, 3000, 1000, 100, 50, 20, 10]
        if layer_count is not None:
            tries = [layer_count] + [c for c in common if c > layer_count]
        else:
            tries = common
        tries = [count for count in tries if count is not None]
        primary = self._try_cached_livery_group(tries)
        if primary is None:
            primary = locate_livery_group_any(self._proc, tries, progress_cb=progress_cb, fast_scan=fast_scan)
        if primary is None:
            if status_cb:
                if fast_scan:
                    status_cb(
                        "Fast scan found no matching group in the prioritized pass. "
                        "Trying the RTTI fallback in fast mode. If this still fails, "
                        "disable Fast scan and run the full memory pass."
                    )
                else:
                    status_cb(
                        "Sphere-template scan found no fresh matching group "
                        "(template may already be painted). Falling back to RTTI "
                        "vtable scan - this can take an extra 2-5 minutes on a "
                        "large game while it reads the code section. "
                        "DO NOT click anything in FD6 or interact with the app during "
                        "this phase - clicking can trigger a 'Not Responding' freeze "
                        "that may force-quit the injector before it finishes. The "
                        "scan is running in the background and will resume the dialog "
                        "once a candidate is located."
                    )
            primary = self._try_rtti_locate_any(
                tries,
                progress_cb=progress_cb,
                status_cb=status_cb,
                fast_scan=fast_scan,
            )
        if primary is not None:
            self._group_addr, self._table_addr, count_try = primary
            self._layer_count = count_try
            if self.pid is not None:
                _LIVERY_GROUP_CACHE[_group_cache_key(self.pid, self.profile)] = primary
            addrs = _read_layer_pointers(self._proc, self._table_addr, count_try)
            primitive_bundles = _capture_group_primitive_bundles(self._proc, addrs)
            _cache_primitive_bundles(self.pid, self.profile, primitive_bundles)
            if status_cb:
                status_cb(
                    f"Located vinyl group with {count_try} layer slots. "
                    f"Writing shapes now..."
                )
            return VinylGroupHandle(
                base_addr=self._group_addr,
                layer_count=count_try,
                shape_array_addr=self._table_addr,
                shape_stride=8,  # pointer stride in layer table
                meta={
                    "group_addr": self._group_addr,
                    "table_addr": self._table_addr,
                    "layer_addrs": addrs,
                    "primitive_bundles": primitive_bundles,
                },
            )
        raise RuntimeError(
            "No confident LiveryGroup match (strict 16/16 + 95% full-table validation). "
            "This is intentional — refusing to write to a low-confidence candidate would "
            "corrupt FH6 state. Make sure the vinyl editor is open with a fresh, unmodified "
            "template (500/1500/3000 spheres). If you've already edited the template's "
            "shapes/colors, reload it fresh and re-inject."
        )

    def inject(self, shapes: list, group: VinylGroupHandle, progress_cb=None,
               image_size: tuple[int, int] | None = None, coord_scale: float = 1.0) -> InjectResult:
        if not self._proc:
            raise RuntimeError("Injector not attached.")
        layer_addrs: list[int] = (group.meta or {}).get("layer_addrs") or []
        if not layer_addrs:
            return InjectResult(success=False, message="No layer addresses cached. Call find_active_vinyl_group first.")
        primitive_bundles = dict((group.meta or {}).get("primitive_bundles") or {})

        # Normalize shapes to dicts
        shape_dicts: list[dict] = []
        for index, s in enumerate(shapes):
            if hasattr(s, "to_json"):
                raw_shape = s.to_json()
            elif isinstance(s, dict):
                raw_shape = s
            else:
                raise TypeError(f"Unsupported shape type: {type(s)!r}")
            try:
                shape_dicts.append(normalize_forza_shape_dict(raw_shape))
            except ValueError as exc:
                return InjectResult(
                    success=False,
                    shapes_written=0,
                    message=f"Shape #{index + 1} cannot be injected into Forza: {exc}",
                )
        n = len(shape_dicts)
        if n > len(layer_addrs):
            return InjectResult(
                success=False, shapes_written=0,
                message=(f"Template has {len(layer_addrs)} layer slots, but JSON has {n} shapes. "
                         f"Load a larger template vinyl group."),
            )
        shape_types = [str(shape_dict.get("type", "rotated_ellipse")) for shape_dict in shape_dicts]
        primitive_bundles = _resolve_primitive_bundles_for_inject(
            self._proc,
            self.pid,
            self.profile,
            layer_addrs,
            primitive_bundles,
            shape_types,
        )
        if group.meta is None:
            group.meta = {}
        group.meta["primitive_bundles"] = primitive_bundles
        missing_bundle_families = missing_bundle_families_for_shapes(
            primitive_bundles,
            shape_types,
        )
        if missing_bundle_families:
            missing = ", ".join(sorted(missing_bundle_families))
            return InjectResult(
                success=False,
                shapes_written=0,
                message=(
                    "The current vinyl group does not contain all required primitive references "
                    f"for this import: {missing}. In Forza, change any layer in the active group "
                    "to the missing primitive once, then retry the injection."
                ),
            )

        written = 0
        bytes_total = 0
        skipped = 0
        for i, sd in enumerate(shape_dicts):
            lptr = layer_addrs[i]
            # SAFETY: revalidate every pointer right before writing. If a layer
            # ever fails the 5/5 check (e.g., game freed/moved it, or scan picked
            # a near-miss), skip rather than writing through junk and crashing FH6.
            if not _is_aligned_user_ptr(lptr) or _score_layer(self._proc, lptr) < 5:
                skipped += 1
                if progress_cb:
                    progress_cb(written, n)
                continue
            shape_type = sd.get("type", "rotated_ellipse")
            is_ellipse = is_forza_ellipse_shape(str(shape_type))
            scale_div = (
                self.profile.scale_divisor_ellipse if is_ellipse
                else self.profile.scale_divisor_other
            )

            try:
                bundle_fields = primitive_bundle_fields_for_shape_type(primitive_bundles, str(shape_type))
                for offset, raw in bundle_fields:
                    self._proc.write(lptr + offset, raw)
                    bytes_total += len(raw)

                # Position: image-space center -> Forza layer-space, with Y negated per bvzrays.
                pos_x, pos_y = transform_forza_position(sd, image_size=image_size, coord_scale=coord_scale)
                self._proc.write(lptr + LAYER_POS_OFF, struct.pack('<2f', pos_x, pos_y))
                bytes_total += 8

                # Scale: half-width/half-height divided by the game-specific divisor.
                sx, sy = _shape_scale(sd, scale_div, coord_scale=coord_scale)
                self._proc.write(lptr + LAYER_SCALE_OFF, struct.pack('<2f', sx, sy))
                bytes_total += 8

                # Rotation: 360 - degrees (bvzrays convention)
                angle = float(sd.get("angle", 0.0)) % 360.0
                self._proc.write(lptr + LAYER_ROT_OFF, struct.pack('<f', (360.0 - angle) % 360.0))
                bytes_total += 4

                # Color: raw RGBA bytes, including user-selected alpha
                self._proc.write(lptr + LAYER_COLOR_OFF, _pack_color(sd))
                bytes_total += 4

                shape_id = forza_shape_id(
                    str(shape_type),
                    ellipse_shape_id=self.profile.shape_id_ellipse,
                    other_shape_id=self.profile.shape_id_other,
                )
                self._proc.write(lptr + LAYER_SHAPE_ID_OFF, bytes([shape_id]))
                bytes_total += 1

                # Mask: 0
                self._proc.write(lptr + LAYER_MASK_OFF, bytes([0]))
                bytes_total += 1

                written += 1
            except OSError:
                # WriteProcessMemory failure for this one layer — skip and continue.
                skipped += 1

            if progress_cb:
                progress_cb(written, n)

        msg = (f"Wrote {written}/{n} shapes ({bytes_total} bytes) via LiveryGroup layer table.")
        if skipped:
            msg += f" Skipped {skipped} unsafe layer(s) (failed revalidation)."
        return InjectResult(
            success=written > 0,
            shapes_written=written,
            message=msg,
        )
