"""RTTI-based LiveryGroup locator.

Discovery approach learned from the publicly available bvzrays/forza-painter-fh6
source (MIT). Adapted for FD6's pipeline. We intentionally do NOT load
community-distributed `forza-codes.dat` / `update-codes.dat` files at runtime —
the single baseline MSVC RTTI class name `.?AVCLiveryGroup@@` is the only
pattern used. If a future game patch renames the class we ship a code update
rather than a data update.

How it works:
  1. Find the MSVC RTTI TypeDescriptor string `.?AVCLiveryGroup@@` inside the
     game module's read-only data section (MEM_IMAGE region).
  2. From that string's address, derive the TypeDescriptor address
     (string starts at offset 0x10 inside the descriptor).
  3. Scan the module for u32 references to the TypeDescriptor's RVA. Each one
     that's preceded by an MSVC RTTI signature byte (0x01) is a
     CompleteObjectLocator (COL).
  4. Scan the module for u64 pointers to each COL address. Those pointers
     live at vtable[-1] (just before the first virtual function). The vtable
     address is therefore `match_address + 8`.
  5. Scan writable private heap for objects whose first qword equals one of
     the discovered vtables — those are guaranteed CLiveryGroup instances by
     type. Same approach bvzrays uses.

This is strictly more reliable than fresh-sphere fingerprint matching because:
  - Identity is by class type, not by content state, so re-injection works.
  - It will find a CLiveryGroup even after the user has edited/painted it.
  - Game-version-independent as long as the class is still named the same.

We still cross-check each candidate with the existing 5/5 layer fingerprint
scoring before accepting it — that filter is what protects FH6 today and we
do not loosen it. RTTI just enumerates the candidate set faster and more
honestly than scanning for `u16 == layer_count` ever did.

If RTTI returns no candidates, callers MUST fall back to the legacy
fresh-sphere u16-scan locator. Treat this module as an opportunistic
fast-path — never a replacement for the strict validator.
"""

from __future__ import annotations

import ctypes
import re
import struct
from collections.abc import Iterator
from ctypes import wintypes
from dataclasses import dataclass

from fd6.inject.region_order import split_priority_band
from fd6.inject.win_process import ProcessHandle


@dataclass(frozen=True)
class _MemorySnapshot:
    base: int
    data: bytes


RTTI_SCAN_BLOCK_SIZE = 8 * 1024 * 1024
RTTI_DEFERRED_REGION_SIZE = 64 * 1024 * 1024
RTTI_FAST_MIN_REGION_SIZE = 1 * 1024 * 1024
RTTI_FAST_PRIORITY_START_INDEX = 140
RTTI_FAST_PRIORITY_END_INDEX = 320


def _is_user_ptr(val: int) -> bool:
    return 0x000001000000 < val < 0x800000000000


def _is_aligned_user_ptr(val: int) -> bool:
    return _is_user_ptr(val) and val % 8 == 0


def _read_u8(proc: ProcessHandle, addr: int) -> int | None:
    b = proc.try_read(addr, 1)
    return b[0] if b and len(b) == 1 else None


def _read_u32(proc: ProcessHandle, addr: int) -> int | None:
    b = proc.try_read(addr, 4)
    return struct.unpack('<I', b)[0] if b and len(b) == 4 else None


def _read_u64(proc: ProcessHandle, addr: int) -> int | None:
    b = proc.try_read(addr, 8)
    return struct.unpack('<Q', b)[0] if b and len(b) == 8 else None


def _read_snapshots(proc: ProcessHandle, *, image: bool) -> list[_MemorySnapshot]:
    snapshots: list[_MemorySnapshot] = []
    for region in proc.enumerate_regions():
        if image and not (region.is_image and region.readable):
            continue
        if not image and not (region.is_private and region.readable and region.writable):
            continue
        data = proc.try_read(region.base, region.size)
        if data is not None:
            snapshots.append(_MemorySnapshot(region.base, data))
    return snapshots


def _read_u8_from_snapshots(snapshots: list[_MemorySnapshot], addr: int) -> int | None:
    for snapshot in snapshots:
        offset = addr - snapshot.base
        if 0 <= offset < len(snapshot.data):
            return snapshot.data[offset]
    return None


def _read_u32_from_snapshot(snapshot: _MemorySnapshot, addr: int) -> int | None:
    offset = addr - snapshot.base
    if offset < 0 or offset + 4 > len(snapshot.data):
        return None
    return struct.unpack_from('<I', snapshot.data, offset)[0]


def _read_u64_from_snapshot(snapshot: _MemorySnapshot, addr: int) -> int | None:
    offset = addr - snapshot.base
    if offset < 0 or offset + 8 > len(snapshot.data):
        return None
    return struct.unpack_from('<Q', snapshot.data, offset)[0]


def _heap_regions(proc: ProcessHandle, fast_scan: bool = False):
    regions = [
        region for region in proc.enumerate_regions()
        if region.readable and region.writable and not region.is_image
    ]
    if fast_scan:
        large = [region for region in regions if region.size >= RTTI_FAST_MIN_REGION_SIZE]
        small = [region for region in regions if region.size < RTTI_FAST_MIN_REGION_SIZE]
        ranked_large = sorted(large, key=lambda region: (-region.size, not region.is_private))
        priority, fattest, remaining_large = split_priority_band(
            ranked_large,
            RTTI_FAST_PRIORITY_START_INDEX,
            RTTI_FAST_PRIORITY_END_INDEX,
        )
        middle = sorted(small, key=lambda region: (not region.is_private, region.size))
        return priority + middle + remaining_large + fattest
    regions = [region for region in regions if region.is_private]
    return sorted(regions, key=lambda region: (region.size > RTTI_DEFERRED_REGION_SIZE, region.size))


def _iter_region_snapshots(
    proc: ProcessHandle,
    region,
    block_size: int | None = None,
) -> Iterator[_MemorySnapshot]:
    block_size = RTTI_SCAN_BLOCK_SIZE if block_size is None else block_size
    if block_size <= 0 or region.size <= block_size:
        data = proc.try_read(region.base, region.size)
        if data is not None:
            yield _MemorySnapshot(region.base, data)
        return

    offset = 0
    while offset < region.size:
        read_size = min(block_size, region.size - offset)
        block_base = region.base + offset
        data = proc.try_read(block_base, read_size)
        if data is not None:
            yield _MemorySnapshot(block_base, data)
        offset += read_size


def _get_main_module_base(pid: int) -> int | None:
    """Return the base address of the process's main module (the .exe itself).

    Callers use this only to compute TypeDescriptor RVAs; if we can't find it,
    RTTI scanning is skipped and we fall back to the legacy locator.
    """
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

    h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return None
    try:
        modules = (ctypes.c_void_p * 1024)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(h, modules, ctypes.sizeof(modules),
                                          ctypes.byref(needed), LIST_MODULES_ALL):
            return None
        # The first entry returned by EnumProcessModulesEx is the executable itself.
        first = modules[0]
        if first is None:
            return None
        return int(first)
    finally:
        k32.CloseHandle(h)


def _find_pattern_in_image(proc: ProcessHandle, pattern: bytes,
                           alignment: int = 1, stop_after: int | None = None,
                           progress_cb=None, progress_label: str = "") -> list[int]:
    """Find every occurrence of `pattern` inside MEM_IMAGE regions.

    Emits progress on every region read so the inject dialog doesn't freeze
    during the multi-minute code-section scans.
    """
    return _find_pattern_in_snapshots(
        _read_snapshots(proc, image=True),
        pattern,
        alignment=alignment,
        stop_after=stop_after,
        progress_cb=progress_cb,
    )


def _find_pattern_in_snapshots(
    snapshots: list[_MemorySnapshot],
    pattern: bytes,
    alignment: int = 1,
    stop_after: int | None = None,
    progress_cb=None,
) -> list[int]:
    matches: list[int] = []
    total = len(snapshots) or 1
    for i, snapshot in enumerate(snapshots):
        start = 0
        while True:
            pos = snapshot.data.find(pattern, start)
            if pos < 0:
                break
            addr = snapshot.base + pos
            if alignment <= 1 or addr % alignment == 0:
                matches.append(addr)
                if stop_after is not None and len(matches) >= stop_after:
                    if progress_cb:
                        progress_cb(i + 1, total, len(matches))
                    return matches
            start = pos + 1
        if progress_cb:
            progress_cb(i + 1, total, len(matches))
    return matches


def _iter_vtable_hits(data: bytes, vtables: list[int]) -> list[int]:
    if not vtables:
        return []
    if len(vtables) == 1:
        pattern = struct.pack('<Q', vtables[0])
        offsets: list[int] = []
        start = 0
        while True:
            pos = data.find(pattern, start)
            if pos < 0:
                return offsets
            offsets.append(pos)
            start = pos + 8
    alternatives = b'|'.join(re.escape(struct.pack('<Q', vtable)) for vtable in vtables)
    pattern = re.compile(b'(?=(' + alternatives + b'))')
    return [match.start() for match in pattern.finditer(data)]


def _find_clivery_group_vtables(proc: ProcessHandle, module_base: int,
                                rtti_class_name: bytes,
                                progress_cb=None, status_cb=None) -> list[int]:
    """Return all candidate CLiveryGroup vtable addresses inside the main module.

    Returns an empty list if anything along the chain fails — callers MUST
    treat empty as "fall back to legacy locator", never as "definitive miss".

    Each MEM_IMAGE sub-scan emits progress via `progress_cb(scanned, total, 0)`
    so the inject dialog doesn't sit frozen during this multi-minute phase.
    """
    image_snapshots = _read_snapshots(proc, image=True)

    # Step 1: locate the RTTI class-name string.
    if status_cb:
        status_cb("RTTI phase 1/3 — searching code section for CLiveryGroup class name (progress bar restarts per phase, this is normal)…")
    name_hits = _find_pattern_in_snapshots(
        image_snapshots, rtti_class_name, stop_after=1, progress_cb=progress_cb,
    )
    if not name_hits:
        return []
    descriptor_string_addr = name_hits[0]
    type_descriptor_addr = descriptor_string_addr - 0x10
    if type_descriptor_addr < module_base or type_descriptor_addr > 0x7FFFFFFFFFFF:
        return []

    # Step 2: scan MEM_IMAGE for u32 == descriptor RVA.
    if status_cb:
        status_cb("RTTI phase 2/3 — searching for TypeDescriptor references in code section…")
    descriptor_rva = type_descriptor_addr - module_base
    if not 0 <= descriptor_rva <= 0xFFFFFFFF:
        return []
    rva_pattern = struct.pack('<I', descriptor_rva)
    col_addrs: list[int] = []
    for hit in _find_pattern_in_snapshots(image_snapshots, rva_pattern, alignment=4,
                                          progress_cb=progress_cb):
        col_addr = hit - 0x0C
        sig = _read_u8_from_snapshots(image_snapshots, col_addr)
        if sig == 1:
            col_addrs.append(col_addr)
    col_addrs = sorted(set(col_addrs))
    if not col_addrs:
        return []

    # Step 3: for each COL, find pointers to it in MEM_IMAGE.
    if status_cb:
        status_cb(f"RTTI phase 3/3 — searching for vtable references ({len(col_addrs)} COL slot(s))…")
    vtables: list[int] = []
    for col_addr in col_addrs:
        ptr_pattern = struct.pack('<Q', col_addr)
        for hit in _find_pattern_in_snapshots(image_snapshots, ptr_pattern, alignment=8,
                                              progress_cb=progress_cb):
            vtables.append(hit + 8)
    return sorted(set(vtables))


def find_livery_group_candidates(
    proc: ProcessHandle, pid: int, profile,
    layer_count: int, progress_cb=None, accept_cb=None, status_cb=None,
    fast_scan: bool = False,
) -> list[tuple[int, int]]:
    """Return [(group_addr, table_addr), ...] candidates discovered via RTTI.

    `accept_cb(group_addr, table_addr) -> bool` — optional early-exit hook.
    Called on each candidate as soon as it's found in the heap scan. If it
    returns True, this function returns immediately with that single
    candidate, skipping the rest of memory. Use this to cut scan time
    short once you have a verified winner.

    Each candidate has been filtered to those whose count field matches
    `layer_count` and whose layer-table pointer looks like a valid heap
    pointer. No deep validation is applied here — the caller's loose or
    strict layer check still runs unless accept_cb short-circuits.

    If the RTTI chain can't be resolved (e.g., class name not present,
    module base unknown, no vtables found), returns an empty list. Callers
    MUST then fall back to the legacy locator.
    """
    def _accept_any(group_addr: int, table_addr: int, found_count: int) -> bool:
        return found_count == layer_count and accept_cb is not None and accept_cb(group_addr, table_addr)

    candidates = find_livery_group_candidates_any(
        proc, pid, profile, [layer_count],
        progress_cb=progress_cb,
        accept_cb=(_accept_any if accept_cb is not None else None),
        status_cb=status_cb,
        fast_scan=fast_scan,
    )
    return [(group_addr, table_addr) for group_addr, table_addr, _count in candidates]


def find_livery_group_candidates_any(
    proc: ProcessHandle, pid: int, profile,
    layer_counts: list[int], progress_cb=None, accept_cb=None, status_cb=None,
    fast_scan: bool = False,
) -> list[tuple[int, int, int]]:
    """Return [(group_addr, table_addr, layer_count), ...] for RTTI candidates.

    This is the multi-count variant used by the injector fallback. It resolves
    CLiveryGroup vtables once and scans the private heap once, then filters live
    instances by any acceptable layer count. The older single-count API is kept
    as a wrapper for compatibility.
    """
    ordered_counts = list(dict.fromkeys(count for count in layer_counts if 0 < count <= 0xFFFF))
    if not ordered_counts:
        return []
    wanted_counts = set(ordered_counts)
    module_base = _get_main_module_base(pid)
    if module_base is None:
        return []

    if status_cb:
        status_cb("RTTI fallback: scanning game code for CLiveryGroup class signature...")
    vtables = _find_clivery_group_vtables(
        proc, module_base, profile.rtti_class_name,
        progress_cb=progress_cb, status_cb=status_cb,
    )
    if not vtables:
        return []
    if status_cb:
        status_cb(
            f"RTTI: located {len(vtables)} CLiveryGroup vtable(s). "
            f"Scanning game heap once for {len(ordered_counts)} accepted layer count(s)..."
        )

    heap_regions = _heap_regions(proc, fast_scan=fast_scan)

    candidates: list[tuple[int, int, int]] = []
    seen_groups: set[int] = set()
    total = len(heap_regions)
    for ri, region in enumerate(heap_regions):
        for snapshot in _iter_region_snapshots(proc, region):
            for pos in _iter_vtable_hits(snapshot.data, vtables):
                group_addr = snapshot.base + pos
                if group_addr in seen_groups or group_addr % 8 != 0:
                    continue
                count_addr = group_addr + profile.livery_count_offset
                count = _read_u32_from_snapshot(snapshot, count_addr)
                if count is None:
                    count = _read_u32(proc, count_addr)
                if count is None:
                    continue
                count_u16 = count & 0xFFFF
                if count_u16 not in wanted_counts:
                    continue
                table_ptr_addr = group_addr + profile.layer_table_offset
                table_addr = _read_u64_from_snapshot(snapshot, table_ptr_addr)
                if table_addr is None:
                    table_addr = _read_u64(proc, table_ptr_addr)
                if not table_addr or not _is_aligned_user_ptr(table_addr):
                    continue
                candidates.append((group_addr, table_addr, count_u16))
                seen_groups.add(group_addr)
                if accept_cb is not None and accept_cb(group_addr, table_addr, count_u16):
                    if progress_cb:
                        progress_cb(ri + 1, total, len(candidates))
                    return [(group_addr, table_addr, count_u16)]
        if progress_cb:
            progress_cb(ri + 1, total, len(candidates))
    return candidates
