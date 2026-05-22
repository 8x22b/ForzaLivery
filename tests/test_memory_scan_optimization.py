from __future__ import annotations

import struct
from types import SimpleNamespace

from fd6.inject import rtti_locator
from fd6.inject.fh6_injector import (
    COUNT_OFF,
    LAYER_COLOR_OFF,
    LAYER_MASK_OFF,
    LAYER_POS_OFF,
    LAYER_READ_SIZE,
    LAYER_READ_START,
    LAYER_SCALE_OFF,
    LAYER_SHAPE_ID_OFF,
    TABLE_OFF,
    FH6Injector,
    _LIVERY_GROUP_CACHE,
    _count_valid_layers,
    _iter_layer_count_hits,
    _iter_region_blocks,
    _livery_heap_regions,
    _score_layer,
    _is_aligned_user_ptr,
    locate_livery_group,
    locate_livery_group_any,
)
from fd6.inject.win_process import (
    MEM_IMAGE,
    MEM_MAPPED,
    MEM_PRIVATE,
    PAGE_EXECUTE_READ,
    PAGE_READWRITE,
    MemoryRegion,
)


class FakeProcess:
    def __init__(
        self,
        regions: list[MemoryRegion],
        memory: dict[int, bytes],
        denied_reads: set[tuple[int, int]] | None = None,
    ) -> None:
        self._regions = regions
        self._memory = memory
        self._denied_reads = denied_reads or set()
        self.reads: list[tuple[int, int]] = []

    def enumerate_regions(self) -> list[MemoryRegion]:
        return list(self._regions)

    def try_read(self, addr: int, size: int) -> bytes | None:
        self.reads.append((addr, size))
        if (addr, size) in self._denied_reads:
            return None
        for base, data in self._memory.items():
            offset = addr - base
            if 0 <= offset and offset + size <= len(data):
                return data[offset:offset + size]
        return None


def _region(base: int, data: bytes, mem_type: int = MEM_PRIVATE) -> MemoryRegion:
    protect = PAGE_EXECUTE_READ if mem_type == MEM_IMAGE else PAGE_READWRITE
    return MemoryRegion(base=base, size=len(data), protect=protect, type=mem_type)


def _valid_layer() -> bytes:
    data = bytearray(0x100)
    struct.pack_into('<2f', data, LAYER_POS_OFF, 1.0, 2.0)
    struct.pack_into('<2f', data, LAYER_SCALE_OFF, 1.0, 1.0)
    data[LAYER_COLOR_OFF:LAYER_COLOR_OFF + 4] = bytes([10, 20, 30, 255])
    data[LAYER_MASK_OFF] = 0
    data[LAYER_SHAPE_ID_OFF] = 102
    return bytes(data)


def _table(addrs: list[int]) -> bytes:
    return b''.join(struct.pack('<Q', addr) for addr in addrs)


def test_score_layer_uses_single_layer_window_read() -> None:
    layer_addr = 0x1000_0000
    proc = FakeProcess([], {layer_addr: _valid_layer()})

    assert _score_layer(proc, layer_addr) == 5
    assert proc.reads == [(layer_addr + LAYER_READ_START, LAYER_READ_SIZE)]


def test_score_layer_rejects_unaligned_layer_pointer_without_reading() -> None:
    layer_addr = 0x1000_0001
    proc = FakeProcess([], {layer_addr: _valid_layer()})

    assert _score_layer(proc, layer_addr) == 0
    assert proc.reads == []
    assert _is_aligned_user_ptr(layer_addr) is False


def test_score_layer_falls_back_to_field_reads_when_window_is_unreadable() -> None:
    layer_addr = 0x1000_0000
    denied = {(layer_addr + LAYER_READ_START, LAYER_READ_SIZE)}
    proc = FakeProcess([], {layer_addr: _valid_layer()}, denied_reads=denied)

    assert _score_layer(proc, layer_addr) == 5
    assert (layer_addr + LAYER_READ_START, LAYER_READ_SIZE) in proc.reads
    assert (layer_addr + LAYER_POS_OFF, 8) in proc.reads
    assert (layer_addr + LAYER_SHAPE_ID_OFF, 1) in proc.reads


def test_count_valid_layers_bulk_reads_layer_pointer_table() -> None:
    table_addr = 0x2000_0000
    layer_addrs = [0x2100_0000 + i * 0x1000 for i in range(4)]
    memory = {table_addr: _table(layer_addrs)}
    memory.update({addr: _valid_layer() for addr in layer_addrs})
    proc = FakeProcess([], memory)

    assert _count_valid_layers(proc, table_addr, len(layer_addrs)) == len(layer_addrs)
    assert (table_addr, len(layer_addrs) * 8) in proc.reads
    for i in range(len(layer_addrs)):
        assert (table_addr + i * 8, 8) not in proc.reads


def test_locate_livery_group_uses_scanned_region_for_table_pointer() -> None:
    layer_count = 4
    heap_base = 0x3000_0000
    group_addr = heap_base + 0x100
    table_addr = 0x3100_0000
    layer_addrs = [0x3200_0000 + i * 0x1000 for i in range(layer_count)]

    heap = bytearray(0x400)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    memory = {
        heap_base: bytes(heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)

    assert locate_livery_group(proc, layer_count) == (group_addr, table_addr)
    assert (heap_base, len(heap)) in proc.reads
    assert (group_addr + TABLE_OFF, 8) not in proc.reads


def test_locate_livery_group_skips_unaligned_count_hits_without_table_reads() -> None:
    layer_count = 4
    heap_base = 0x3000_0000
    unaligned_group = heap_base + 0x111
    heap = bytearray(0x400)
    struct.pack_into('<H', heap, unaligned_group - heap_base + COUNT_OFF, layer_count)
    proc = FakeProcess([_region(heap_base, bytes(heap))], {heap_base: bytes(heap)})

    assert locate_livery_group(proc, layer_count) is None
    assert (unaligned_group + TABLE_OFF, 8) not in proc.reads


def test_layer_count_hit_scan_checks_only_group_aligned_offsets() -> None:
    layer_count = 4
    heap_base = 0x3000_0000
    aligned_group = heap_base + 0x100
    unaligned_group = heap_base + 0x111
    heap = bytearray(0x400)
    struct.pack_into('<H', heap, aligned_group - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<H', heap, unaligned_group - heap_base + COUNT_OFF, layer_count)

    assert _iter_layer_count_hits(bytes(heap), heap_base, [layer_count]) == [
        (aligned_group - heap_base + COUNT_OFF, layer_count)
    ]


def test_layer_count_hit_scan_uses_native_fastcore_when_available(monkeypatch) -> None:
    calls = []

    def _fake_native(data: bytes, region_base: int, count_offset: int, layer_counts: list[int]):
        calls.append((data, region_base, count_offset, layer_counts))
        return [(0x5A, 4)]

    monkeypatch.setattr("fd6.inject.fh6_injector._native_find_livery_count_hits", _fake_native)

    assert _iter_layer_count_hits(b'\x00' * 0x100, 0x3000_0000, [4]) == [(0x5A, 4)]
    assert calls == [(b'\x00' * 0x100, 0x3000_0000, COUNT_OFF, [4])]


def test_locate_livery_group_scans_private_regions_before_mapped_regions() -> None:
    layer_count = 4
    private_base = 0x3300_0000
    mapped_base = 0x3400_0000
    group_addr = private_base + 0x100
    table_addr = 0x3500_0000
    layer_addrs = [0x3600_0000 + i * 0x1000 for i in range(layer_count)]

    private_heap = bytearray(0x400)
    struct.pack_into('<H', private_heap, group_addr - private_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', private_heap, group_addr - private_base + TABLE_OFF, table_addr)
    mapped_heap = b'\x00' * 0x1000
    memory = {
        private_base: bytes(private_heap),
        mapped_base: mapped_heap,
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    regions = [
        _region(mapped_base, mapped_heap, MEM_MAPPED),
        _region(private_base, bytes(private_heap)),
    ]
    proc = FakeProcess(regions, memory)
    progress: list[tuple[int, int, int]] = []

    assert locate_livery_group(proc, layer_count, progress_cb=lambda *args: progress.append(args)) == (
        group_addr,
        table_addr,
    )
    assert proc.reads[0] == (private_base, len(private_heap))
    assert (mapped_base, len(mapped_heap)) not in proc.reads
    assert progress[-1][1] == 2


def test_locate_livery_group_uses_mapped_regions_as_last_resort() -> None:
    layer_count = 4
    mapped_base = 0x3400_0000
    group_addr = mapped_base + 0x100
    table_addr = 0x3500_0000
    layer_addrs = [0x3600_0000 + i * 0x1000 for i in range(layer_count)]

    mapped_heap = bytearray(0x400)
    struct.pack_into('<H', mapped_heap, group_addr - mapped_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', mapped_heap, group_addr - mapped_base + TABLE_OFF, table_addr)
    memory = {
        mapped_base: bytes(mapped_heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([_region(mapped_base, bytes(mapped_heap), MEM_MAPPED)], memory)

    assert locate_livery_group(proc, layer_count) == (group_addr, table_addr)
    assert proc.reads[0] == (mapped_base, len(mapped_heap))


def test_livery_heap_regions_defer_huge_regions() -> None:
    small = _region(0x3700_0000, b'\x00' * 0x400)
    medium = _region(0x3800_0000, b'\x00' * 0x800)
    mapped = _region(0x3A00_0000, b'\x00' * 0x400, MEM_MAPPED)
    image = _region(0x3B00_0000, b'\x00' * 0x400, MEM_IMAGE)
    huge = MemoryRegion(
        base=0x3900_0000,
        size=128 * 1024 * 1024,
        protect=PAGE_READWRITE,
        type=MEM_PRIVATE,
    )

    assert [r.base for r in _livery_heap_regions([huge, mapped, image, medium, small])] == [
        small.base,
        medium.base,
        huge.base,
        mapped.base,
    ]


def test_livery_heap_regions_fast_mode_prioritizes_large_regions_before_small(monkeypatch) -> None:
    small_private = _region(0x3C00_0000, b'\x00' * 0x400)
    large_mapped = _region(0x3D00_0000, b'\x00' * 0x3000, MEM_MAPPED)
    large_private = MemoryRegion(
        base=0x3E00_0000,
        size=0x2000,
        protect=PAGE_READWRITE,
        type=MEM_PRIVATE,
    )
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_MIN_REGION_SIZE", 0x1000)

    assert [r.base for r in _livery_heap_regions(
        [large_private, small_private, large_mapped], fast_scan=True
    )] == [
        large_mapped.base,
        large_private.base,
        small_private.base,
    ]


def test_livery_heap_regions_fast_mode_prioritizes_observed_band_and_defers_fattest(monkeypatch) -> None:
    regions = [
        MemoryRegion(
            base=0x3F00_0000 + i * 0x10000,
            size=(20 - i) * 0x1000,
            protect=PAGE_READWRITE,
            type=MEM_PRIVATE,
        )
        for i in range(10)
    ]
    small = MemoryRegion(
        base=0x4000_0000,
        size=0x800,
        protect=PAGE_READWRITE,
        type=MEM_PRIVATE,
    )
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_MIN_REGION_SIZE", 0x1000)
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_PRIORITY_START_INDEX", 3)
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_PRIORITY_END_INDEX", 6)

    ordered = _livery_heap_regions(regions + [small], fast_scan=True)

    assert [r.base for r in ordered] == [
        regions[3].base,
        regions[4].base,
        regions[5].base,
        small.base,
        regions[6].base,
        regions[7].base,
        regions[8].base,
        regions[9].base,
        regions[0].base,
        regions[1].base,
        regions[2].base,
    ]


def test_iter_region_blocks_chunks_large_regions(monkeypatch) -> None:
    block_size = 0x100
    region_size = block_size * 3
    base = 0x3A00_0000
    data = bytes([i % 256 for i in range(region_size)])
    proc = FakeProcess([_region(base, data)], {base: data})
    region = MemoryRegion(base=base, size=region_size, protect=PAGE_READWRITE, type=MEM_PRIVATE)

    blocks = list(_iter_region_blocks(proc, region, block_size=block_size))

    assert [addr for addr, _data in blocks] == [base, base + block_size, base + block_size * 2]
    assert [len(block) for _addr, block in blocks] == [block_size, block_size, block_size]
    assert (base, region_size) not in proc.reads


def test_locate_livery_group_reads_large_region_in_blocks(monkeypatch) -> None:
    layer_count = 4
    block_size = 0x100
    heap_base = 0x3B00_0000
    group_addr = heap_base + 0x40
    table_addr = 0x3C00_0000
    layer_addrs = [0x3D00_0000 + i * 0x1000 for i in range(layer_count)]

    heap = bytearray(block_size * 3)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    memory = {
        heap_base: bytes(heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_SCAN_BLOCK_SIZE", block_size)

    assert locate_livery_group(proc, layer_count) == (group_addr, table_addr)
    assert (heap_base, len(heap)) not in proc.reads
    assert (heap_base, block_size) in proc.reads


def test_locate_livery_group_fast_mode_prioritizes_large_regions(monkeypatch) -> None:
    layer_count = 4
    small_base = 0x3E80_0000
    large_base = 0x3F00_0000
    group_addr = large_base + 0x100
    table_addr = 0x4000_0000
    layer_addrs = [0x4100_0000 + i * 0x1000 for i in range(layer_count)]

    small_heap = b'\x00' * 0x400
    large_heap = bytearray(0x2000)
    struct.pack_into('<H', large_heap, group_addr - large_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', large_heap, group_addr - large_base + TABLE_OFF, table_addr)
    memory = {
        small_base: small_heap,
        large_base: bytes(large_heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    regions = [
        _region(small_base, small_heap),
        MemoryRegion(base=large_base, size=len(large_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
    ]
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_MIN_REGION_SIZE", 0x1000)

    fast_proc = FakeProcess(regions, memory)
    assert locate_livery_group(fast_proc, layer_count, fast_scan=True) == (group_addr, table_addr)
    assert (small_base, len(small_heap)) not in fast_proc.reads
    assert (large_base, len(large_heap)) in fast_proc.reads

    full_proc = FakeProcess(regions, memory)
    assert locate_livery_group(full_proc, layer_count, fast_scan=False) == (group_addr, table_addr)


def test_locate_livery_group_fast_mode_keeps_small_regions_as_fallback(monkeypatch) -> None:
    layer_count = 4
    large_base = 0x4120_0000
    small_base = 0x4130_0000
    group_addr = small_base + 0x100
    table_addr = 0x4140_0000
    layer_addrs = [0x4150_0000 + i * 0x1000 for i in range(layer_count)]

    large_heap = b'\x00' * 0x2000
    small_heap = bytearray(0x400)
    struct.pack_into('<H', small_heap, group_addr - small_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', small_heap, group_addr - small_base + TABLE_OFF, table_addr)
    memory = {
        large_base: large_heap,
        small_base: bytes(small_heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    regions = [
        MemoryRegion(base=large_base, size=len(large_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
        MemoryRegion(base=small_base, size=len(small_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
    ]
    monkeypatch.setattr("fd6.inject.fh6_injector.LIVERY_FAST_MIN_REGION_SIZE", 0x1000)

    proc = FakeProcess(regions, memory)

    assert locate_livery_group(proc, layer_count, fast_scan=True) == (group_addr, table_addr)
    assert (large_base, len(large_heap)) in proc.reads
    assert (small_base, len(small_heap)) in proc.reads


def test_locate_livery_group_any_scans_region_once_for_multiple_counts() -> None:
    layer_count = 8
    heap_base = 0x3700_0000
    group_addr = heap_base + 0x100
    table_addr = 0x3800_0000
    layer_addrs = [0x3900_0000 + i * 0x1000 for i in range(layer_count)]

    heap = bytearray(0x400)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    memory = {
        heap_base: bytes(heap),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)

    assert locate_livery_group_any(proc, [4, layer_count]) == (group_addr, table_addr, layer_count)
    assert proc.reads.count((heap_base, len(heap))) == 1
    assert (group_addr + TABLE_OFF, 8) not in proc.reads


def test_locate_livery_group_any_keeps_requested_count_priority() -> None:
    preferred_count = 4
    fallback_count = 8
    heap_base = 0x3A00_0000
    fallback_group = heap_base + 0x100
    preferred_group = heap_base + 0x200
    fallback_table = 0x3B00_0000
    preferred_table = 0x3C00_0000
    fallback_layers = [0x3D00_0000 + i * 0x1000 for i in range(fallback_count)]
    preferred_layers = [0x3E00_0000 + i * 0x1000 for i in range(preferred_count)]

    heap = bytearray(0x500)
    struct.pack_into('<H', heap, fallback_group - heap_base + COUNT_OFF, fallback_count)
    struct.pack_into('<Q', heap, fallback_group - heap_base + TABLE_OFF, fallback_table)
    struct.pack_into('<H', heap, preferred_group - heap_base + COUNT_OFF, preferred_count)
    struct.pack_into('<Q', heap, preferred_group - heap_base + TABLE_OFF, preferred_table)
    memory = {
        heap_base: bytes(heap),
        fallback_table: _table(fallback_layers),
        preferred_table: _table(preferred_layers),
        **{addr: _valid_layer() for addr in fallback_layers + preferred_layers},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)

    assert locate_livery_group_any(proc, [preferred_count, fallback_count]) == (
        preferred_group,
        preferred_table,
        preferred_count,
    )
    assert proc.reads.count((heap_base, len(heap))) == 1


def test_locate_livery_group_accepts_single_strict_sample_candidate_below_full_threshold() -> None:
    layer_count = 20
    heap_base = 0x3F00_0000
    group_addr = heap_base + 0x100
    table_addr = 0x4000_0000
    valid_layer_addrs = [0x4100_0000 + i * 0x1000 for i in range(16)]

    heap = bytearray(0x400)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    table = _table(valid_layer_addrs + [0] * (layer_count - len(valid_layer_addrs)))
    memory = {
        heap_base: bytes(heap),
        table_addr: table,
        **{addr: _valid_layer() for addr in valid_layer_addrs},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)

    assert locate_livery_group(proc, layer_count) == (group_addr, table_addr)


def test_locate_livery_group_rejects_multiple_weak_strict_sample_candidates() -> None:
    layer_count = 20
    heap_base = 0x4200_0000
    first_group = heap_base + 0x100
    second_group = heap_base + 0x200
    first_table = 0x4300_0000
    second_table = 0x4400_0000
    first_layers = [0x4500_0000 + i * 0x1000 for i in range(16)]
    second_layers = [0x4600_0000 + i * 0x1000 for i in range(16)]

    heap = bytearray(0x400)
    struct.pack_into('<H', heap, first_group - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, first_group - heap_base + TABLE_OFF, first_table)
    struct.pack_into('<H', heap, second_group - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, second_group - heap_base + TABLE_OFF, second_table)
    memory = {
        heap_base: bytes(heap),
        first_table: _table(first_layers + [0] * (layer_count - len(first_layers))),
        second_table: _table(second_layers + [0] * (layer_count - len(second_layers))),
        **{addr: _valid_layer() for addr in first_layers + second_layers},
    }
    proc = FakeProcess([_region(heap_base, bytes(heap))], memory)

    assert locate_livery_group(proc, layer_count) is None


def test_rtti_vtable_scan_reads_image_region_once() -> None:
    module_base = 0x1400_0000
    class_name = b'.?AVCLiveryGroup@@'
    col_addr = module_base + 0x500
    image = bytearray(0x1000)
    image[0x300:0x300 + len(class_name)] = class_name
    image[0x500] = 1
    struct.pack_into('<I', image, 0x50C, 0x2F0)
    struct.pack_into('<Q', image, 0x700, col_addr)
    proc = FakeProcess([_region(module_base, bytes(image), MEM_IMAGE)], {module_base: bytes(image)})

    assert rtti_locator._find_clivery_group_vtables(proc, module_base, class_name) == [
        module_base + 0x708
    ]
    assert proc.reads == [(module_base, len(image))]


def test_rtti_heap_scan_uses_scanned_region_for_count_and_table(monkeypatch) -> None:
    layer_count = 4
    heap_base = 0x4000_0000
    group_addr = heap_base + 0x80
    table_addr = 0x4100_0000
    vtable = 0x1400_0708
    heap = bytearray(0x300)
    struct.pack_into('<Q', heap, group_addr - heap_base, vtable)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    proc = FakeProcess([_region(heap_base, bytes(heap))], {heap_base: bytes(heap)})
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)
    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', lambda *args, **kwargs: [vtable])

    assert rtti_locator.find_livery_group_candidates(proc, 1234, profile, layer_count) == [
        (group_addr, table_addr)
    ]
    assert (heap_base, len(heap)) in proc.reads
    assert (group_addr + COUNT_OFF, 4) not in proc.reads
    assert (group_addr + TABLE_OFF, 8) not in proc.reads


def test_rtti_heap_scan_uses_one_pass_for_multiple_vtables(monkeypatch) -> None:
    layer_count = 4
    heap_base = 0x4200_0000
    group_addr = heap_base + 0x80
    table_addr = 0x4300_0000
    vtables = [0x1400_0708, 0x1400_0808]
    heap = bytearray(0x300)
    struct.pack_into('<Q', heap, group_addr - heap_base, vtables[1])
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    proc = FakeProcess([_region(heap_base, bytes(heap))], {heap_base: bytes(heap)})
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)
    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', lambda *args, **kwargs: vtables)

    assert rtti_locator.find_livery_group_candidates(proc, 1234, profile, layer_count) == [
        (group_addr, table_addr)
    ]
    assert proc.reads == [(heap_base, len(heap))]


def test_rtti_heap_scan_reads_large_region_in_blocks(monkeypatch) -> None:
    layer_count = 4
    block_size = 0x100
    heap_base = 0x4250_0000
    group_addr = heap_base + 0x80
    table_addr = 0x4350_0000
    vtable = 0x1400_0708
    heap = bytearray(block_size * 3)
    struct.pack_into('<Q', heap, group_addr - heap_base, vtable)
    struct.pack_into('<H', heap, group_addr - heap_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', heap, group_addr - heap_base + TABLE_OFF, table_addr)
    proc = FakeProcess([_region(heap_base, bytes(heap))], {heap_base: bytes(heap)})
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)
    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', lambda *args, **kwargs: [vtable])
    monkeypatch.setattr(rtti_locator, 'RTTI_SCAN_BLOCK_SIZE', block_size)

    assert rtti_locator.find_livery_group_candidates(proc, 1234, profile, layer_count) == [
        (group_addr, table_addr)
    ]
    assert (heap_base, len(heap)) not in proc.reads
    assert (heap_base, block_size) in proc.reads


def test_rtti_fast_scan_prioritizes_large_regions(monkeypatch) -> None:
    layer_count = 4
    small_base = 0x4370_0000
    mapped_base = 0x4380_0000
    mapped_group = mapped_base + 0x80
    mapped_table = 0x4390_0000
    vtable = 0x1400_0708
    small_heap = bytearray(0x400)
    mapped_heap = bytearray(0x1000)
    struct.pack_into('<Q', mapped_heap, mapped_group - mapped_base, vtable)
    struct.pack_into('<H', mapped_heap, mapped_group - mapped_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', mapped_heap, mapped_group - mapped_base + TABLE_OFF, mapped_table)
    proc = FakeProcess(
        [
            MemoryRegion(base=small_base, size=len(small_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
            _region(mapped_base, bytes(mapped_heap), MEM_MAPPED),
        ],
        {
            small_base: bytes(small_heap),
            mapped_base: bytes(mapped_heap),
        },
    )
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)
    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', lambda *args, **kwargs: [vtable])
    monkeypatch.setattr(rtti_locator, 'RTTI_FAST_MIN_REGION_SIZE', 0x800)

    assert rtti_locator.find_livery_group_candidates(
        proc, 1234, profile, layer_count, fast_scan=True
    ) == [(mapped_group, mapped_table)]
    assert (mapped_base, len(mapped_heap)) in proc.reads
    assert (small_base, len(small_heap)) in proc.reads


def test_rtti_fast_scan_keeps_small_regions_as_fallback(monkeypatch) -> None:
    layer_count = 4
    large_base = 0x4460_0000
    small_base = 0x4470_0000
    group_addr = small_base + 0x80
    table_addr = 0x4480_0000
    vtable = 0x1400_0708
    large_heap = b'\x00' * 0x2000
    small_heap = bytearray(0x400)
    struct.pack_into('<Q', small_heap, group_addr - small_base, vtable)
    struct.pack_into('<H', small_heap, group_addr - small_base + COUNT_OFF, layer_count)
    struct.pack_into('<Q', small_heap, group_addr - small_base + TABLE_OFF, table_addr)
    proc = FakeProcess(
        [
            MemoryRegion(base=large_base, size=len(large_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
            MemoryRegion(base=small_base, size=len(small_heap), protect=PAGE_READWRITE, type=MEM_PRIVATE),
        ],
        {
            large_base: large_heap,
            small_base: bytes(small_heap),
        },
    )
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)
    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', lambda *args, **kwargs: [vtable])
    monkeypatch.setattr(rtti_locator, 'RTTI_FAST_MIN_REGION_SIZE', 0x1000)

    assert rtti_locator.find_livery_group_candidates(
        proc, 1234, profile, layer_count, fast_scan=True
    ) == [(group_addr, table_addr)]
    assert (large_base, len(large_heap)) in proc.reads
    assert (small_base, len(small_heap)) in proc.reads


def test_rtti_fast_scan_prioritizes_observed_band_and_defers_fattest(monkeypatch) -> None:
    regions = [
        MemoryRegion(
            base=0x43A0_0000 + i * 0x10000,
            size=(20 - i) * 0x1000,
            protect=PAGE_READWRITE,
            type=MEM_PRIVATE,
        )
        for i in range(10)
    ]
    small = MemoryRegion(
        base=0x4450_0000,
        size=0x800,
        protect=PAGE_READWRITE,
        type=MEM_PRIVATE,
    )
    monkeypatch.setattr(rtti_locator, 'RTTI_FAST_MIN_REGION_SIZE', 0x1000)
    monkeypatch.setattr(rtti_locator, 'RTTI_FAST_PRIORITY_START_INDEX', 3)
    monkeypatch.setattr(rtti_locator, 'RTTI_FAST_PRIORITY_END_INDEX', 6)

    proc = FakeProcess(regions + [small], {})
    ordered = rtti_locator._heap_regions(proc, fast_scan=True)

    assert [r.base for r in ordered] == [
        regions[3].base,
        regions[4].base,
        regions[5].base,
        small.base,
        regions[6].base,
        regions[7].base,
        regions[8].base,
        regions[9].base,
        regions[0].base,
        regions[1].base,
        regions[2].base,
    ]


def test_rtti_heap_scan_matches_multiple_counts_in_one_pass(monkeypatch) -> None:
    preferred_count = 4
    fallback_count = 8
    heap_base = 0x4400_0000
    preferred_group = heap_base + 0x80
    fallback_group = heap_base + 0x180
    preferred_table = 0x4500_0000
    fallback_table = 0x4600_0000
    vtable = 0x1400_0708
    heap = bytearray(0x300)
    struct.pack_into('<Q', heap, preferred_group - heap_base, vtable)
    struct.pack_into('<H', heap, preferred_group - heap_base + COUNT_OFF, preferred_count)
    struct.pack_into('<Q', heap, preferred_group - heap_base + TABLE_OFF, preferred_table)
    struct.pack_into('<Q', heap, fallback_group - heap_base, vtable)
    struct.pack_into('<H', heap, fallback_group - heap_base + COUNT_OFF, fallback_count)
    struct.pack_into('<Q', heap, fallback_group - heap_base + TABLE_OFF, fallback_table)
    proc = FakeProcess([_region(heap_base, bytes(heap))], {heap_base: bytes(heap)})
    profile = SimpleNamespace(
        rtti_class_name=b'.?AVCLiveryGroup@@',
        livery_count_offset=COUNT_OFF,
        layer_table_offset=TABLE_OFF,
    )
    vtable_calls = []
    monkeypatch.setattr(rtti_locator, '_get_main_module_base', lambda _pid: 0x1400_0000)

    def _fake_vtables(*args, **kwargs):
        vtable_calls.append((args, kwargs))
        return [vtable]

    monkeypatch.setattr(rtti_locator, '_find_clivery_group_vtables', _fake_vtables)

    assert rtti_locator.find_livery_group_candidates_any(
        proc, 1234, profile, [preferred_count, fallback_count]
    ) == [
        (preferred_group, preferred_table, preferred_count),
        (fallback_group, fallback_table, fallback_count),
    ]
    assert len(vtable_calls) == 1
    assert proc.reads == [(heap_base, len(heap))]


def test_injector_rtti_fallback_scans_all_counts_once_and_preserves_priority(monkeypatch) -> None:
    preferred_count = 4
    fallback_count = 8
    preferred_group = 0x4700_0000
    fallback_group = 0x4800_0000
    preferred_table = 0x4900_0000
    fallback_table = 0x4A00_0000
    preferred_layers = [0x4B00_0000 + i * 0x1000 for i in range(preferred_count)]
    fallback_layers = [0x4C00_0000 + i * 0x1000 for i in range(fallback_count)]
    memory = {
        preferred_table: _table(preferred_layers),
        fallback_table: _table(fallback_layers),
        **{addr: _valid_layer() for addr in preferred_layers + fallback_layers},
    }
    proc = FakeProcess([], memory)
    injector = FH6Injector(pid=1234, profile=SimpleNamespace())
    injector._proc = proc
    calls = []

    def _fake_rtti_any(
        proc_arg, pid, profile, counts, progress_cb=None, accept_cb=None,
        status_cb=None, fast_scan=False,
    ):
        calls.append((proc_arg, pid, profile, counts))
        candidates = [
            (fallback_group, fallback_table, fallback_count),
            (preferred_group, preferred_table, preferred_count),
        ]
        for candidate in candidates:
            if accept_cb is not None and accept_cb(*candidate):
                return [candidate]
        return candidates

    monkeypatch.setattr("fd6.inject.fh6_injector.rtti_find_candidates_any", _fake_rtti_any)

    assert injector._try_rtti_locate_any([preferred_count, fallback_count]) == (
        preferred_group,
        preferred_table,
        preferred_count,
    )
    assert len(calls) == 1
    assert calls[0][3] == [preferred_count, fallback_count]


def test_injector_accepts_single_rtti_candidate_for_fallback_count(monkeypatch) -> None:
    preferred_count = 4
    fallback_count = 500
    fallback_group = 0x4C80_0000
    fallback_table = 0x4C90_0000
    valid_layers = [0x4CA0_0000 + i * 0x1000 for i in range(16)]
    memory = {
        fallback_table: _table(valid_layers + [0] * (fallback_count - len(valid_layers))),
        **{addr: _valid_layer() for addr in valid_layers},
    }
    proc = FakeProcess([], memory)
    injector = FH6Injector(pid=1234, profile=SimpleNamespace())
    injector._proc = proc

    def _fake_rtti_any(
        proc_arg, pid, profile, counts, progress_cb=None, accept_cb=None,
        status_cb=None, fast_scan=False,
    ):
        assert counts == [preferred_count, fallback_count]
        return [(fallback_group, fallback_table, fallback_count)]

    monkeypatch.setattr("fd6.inject.fh6_injector.rtti_find_candidates_any", _fake_rtti_any)

    assert injector._try_rtti_locate_any([preferred_count, fallback_count]) == (
        fallback_group,
        fallback_table,
        fallback_count,
    )


def test_injector_reuses_valid_cached_group_before_scanning(monkeypatch) -> None:
    layer_count = 4
    pid = 1234
    profile = SimpleNamespace(key="fh6")
    group_addr = 0x4D00_0000
    table_addr = 0x4E00_0000
    layer_addrs = [0x4F00_0000 + i * 0x1000 for i in range(layer_count)]
    group = bytearray(0x100)
    struct.pack_into('<H', group, COUNT_OFF, layer_count)
    struct.pack_into('<Q', group, TABLE_OFF, table_addr)
    memory = {
        group_addr: bytes(group),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([], memory)
    injector = FH6Injector(pid=pid, profile=profile)
    injector._proc = proc
    _LIVERY_GROUP_CACHE.clear()
    _LIVERY_GROUP_CACHE[(pid, profile.key)] = (group_addr, table_addr, layer_count)
    monkeypatch.setattr(
        "fd6.inject.fh6_injector.locate_livery_group_any",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scan should not run")),
    )

    handle = injector.find_active_vinyl_group(layer_count=layer_count)

    assert handle.base_addr == group_addr
    assert handle.shape_array_addr == table_addr
    assert handle.layer_count == layer_count
    assert (group_addr + COUNT_OFF, 2) in proc.reads
    _LIVERY_GROUP_CACHE.clear()


def test_injector_reuses_cached_group_when_template_is_larger_than_request(monkeypatch) -> None:
    requested_count = 100
    cached_count = 500
    pid = 1234
    profile = SimpleNamespace(key="fh6")
    group_addr = 0x5010_0000
    table_addr = 0x5020_0000
    layer_addrs = [0x5030_0000 + i * 0x1000 for i in range(cached_count)]
    group = bytearray(0x100)
    struct.pack_into('<H', group, COUNT_OFF, cached_count)
    struct.pack_into('<Q', group, TABLE_OFF, table_addr)
    memory = {
        group_addr: bytes(group),
        table_addr: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([], memory)
    injector = FH6Injector(pid=pid, profile=profile)
    injector._proc = proc
    _LIVERY_GROUP_CACHE.clear()
    _LIVERY_GROUP_CACHE[(pid, profile.key)] = (group_addr, table_addr, cached_count)
    monkeypatch.setattr(
        "fd6.inject.fh6_injector.locate_livery_group_any",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scan should not run")),
    )

    handle = injector.find_active_vinyl_group(layer_count=requested_count)

    assert handle.base_addr == group_addr
    assert handle.shape_array_addr == table_addr
    assert handle.layer_count == cached_count
    _LIVERY_GROUP_CACHE.clear()


def test_injector_ignores_cache_when_preferred_count_differs(monkeypatch) -> None:
    preferred_count = 4
    cached_count = 8
    pid = 1234
    profile = SimpleNamespace(key="fh6")
    fresh_group = 0x5100_0000
    fresh_table = 0x5200_0000
    layer_addrs = [0x5300_0000 + i * 0x1000 for i in range(preferred_count)]
    memory = {
        fresh_table: _table(layer_addrs),
        **{addr: _valid_layer() for addr in layer_addrs},
    }
    proc = FakeProcess([], memory)
    injector = FH6Injector(pid=pid, profile=profile)
    injector._proc = proc
    _LIVERY_GROUP_CACHE.clear()
    _LIVERY_GROUP_CACHE[(pid, profile.key)] = (0x5400_0000, 0x5500_0000, cached_count)
    monkeypatch.setattr(
        "fd6.inject.fh6_injector.locate_livery_group_any",
        lambda *args, **kwargs: (fresh_group, fresh_table, preferred_count),
    )

    handle = injector.find_active_vinyl_group(layer_count=preferred_count)

    assert handle.base_addr == fresh_group
    assert handle.shape_array_addr == fresh_table
    assert handle.layer_count == preferred_count
    _LIVERY_GROUP_CACHE.clear()
