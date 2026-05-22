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
    _count_valid_layers,
    _score_layer,
    locate_livery_group,
)
from fd6.inject.win_process import (
    MEM_IMAGE,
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
