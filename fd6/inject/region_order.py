from __future__ import annotations

from typing import TypeVar


T = TypeVar("T")


def split_priority_band(
    regions: list[T],
    start_index: int,
    end_index: int,
) -> tuple[list[T], list[T], list[T]]:
    if start_index <= 0 or end_index <= start_index or len(regions) <= start_index:
        return regions, [], []
    end_index = min(end_index, len(regions))
    return regions[start_index:end_index], regions[:start_index], regions[end_index:]


def prioritize_region_band(regions: list[T], start_index: int, end_index: int) -> list[T]:
    priority, before, after = split_priority_band(regions, start_index, end_index)
    return priority + before + after
