"""Sorting workloads (Merge Sort and Quick Sort) for memory trace generation."""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def run_merge_sort(
    size: int = 50_000,
    element_size: int = 8,
    seed: int = 42,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute bottom-up Merge Sort on an array and record memory accesses."""
    if size <= 0:
        raise ValueError(f"Array size must be positive, got {size}.")
    if element_size not in (4, 8):
        raise ValueError("element_size must be 4 or 8 bytes.")

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, size * 10, size=size, dtype=np.int64).tolist()
    temp: List[int] = [0] * size

    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_arr = gen.allocate_region("Sort_Array", size, element_size)
    base_tmp = gen.allocate_region("Temp_Buffer", size, element_size)

    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    width = 1
    while width < size:
        for left in range(0, size, 2 * width):
            mid = min(left + width, size)
            right = min(left + 2 * width, size)

            i = left
            j = mid
            k = left

            while i < mid and j < right:
                record_read(addr_fn(base_arr, i, element_size))
                record_read(addr_fn(base_arr, j, element_size))
                if arr[i] <= arr[j]:
                    temp[k] = arr[i]
                    i += 1
                else:
                    temp[k] = arr[j]
                    j += 1
                record_write(addr_fn(base_tmp, k, element_size))
                k += 1

            while i < mid:
                record_read(addr_fn(base_arr, i, element_size))
                temp[k] = arr[i]
                record_write(addr_fn(base_tmp, k, element_size))
                i += 1
                k += 1

            while j < right:
                record_read(addr_fn(base_arr, j, element_size))
                temp[k] = arr[j]
                record_write(addr_fn(base_tmp, k, element_size))
                j += 1
                k += 1

            for idx in range(left, right):
                record_read(addr_fn(base_tmp, idx, element_size))
                arr[idx] = temp[idx]
                record_write(addr_fn(base_arr, idx, element_size))

        width *= 2

    if any(arr[i] > arr[i + 1] for i in range(size - 1)):
        raise RuntimeError("Merge Sort output verification failed.")

    return gen.build_trace(
        workload_name="Sorting (Merge Sort)",
        input_size=f"{size} elements",
    )


def run_quick_sort(
    size: int = 50_000,
    element_size: int = 8,
    seed: int = 42,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute iterative in-place Quick Sort on an array and record accesses."""
    if size <= 0:
        raise ValueError(f"Array size must be positive, got {size}.")
    if element_size not in (4, 8):
        raise ValueError("element_size must be 4 or 8 bytes.")

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, size * 10, size=size, dtype=np.int64).tolist()

    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_arr = gen.allocate_region("Sort_Array", size, element_size)

    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    if size > 1:
        stack = [(0, size - 1)]
        while stack:
            lo, hi = stack.pop()
            if lo >= hi:
                continue

            mid = (lo + hi) // 2
            record_read(addr_fn(base_arr, mid, element_size))
            pivot = arr[mid]

            i = lo
            j = hi
            while i <= j:
                while True:
                    record_read(addr_fn(base_arr, i, element_size))
                    if arr[i] < pivot:
                        i += 1
                    else:
                        break
                while True:
                    record_read(addr_fn(base_arr, j, element_size))
                    if arr[j] > pivot:
                        j -= 1
                    else:
                        break
                if i <= j:
                    if i != j:
                        record_write(addr_fn(base_arr, i, element_size))
                        record_write(addr_fn(base_arr, j, element_size))
                        arr[i], arr[j] = arr[j], arr[i]
                    i += 1
                    j -= 1

            if lo < j:
                stack.append((lo, j))
            if i < hi:
                stack.append((i, hi))

    if any(arr[i] > arr[i + 1] for i in range(size - 1)):
        raise RuntimeError("Quick Sort output verification failed.")

    return gen.build_trace(
        workload_name="Sorting (Quick Sort)",
        input_size=f"{size} elements",
    )
