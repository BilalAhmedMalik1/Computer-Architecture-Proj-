"""Matrix multiplication workloads (IJK and IKJ loop orders) using NumPy."""

from __future__ import annotations

from typing import Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def _execute_matrix_multiply(
    size: int,
    order: str,
    trace_gen: Optional[TraceGenerator] = None,
    max_exact_size: int = 128,
    tile_size: int = 32,
) -> MemoryTrace:
    """Multiply two size×size row-major NumPy matrices and record memory accesses.

    Records reads from matrices A and B, and writes to matrix C.

    For ``size <= max_exact_size``, executes the full matrix multiplication and
    verifies against ``mat_a @ mat_b``. For larger custom dimensions (e.g.,
    2560×2560, 3200×3200, 3840×3840, 5120×5120), allocates the full ``size×size``
    virtual address regions so row-stride cache conflicts match the real matrix
    width, and executes/traces a representative ``tile_size×tile_size`` block.
    """
    if size <= 0:
        raise ValueError(f"Matrix dimension must be positive, got {size}.")

    elem_size = 8  # bytes for float64
    num_elements = size * size

    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_a = gen.allocate_region("Matrix_A", num_elements, elem_size)
    base_b = gen.allocate_region("Matrix_B", num_elements, elem_size)
    base_c = gen.allocate_region("Matrix_C", num_elements, elem_size)

    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    if size <= max_exact_size:
        rng = np.random.default_rng(42)
        mat_a = rng.uniform(0.0, 10.0, size=(size, size)).astype(np.float64)
        mat_b = rng.uniform(0.0, 10.0, size=(size, size)).astype(np.float64)
        mat_c = np.zeros((size, size), dtype=np.float64)

        if order == "IJK":
            for i in range(size):
                row_offset = i * size
                for j in range(size):
                    acc = 0.0
                    c_idx = row_offset + j
                    c_addr = addr_fn(base_c, c_idx, elem_size)
                    for k in range(size):
                        a_addr = addr_fn(base_a, row_offset + k, elem_size)
                        b_addr = addr_fn(base_b, k * size + j, elem_size)
                        record_read(a_addr)
                        record_read(b_addr)
                        acc += float(mat_a[i, k] * mat_b[k, j])
                    mat_c[i, j] = acc
                    record_write(c_addr)
        elif order == "IKJ":
            for i in range(size):
                row_offset = i * size
                for k in range(size):
                    a_val = float(mat_a[i, k])
                    a_addr = addr_fn(base_a, row_offset + k, elem_size)
                    k_row_offset = k * size
                    record_read(a_addr)  # A[i][k] is loaded once, then kept in a register
                    for j in range(size):
                        b_addr = addr_fn(base_b, k_row_offset + j, elem_size)
                        c_addr = addr_fn(base_c, row_offset + j, elem_size)
                        record_read(b_addr)
                        record_read(c_addr)
                        mat_c[i, j] += a_val * float(mat_b[k, j])
                        record_write(c_addr)
        else:
            raise ValueError(f"Unsupported matrix loop order: {order}")

        # Verify actual computation accuracy against NumPy BLAS matmul
        if not np.allclose(mat_c, mat_a @ mat_b):
            raise RuntimeError("Matrix multiplication result verification failed.")

        input_label = f"{size}x{size}"
    else:
        t = min(tile_size, size)
        rng = np.random.default_rng(42)
        tile_a = rng.uniform(0.0, 10.0, size=(t, t)).astype(np.float64)
        tile_b = rng.uniform(0.0, 10.0, size=(t, t)).astype(np.float64)
        tile_c = np.zeros((t, t), dtype=np.float64)

        if order == "IJK":
            for i in range(t):
                row_offset = i * size
                for j in range(t):
                    acc = 0.0
                    c_addr = addr_fn(base_c, row_offset + j, elem_size)
                    for k in range(t):
                        a_addr = addr_fn(base_a, row_offset + k, elem_size)
                        b_addr = addr_fn(base_b, k * size + j, elem_size)
                        record_read(a_addr)
                        record_read(b_addr)
                        acc += float(tile_a[i, k] * tile_b[k, j])
                    tile_c[i, j] = acc
                    record_write(c_addr)
        elif order == "IKJ":
            for i in range(t):
                row_offset = i * size
                for k in range(t):
                    a_val = float(tile_a[i, k])
                    a_addr = addr_fn(base_a, row_offset + k, elem_size)
                    k_row_offset = k * size
                    record_read(a_addr)
                    for j in range(t):
                        b_addr = addr_fn(base_b, k_row_offset + j, elem_size)
                        c_addr = addr_fn(base_c, row_offset + j, elem_size)
                        record_read(b_addr)
                        record_read(c_addr)
                        tile_c[i, j] += a_val * float(tile_b[k, j])
                        record_write(c_addr)
        else:
            raise ValueError(f"Unsupported matrix loop order: {order}")

        if not np.allclose(tile_c, tile_a @ tile_b):
            raise RuntimeError("Matrix tile multiplication verification failed.")

        input_label = f"{size}x{size} ({t}x{t} tiled window)"

    return gen.build_trace(
        workload_name=f"Matrix Multiplication ({order})",
        input_size=input_label,
    )


def run_matrix_ijk(
    size: int = 32,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute IJK matrix multiplication and return its memory trace."""
    return _execute_matrix_multiply(size=size, order="IJK", trace_gen=trace_gen)


def run_matrix_ikj(
    size: int = 32,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute IKJ matrix multiplication and return its memory trace."""
    return _execute_matrix_multiply(size=size, order="IKJ", trace_gen=trace_gen)
