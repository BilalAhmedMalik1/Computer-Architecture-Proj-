"""2D Image processing (3x3 convolution / box filter) workload generator."""

from __future__ import annotations

from typing import Optional
import numpy as np

from trace_generator.generator import MemoryTrace, TraceGenerator


def run_image_2d_filter(
    size: int = 2560,
    element_size: int = 4,
    max_pixels: int = 16_384,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute a 2D 3x3 box-filter convolution over a row-major image.

    Allocates the full ``size x size`` simulated virtual address regions for both
    ``Input_Image`` and ``Output_Image`` so row-stride cache behavior matches the
    real image dimensions (e.g., 2560x2560, 3200x3200, 3840x3840, 5120x5120).

    For small images where ``(size - 2)^2 <= max_pixels``, every interior pixel
    is processed and verified against a NumPy reference convolution. For larger
    images, a contiguous row-major window of up to ``max_pixels`` interior pixels
    starting near the image center is executed and traced using the true full-width
    row stride ``size``.
    """
    if size < 3:
        raise ValueError(f"Image dimension must be at least 3, got {size}.")
    if element_size not in (1, 4, 8):
        raise ValueError("element_size must be 1, 4, or 8 bytes.")
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive.")

    num_elements = size * size
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_in = gen.allocate_region("Input_Image", num_elements, element_size)
    base_out = gen.allocate_region("Output_Image", num_elements, element_size)
    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    total_interior = (size - 2) * (size - 2)
    is_windowed = total_interior > max_pixels

    if not is_windowed:
        rng = np.random.default_rng(42)
        img_in = rng.integers(0, 256, size=(size, size), dtype=np.int32)
        img_out = np.zeros((size, size), dtype=np.float64)

        for r in range(1, size - 1):
            row_prev = (r - 1) * size
            row_curr = r * size
            row_next = (r + 1) * size
            for c in range(1, size - 1):
                acc = 0
                for ro, dr in ((row_prev, -1), (row_curr, 0), (row_next, 1)):
                    rr = r + dr
                    for dc in (-1, 0, 1):
                        record_read(addr_fn(base_in, ro + c + dc, element_size))
                        acc += int(img_in[rr, c + dc])
                img_out[r, c] = acc / 9.0
                record_write(addr_fn(base_out, row_curr + c, element_size))

        # Verify against vectorized 3x3 average
        expected = (
            img_in[:-2, :-2] + img_in[:-2, 1:-1] + img_in[:-2, 2:]
            + img_in[1:-1, :-2] + img_in[1:-1, 1:-1] + img_in[1:-1, 2:]
            + img_in[2:, :-2] + img_in[2:, 1:-1] + img_in[2:, 2:]
        ) / 9.0
        if not np.allclose(img_out[1:-1, 1:-1], expected):
            raise RuntimeError("Image 2D 3x3 box filter verification failed.")

        input_label = f"{size}x{size}"
    else:
        # Process a representative contiguous window of rows centered vertically
        interior_cols = size - 2
        win_cols = min(interior_cols, 128)
        win_rows = max(1, max_pixels // win_cols)
        start_r = max(1, (size - win_rows) // 2)
        end_r = min(size - 1, start_r + win_rows)
        start_c = max(1, (size - win_cols) // 2)
        end_c = min(size - 1, start_c + win_cols)

        rng = np.random.default_rng(42)
        patch_h = (end_r - start_r) + 2
        patch_w = (end_c - start_c) + 2
        patch_in = rng.integers(0, 256, size=(patch_h, patch_w), dtype=np.int32)
        patch_out = np.zeros((end_r - start_r, end_c - start_c), dtype=np.float64)

        for pr_idx, r in enumerate(range(start_r, end_r)):
            row_prev = (r - 1) * size
            row_curr = r * size
            row_next = (r + 1) * size
            for pc_idx, c in enumerate(range(start_c, end_c)):
                acc = 0
                for ro, pdr in ((row_prev, 0), (row_curr, 1), (row_next, 2)):
                    for dc, pdc in ((-1, 0), (0, 1), (1, 2)):
                        record_read(addr_fn(base_in, ro + c + dc, element_size))
                        acc += int(patch_in[pr_idx + pdr, pc_idx + pdc])
                patch_out[pr_idx, pc_idx] = acc / 9.0
                record_write(addr_fn(base_out, row_curr + c, element_size))

        traced_pixels = (end_r - start_r) * (end_c - start_c)
        input_label = f"{size}x{size} ({traced_pixels:,}-pixel window)"

    return gen.build_trace(
        workload_name="Image 2D Convolution (3x3)",
        input_size=input_label,
    )
