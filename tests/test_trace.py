"""Unit tests for workload execution and memory trace generation."""

from pathlib import Path

from trace_generator.generator import TraceGenerator
from workloads.array import run_array_traversal
from workloads.graph import run_graph_bfs, run_graph_dfs
from workloads.image_2d import run_image_2d_filter
from workloads.linked_list import run_linked_list_traversal
from workloads.matrix import run_matrix_ijk, run_matrix_ikj
from workloads.search import run_binary_search, run_linear_search
from workloads.sorting import run_merge_sort, run_quick_sort


def test_address_calculation_and_non_overlapping_regions() -> None:
    gen = TraceGenerator(base_start=0x10000000)
    base_a = gen.allocate_region("A", 100, 8)
    base_b = gen.allocate_region("B", 100, 8)
    assert base_a == 0x10000000
    assert base_b >= base_a + 100 * 8
    assert gen.element_address(base_a, 5, 8) == base_a + 40


def test_matrix_ijk_and_ikj_traces() -> None:
    trace_ijk = run_matrix_ijk(size=8)
    trace_ikj = run_matrix_ikj(size=8)

    # For N=8, inner loop executes 8^3 = 512 iterations with 3 accesses each = 1536
    assert trace_ijk.total_accesses == 2 * 8**3 + 8**2
    assert trace_ikj.total_accesses == 3 * 8**3 + 8**2
    assert trace_ijk.workload_name == "Matrix Multiplication (IJK)"
    assert trace_ikj.workload_name == "Matrix Multiplication (IKJ)"
    assert any(op == "W" for op, _ in trace_ijk.accesses)
    assert any(op == "R" for op, _ in trace_ijk.accesses)


def test_array_vs_linked_list_address_patterns() -> None:
    arr_trace = run_array_traversal(size=200, element_size=8)
    ll_trace = run_linked_list_traversal(size=200, node_size=32)

    assert arr_trace.total_accesses == 200
    assert ll_trace.total_accesses == 200

    # Array addresses are strictly contiguous (+8 bytes)
    arr_addrs = [addr for _, addr in arr_trace.accesses]
    diffs = {arr_addrs[i + 1] - arr_addrs[i] for i in range(len(arr_addrs) - 1)}
    assert diffs == {8}

    # Linked list addresses are non-contiguous across the heap arena
    ll_addrs = [addr for _, addr in ll_trace.accesses]
    ll_diffs = {ll_addrs[i + 1] - ll_addrs[i] for i in range(len(ll_addrs) - 1)}
    assert len(ll_diffs) > 1


def test_search_workloads() -> None:
    lin = run_linear_search(size=100, num_queries=10)
    bin_s = run_binary_search(size=100, num_queries=10)
    assert lin.total_accesses > bin_s.total_accesses
    assert bin_s.total_accesses > 0


def test_trace_save_and_load_roundtrip(tmp_path: Path) -> None:
    trace = run_array_traversal(size=50, element_size=8)
    saved_path = TraceGenerator.save_trace(trace, tmp_path)
    assert saved_path.exists()

    text = saved_path.read_text(encoding="utf-8")
    assert "0x" in text
    assert "# Workload: Sequential Array Traversal" in text

    loaded = TraceGenerator.load_trace(saved_path)
    assert loaded.workload_name == trace.workload_name
    assert loaded.input_size == trace.input_size
    assert loaded.total_accesses == trace.total_accesses
    assert loaded.accesses == trace.accesses


def test_image_2d_workload_small_and_large() -> None:
    small = run_image_2d_filter(size=16)
    # Interior pixels: 14*14 = 196; each has 9 reads + 1 write = 10 accesses
    assert small.total_accesses == 14 * 14 * 10
    assert small.workload_name == "Image 2D Convolution (3x3)"

    large = run_image_2d_filter(size=2560, max_pixels=256)
    assert large.total_accesses > 0
    assert "2560x2560" in large.input_size
    assert large.regions["Input_Image"][1] == 2560 * 2560


def test_graph_bfs_and_dfs_workloads() -> None:
    bfs = run_graph_bfs(num_vertices=2000, avg_degree=8)
    dfs = run_graph_dfs(num_vertices=2000, avg_degree=8)
    assert bfs.total_accesses > 0
    assert dfs.total_accesses > 0
    assert bfs.workload_name == "Graph Traversal (BFS)"
    assert dfs.workload_name == "Graph Traversal (DFS)"
    assert bfs.input_size == "2000 vertices"
    assert dfs.input_size == "2000 vertices"


def test_sorting_workloads() -> None:
    merge_t = run_merge_sort(size=500)
    quick_t = run_quick_sort(size=500)
    assert merge_t.total_accesses > 0
    assert quick_t.total_accesses > 0
    assert merge_t.workload_name == "Sorting (Merge Sort)"
    assert quick_t.workload_name == "Sorting (Quick Sort)"
    assert any(op == "W" for op, _ in merge_t.accesses)
    assert any(op == "W" for op, _ in quick_t.accesses)


def test_large_matrix_tiled_stride_preserving() -> None:
    trace_ijk = run_matrix_ijk(size=2560)
    trace_ikj = run_matrix_ikj(size=2560)
    assert "2560x2560" in trace_ijk.input_size
    assert "2560x2560" in trace_ikj.input_size
    assert trace_ijk.regions["Matrix_A"][1] == 2560 * 2560
    assert trace_ikj.regions["Matrix_A"][1] == 2560 * 2560
    assert trace_ijk.total_accesses == 2 * 32**3 + 32**2
    assert trace_ikj.total_accesses == 3 * 32**3 + 32**2
