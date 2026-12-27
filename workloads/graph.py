"""Graph traversal workloads (BFS and DFS) using CSR adjacency arrays."""

from __future__ import annotations

from collections import deque
import random
from typing import List, Optional, Tuple

from trace_generator.generator import MemoryTrace, TraceGenerator


def _build_csr_graph(
    num_vertices: int,
    avg_degree: int = 8,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Build a deterministic connected undirected graph in CSR format.

    Returns ``(row_offsets, col_indices)`` where the neighbors of vertex ``u``
    live in ``col_indices[row_offsets[u]:row_offsets[u + 1]]``.
    """
    if num_vertices <= 0:
        raise ValueError(f"num_vertices must be positive, got {num_vertices}.")
    if avg_degree <= 0:
        raise ValueError(f"avg_degree must be positive, got {avg_degree}.")

    rng = random.Random(seed)
    adj: List[set[int]] = [set() for _ in range(num_vertices)]

    # Spanning chain guarantees connectivity so BFS/DFS touch every vertex
    for u in range(num_vertices - 1):
        adj[u].add(u + 1)
        adj[u + 1].add(u)

    target_edges = (num_vertices * avg_degree) // 2
    max_possible = (num_vertices * (num_vertices - 1)) // 2
    target_edges = min(target_edges, max_possible)
    current_edges = max(0, num_vertices - 1)

    while current_edges < target_edges:
        u = rng.randrange(num_vertices)
        v = rng.randrange(num_vertices)
        if u != v and v not in adj[u]:
            adj[u].add(v)
            adj[v].add(u)
            current_edges += 1

    row_offsets: List[int] = [0] * (num_vertices + 1)
    col_indices: List[int] = []
    for u in range(num_vertices):
        neighbors = list(adj[u])
        rng.shuffle(neighbors)
        col_indices.extend(neighbors)
        row_offsets[u + 1] = len(col_indices)

    return row_offsets, col_indices


def run_graph_bfs(
    num_vertices: int = 2000,
    avg_degree: int = 8,
    seed: int = 42,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute Breadth-First Search on a CSR graph and record memory accesses."""
    row_offsets, col_indices = _build_csr_graph(num_vertices, avg_degree, seed)

    elem_size = 4
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_offsets = gen.allocate_region("CSR_Offsets", len(row_offsets), elem_size)
    base_edges = gen.allocate_region("CSR_Edges", max(1, len(col_indices)), elem_size)
    base_visited = gen.allocate_region("Visited", num_vertices, 1)
    base_queue = gen.allocate_region("BFS_Queue", num_vertices, elem_size)

    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    visited = [False] * num_vertices
    visited[0] = True
    queue: deque[int] = deque([0])
    q_tail = 1
    q_head = 0

    record_write(addr_fn(base_visited, 0, 1))
    record_write(addr_fn(base_queue, 0, elem_size))
    visited_count = 1

    while queue:
        record_read(addr_fn(base_queue, q_head, elem_size))
        q_head += 1
        u = queue.popleft()

        record_read(addr_fn(base_offsets, u, elem_size))
        record_read(addr_fn(base_offsets, u + 1, elem_size))
        start = row_offsets[u]
        end = row_offsets[u + 1]

        for edge_idx in range(start, end):
            record_read(addr_fn(base_edges, edge_idx, elem_size))
            v = col_indices[edge_idx]
            record_read(addr_fn(base_visited, v, 1))
            if not visited[v]:
                visited[v] = True
                record_write(addr_fn(base_visited, v, 1))
                queue.append(v)
                record_write(addr_fn(base_queue, q_tail, elem_size))
                q_tail += 1
                visited_count += 1

    if visited_count != num_vertices:
        raise RuntimeError("BFS did not visit all vertices in connected graph.")

    return gen.build_trace(
        workload_name="Graph Traversal (BFS)",
        input_size=f"{num_vertices} vertices",
    )


def run_graph_dfs(
    num_vertices: int = 2000,
    avg_degree: int = 8,
    seed: int = 42,
    trace_gen: Optional[TraceGenerator] = None,
) -> MemoryTrace:
    """Execute iterative Depth-First Search on a CSR graph and record accesses."""
    row_offsets, col_indices = _build_csr_graph(num_vertices, avg_degree, seed)

    elem_size = 4
    gen = trace_gen if trace_gen is not None else TraceGenerator()
    base_offsets = gen.allocate_region("CSR_Offsets", len(row_offsets), elem_size)
    base_edges = gen.allocate_region("CSR_Edges", max(1, len(col_indices)), elem_size)
    base_visited = gen.allocate_region("Visited", num_vertices, 1)
    base_stack = gen.allocate_region("DFS_Stack", max(1, len(col_indices) + 1), elem_size)

    addr_fn = gen.element_address
    record_read = gen.record_read
    record_write = gen.record_write

    visited = [False] * num_vertices
    stack: List[int] = [0]
    sp = 0
    record_write(addr_fn(base_stack, sp, elem_size))
    visited_count = 0

    while stack:
        record_read(addr_fn(base_stack, sp, elem_size))
        u = stack.pop()
        sp -= 1

        record_read(addr_fn(base_visited, u, 1))
        if visited[u]:
            continue
        visited[u] = True
        record_write(addr_fn(base_visited, u, 1))
        visited_count += 1

        record_read(addr_fn(base_offsets, u, elem_size))
        record_read(addr_fn(base_offsets, u + 1, elem_size))
        start = row_offsets[u]
        end = row_offsets[u + 1]

        for edge_idx in range(start, end):
            record_read(addr_fn(base_edges, edge_idx, elem_size))
            v = col_indices[edge_idx]
            record_read(addr_fn(base_visited, v, 1))
            if not visited[v]:
                sp += 1
                stack.append(v)
                record_write(addr_fn(base_stack, sp, elem_size))

    if visited_count != num_vertices:
        raise RuntimeError("DFS did not visit all vertices in connected graph.")

    return gen.build_trace(
        workload_name="Graph Traversal (DFS)",
        input_size=f"{num_vertices} vertices",
    )
