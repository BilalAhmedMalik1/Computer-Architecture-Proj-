"""Interactive CLI prompts for cache configuration and workload selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

from rich.panel import Panel
from rich.prompt import IntPrompt, Prompt
from rich.table import Table

from cli.display import console
from simulator.cache import (
    VALID_ASSOCIATIVITIES,
    VALID_BLOCK_SIZES_BYTES,
    VALID_CAPACITIES_BYTES,
    VALID_ORGANIZATIONS,
    CacheConfig,
)
from simulator.replacement import SUPPORTED_POLICIES
from trace_generator.generator import MemoryTrace
from workloads.array import run_array_traversal
from workloads.graph import run_graph_bfs, run_graph_dfs
from workloads.image_2d import run_image_2d_filter
from workloads.linked_list import run_linked_list_traversal
from workloads.matrix import run_matrix_ijk, run_matrix_ikj
from workloads.search import run_binary_search, run_linear_search
from workloads.sorting import run_merge_sort, run_quick_sort


@dataclass(frozen=True)
class WorkloadSelection:
    """Represents a chosen workload type and input size."""

    key: str
    name: str
    size_value: int
    size_label: str
    generator_fn: Callable[[int], MemoryTrace]

    @property
    def label(self) -> str:
        return f"{self.name} ({self.size_label})"


MATRIX_SIZES: List[Tuple[int, str]] = [
    (16, "16x16"),
    (32, "32x32"),
    (48, "48x48"),
    (64, "64x64"),
    (2560, "2560x2560 (Group 1)"),
    (3840, "3840x3840 (Group 2)"),
    (5120, "5120x5120 (Group 3)"),
    (3200, "3200x3200 (Group 4)"),
]

ARRAY_SIZES: List[Tuple[int, str]] = [
    (1000, "1,000 elements"),
    (5000, "5,000 elements"),
    (10000, "10,000 elements"),
    (50000, "50,000 elements (Group 1)"),
    (75000, "75,000 elements (Group 2)"),
    (100000, "100,000 elements (Group 3)"),
    (60000, "60,000 elements (Group 4)"),
]

GRAPH_SIZES: List[Tuple[int, str]] = [
    (500, "500 vertices"),
    (1000, "1,000 vertices"),
    (2000, "2,000 vertices (Group 1)"),
    (3000, "3,000 vertices (Group 2)"),
    (4000, "4,000 vertices (Group 3)"),
    (2500, "2,500 vertices (Group 4)"),
]

IMAGE_SIZES: List[Tuple[int, str]] = [
    (64, "64x64"),
    (128, "128x128"),
    (2560, "2560x2560 (Group 1)"),
    (3840, "3840x3840 (Group 2)"),
    (5120, "5120x5120 (Group 3)"),
    (3200, "3200x3200 (Group 4)"),
]


WORKLOAD_CATALOG: Dict[str, Tuple[str, List[Tuple[int, str]], Callable[[int], MemoryTrace]]] = {
    "1": (
        "Matrix Multiplication (IJK)",
        MATRIX_SIZES,
        lambda sz: run_matrix_ijk(size=sz),
    ),
    "2": (
        "Matrix Multiplication (IKJ)",
        MATRIX_SIZES,
        lambda sz: run_matrix_ikj(size=sz),
    ),
    "3": (
        "Sequential Array Traversal",
        ARRAY_SIZES,
        lambda sz: run_array_traversal(size=sz),
    ),
    "4": (
        "Linked List Traversal",
        [(v, lbl.replace("elements", "nodes")) for v, lbl in ARRAY_SIZES],
        lambda sz: run_linked_list_traversal(size=sz),
    ),
    "5": (
        "Linear Search",
        ARRAY_SIZES,
        lambda sz: run_linear_search(size=sz),
    ),
    "6": (
        "Binary Search",
        ARRAY_SIZES,
        lambda sz: run_binary_search(size=sz),
    ),
    "7": (
        "Image 2D Convolution (3x3)",
        IMAGE_SIZES,
        lambda sz: run_image_2d_filter(size=sz),
    ),
    "8": (
        "Graph Traversal (BFS)",
        GRAPH_SIZES,
        lambda sz: run_graph_bfs(num_vertices=sz),
    ),
    "9": (
        "Graph Traversal (DFS)",
        GRAPH_SIZES,
        lambda sz: run_graph_dfs(num_vertices=sz),
    ),
    "10": (
        "Sorting (Merge Sort)",
        ARRAY_SIZES,
        lambda sz: run_merge_sort(size=sz),
    ),
    "11": (
        "Sorting (Quick Sort)",
        ARRAY_SIZES,
        lambda sz: run_quick_sort(size=sz),
    ),
}


def _choose_from_list(title: str, options: List[str], default_index: int = 1) -> int:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Option", justify="center", style="bold yellow")
    table.add_column("Value")
    for idx, label in enumerate(options, start=1):
        table.add_row(str(idx), label)
    console.print(table)

    while True:
        choice = IntPrompt.ask("Select option", default=default_index)
        if 1 <= choice <= len(options):
            return choice - 1
        console.print(f"[red]Please enter a number between 1 and {len(options)}.[/red]")


def configure_cache_interactive() -> CacheConfig:
    """Prompt the user to configure cache capacity, block size, organization, and policy."""
    console.print(Panel("Configure CPU Cache Parameters", style="bold cyan"))

    cap_labels = [f"{c // 1024} KB ({c} bytes)" for c in VALID_CAPACITIES_BYTES]
    cap_idx = _choose_from_list("1. Select Cache Capacity", cap_labels, default_index=3)
    capacity_bytes = VALID_CAPACITIES_BYTES[cap_idx]

    bs_labels = [f"{b} bytes" for b in VALID_BLOCK_SIZES_BYTES]
    bs_idx = _choose_from_list("2. Select Block Size", bs_labels, default_index=2)
    block_size_bytes = VALID_BLOCK_SIZES_BYTES[bs_idx]

    org_idx = _choose_from_list(
        "3. Select Cache Organization",
        list(VALID_ORGANIZATIONS),
        default_index=3,
    )
    organization = VALID_ORGANIZATIONS[org_idx]

    associativity = 1
    replacement_policy = None

    if organization == "Direct Mapped":
        associativity = 1
        replacement_policy = None
        console.print(
            "[dim]Direct Mapped selected: associativity = 1, replacement policy not required.[/dim]"
        )
    elif organization == "Fully Associative":
        associativity = capacity_bytes // block_size_bytes
        pol_idx = _choose_from_list(
            "4. Select Replacement Policy",
            list(SUPPORTED_POLICIES),
            default_index=1,
        )
        replacement_policy = SUPPORTED_POLICIES[pol_idx]
    else:  # Set Associative
        assoc_labels = [f"{a}-way" for a in VALID_ASSOCIATIVITIES]
        assoc_idx = _choose_from_list(
            "4. Select Associativity",
            assoc_labels,
            default_index=2,
        )
        associativity = VALID_ASSOCIATIVITIES[assoc_idx]

        pol_idx = _choose_from_list(
            "5. Select Replacement Policy",
            list(SUPPORTED_POLICIES),
            default_index=1,
        )
        replacement_policy = SUPPORTED_POLICIES[pol_idx]

    config = CacheConfig(
        capacity_bytes=capacity_bytes,
        block_size_bytes=block_size_bytes,
        organization=organization,
        associativity=associativity,
        replacement_policy=replacement_policy,
    )

    summary = Table(title="Configured Cache Geometry", show_header=True, header_style="bold green")
    summary.add_column("Parameter", style="bold")
    summary.add_column("Value")
    summary.add_row("Cache Capacity", f"{config.capacity_label} ({config.capacity_bytes} bytes)")
    summary.add_row("Block Size", f"{config.block_size_bytes} bytes")
    summary.add_row("Organization", config.organization)
    summary.add_row("Associativity", config.associativity_label)
    summary.add_row("Replacement Policy", config.policy_label)
    summary.add_row("Total Cache Blocks", str(config.num_blocks))
    summary.add_row("Number of Sets", str(config.num_sets))
    summary.add_row("Address Offset Bits", str(config.offset_bits))
    summary.add_row("Address Index Bits", str(config.index_bits))
    console.print(summary)

    return config


def select_workload_interactive() -> WorkloadSelection:
    """Prompt the user to choose a workload and a preset or custom input size."""
    console.print(Panel("Select Memory Workload", style="bold cyan"))

    table = Table(title="Available Workloads", show_header=True, header_style="bold cyan")
    table.add_column("Option", justify="center", style="bold yellow")
    table.add_column("Workload Name")
    table.add_column("Category")

    categories = {
        "1": "Matrix Multiplication",
        "2": "Matrix Multiplication",
        "3": "Array vs Linked List",
        "4": "Array vs Linked List",
        "5": "Search",
        "6": "Search",
        "7": "Image 2D Processing",
        "8": "Graph Traversal",
        "9": "Graph Traversal",
        "10": "Sorting",
        "11": "Sorting",
    }

    for key, (name, _, _) in WORKLOAD_CATALOG.items():
        table.add_row(key, name, categories[key])
    console.print(table)

    choice_key = Prompt.ask(
        "Select workload",
        choices=list(WORKLOAD_CATALOG.keys()),
        default="1",
    )
    name, sizes, gen_fn = WORKLOAD_CATALOG[choice_key]

    size_labels = [label for _, label in sizes] + ["Custom Size (enter any value, e.g. > 2000)"]
    size_idx = _choose_from_list(
        f"Select Input Size for {name}",
        size_labels,
        default_index=min(2, len(sizes)),
    )

    if size_idx == len(sizes):
        min_val = 3 if choice_key == "7" else 1
        while True:
            size_val = IntPrompt.ask(
                f"Enter custom size for {name} (min {min_val}, e.g. 2560, 3200, 50000)",
                default=max(2001, min_val),
            )
            if size_val >= min_val:
                break
            console.print(f"[red]Please enter an integer >= {min_val}.[/red]")

        if choice_key in ("1", "2", "7"):
            size_label = f"{size_val}x{size_val} (custom)"
        elif choice_key in ("8", "9"):
            size_label = f"{size_val:,} vertices (custom)"
        elif choice_key == "4":
            size_label = f"{size_val:,} nodes (custom)"
        else:
            size_label = f"{size_val:,} elements (custom)"
    else:
        size_val, size_label = sizes[size_idx]

    selection = WorkloadSelection(
        key=choice_key,
        name=name,
        size_value=size_val,
        size_label=size_label,
        generator_fn=gen_fn,
    )
    console.print(f"[green]Selected workload:[/green] {selection.label}")
    return selection
