"""Cache simulation engine package."""

from simulator.cache import Cache, CacheConfig
from simulator.cache_block import CacheBlock
from simulator.cache_set import CacheSet
from simulator.cache_simulator import CacheSimulator, SimulationResult
from simulator.replacement import FIFO, LRU, RandomReplacement, ReplacementPolicy, create_policy

__all__ = [
    "Cache",
    "CacheBlock",
    "CacheConfig",
    "CacheSet",
    "CacheSimulator",
    "SimulationResult",
    "ReplacementPolicy",
    "LRU",
    "FIFO",
    "RandomReplacement",
    "create_policy",
]
