"""Configurable eviction (Clock-Pro, LRU, LFU, ARC, Workload-Aware) and prefetch schedulers."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple

from .metadata import MemoryTier, TensorRole


class EvictionPolicy(str, Enum):
    CLOCK_PRO = "clock_pro"
    LRU = "lru"
    LFU = "lfu"
    ARC = "arc"
    WORKLOAD_AWARE = "workload_aware"


@dataclass
class TrackedObjectState:
    obj_id: int
    role: TensorRole
    tier: MemoryTier
    logical_bytes: int
    physical_bytes: int
    compression_ratio: float
    access_count: int = 1
    last_access_step: int = 0
    layer_idx: int = -1
    hot: bool = False
    pinned: int = 0


_ROLE_RETENTION_WEIGHT: Dict[TensorRole, float] = {
    TensorRole.KV_CACHE: 3.0,
    TensorRole.ACTIVATION: 2.0,
    TensorRole.ATTENTION: 2.0,
    TensorRole.OPTIMIZER_STATE: 1.8,
    TensorRole.GRADIENT: 1.5,
    TensorRole.WEIGHT: 1.0,
    TensorRole.EMBEDDING: 1.1,
    TensorRole.TEMP_BUFFER: 0.4,
    TensorRole.GENERIC: 0.8,
}


class EvictionScheduler:
    """Multi-policy victim selector supporting Clock-Pro, LRU, LFU, ARC, and Workload-Aware."""

    def __init__(self, policy: EvictionPolicy = EvictionPolicy.WORKLOAD_AWARE, ghost_limit: int = 4096) -> None:
        self.policy = EvictionPolicy(policy)
        self.ghost_limit = int(ghost_limit)
        self._step = 0
        self._states: Dict[int, TrackedObjectState] = {}

        # LRU / Clock-Pro tracking
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._ghost: OrderedDict[int, int] = OrderedDict()

        # ARC lists: T1 (once), T2 (frequent), B1/B2 ghosts
        self._arc_t1: OrderedDict[int, None] = OrderedDict()
        self._arc_t2: OrderedDict[int, None] = OrderedDict()
        self._arc_b1: OrderedDict[int, None] = OrderedDict()
        self._arc_b2: OrderedDict[int, None] = OrderedDict()
        self._arc_p: int = 0
        self._arc_cap: int = 256

        self.evictions = 0
        self.ghost_promotions = 0
        self.refaults = 0

    def register(self, state: TrackedObjectState) -> None:
        self._step += 1
        state.last_access_step = self._step
        oid = state.obj_id
        self._states[oid] = state

        if oid in self._ghost:
            self.refaults += 1
            if not state.hot:
                state.hot = True
                self.ghost_promotions += 1
            self._ghost.pop(oid, None)

        self._lru[oid] = None
        self._lru.move_to_end(oid)

        if oid in self._arc_b1:
            self.refaults += 1
            self.ghost_promotions += 1
            delta = max(1, len(self._arc_b2) // max(1, len(self._arc_b1)))
            self._arc_p = min(self._arc_cap, self._arc_p + delta)
            self._arc_b1.pop(oid, None)
            self._arc_t2[oid] = None
            state.hot = True
        elif oid in self._arc_b2:
            self.refaults += 1
            self.ghost_promotions += 1
            delta = max(1, len(self._arc_b1) // max(1, len(self._arc_b2)))
            self._arc_p = max(0, self._arc_p - delta)
            self._arc_b2.pop(oid, None)
            self._arc_t2[oid] = None
            state.hot = True
        else:
            self._arc_t1[oid] = None

    def record_access(self, obj_id: int) -> None:
        st = self._states.get(obj_id)
        if st is None:
            return
        self._step += 1
        st.access_count += 1
        st.last_access_step = self._step
        if self._step - st.last_access_step <= 1 and st.access_count >= 2:
            st.hot = True
        if obj_id in self._lru:
            self._lru.move_to_end(obj_id)
        if obj_id in self._arc_t1:
            self._arc_t1.pop(obj_id, None)
            self._arc_t2[obj_id] = None
            st.hot = True
        elif obj_id in self._arc_t2:
            self._arc_t2.move_to_end(obj_id)

    def update_tier(self, obj_id: int, new_tier: MemoryTier, physical_bytes: Optional[int] = None) -> None:
        st = self._states.get(obj_id)
        if st is None:
            return
        st.tier = new_tier
        if physical_bytes is not None:
            st.physical_bytes = physical_bytes

    def remove(self, obj_id: int) -> None:
        self._states.pop(obj_id, None)
        self._lru.pop(obj_id, None)
        self._arc_t1.pop(obj_id, None)
        self._arc_t2.pop(obj_id, None)

    def select_victims(
        self,
        from_tier: MemoryTier,
        bytes_needed: int,
        *,
        exclude_ids: Optional[Iterable[int]] = None,
    ) -> List[int]:
        if bytes_needed <= 0:
            return []
        excluded = set(exclude_ids) if exclude_ids else set()
        candidates = [
            st
            for st in self._states.values()
            if st.tier == from_tier and st.pinned == 0 and st.obj_id not in excluded and st.physical_bytes > 0
        ]
        if not candidates:
            return []

        ordered = self._rank_candidates(candidates)
        victims: List[int] = []
        freed = 0
        for st in ordered:
            victims.append(st.obj_id)
            freed += st.physical_bytes
            self.evictions += 1
            self._record_ghost(st.obj_id)
            if freed >= bytes_needed:
                break
        return victims

    def _record_ghost(self, obj_id: int) -> None:
        self._ghost[obj_id] = self._step
        while len(self._ghost) > self.ghost_limit:
            self._ghost.popitem(last=False)
        if obj_id in self._arc_t1:
            self._arc_t1.pop(obj_id, None)
            self._arc_b1[obj_id] = None
            while len(self._arc_b1) > self.ghost_limit:
                self._arc_b1.popitem(last=False)
        elif obj_id in self._arc_t2:
            self._arc_t2.pop(obj_id, None)
            self._arc_b2[obj_id] = None
            while len(self._arc_b2) > self.ghost_limit:
                self._arc_b2.popitem(last=False)

    def _rank_candidates(self, candidates: List[TrackedObjectState]) -> List[TrackedObjectState]:
        if self.policy == EvictionPolicy.LRU:
            lru_pos = {oid: idx for idx, oid in enumerate(self._lru.keys())}
            return sorted(candidates, key=lambda s: lru_pos.get(s.obj_id, s.last_access_step))

        if self.policy == EvictionPolicy.LFU:
            return sorted(candidates, key=lambda s: (s.access_count, s.last_access_step))

        if self.policy == EvictionPolicy.CLOCK_PRO:
            return sorted(candidates, key=lambda s: (1 if s.hot else 0, s.last_access_step, s.access_count))

        if self.policy == EvictionPolicy.ARC:
            t1_prefer = len(self._arc_t1) >= max(1, self._arc_p)
            return sorted(
                candidates,
                key=lambda s: (
                    0 if (t1_prefer and s.obj_id in self._arc_t1) else 1,
                    s.last_access_step,
                ),
            )

        # WORKLOAD_AWARE: lower retention score evicted first (frees most tier bytes cleanly)
        def score(s: TrackedObjectState) -> float:
            age = max(1.0, float(self._step - s.last_access_step))
            freq = float(s.access_count)
            role_w = _ROLE_RETENTION_WEIGHT.get(s.role, 1.0)
            size_mb = max(0.01, float(s.physical_bytes) / (1024.0 * 1024.0))
            return (role_w * (freq + 1.0)) / (age * math.log2(size_mb + 2.0) + 1e-6)

        return sorted(candidates, key=score)


class PrefetchScheduler:
    """Layer/sequence transition predictor + prefetch hit/miss tracker."""

    def __init__(self, window: int = 2) -> None:
        self.window = int(window)
        self._last_id: Optional[int] = None
        self._next_map: Dict[int, int] = {}
        self._pending_prefetch: set[int] = set()
        self.prefetches_issued = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0

    def observe_access(self, obj_id: int) -> List[int]:
        if obj_id in self._pending_prefetch:
            self.prefetch_hits += 1
            self._pending_prefetch.discard(obj_id)
        else:
            self.prefetch_misses += 1

        if self._last_id is not None and self._last_id != obj_id:
            self._next_map[self._last_id] = obj_id
        self._last_id = obj_id

        preds: List[int] = []
        cur = obj_id
        for _ in range(self.window):
            nxt = self._next_map.get(cur)
            if nxt is None or nxt == obj_id or nxt in preds:
                break
            preds.append(nxt)
            cur = nxt
        return preds

    def mark_prefetched(self, obj_id: int) -> None:
        self._pending_prefetch.add(obj_id)
        self.prefetches_issued += 1

    def stats(self) -> Dict[str, object]:
        total = self.prefetch_hits + self.prefetch_misses
        return {
            "prefetches_issued": self.prefetches_issued,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "prefetch_hit_rate": float(self.prefetch_hits) / max(1.0, float(total)),
        }
