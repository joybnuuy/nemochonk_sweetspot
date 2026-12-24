"""Exclusive 2-Tier VRAM Hot Slab + Unpacked Host RAM Warm Cache + Async Unbuffered NVMe Prefetcher."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .config import EngineConfig
from .loader import (
    DirectBlockReader,
    SweetSpotPack,
    decode_mx4s_record_into,
)

LOG_MIN_P = -math.log(0.005)  # 5.298317366548036
EXPERT_UNPACKED_BYTES = 3_342_336  # 3.1875 MiB


def grand_canonical_fermi_dirac_1d(scores: np.ndarray, beta: float = 25.0, K: int = 10) -> np.ndarray:
    """Solve sum_i sigmoid(beta * (s_i - mu)) = K for chemical potential mu (<5 us on CPU)."""
    s = scores.astype(np.float64, copy=False)
    inv_b = 30.0 / max(beta, 1e-6)
    lo = float(s.min()) - inv_b
    hi = float(s.max()) + inv_b
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mid), -60.0, 60.0)))
        if float(p.sum()) > K:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return 1.0 / (1.0 + np.exp(-np.clip(beta * (s - mu), -60.0, 60.0)))


@dataclass
class CacheStats:
    total_calls: int = 0
    vram_hits: int = 0
    prefetch_hits: int = 0
    ram_hits: int = 0
    nvme_misses: int = 0
    psr_subs: int = 0
    prefetches_issued: int = 0
    wait_ms: float = 0.0
    decode_tokens: int = 0

    def reset(self) -> None:
        self.total_calls = 0
        self.vram_hits = 0
        self.prefetch_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.psr_subs = 0
        self.prefetches_issued = 0
        self.wait_ms = 0.0
        self.decode_tokens = 0

    def summary(self) -> str:
        c = max(self.total_calls, 1)
        t = max(self.decode_tokens, 1)
        vh = self.vram_hits / c * 100.0
        pfh = self.prefetch_hits / c * 100.0
        rh = self.ram_hits / c * 100.0
        nm = self.nvme_misses / c * 100.0
        sub = self.psr_subs / c * 100.0
        wms = self.wait_ms / t
        return (
            f"VRAM={vh:.1f}% | Prefetch={pfh:.1f}% | RAM={rh:.1f}% | "
            f"NVMe={nm:.1f}% | PSR-Sub={sub:.1f}% | Stall={wms:.2f} ms/tok"
        )


@dataclass
class _StagingSlot:
    idx: int
    w1_u8: torch.Tensor   # pinned CPU (4096, 384) uint8
    s1_u8: torch.Tensor   # pinned CPU (4096, 24) uint8
    w2_u8: torch.Tensor   # pinned CPU (768, 2048) uint8
    s2_u8: torch.Tensor   # pinned CPU (768, 128) uint8
    mv_w1: memoryview
    mv_s1: memoryview
    mv_w2: memoryview
    mv_s2: memoryview


@dataclass
class _RAMExpert:
    w1_u8: torch.Tensor   # regular host RAM (4096, 384) uint8
    s1_u8: torch.Tensor   # regular host RAM (4096, 24) uint8
    w2_u8: torch.Tensor   # regular host RAM (768, 2048) uint8
    s2_u8: torch.Tensor   # regular host RAM (768, 128) uint8


@dataclass
class _InFlightEntry:
    key: tuple[int, int]
    vram_slot: int
    staging_slot: _StagingSlot
    future: Optional[Future]  # None if promoted directly from RAM!
    h2d_started: bool = False
    event: Optional[torch.cuda.Event] = None
    from_ram: bool = False
    is_prefetch: bool = False


class TieredExpertCache:
    """Exclusive 2-tier expert cache:

    - Tier 1 (VRAM hot slab): native unpacked MXFP4, zero fragmentation, auto-sized to avoid WDDM paging.
    - Tier 2 (Exclusive Host RAM warm cache): unpacked MXFP4 demoted on VRAM eviction (0 duplicate slots!).
      RAM hits promote back to VRAM via 0.53 ms DMA with ZERO NVMe read and ZERO Zstd decompression.
    - Tier 3 (NVMe cold store): 4 KB-aligned Windows FILE_FLAG_NO_BUFFERING direct I/O + 8-thread Zstd decode.
    """

    def __init__(self, pack: SweetSpotPack, cfg: EngineConfig):
        self.pack = pack
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        if cfg.vram_expert_slots > 0:
            self.vram_cap = int(cfg.vram_expert_slots)
        elif self.device.type == "cuda":
            free_b, _ = torch.cuda.mem_get_info(self.device)
            usable_b = max(free_b - int(cfg.vram_headroom_gb * 1e9), 256 * EXPERT_UNPACKED_BYTES)
            self.vram_cap = max(128, min(4096, int(usable_b // EXPERT_UNPACKED_BYTES)))
        else:
            self.vram_cap = 512
        self.ram_cap = int(cfg.ram_expert_slots)

        # 1. Pre-allocate contiguous native MXFP4 VRAM slabs
        self.w1_slab = torch.empty((self.vram_cap, 4096, 384), dtype=torch.uint8, device=self.device)
        self.s1_slab = torch.empty((self.vram_cap, 4096, 24), dtype=torch.uint8, device=self.device)
        self.w2_slab = torch.empty((self.vram_cap, 768, 2048), dtype=torch.uint8, device=self.device)
        self.s2_slab = torch.empty((self.vram_cap, 768, 128), dtype=torch.uint8, device=self.device)

        # Reusable scratch buffers for decode/prefill MoE
        self.mid_buf = torch.empty((10, 4096), dtype=torch.float32, device=self.device)
        self.partial_buf = torch.empty((10, 768), dtype=torch.float32, device=self.device)
        self.prefill_w1_bf16 = torch.empty((4096, 768), dtype=torch.bfloat16, device=self.device)
        self.prefill_w2_bf16 = torch.empty((768, 4096), dtype=torch.bfloat16, device=self.device)

        # Dedicated CUDA transfer stream for overlapped H2D/D2H copies
        self.transfer_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

        # 2. Pinned host staging ring buffer (32 slots = ~107 MB pinned RAM)
        pin = self.device.type == "cuda"
        self._staging_pool: list[_StagingSlot] = []
        self._free_staging: list[_StagingSlot] = []
        for idx in range(32):
            w1 = torch.empty((4096, 384), dtype=torch.uint8, pin_memory=pin)
            s1 = torch.empty((4096, 24), dtype=torch.uint8, pin_memory=pin)
            w2 = torch.empty((768, 2048), dtype=torch.uint8, pin_memory=pin)
            s2 = torch.empty((768, 128), dtype=torch.uint8, pin_memory=pin)
            slot = _StagingSlot(
                idx=idx,
                w1_u8=w1,
                s1_u8=s1,
                w2_u8=w2,
                s2_u8=s2,
                mv_w1=memoryview(w1.numpy()).cast("B"),
                mv_s1=memoryview(s1.numpy()).cast("B"),
                mv_w2=memoryview(w2.numpy()).cast("B"),
                mv_s2=memoryview(s2.numpy()).cast("B"),
            )
            self._staging_pool.append(slot)
            self._free_staging.append(slot)

        # 3. Exclusive cache maps (VRAM and RAM are 100% disjoint!)
        self.vram_map: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.ram_cache: OrderedDict[tuple[int, int], _RAMExpert] = OrderedDict()
        self._ram_free_pool: list[_RAMExpert] = []  # Recycled RAM expert buffers (zero GC churn!)
        self._free_vram_slots: list[int] = list(range(self.vram_cap - 1, -1, -1))
        self._pinned_vram_slots: set[int] = set()

        self._inflight: dict[tuple[int, int], _InFlightEntry] = {}
        self._retiring_staging: list[tuple[torch.cuda.Event, _StagingSlot]] = []

        # 4. Direct unbuffered NVMe reader + thread pool
        self.reader = DirectBlockReader(
            pack.main_experts_path,
            use_unbuffered=cfg.use_unbuffered_io,
        )
        self.io_pool = ThreadPoolExecutor(max_workers=max(1, cfg.io_threads), thread_name_prefix="nvme_io")
        self.stats = CacheStats()

    @property
    def vram_gb(self) -> float:
        return (
            self.w1_slab.nbytes + self.s1_slab.nbytes + self.w2_slab.nbytes + self.s2_slab.nbytes
        ) / 1e9

    def close(self) -> None:
        self.drain_inflight()
        self.io_pool.shutdown(wait=True, cancel_futures=True)
        self.reader.close()

    def _demote_vram_to_ram(self, old_key: tuple[int, int], old_slot: int) -> None:
        """Save evicted VRAM expert into exclusive Host RAM warm cache (~0.59 ms D2H, 0 Zstd)."""
        if self.ram_cap <= 0:
            return
        if old_key in self.ram_cache:
            self.ram_cache.move_to_end(old_key)
            return

        if len(self.ram_cache) >= self.ram_cap:
            _, buf = self.ram_cache.popitem(last=False)
        elif self._ram_free_pool:
            buf = self._ram_free_pool.pop()
        else:
            buf = _RAMExpert(
                w1_u8=torch.empty((4096, 384), dtype=torch.uint8),
                s1_u8=torch.empty((4096, 24), dtype=torch.uint8),
                w2_u8=torch.empty((768, 2048), dtype=torch.uint8),
                s2_u8=torch.empty((768, 128), dtype=torch.uint8),
            )

        # Copy D2H on transfer_stream so it completes strictly BEFORE subsequent H2D overwrites old_slot!
        if self.transfer_stream is not None:
            with torch.cuda.stream(self.transfer_stream):
                buf.w1_u8.copy_(self.w1_slab[old_slot])
                buf.s1_u8.copy_(self.s1_slab[old_slot])
                buf.w2_u8.copy_(self.w2_slab[old_slot])
                buf.s2_u8.copy_(self.s2_slab[old_slot])
        else:
            buf.w1_u8.copy_(self.w1_slab[old_slot])
            buf.s1_u8.copy_(self.s1_slab[old_slot])
            buf.w2_u8.copy_(self.w2_slab[old_slot])
            buf.s2_u8.copy_(self.s2_slab[old_slot])

        self.ram_cache[old_key] = buf

    def _acquire_vram_slot(self, protect_keys: Optional[set[tuple[int, int]]] = None) -> int:
        if self._free_vram_slots:
            return self._free_vram_slots.pop()

        for old_key, old_slot in list(self.vram_map.items()):
            if old_slot in self._pinned_vram_slots:
                continue
            if protect_keys and old_key in protect_keys:
                continue
            del self.vram_map[old_key]
            self._demote_vram_to_ram(old_key, old_slot)
            return old_slot

        self.drain_inflight()
        for old_key, old_slot in list(self.vram_map.items()):
            if protect_keys and old_key in protect_keys:
                continue
            del self.vram_map[old_key]
            self._demote_vram_to_ram(old_key, old_slot)
            return old_slot
        raise RuntimeError("No evictable VRAM expert slot available")

    def _reap_retiring_staging(self) -> None:
        if not self._retiring_staging:
            return
        still = []
        for ev, st in self._retiring_staging:
            if ev.query():
                self._free_staging.append(st)
            else:
                still.append((ev, st))
        self._retiring_staging = still

    def _acquire_staging(self) -> _StagingSlot:
        self._reap_retiring_staging()
        if self._free_staging:
            return self._free_staging.pop()
        self._poll_inflight(block_if_none=False)
        self._reap_retiring_staging()
        if self._free_staging:
            return self._free_staging.pop()
        if self._retiring_staging:
            ev, st = self._retiring_staging.pop(0)
            ev.synchronize()
            return st
        self._poll_inflight(block_if_none=True)
        return self._free_staging.pop()

    def _nvme_decode_worker(self, key: tuple[int, int], staging: _StagingSlot) -> None:
        """Background thread: unbuffered 4 KB-aligned NVMe read + Zstd decode into pinned staging."""
        off, alen, clen = self.pack.expert_index[key]
        rec = self.reader.read_aligned(off, alen, clen)
        dctx = self.reader.get_decompressor()
        decode_mx4s_record_into(rec, dctx, staging.mv_w1, staging.mv_w2, staging.mv_s1, staging.mv_s2)

    def _ram_stage_worker(self, ram_buf: _RAMExpert, staging: _StagingSlot) -> None:
        """Background thread: fast memcpy from unpacked RAM warm cache into pinned staging (0 Zstd!)."""
        staging.w1_u8.copy_(ram_buf.w1_u8)
        staging.s1_u8.copy_(ram_buf.s1_u8)
        staging.w2_u8.copy_(ram_buf.w2_u8)
        staging.s2_u8.copy_(ram_buf.s2_u8)
        self._ram_free_pool.append(ram_buf)

    def _kick_h2d(self, entry: _InFlightEntry) -> None:
        if entry.h2d_started:
            return
        if entry.future is not None:
            entry.future.result()
        st = entry.staging_slot
        sl = entry.vram_slot
        if self.transfer_stream is not None:
            with torch.cuda.stream(self.transfer_stream):
                self.w1_slab[sl].copy_(st.w1_u8, non_blocking=True)
                self.s1_slab[sl].copy_(st.s1_u8, non_blocking=True)
                self.w2_slab[sl].copy_(st.w2_u8, non_blocking=True)
                self.s2_slab[sl].copy_(st.s2_u8, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.transfer_stream)
                entry.event = ev
        else:
            self.w1_slab[sl].copy_(st.w1_u8)
            self.s1_slab[sl].copy_(st.s1_u8)
            self.w2_slab[sl].copy_(st.w2_u8)
            self.s2_slab[sl].copy_(st.s2_u8)
        entry.h2d_started = True

    def _poll_inflight(self, block_if_none: bool = False) -> None:
        self._reap_retiring_staging()
        retired = []
        for key, entry in list(self._inflight.items()):
            if not entry.h2d_started:
                if entry.future is None or entry.future.done():
                    self._kick_h2d(entry)
            if entry.h2d_started:
                if entry.event is None or entry.event.query():
                    retired.append(key)

        for key in retired:
            entry = self._inflight.pop(key)
            self._pinned_vram_slots.discard(entry.vram_slot)
            self.vram_map[key] = entry.vram_slot
            self.vram_map.move_to_end(key)
            self._free_staging.append(entry.staging_slot)

        if block_if_none and not self._free_staging and self._inflight:
            key, entry = next(iter(self._inflight.items()))
            self._finish_entry(entry)
            self._inflight.pop(key, None)

    def _finish_entry(self, entry: _InFlightEntry) -> int:
        if not entry.h2d_started:
            self._kick_h2d(entry)
        if entry.event is not None:
            torch.cuda.current_stream(self.device).wait_event(entry.event)
            self._retiring_staging.append((entry.event, entry.staging_slot))
        else:
            self._free_staging.append(entry.staging_slot)
        self._pinned_vram_slots.discard(entry.vram_slot)
        self.vram_map[entry.key] = entry.vram_slot
        self.vram_map.move_to_end(entry.key)
        return entry.vram_slot

    def drain_inflight(self) -> None:
        for key in list(self._inflight.keys()):
            entry = self._inflight.pop(key)
            self._finish_entry(entry)
        for ev, st in self._retiring_staging:
            ev.synchronize()
            self._free_staging.append(st)
        self._retiring_staging.clear()

    def is_resident_or_inflight(self, layer_idx: int, eid: int) -> int:
        """Return cache tier: 2=VRAM/inflight, 1=exclusive RAM warm cache, 0=NVMe cold."""
        key = (layer_idx, eid)
        if key in self.vram_map or key in self._inflight:
            return 2
        if key in self.ram_cache:
            return 1
        return 0

    def _enqueue_load(
        self,
        key: tuple[int, int],
        is_prefetch: bool,
        protect_keys: Optional[set[tuple[int, int]]] = None,
    ) -> _InFlightEntry:
        """Promote from exclusive RAM warm cache (0.5 ms DMA, 0 Zstd!) or read/decode from NVMe."""
        ram_buf = self.ram_cache.pop(key, None)
        from_ram = ram_buf is not None
        vslot = self._acquire_vram_slot(protect_keys=protect_keys)
        self._pinned_vram_slots.add(vslot)
        staging = self._acquire_staging()

        if from_ram and ram_buf is not None:
            # Fast RAM -> VRAM promotion directly on transfer_stream (no thread-pool latency!)
            if self.transfer_stream is not None:
                staging.w1_u8.copy_(ram_buf.w1_u8)
                staging.s1_u8.copy_(ram_buf.s1_u8)
                staging.w2_u8.copy_(ram_buf.w2_u8)
                staging.s2_u8.copy_(ram_buf.s2_u8)
                self._ram_free_pool.append(ram_buf)
                entry = _InFlightEntry(
                    key=key, vram_slot=vslot, staging_slot=staging, future=None,
                    from_ram=True, is_prefetch=is_prefetch,
                )
                self._kick_h2d(entry)
                return entry
            fut = self.io_pool.submit(self._ram_stage_worker, ram_buf, staging)
        else:
            fut = self.io_pool.submit(self._nvme_decode_worker, key, staging)

        return _InFlightEntry(
            key=key,
            vram_slot=vslot,
            staging_slot=staging,
            future=fut,
            from_ram=from_ram,
            is_prefetch=is_prefetch,
        )

    def select_experts_with_psr(
        self,
        layer_idx: int,
        sig_scores: torch.Tensor,
        sel_scores: torch.Tensor,
        is_decode: bool,
        mtp_margin: Optional[float] = None,
    ) -> tuple[list[int], torch.Tensor]:
        K = 10
        if not is_decode or not self.cfg.psr_enabled or self.cfg.psr_protect_k >= K:
            _, top_idx = torch.topk(sel_scores, K, sorted=True)
            eids = top_idx.tolist()
            w = sig_scores.index_select(0, top_idx)
            w = (w / (w.sum() + 1e-20)) * 3.16
            return eids, w

        # Single combined GPU->CPU sync for top-32 (instead of 2 separate .tolist() syncs!)
        top32_vals, top32_idx = torch.topk(sel_scores, 32, sorted=True)
        top32_sig = sig_scores.index_select(0, top32_idx)
        stacked_cpu = torch.stack((top32_vals, top32_sig, top32_idx.float()), dim=0).cpu().numpy()
        sc32 = stacked_cpu[0]
        sig32 = stacked_cpu[1]
        ids32 = stacked_cpu[2].astype(np.int64)
        prot_k = self.cfg.psr_protect_k

        if mtp_margin is not None:
            c_t = min(max(float(mtp_margin) / LOG_MIN_P, 0.0), 1.0) ** self.cfg.psr_gamma
            delta = self.cfg.psr_delta_min + (self.cfg.psr_delta_max - self.cfg.psr_delta_min) * c_t
        else:
            delta = self.cfg.psr_delta_min + 0.35 * (self.cfg.psr_delta_max - self.cfg.psr_delta_min)

        chosen = [int(ids32[j]) for j in range(prot_k)]
        chosen_sig = [float(sig32[j]) for j in range(prot_k)]
        orig_top10 = set(int(ids32[j]) for j in range(K))

        rem_scored = []
        for j in range(prot_k, 32):
            eid = int(ids32[j])
            tier = self.is_resident_or_inflight(layer_idx, eid)
            bonus = delta if tier == 2 else (0.75 * delta if tier == 1 else 0.0)
            rem_scored.append((float(sc32[j]) + bonus, eid, float(sig32[j])))
        rem_scored.sort(key=lambda x: x[0], reverse=True)
        for _, eid, sv in rem_scored[: (K - prot_k)]:
            chosen.append(eid)
            chosen_sig.append(sv)

        self.stats.psr_subs += sum(1 for e in chosen if e not in orig_top10)
        s_sum = sum(chosen_sig) + 1e-20
        scale = 3.16 / s_sum
        w = torch.tensor([v * scale for v in chosen_sig], dtype=torch.float32, device=sig_scores.device)
        return chosen, w

    def submit_prefetch(self, next_layer_idx: int, lookahead_scores_np: np.ndarray) -> None:
        if not self.cfg.prefetch_enabled:
            return
        self._poll_inflight(block_if_none=False)

        max_inflight = max(self.cfg.prefetch_max_per_layer * 2, 4)
        if len(self._inflight) >= max_inflight or len(self._free_staging) < 4:
            return

        probs = grand_canonical_fermi_dirac_1d(
            lookahead_scores_np, beta=self.cfg.prefetch_fd_beta, K=10
        )
        top_cand = np.argpartition(-probs, 16)[:16]
        top_cand = top_cand[np.argsort(-probs[top_cand])]

        issued = 0
        for eid_i in top_cand:
            if issued >= self.cfg.prefetch_max_per_layer:
                break
            if float(probs[eid_i]) < self.cfg.prefetch_threshold:
                break
            eid = int(eid_i)
            key = (next_layer_idx, eid)
            if key in self.vram_map or key in self._inflight:
                continue
            if len(self._free_staging) < 2:
                break

            self._inflight[key] = self._enqueue_load(key, is_prefetch=True)
            self.stats.prefetches_issued += 1
            issued += 1

    def start_fetch_async(self, layer_idx: int, expert_ids: list[int]) -> None:
        """Kick off async RAM promotion / NVMe read for current layer's misses BEFORE mixer runs."""
        self._poll_inflight(block_if_none=False)
        protect = {(layer_idx, eid) for eid in expert_ids}
        for eid in expert_ids:
            key = (layer_idx, eid)
            if key in self.vram_map or key in self._inflight:
                continue
            if len(self._free_staging) < 2:
                break
            self._inflight[key] = self._enqueue_load(key, is_prefetch=False, protect_keys=protect)

    def fetch_experts(
        self,
        layer_idx: int,
        expert_ids: list[int],
        record_stats: bool = True,
    ) -> list[int]:
        """Ensure all requested experts for layer_idx are resident in VRAM and return their VRAM slots."""
        t0 = time.perf_counter()
        self._poll_inflight(block_if_none=False)

        protect = {(layer_idx, eid) for eid in expert_ids}
        slots: dict[int, int] = {}
        wait_entries: list[tuple[int, _InFlightEntry]] = []
        urgent_entries: list[tuple[int, _InFlightEntry]] = []

        for eid in expert_ids:
            key = (layer_idx, eid)
            if record_stats:
                self.stats.total_calls += 1

            vslot = self.vram_map.get(key)
            if vslot is not None:
                self.vram_map.move_to_end(key)
                self._pinned_vram_slots.add(vslot)
                slots[eid] = vslot
                if record_stats:
                    self.stats.vram_hits += 1
                continue

            infl = self._inflight.pop(key, None)
            if infl is not None:
                wait_entries.append((eid, infl))
                if record_stats:
                    if infl.is_prefetch:
                        self.stats.prefetch_hits += 1
                    elif infl.from_ram:
                        self.stats.ram_hits += 1
                    else:
                        self.stats.nvme_misses += 1
                continue

            entry = self._enqueue_load(key, is_prefetch=False, protect_keys=protect)
            if record_stats:
                if entry.from_ram:
                    self.stats.ram_hits += 1
                else:
                    self.stats.nvme_misses += 1
            urgent_entries.append((eid, entry))

        all_pending = wait_entries + urgent_entries
        for _, entry in all_pending:
            self._kick_h2d(entry)

        if all_pending and self.transfer_stream is not None:
            done_ev = torch.cuda.Event()
            done_ev.record(self.transfer_stream)
            torch.cuda.current_stream(self.device).wait_event(done_ev)
            for eid, entry in all_pending:
                self.vram_map[entry.key] = entry.vram_slot
                self.vram_map.move_to_end(entry.key)
                self._retiring_staging.append((done_ev, entry.staging_slot))
                slots[eid] = entry.vram_slot
        else:
            for eid, entry in all_pending:
                self.vram_map[entry.key] = entry.vram_slot
                self.vram_map.move_to_end(entry.key)
                self._free_staging.append(entry.staging_slot)
                slots[eid] = entry.vram_slot

        for eid in expert_ids:
            self._pinned_vram_slots.discard(slots[eid])

        if record_stats and all_pending:
            self.stats.wait_ms += (time.perf_counter() - t0) * 1000.0

        return [slots[eid] for eid in expert_ids]
