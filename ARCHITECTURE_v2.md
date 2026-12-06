# `libvramx` v2.0 — Explicit Tile-Aware GPU Memory Virtualization & Compression Architecture

## 1. Architectural Pivot (v1.0 → v2.0)

`libvramx` v2.0 drops transparent binary/SASS `LDG`/`STG` interception and variable-offset 128-byte sub-block pointers in favor of an **explicit, tile-aware C++/CUDA runtime** (`vramx::buffer<T>`, `vramx::page_view<T>`, and `vramx::Runtime`).

| Design Dimension | Rejected v1.x Concept | Finalized v2.0 Specification |
| :--- | :--- | :--- |
| **Kernel Integration** | Transparent `cudaMalloc` / NVBit SASS trampolines | Explicit C++ device accessor (`vramx::page_view<T>`) + caller-owned `__shared__` workspace |
| **Compression Unit** | 128-byte sub-blocks under a single 4 KB pointer | **Whole 4 KB pages** (`1,024 × 32-bit` words), matching GDDR6 row-buffer & `32 B` burst boundaries |
| **Translation Table** | Untagged 512 B block TLB / 2 GiB flat table | **8-byte union `VramxPTE`** (`128 MiB` for `64 GiB`) + **warp-private 16-byte tagged SMEM TLB** |
| **Writes & Atomics** | In-place `STG` recompression + GPU spinlocks | Pre-batch **Zone 1 checkout** (native L1/L2 atomics) + **partitioned out-of-core** tile streaming |
| **Deduplication** | Global `wyhash` table + refcounting + CoW | Single-state **`RES_ZERO_ELIDED`** flag (0 bytes allocated in Zone 2) |
| **Host Spillover** | Mid-kernel GPU spin-wait on mapped ring buffer | **Inter-batch double-buffered `cudaMemcpyAsync`** + lightweight PTE commit kernel (TDR-safe) |

---

## 2. Target Hardware Baseline & VRAM Partitioning

Grounded in the **NVIDIA RTX 2050 (4 GB, 64-bit GDDR6, Ampere `sm_86`)** physical array layout ([RTX_2050_VRAM_Notes.md](RTX_2050_VRAM_Notes.md)):
- **Minimum GDDR6 column burst:** `32 bytes` (`16n` prefetch over 16-bit channel).
- **DRAM row buffer (page) size:** `4,096 bytes` (`4 KB`).

The 4,096 MiB physical VRAM pool is partitioned explicitly at runtime initialization:

| Partition | Approximate Size | Purpose |
| :--- | :--- | :--- |
| **Zone 2 (Compressed Pool)** | **~2.4 GiB** (`9,830 × 256 KiB` super-slabs) | Stores compressed 4 KB pages (`128 B – 4,096 B`) packed in 32-byte burst units |
| **Zone 1 (Active Scratchpad)** | **~512 MiB** (`131,072 × 4 KB` frames) | Uncompressed checkout frames for in-place `STG` writes and hardware `atomicAdd`/`atomicCAS` |
| **Page Table (`VramxPTE[]`)** | **128 MiB** (`16,777,216 × 8 B` entries) | Covers a `64 GiB` virtual address space at 4 KB page granularity |
| **Allocator & Runtime Metadata** | **~32–64 MiB** | Super-slab headers, hierarchical free bitmaps, and epoch deferred-free queues |
| **CUDA Driver / Display Reserve** | **~800–1,000 MiB** | CUDA context, kernel binaries, display/WDDM/X11 overhead, and pinned staging buffers |

> **Effective Pure-VRAM Capacity:** Subtracting runtime reserves, Zone 1, and metadata leaves **~2.4 GiB** in Zone 2. On compressible numeric/sparse workloads (`2×–4×` measured BDI ratios), `libvramx` holds **~4.5 GB–10 GB** purely inside VRAM before spilling to System RAM, and scales to **12+ GB** via tiered host backing. High-entropy / already-dense data (`1.0×` ratio) triggers `CODEC_RAW_4KB` with no capacity multiplication.

---

## 3. Virtual Memory & Translation Layer

### 3.1 Union 8-Byte `VramxPTE` Layout

`residency` (`[28:27]`), `codec` (`[30:29]`), `dirty` (`[31]`), and `burst_count_32B` (`[39:32]`) occupy **fixed bit positions across every state**. When `residency == RES_HOST_BACKED`, the remaining **51 bits** (`[26:0]` and `[63:40]`) combine into a 51-bit, 32-byte-aligned compressed host slab index addressing up to **64 PiB** (`2^51 × 32 B`) of System RAM.

```cpp
enum VramxResidency : uint32_t {
    RES_ZERO_ELIDED     = 0, // All-zero 4 KB page (0 bytes allocated in VRAM/Host)
    RES_VRAM_COMPRESSED = 1, // Resident in Zone 2 compressed super-slabs
    RES_ZONE1_ACTIVE    = 2, // Checked out uncompressed in Zone 1 for STG / atomics
    RES_HOST_BACKED     = 3  // Evicted to compressed pinned System RAM pool
};

enum VramxCodec : uint32_t {
    CODEC_RAW_4KB      = 0, // Incompressible fallback (128 x 32B bursts = 4,096 B)
    CODEC_BDI_PACKED   = 1, // Unsigned min-subtracted Warp BDI bit-packing
    CODEC_DELTA_XOR    = 2, // Sequential delta + XOR zero-run packing
    CODEC_LOWRANK_1BIT = 3  // (v3.0) Shared-Basis 1-bit dictionary + sparse FP16 outliers
};

// 8 bytes per 4 KB virtual page -> 128 MiB for 64 GiB virtual address space
struct __align__(8) VramxPTE {
    uint32_t word0; // [26:0] vram_slab_32B or host_lo | [28:27] residency | [30:29] codec | [31] dirty
    uint32_t word1; // [7:0] burst_count_32B (0..128) | [31:8] zone1_slot_or_epoch or host_hi

    __device__ __forceinline__ uint32_t residency() const { return (word0 >> 27) & 0x3u; }
    __device__ __forceinline__ uint32_t codec()     const { return (word0 >> 29) & 0x3u; }
    __device__ __forceinline__ bool     dirty()     const { return ((word0 >> 31) & 0x1u) != 0u; }
    __device__ __forceinline__ uint32_t bursts()    const { return word1 & 0xFFu; } // 0..128
    __device__ __forceinline__ uint32_t slot_or_epoch() const { return word1 >> 8; }

    // Valid when residency == RES_VRAM_COMPRESSED (addresses up to 4 GiB at 32B alignment)
    __device__ __forceinline__ uint64_t vram_offset_bytes() const {
        return static_cast<uint64_t>(word0 & 0x07FFFFFFu) << 5;
    }

    // Valid when residency == RES_HOST_BACKED (51-bit index -> up to 64 PiB at 32B alignment)
    __device__ __forceinline__ uint64_t host_offset_bytes() const {
        uint64_t lo = static_cast<uint64_t>(word0 & 0x07FFFFFFu);
        uint64_t hi = static_cast<uint64_t>(word1 >> 8);
        return ((hi << 27) | lo) << 5;
    }
};
```

> **Invariant for Reclamation:** Whenever `residency == RES_VRAM_COMPRESSED`, `burst_count_32B` **must** preserve the page's exact logical burst count (`1..128`) so deferred reclamation deterministically maps `bursts()` back to its Zone 2 super-slab size class without storing a separate allocation header.

### 3.2 Warp-Private 16-Byte Tagged SMEM TLB

Because the `128 MiB` `VramxPTE` array exceeds GPU L2 cache capacity, each CTA maintains a **warp-private direct-mapped TLB in Shared Memory** (`16 entries × 16 bytes = 256 bytes/warp`, or **2 KB** for an 8-warp CTA):

```cpp
// 16-byte aligned entry: 16 entries per warp = 256 bytes/warp (zero cross-warp races)
struct __align__(16) WarpTlbEntry {
    uint32_t tag_and_valid; // Bit 31 = valid, Bits [30:0] = (vpage_id >> 4)
    uint32_t pte_w0;
    uint32_t pte_w1;
    uint32_t reserved;
};
```

- **Indexing & Tagging:** `slot = vpage_id & 15u`, `tag = (vpage_id >> 4)` (20 bits for a `64 GiB` virtual space).
- **Ampere ITS Safety:** Only Lane 0 (or a uniform warp lookup guarded by `__syncwarp()`) writes a missed `WarpTlbEntry` via a single 16-byte `uint4` store, preventing intra-warp torn `(tag, pte)` reads under Independent Thread Scheduling.
- **Invalidation:** Warp-private SMEM TLBs are scoped to a kernel invocation and discarded/invalidated cleanly at phase or kernel boundaries.

---

## 4. Zone 2 Super-Slab Allocator & Deferred Reclamation

### 4.1 256 KB Super-Slabs & 12 Coarse Size Classes

Zone 2 (`~2.4 GiB`, `~9,830` super-slabs of `256 KiB` each) avoids both linear bitmap scanning contention and cross-class fragmentation:

- **12 Coarse Size Classes (bytes):**
  `{128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096}`
  *(Every class is an exact multiple of 32-byte GDDR6 bursts: `4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128` bursts.)*
- **2-Level Hierarchical Bitmask:** At the `128 B` minimum class, one `256 KiB` super-slab contains `2,048` slots = **`32` leaf `uint64_t` words**, summarized by a single `uint32_t` occupancy bitmask in the super-slab header alongside a global `uint64_t` summary bitmap across super-slabs per size class. Allocations resolve in **2–3 atomic steps** (`atomicAnd` / `atomicOr`).
- **Dynamic Recycling:** When a super-slab's `uint32_t` summary drops to empty, it is unbound from its current size class and returned to the global free super-slab pool.

### 4.2 Epoch-Based Deferred Slab Reclamation

When a streaming/out-of-core pass swaps a `VramxPTE` using 64-bit `atomicExch`:
1. If the returned `old_pte.residency() == RES_VRAM_COMPRESSED`, its `(old_pte.vram_slab_32B, old_pte.bursts())` pair is appended to an **epoch-tagged deferred free queue** (not freed immediately).
2. Active reader warps finishing in the same batch remain safe against use-after-free.
3. At the **batch synchronization boundary** (stream sync / event fence), the runtime advances the epoch and returns queued slabs to their Zone 2 super-slabs.

---

## 5. Inline Codecs & Explicit `vramx::page_view<T>`

### 5.1 Unsigned Min-Subtracted Warp BDI Codec

Each 32-thread warp compresses/decompresses a 4 KB page in **32 steps of 128 bytes** (`32 × 32-bit` words per step):

1. **Base Selection (Signed-Safe):**
   - For unsigned/monotonic indices, compute `min_val = warp_min_u32(val)` and `udelta = val - min_val`.
   - For signed `int32_t` data that can cross `0` (where unsigned `min` would pick `+1` over `-1` and yield `0xFFFFFFFE`), compute `min_i32 = warp_min_i32(val)` and `udelta = static_cast<uint32_t>(val) - static_cast<uint32_t>(min_i32)`, keeping `udelta >= 0` and guaranteeing exact round-trip reconstruction via `min_i32 + udelta` in modular 32-bit arithmetic.
2. **Exact Bit-Width & Power-of-Two Snapping:**
   Compute `max_udelta = warp_max_u32(udelta)`. Because `udelta` is strictly unsigned, `__clz(max_udelta)` gives exact active bits, which are snapped to `{0, 1, 2, 4, 8, 16, 32}` for **branchless lane unpacking** without cross-word `__funnelshift_l` boundary splits.
3. **`RAW_4KB` Fallback:** If total compressed page size exceeds **`96` bursts (`3,072 bytes`)**, compression aborts and emits `CODEC_RAW_4KB` (`128` bursts) to avoid burning ALU cycles on high-entropy payloads.
4. **Instruction Budget:** **~25–45 warp instructions** per 128 B step for compression (min-reduction + max-reduction + ballot/prefix + bit-pack) and **~15–25 warp instructions** per 128 B step for decompression (`~0.5–0.8` warp instructions per 32-bit word).

```cpp
__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int32_t warp_min_i32(int32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Returns snapped power-of-two delta width in {0, 1, 2, 4, 8, 16, 32}
__device__ __forceinline__ uint32_t compute_snapped_bitwidth(uint32_t max_udelta) {
    if (max_udelta == 0u) return 0u;
    uint32_t raw_bits = 32u - __clz(max_udelta);
    if (raw_bits <= 1u)  return 1u;
    if (raw_bits <= 2u)  return 2u;
    if (raw_bits <= 4u)  return 4u;
    if (raw_bits <= 8u)  return 8u;
    if (raw_bits <= 16u) return 16u;
    return 32u;
}
```

### 5.2 `vramx::page_view<T>` Direct Pointer Bypass

- **`RES_ZONE1_ACTIVE` or `CODEC_RAW_4KB`:** `vramx::page_view<T>` resolves the PTE through `WarpTlbEntry` and returns a **direct global memory pointer (`T*`)** with **zero Shared Memory copy overhead**.
- **`RES_ZERO_ELIDED`:** Returns zeroed registers / fills target SMEM slice with `0` without touching Zone 2 DRAM.
- **`RES_VRAM_COMPRESSED` (`BDI_PACKED` / `DELTA_XOR`):** Cooperatively decompresses the 4 KB page across the 32 warp lanes into the caller-supplied `__shared__` tile buffer (`4,096 B`).

---

## 6. Execution Model, Mutations & Host Spillover

### 6.1 `vramx::Runtime::submit(tile_tasks)` & Zone 1 Checkout

Kernels register tile tasks upfront via `vramx::Runtime::submit(tile_tasks)`, declaring read and write virtual page spans per tile:
- **In-Place Writes & Atomics:** Before launching a compute batch, the scheduler checks out declared writable pages into **Zone 1** (`RES_ZONE1_ACTIVE`). Inside the kernel, `STG`, `atomicAdd`, and `atomicCAS` execute natively on Zone 1 addresses using Ampere hardware L1/L2 coherence—no SIMT spinlocks required. Dirty Zone 1 pages are asynchronously recompressed to Zone 2 at batch boundaries.
- **Out-of-Core Partitioned Radix Sort (64 GB):** Implemented as an explicit **3-step tile-aligned pass**—**(1) tile histogram → (2) global prefix sum → (3) contiguous 4 KB bucket emit**—ensuring each CTA writes exclusively to disjoint destination page ranges, compresses each finished 4 KB SMEM tile directly into a new Zone 2 slab, and swaps the PTE via `atomicExch` (pushing any replaced Zone 2 slab to the deferred-free queue).
- **Two-Phase Pointer-Chasing Graph Coalescing:** Indirect workloads first run a fast **frontier bucketing pass** grouping active requests by `(vaddr >> 12)` (`page_id`). Phase 2 then processes bucketed pages so warps decompress each touched 4 KB page into Shared Memory once rather than suffering 32× uncoalesced decompression amplification.

### 6.2 TDR-Safe Inter-Batch Host Prefetch Pipeline

**Rule:** Running GPU kernels **never** spin-wait on host DMA transfers (preventing Windows TDR / compute preemption watchdog timeouts and PCIe-to-VRAM atomic races).

1. **Upfront & Inter-Phase Discovery:** The batch planner inspects declared tile spans (or the Phase 1 frontier bucket list for dynamic graph traversals) to identify `RES_HOST_BACKED` pages.
2. **Double-Buffered DMA:** While Compute Stream B executes Batch $k$, Copy Stream A issues `cudaMemcpyAsync` transfers from pinned compressed System RAM (`cudaHostAlloc`) into Zone 2 staging slabs for Batch $k+1$.
3. **Device PTE Commit:** A lightweight commit kernel atomically transitions staged pages from `RES_HOST_BACKED` to `RES_VRAM_COMPRESSED` before Batch $k+1$ launches.

---

## 7. Calibrated Performance Envelope & Validation Plan

### 7.1 Realistic Capacity & Throughput Envelope (4 GB RTX 2050)

| Working Set Size | Structured / Sparse Data (2×–4× Compressible) | High-Entropy Random Data (1.0× Incompressible) |
| :--- | :--- | :--- |
| **Under ~2.4 GiB** | Fits 100% in compressed Zone 2; elevated effective bandwidth via fewer GDDR6 bursts | Falls back to `CODEC_RAW_4KB` with direct `T*` bypass (**~10% parity** with native VRAM) |
| **~2.4 GiB – 3.6 GiB** | Stays resident in compressed Zone 2 (zero PCIe traffic vs. Unified Memory spilling near ~3.6 GiB) | **Expected Crossover Window:** `libvramx` spills to host RAM earlier than `cudaMallocManaged` (which remains resident in native VRAM) |
| **~4 GiB – 64 GiB** | Inter-batch async DMA streams compressed 4 KB pages over PCIe (**40%–75% less PCIe traffic**) | Out-of-core tiled streaming matches advised `cudaMallocManaged` without page-fault storms or TDR stalls |

### 7.2 Dual Unified Memory Baselines & Metrics

All benchmarks (parallel partitioned radix sort, 3D finite-difference stencils, and two-phase pointer-chasing BFS/SSSP) are evaluated against **both**:
1. **Default `cudaMallocManaged`** (demand page-faulting), and
2. **Advised `cudaMallocManaged`** (`cudaMemAdviseSetPreferredLocation` + `cudaMemPrefetchAsync`).

| Metric | Profiling Tool / Method | Target on 4 GB RTX 2050 |
| :--- | :--- | :--- |
| **Effective Pure-VRAM Capacity** | Max working set before `RES_HOST_BACKED` eviction | **~4.5 GB – 10 GB** (structured/sparse); **~2.4 GB** (incompressible) |
| **Warp BDI Instruction Delta** | Nsight Compute (`ncu`) instruction delta per 4 KB page | **~15–25** warp inst/128 B decompress; **~25–45** warp inst/128 B compress |
| **SMEM TLB Efficiency** | `WarpTlbEntry` hit rate + `dram__bytes_read.sum` | **>85% SMEM TLB hit rate** on tiled stencils & bucketed frontiers |
| **PCIe Byte Reduction** | Nsight Systems (`nsys`) PCIe counters vs. `cudaMemPrefetchAsync` | **40%–75% less PCIe traffic** at `6 GB – 16 GB` compressible working sets |
| **End-to-End Speedup** | Wall-clock kernel + DMA time (`8 GB – 24 GB` dataset) | **1.5×–3.5× faster** on compressible/sparse sets; **~10% parity** below `~2.4 GiB` & above `~4 GiB` |

> **Design Targets vs. Measured Phase 4 Results:** The table above reflects the original v2.0 planning targets. See [README.md](README.md) for measured RTX 2050 benchmarks: native `cudaMalloc` (and `UM-Pref`) leads on in-VRAM (`<= 3 GiB`) and incompressible data (`0.04x–0.17x`), while `libvramx` beats `UM-Pref` across tested over-VRAM (`>= 6.0 GiB`) compressible workloads (`1.90x` on `6 GiB` 3D Jacobi, `2.13x` on `12 GiB` Radix Sort, and `153.25x` on `12 GiB` Graph Traversal).

---

## 8. Phased Implementation Roadmap

1. **Phase 1 — Core Types & Allocator (`vramx_pte.cuh`, `slab_alloc.cuh`):** Implement `VramxPTE`, `WarpTlbEntry`, 256 KB super-slab 2-level bitmap allocator, and epoch deferred-free queue; unit-test concurrent `atomicAnd`/`atomicOr` allocation and recycling.
2. **Phase 2 — Warp Codecs & `page_view<T>` (`bdi_codec.cuh`, `page_view.cuh`):** Implement signed/unsigned warp BDI, `RAW_4KB` direct-pointer bypass, and SMEM TLB lookup; verify bit-exact round-trip across edge inputs (zeros, `-1/+1` zero-crossing, random noise) and profile instruction deltas in `ncu`.
3. **Phase 3 — Tile Scheduler & Host Spillover (`runtime.hpp`, `runtime.cu`):** Build `vramx::Runtime::submit(tile_tasks)`, Zone 1 checkout/eviction, double-buffered `cudaMemcpyAsync` staging, and the PTE commit kernel.
4. **Phase 4 — Workloads & Unified Memory Benchmarks (`bench_suite.cu`):** Implement 3D stencil, 3-step partitioned radix sort, and two-phase frontier graph traversal; benchmark at `2 GB`, `3 GB` (crossover check), `8 GB`, `16 GB`, and `32–64 GB` against default and advised `cudaMallocManaged`.
