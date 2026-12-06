# NVIDIA RTX 2050 (4 GB GDDR6) — VRAM Array Organization Notes

## 1. Recorded VRAM Array Specifications

- **Channels:** `4` channels total (64-bit aggregate bus across 2 × 16 Gb GDDR6 chips, 2 channels per chip).
- **Banks:** `16` banks per channel (`4`-bit bank address, `BA[3:0]`) → **`32` banks per chip** and **`64` banks total** across the GPU's 4 GB VRAM.
- **Cell Rows:** `32,768` rows per bank (`15`-bit row address, `R[14:0]`). *(See [Section 3](#3-math--jedec-16-gb-gddr6-addressing-check) regarding `R[14:0]` vs. `R[13:0]` in x16 mode.)*
- **Cell Columns:** `2,048` columns per row (`11`-bit total column depth per `x16` word), addressed as **`128` burst-aligned column locations** (`7`-bit column address, `C[6:0]`), because GDDR6 uses a fixed `16`-word (`16n`) prefetch burst per column command.

---

## 2. Hierarchy & Access Granularity Summary

```text
RTX 2050 VRAM (4 GB, 64-bit GDDR6)
 ├── 2 GDDR6 Chips (16 Gb / 2 GB each, dual-channel)
 │    └── 4 Independent 16-bit Channels total
 │         └── 16 Banks per channel (BA[3:0]) ──► 64 Banks total
 │              └── Rows per bank (R[13:0] in x16 / R[14:0] in x8)
 │                   └── 128 Burst Column Locations (C[6:0])
 │                        └── 16n Prefetch Burst = 32 Bytes per READ/WRITE
```

- **Minimum Column Transfer (x16 channel):** `16 words × 16 bits = 256 bits = 32 bytes` per column command.
- **Row Buffer (Page) Size (x16 channel):** `128 bursts × 32 bytes = 4,096 bytes (4 KB)` per open row in a bank.

---

## 3. Math & JEDEC 16 Gb GDDR6 Addressing Check

Checking total capacity from the raw dimensions above:

| Parameter | Recorded (`R[14:0]` + `x16`) | Standard 16 Gb GDDR6 (`x16` Mode) | Standard 16 Gb GDDR6 (`x8` Mode) |
| :--- | :--- | :--- | :--- |
| **Channels (4 GB GPU)** | 4 × 16-bit | 4 × 16-bit | 4 × 8-bit (or 8 × 8-bit clamshell) |
| **Banks per Channel** | 16 (`BA[3:0]`) | 16 (`BA[3:0]`) | 16 (`BA[3:0]`) |
| **Rows per Bank** | 32,768 (`R[14:0]`) | **16,384 (`R[13:0]`)** | 32,768 (`R[14:0]`) |
| **Columns / Burst** | 128 (`C[6:0]`) × 16 × 16-bit | 128 (`C[6:0]`) × 16 × 16-bit | 128 (`C[6:0]`) × 16 × 8-bit |
| **Row Buffer (Page) Size** | 4 KB | **4 KB** | **2 KB** |
| **Per-Bank Capacity** | 128 MB *(1 Gb)* | **64 MB *(512 Mb)*** | **64 MB *(512 Mb)*** |
| **Total (64 Banks)** | **8 GB** *(exceeds 4 GB)* | **4 GB** | **4 GB** |

- **Takeaway:** On a standard 16 Gb (2 GB) GDDR6 chip (two 8 Gb channels), each 16-bank channel has **64 MB per bank** (512 Mb/bank). In **`x16` mode** (4 KB page, 2,048 x16 columns), the row address is **`R[13:0]` (14 bits = 16,384 rows)**; **`R[14:0]` (15 bits = 32,768 rows)** applies to **`x8` mode** (2 KB page). With `R[14:0]` *and* 2,048 `x16` columns across 64 banks, the array would total **8 GB** rather than 4 GB.
