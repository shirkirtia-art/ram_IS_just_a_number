# Hardware & Toolchain Compatibility

## 1. Dynamic Sizing vs Hardware Assumptions

VRAMX-AI removes fixed GPU size assumptions cleanly from runtime configuration:
- **C++/CUDA (`runtime.cu`):** `DeviceCapabilities` queries `cuDeviceGetAttribute` at `Runtime::init` (`total_vram_bytes`, `free_vram_bytes`, `sm_major`, `sm_minor`, `max_smem_per_block_optin`, `multiprocessor_count`, `async_engine_count`, `mem_clock_khz`, `mem_bus_width_bits`) and scales `zone1_frames` (`~4%` free VRAM clamped `[64 MiB, 512 MiB]`), `zone2_superslabs` (`~70%` free VRAM), and `native_headroom_margin_bytes` (`max(256 MiB, 6% total VRAM)`).
- **Python (`vramx.Runtime.enable_ai_optimization`):** Derives Zone 1/2 budgets proportionally from `torch.cuda.get_device_properties(device_id).total_memory` when no explicit `VramxAIConfig` is passed, and automatically falls back to CPU execution when `torch.cuda.is_available()` is false (note `vramx.Runtime` C library itself requires CUDA Driver initialization).

## 2. Tested & Pending Hardware / Build Matrix

| Configuration | Status | Notes |
| :--- | :--- | :--- |
| NVIDIA RTX 2050 (`sm_86`, 4 GB VRAM), CUDA 13.0 Driver + NVRTC (`USE_NVRTC=1`, `g++`) | **Verified** | Full C++ tests (`test_phase1`–`test_phase3`), `libvramx.so`, Python `test_vramx_ai.py`, `bench_vramx_ai.py` |
| NVIDIA Ampere/Ada/Hopper (`sm_80`, `sm_86`, `sm_89`) via `nvcc` (`USE_NVRTC=0`) | **Statically audited / CI-ready, Unverified locally** | `.github/workflows/build.yml` targets CUDA Toolkit on `ubuntu-latest`; `nvcc` binary absent on local test host |
| Zone 4 SSD `Zone4DiskStore` & C `DiskSlabPool` `pread`/`pwrite` | **Verified** | Tested on Linux x86_64 filesystem (`/tmp`) with CRC32 validation |
| C `DiskSlabPool` `io_uring` raw syscalls | **Implemented, Unverified locally** | `SYS_io_uring_setup` returns `ENOSYS` in the container kernel; runtime automatically engages `pread`/`pwrite` fallback |
| OCP FP8 E4M3 (`torch.float8_e4m3fn`) quantization | **Verified (emulated/cast path)** | Works on PyTorch `2.12.0+cu130` on `sm_86` via float32 scale + cast (`FP8_E4M3`) |
