#pragma once

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vramx_pte.cuh"

namespace vramx {

struct DiskIoOp {
    uint64_t file_offset = 0ull;
    void* buf = nullptr;
    uint32_t len = 0u;
};

// Tier-4 NVMe swap slab pool using Linux io_uring raw syscalls with automatic
// pread/pwrite fallback when io_uring_setup returns ENOSYS/EPERM.
class DiskSlabPool {
public:
    DiskSlabPool() = default;
    ~DiskSlabPool() { close(); }

    DiskSlabPool(const DiskSlabPool&) = delete;
    DiskSlabPool& operator=(const DiskSlabPool&) = delete;

    bool open(const std::string& path, uint64_t max_bytes, uint32_t queue_depth = 128u) {
        close();
        if (path.empty() || max_bytes < static_cast<uint64_t>(VRAMX_PAGE_BYTES)) {
            return false;
        }
        int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            return false;
        }

        fd_ = fd;
        path_ = path;
        max_bytes_ = (max_bytes / VRAMX_BURST_BYTES) * VRAMX_BURST_BYTES;
        max_bursts_32B_ = max_bytes_ >> VRAMX_BURST_SHIFT;
        next_bump_32B_ = 0ull;
        used_bytes_ = 0ull;
        peak_used_bytes_ = 0ull;
        for (uint32_t c = 0u; c < VRAMX_NUM_SIZE_CLASSES; ++c) {
            free_lists_[c].clear();
        }

        init_io_uring(queue_depth);
        return true;
    }

    void close() {
        teardown_io_uring();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (!path_.empty()) {
            ::unlink(path_.c_str());
            path_.clear();
        }
        max_bytes_ = 0ull;
        max_bursts_32B_ = 0ull;
        next_bump_32B_ = 0ull;
        used_bytes_ = 0ull;
        for (uint32_t c = 0u; c < VRAMX_NUM_SIZE_CLASSES; ++c) {
            free_lists_[c].clear();
        }
    }

    bool is_open() const { return fd_ >= 0; }
    bool io_uring_active() const { return io_uring_active_; }
    uint64_t capacity_bytes() const { return max_bytes_; }
    uint64_t used_bytes() const { return used_bytes_; }
    uint64_t peak_used_bytes() const { return peak_used_bytes_; }
    const std::string& path() const { return path_; }

    // Contiguous multi-slab bump allocation for coalesced 4-8 MiB sequential spills.
    uint64_t alloc_contiguous_run(uint32_t total_bursts) {
        if (fd_ < 0 || total_bursts == 0u) return UINT64_MAX;
        if (next_bump_32B_ + static_cast<uint64_t>(total_bursts) > max_bursts_32B_) {
            return UINT64_MAX;
        }
        uint64_t start = next_bump_32B_;
        next_bump_32B_ += static_cast<uint64_t>(total_bursts);
        used_bytes_ += static_cast<uint64_t>(total_bursts) * VRAMX_BURST_BYTES;
        if (used_bytes_ > peak_used_bytes_) peak_used_bytes_ = used_bytes_;
        return start;
    }

    // Individual 32B-aligned slab allocation preferring recycled free-list slots.
    uint64_t alloc_disk_slab(uint32_t raw_bursts) {
        if (fd_ < 0) return UINT64_MAX;
        int cls = burst_to_size_class(raw_bursts);
        if (cls < 0) return UINT64_MAX;
        uint32_t cb = size_class_bursts(cls);

        if (!free_lists_[cls].empty()) {
            uint64_t idx = free_lists_[cls].back();
            free_lists_[cls].pop_back();
            used_bytes_ += static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
            if (used_bytes_ > peak_used_bytes_) peak_used_bytes_ = used_bytes_;
            return idx;
        }
        return alloc_contiguous_run(cb);
    }

    void free_disk_slab(uint64_t disk_slab_idx_32B, uint32_t quantized_bursts) {
        if (fd_ < 0) return;
        int cls = burst_to_size_class(quantized_bursts);
        if (cls < 0) return;
        uint32_t cb = size_class_bursts(cls);
        uint64_t bytes = static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
        free_lists_[cls].push_back(disk_slab_idx_32B);
        used_bytes_ = (used_bytes_ >= bytes) ? (used_bytes_ - bytes) : 0ull;
        if (used_bytes_ == 0ull) {
            next_bump_32B_ = 0ull;
            for (uint32_t c = 0u; c < VRAMX_NUM_SIZE_CLASSES; ++c) {
                free_lists_[c].clear();
            }
        }
    }

    bool write_batch(std::vector<DiskIoOp> ops, uint64_t& out_bytes, uint64_t& out_ops) {
        return submit_rw_batch(true, std::move(ops), out_bytes, out_ops);
    }

    bool read_batch(std::vector<DiskIoOp> ops, uint64_t& out_bytes, uint64_t& out_ops) {
        return submit_rw_batch(false, std::move(ops), out_bytes, out_ops);
    }

    // Read sorted adjacent disk extents in single 4-8 MiB sequential syscalls, then scatter to host slabs.
    bool read_coalesced_scatter(std::vector<DiskIoOp> ops, uint64_t& out_bytes, uint64_t& out_ops) {
        if (fd_ < 0) return false;
        if (ops.empty()) return true;
        std::sort(ops.begin(), ops.end(), [](const DiskIoOp& a, const DiskIoOp& b) {
            return a.file_offset < b.file_offset;
        });

        size_t i = 0u;
        while (i < ops.size()) {
            if (ops[i].len == 0u || ops[i].buf == nullptr) {
                ++i;
                continue;
            }
            size_t j = i + 1u;
            uint64_t group_start = ops[i].file_offset;
            uint64_t group_end = group_start + ops[i].len;
            while (j < ops.size()) {
                if (ops[j].len == 0u || ops[j].buf == nullptr) {
                    ++j;
                    continue;
                }
                if (ops[j].file_offset == group_end &&
                    (group_end - group_start) + ops[j].len <= kMaxCoalescedOpBytes) {
                    group_end += ops[j].len;
                    ++j;
                } else {
                    break;
                }
            }

            if (j == i + 1u) {
                if (!submit_rw_batch(false, {ops[i]}, out_bytes, out_ops)) return false;
            } else {
                uint32_t total_len = static_cast<uint32_t>(group_end - group_start);
                if (read_scratch_.size() < total_len) {
                    read_scratch_.resize(total_len);
                }
                if (!submit_rw_batch(false, {DiskIoOp{group_start, read_scratch_.data(), total_len}},
                                     out_bytes, out_ops)) {
                    return false;
                }
                for (size_t k = i; k < j; ++k) {
                    if (ops[k].len == 0u || ops[k].buf == nullptr) continue;
                    size_t off = static_cast<size_t>(ops[k].file_offset - group_start);
                    std::memcpy(ops[k].buf, read_scratch_.data() + off, ops[k].len);
                }
            }
            i = j;
        }
        return true;
    }

private:
    static constexpr uint32_t kMaxCoalescedOpBytes = 8u * 1024u * 1024u;

    static long sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
#ifdef SYS_io_uring_setup
        return ::syscall(SYS_io_uring_setup, entries, p);
#else
        (void)entries;
        (void)p;
        errno = ENOSYS;
        return -1;
#endif
    }

    static long sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
#ifdef SYS_io_uring_enter
        return ::syscall(SYS_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
#else
        (void)fd;
        (void)to_submit;
        (void)min_complete;
        (void)flags;
        errno = ENOSYS;
        return -1;
#endif
    }

    static long sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
#ifdef SYS_io_uring_register
        return ::syscall(SYS_io_uring_register, fd, opcode, arg, nr_args);
#else
        (void)fd;
        (void)opcode;
        (void)arg;
        (void)nr_args;
        errno = ENOSYS;
        return -1;
#endif
    }

    void init_io_uring(uint32_t queue_depth) {
        teardown_io_uring();
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));
        long rfd = sys_io_uring_setup(queue_depth, &params);
        if (rfd < 0) {
            // ENOSYS / EPERM -> automatic pread/pwrite fallback
            io_uring_active_ = false;
            return;
        }
        ring_fd_ = static_cast<int>(rfd);
        sq_entries_ = params.sq_entries;
        sq_ring_sz_ = static_cast<size_t>(params.sq_off.array) +
                      static_cast<size_t>(params.sq_entries) * sizeof(__u32);
        cq_ring_sz_ = static_cast<size_t>(params.cq_off.cqes) +
                      static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);

        single_mmap_ = (params.features & IORING_FEAT_SINGLE_MMAP) != 0u;
        size_t sq_map_sz = single_mmap_ ? std::max(sq_ring_sz_, cq_ring_sz_) : sq_ring_sz_;
        sq_ring_sz_ = sq_map_sz;

        void* sq_ptr = ::mmap(
            nullptr, sq_map_sz, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            teardown_io_uring();
            return;
        }
        sq_ring_ptr_ = sq_ptr;

        if (single_mmap_) {
            cq_ring_ptr_ = sq_ptr;
        } else {
            void* cq_ptr = ::mmap(
                nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                teardown_io_uring();
                return;
            }
            cq_ring_ptr_ = cq_ptr;
        }

        sqes_sz_ = static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
        void* sqe_ptr = ::mmap(
            nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
        if (sqe_ptr == MAP_FAILED) {
            teardown_io_uring();
            return;
        }
        sqes_ = static_cast<struct io_uring_sqe*>(sqe_ptr);

        auto* sq_bytes = static_cast<uint8_t*>(sq_ring_ptr_);
        auto* cq_bytes = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_  = reinterpret_cast<__u32*>(sq_bytes + params.sq_off.head);
        sq_tail_  = reinterpret_cast<__u32*>(sq_bytes + params.sq_off.tail);
        sq_mask_  = *reinterpret_cast<const __u32*>(sq_bytes + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<__u32*>(sq_bytes + params.sq_off.array);

        cq_head_  = reinterpret_cast<__u32*>(cq_bytes + params.cq_off.head);
        cq_tail_  = reinterpret_cast<__u32*>(cq_bytes + params.cq_off.tail);
        cq_mask_  = *reinterpret_cast<const __u32*>(cq_bytes + params.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cq_bytes + params.cq_off.cqes);

        // Probe file registration safely (non-fatal if unsupported)
        if (fd_ >= 0) {
            (void)sys_io_uring_register(ring_fd_, 0u /*IORING_REGISTER_BUFFERS*/, nullptr, 0u);
        }
        io_uring_active_ = true;
    }

    void teardown_io_uring() {
        io_uring_active_ = false;
        if (sqes_ != nullptr) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
            sqes_sz_ = 0u;
        }
        if (cq_ring_ptr_ != nullptr && !single_mmap_) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        cq_ring_ptr_ = nullptr;
        cq_ring_sz_ = 0u;
        if (sq_ring_ptr_ != nullptr) {
            ::munmap(sq_ring_ptr_, sq_ring_sz_);
            sq_ring_ptr_ = nullptr;
            sq_ring_sz_ = 0u;
        }
        single_mmap_ = false;
        sq_head_ = sq_tail_ = sq_array_ = nullptr;
        cq_head_ = cq_tail_ = nullptr;
        cqes_ = nullptr;
        sq_mask_ = cq_mask_ = sq_entries_ = 0u;
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
    }

    static std::vector<DiskIoOp> coalesce_ops(std::vector<DiskIoOp> ops) {
        std::vector<DiskIoOp> merged;
        if (ops.empty()) return merged;
        std::sort(ops.begin(), ops.end(), [](const DiskIoOp& a, const DiskIoOp& b) {
            return a.file_offset < b.file_offset;
        });
        merged.reserve(ops.size());
        for (const DiskIoOp& op : ops) {
            if (op.len == 0u || op.buf == nullptr) continue;
            if (!merged.empty()) {
                DiskIoOp& back = merged.back();
                auto* back_end_ptr = static_cast<uint8_t*>(back.buf) + back.len;
                if (back.file_offset + back.len == op.file_offset &&
                    back_end_ptr == static_cast<const uint8_t*>(op.buf) &&
                    back.len + op.len <= kMaxCoalescedOpBytes) {
                    back.len += op.len;
                    continue;
                }
            }
            merged.push_back(op);
        }
        return merged;
    }

    bool submit_rw_batch(bool is_write, std::vector<DiskIoOp> ops, uint64_t& out_bytes, uint64_t& out_ops) {
        if (fd_ < 0) return false;
        std::vector<DiskIoOp> merged = coalesce_ops(std::move(ops));
        if (merged.empty()) return true;

        if (io_uring_active_) {
            return submit_uring(is_write, merged, out_bytes, out_ops);
        }
        return submit_posix(is_write, merged, out_bytes, out_ops);
    }

    bool submit_posix(bool is_write, const std::vector<DiskIoOp>& ops, uint64_t& out_bytes, uint64_t& out_ops) {
        for (const DiskIoOp& op : ops) {
            uint32_t done = 0u;
            auto* ptr = static_cast<uint8_t*>(op.buf);
            while (done < op.len) {
                uint32_t rem = op.len - done;
                ssize_t r = is_write
                    ? ::pwrite(fd_, ptr + done, rem, static_cast<off_t>(op.file_offset + done))
                    : ::pread(fd_, ptr + done, rem, static_cast<off_t>(op.file_offset + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) {
                    return false;
                }
                done += static_cast<uint32_t>(r);
            }
            out_bytes += op.len;
            out_ops++;
        }
        return true;
    }

    bool submit_uring(bool is_write, std::vector<DiskIoOp> ops, uint64_t& out_bytes, uint64_t& out_ops) {
        std::vector<DiskIoOp> pending = std::move(ops);
        while (!pending.empty()) {
            uint32_t depth = std::max(1u, sq_entries_);
            uint32_t batch = std::min<uint32_t>(static_cast<uint32_t>(pending.size()), depth);
            __u32 tail = __atomic_load_n(sq_tail_, __ATOMIC_RELAXED);

            for (uint32_t i = 0u; i < batch; ++i) {
                __u32 idx = tail & sq_mask_;
                struct io_uring_sqe* sqe = &sqes_[idx];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = is_write ? IORING_OP_WRITE : IORING_OP_READ;
                sqe->fd = fd_;
                sqe->off = pending[i].file_offset;
                sqe->addr = reinterpret_cast<__u64>(pending[i].buf);
                sqe->len = pending[i].len;
                sqe->user_data = static_cast<__u64>(i);
                sq_array_[idx] = idx;
                tail++;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

            unsigned to_submit = batch;
            unsigned completed = 0u;
            std::vector<DiskIoOp> retries;
            while (completed < batch) {
                long ret = sys_io_uring_enter(
                    ring_fd_, to_submit, batch - completed, IORING_ENTER_GETEVENTS);
                if (ret < 0) {
                    if (errno == EINTR || errno == EAGAIN) {
                        to_submit = 0u;
                        continue;
                    }
                    return false;
                }
                to_submit = 0u;

                __u32 c_head = __atomic_load_n(cq_head_, __ATOMIC_RELAXED);
                __u32 c_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                while (c_head != c_tail) {
                    const struct io_uring_cqe* cqe = &cqes_[c_head & cq_mask_];
                    uint32_t i = static_cast<uint32_t>(cqe->user_data);
                    int32_t res = cqe->res;
                    c_head++;
                    completed++;
                    if (i >= batch) return false;
                    const DiskIoOp& orig = pending[i];
                    if (res == -EINTR || res == -EAGAIN) {
                        retries.push_back(orig);
                    } else if (res <= 0) {
                        __atomic_store_n(cq_head_, c_head, __ATOMIC_RELEASE);
                        return false;
                    } else if (static_cast<uint32_t>(res) < orig.len) {
                        DiskIoOp rem{};
                        rem.file_offset = orig.file_offset + static_cast<uint64_t>(res);
                        rem.buf = static_cast<uint8_t*>(orig.buf) + res;
                        rem.len = orig.len - static_cast<uint32_t>(res);
                        retries.push_back(rem);
                        out_bytes += static_cast<uint32_t>(res);
                    } else {
                        out_bytes += orig.len;
                        out_ops++;
                    }
                }
                __atomic_store_n(cq_head_, c_head, __ATOMIC_RELEASE);
            }

            if (!retries.empty()) {
                std::vector<DiskIoOp> rest;
                rest.swap(retries);
                for (size_t j = batch; j < pending.size(); ++j) {
                    rest.push_back(pending[j]);
                }
                pending.swap(rest);
            } else {
                pending.erase(pending.begin(), pending.begin() + batch);
            }
        }
        return true;
    }

    int fd_ = -1;
    std::string path_;
    uint64_t max_bytes_ = 0ull;
    uint64_t max_bursts_32B_ = 0ull;
    uint64_t next_bump_32B_ = 0ull;
    uint64_t used_bytes_ = 0ull;
    uint64_t peak_used_bytes_ = 0ull;
    std::vector<uint64_t> free_lists_[VRAMX_NUM_SIZE_CLASSES];

    bool io_uring_active_ = false;
    bool single_mmap_ = false;
    int ring_fd_ = -1;
    void* sq_ring_ptr_ = nullptr;
    void* cq_ring_ptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sq_ring_sz_ = 0u;
    size_t cq_ring_sz_ = 0u;
    size_t sqes_sz_ = 0u;
    __u32 sq_entries_ = 0u;
    __u32* sq_head_ = nullptr;
    __u32* sq_tail_ = nullptr;
    __u32 sq_mask_ = 0u;
    __u32* sq_array_ = nullptr;
    __u32* cq_head_ = nullptr;
    __u32* cq_tail_ = nullptr;
    __u32 cq_mask_ = 0u;
    struct io_uring_cqe* cqes_ = nullptr;
    std::vector<uint8_t> read_scratch_;
};

} // namespace vramx
