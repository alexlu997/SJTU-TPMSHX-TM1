#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tpmshx {

namespace detail {
inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    asm volatile("yield" ::: "memory");
#endif
#else
    std::this_thread::yield();
#endif
}
}  // namespace detail

// Low-latency persistent C++17 worker pool with zero external runtime
// dependencies (compatible with Windows MSVC and macOS AppleClang).
// Uses generation-counter atomic dispatch with bounded spin-before-sleep
// so tightly spaced multigrid / Krylov barriers avoid OS wakeup overhead
// while idle threads consume zero CPU.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t max_threads = 1) {
        resize(max_threads);
    }

    ~ThreadPool() {
        shutdown();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t thread_count() const noexcept {
        return workers_.size() + 1;
    }

    void resize(std::size_t requested_threads) {
        std::lock_guard<std::mutex> dlock(dispatch_mutex_);
        const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        const std::size_t target = std::clamp<std::size_t>(requested_threads, 1, hw);
        const std::size_t target_workers = target > 1 ? target - 1 : 0;
        if (target_workers == workers_.size()) return;
        shutdown_locked();
        if (target_workers == 0) return;
        stopping_.store(false, std::memory_order_release);
        workers_.reserve(target_workers);
        for (std::size_t i = 0; i < target_workers; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    // Execute fn(chunk_begin, chunk_end, chunk_index) across [begin, end).
    // Falls back to serial execution when work is small, pool has 1 thread,
    // or called recursively from inside a worker of the same pool.
    template <class Func>
    void parallel_for_chunks(std::size_t begin, std::size_t end,
                             std::size_t min_chunk_size, Func&& fn) {
        if (end <= begin) return;
        const std::size_t total = end - begin;
        const std::size_t threads = thread_count();
        if (threads <= 1 || total <= min_chunk_size || active_pool_ == this) {
            fn(begin, end, std::size_t{0});
            return;
        }
        const std::size_t max_chunks = std::max<std::size_t>(1, total / std::max<std::size_t>(1, min_chunk_size));
        const std::size_t num_chunks = std::min<std::size_t>(threads, max_chunks);
        if (num_chunks <= 1) {
            fn(begin, end, std::size_t{0});
            return;
        }

        std::lock_guard<std::mutex> dlock(dispatch_mutex_);
        const std::size_t active_threads = workers_.size() + 1;
        if (active_threads <= 1) {
            fn(begin, end, std::size_t{0});
            return;
        }
        const std::size_t clamped_chunks = std::min<std::size_t>(active_threads, max_chunks);
        if (clamped_chunks <= 1) {
            fn(begin, end, std::size_t{0});
            return;
        }

        using FnType = std::decay_t<Func>;
        const FnType* fn_ptr = &fn;
        auto invoker = [](const void* ctx, std::size_t c_begin, std::size_t c_end, std::size_t c_idx) {
            (*static_cast<const FnType*>(ctx))(c_begin, c_end, c_idx);
        };

        Job job;
        job.begin = begin;
        job.total = total;
        job.num_chunks = clamped_chunks;
        job.ctx = fn_ptr;
        job.invoke = invoker;
        job.next_chunk.store(0, std::memory_order_relaxed);
        job.remaining.store(clamped_chunks, std::memory_order_relaxed);

        current_job_.store(&job, std::memory_order_release);
        const std::uint64_t next_gen = generation_.load(std::memory_order_relaxed) + 1;
        generation_.store(next_gen, std::memory_order_seq_cst);

        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mutex_);
            sleep_cv_.notify_all();
        }

        // Caller participates immediately.
        run_job(&job, true);

        // Wait for all participating workers to finish this job before job leaves stack.
        if (job.remaining.load(std::memory_order_acquire) > 0) {
            for (int spin = 0; spin < 2048; ++spin) {
                if (job.remaining.load(std::memory_order_acquire) == 0) break;
                detail::cpu_pause();
            }
            if (job.remaining.load(std::memory_order_acquire) > 0) {
                std::unique_lock<std::mutex> lk(job.done_mutex);
                job.done_cv.wait(lk, [&] {
                    return job.remaining.load(std::memory_order_acquire) == 0;
                });
            }
        }

        // Ensure no worker starts reading `job` after we return: every worker that
        // observed `next_gen` either claimed a chunk (counted in job.remaining) or
        // saw next_chunk >= num_chunks before touching job again. Clear pointer
        // and wait until all workers that entered this generation have exited.
        // Note: workers never dereference current_job_ after seeing chunk >= num_chunks,
        // and we guarantee full visibility via worker_done_ counter on the job itself.
        current_job_.store(nullptr, std::memory_order_seq_cst);
        while (in_flight_workers_.load(std::memory_order_seq_cst) > 0) {
            detail::cpu_pause();
        }

        if (job.exception) {
            std::rethrow_exception(job.exception);
        }
    }

    template <class Func>
    void parallel_for(std::size_t begin, std::size_t end,
                      std::size_t min_chunk_size, Func&& fn) {
        parallel_for_chunks(begin, end, min_chunk_size,
            [&](std::size_t c_begin, std::size_t c_end, std::size_t) {
                fn(c_begin, c_end);
            });
    }

    // Deterministic parallel reduction: computes one partial value per chunk
    // and reduces chunks in fixed index order [0..num_chunks-1].
    template <class T, class MapChunk, class Reduce>
    T parallel_reduce(std::size_t begin, std::size_t end,
                      std::size_t min_chunk_size, T identity,
                      MapChunk&& map_chunk, Reduce&& reduce) {
        if (end <= begin) return identity;
        const std::size_t total = end - begin;
        const std::size_t threads = thread_count();
        if (threads <= 1 || total <= min_chunk_size || active_pool_ == this) {
            return map_chunk(begin, end);
        }
        const std::size_t max_chunks = std::max<std::size_t>(1, total / std::max<std::size_t>(1, min_chunk_size));
        const std::size_t num_chunks = std::min<std::size_t>(threads, max_chunks);
        if (num_chunks <= 1) {
            return map_chunk(begin, end);
        }
        std::vector<T> partials(num_chunks, identity);
        parallel_for_chunks(begin, end, min_chunk_size,
            [&](std::size_t c_begin, std::size_t c_end, std::size_t c_idx) {
                partials[c_idx] = map_chunk(c_begin, c_end);
            });
        T acc = identity;
        for (std::size_t i = 0; i < num_chunks; ++i) {
            acc = reduce(acc, partials[i]);
        }
        return acc;
    }

private:
    struct Job {
        std::size_t begin = 0;
        std::size_t total = 0;
        std::size_t num_chunks = 0;
        const void* ctx = nullptr;
        void (*invoke)(const void*, std::size_t, std::size_t, std::size_t) = nullptr;
        std::atomic<std::size_t> next_chunk{0};
        std::atomic<std::size_t> remaining{0};
        std::mutex exc_mutex;
        std::exception_ptr exception;
        std::mutex done_mutex;
        std::condition_variable done_cv;
    };

    void run_job(Job* job, bool is_caller) noexcept {
        ThreadPool* prev = active_pool_;
        active_pool_ = this;
        const std::size_t num_chunks = job->num_chunks;
        const std::size_t begin = job->begin;
        const std::size_t total = job->total;
        while (true) {
            const std::size_t idx = job->next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_chunks) break;
            const std::size_t c_begin = begin + (total * idx) / num_chunks;
            const std::size_t c_end = begin + (total * (idx + 1)) / num_chunks;
            try {
                job->invoke(job->ctx, c_begin, c_end, idx);
            } catch (...) {
                std::lock_guard<std::mutex> lock(job->exc_mutex);
                if (!job->exception) job->exception = std::current_exception();
            }
            if (job->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                if (!is_caller) {
                    std::lock_guard<std::mutex> lk(job->done_mutex);
                    job->done_cv.notify_one();
                }
            }
        }
        active_pool_ = prev;
    }

    void worker_loop() {
        std::uint64_t seen_gen = generation_.load(std::memory_order_acquire);
        while (true) {
            // Bounded spin-wait (~40-80 us) to catch consecutive multigrid/Krylov barriers
            // without paying OS condition_variable sleep/wakeup latency.
            std::uint64_t gen = generation_.load(std::memory_order_acquire);
            if (gen == seen_gen && !stopping_.load(std::memory_order_acquire)) {
                for (int spin = 0; spin < 4096; ++spin) {
                    detail::cpu_pause();
                    gen = generation_.load(std::memory_order_acquire);
                    if (gen != seen_gen || stopping_.load(std::memory_order_acquire)) break;
                }
            }
            if (gen == seen_gen) {
                if (stopping_.load(std::memory_order_acquire)) return;
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock<std::mutex> lk(sleep_mutex_);
                    sleep_cv_.wait(lk, [&] {
                        return stopping_.load(std::memory_order_acquire)
                            || generation_.load(std::memory_order_seq_cst) != seen_gen;
                    });
                }
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                if (stopping_.load(std::memory_order_acquire)) return;
                gen = generation_.load(std::memory_order_acquire);
            }
            seen_gen = gen;
            in_flight_workers_.fetch_add(1, std::memory_order_seq_cst);
            Job* job = current_job_.load(std::memory_order_seq_cst);
            if (job != nullptr) {
                run_job(job, false);
            }
            in_flight_workers_.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    void shutdown() {
        std::lock_guard<std::mutex> dlock(dispatch_mutex_);
        shutdown_locked();
    }

    void shutdown_locked() {
        if (workers_.empty()) return;
        stopping_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mutex_);
            sleep_cv_.notify_all();
        }
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        stopping_.store(false, std::memory_order_release);
    }

    static inline thread_local ThreadPool* active_pool_ = nullptr;

    std::mutex dispatch_mutex_;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> generation_{0};
    std::atomic<Job*> current_job_{nullptr};
    std::atomic<std::size_t> in_flight_workers_{0};
    std::atomic<std::size_t> sleeping_workers_{0};
    std::atomic<bool> stopping_{false};
    std::mutex sleep_mutex_;
    std::condition_variable sleep_cv_;
};

}  // namespace tpmshx
