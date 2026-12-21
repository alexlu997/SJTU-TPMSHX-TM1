#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tpmshx {

// Lightweight persistent C++17 worker pool with zero external runtime
// dependencies (compatible with Windows MSVC and macOS AppleClang).
// Owned by solver instances rather than static globals so worker threads join
// cleanly before DLL unload.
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
        const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        const std::size_t target = std::clamp<std::size_t>(requested_threads, 1, hw);
        const std::size_t target_workers = target > 1 ? target - 1 : 0;
        if (target_workers == workers_.size()) return;
        shutdown();
        if (target_workers == 0) return;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = false;
        }
        workers_.reserve(target_workers);
        for (std::size_t i = 0; i < target_workers; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    // Execute fn(chunk_begin, chunk_end, chunk_index) across [begin, end).
    // Falls back to serial execution when work is small or pool has 1 thread.
    template <class Func>
    void parallel_for_chunks(std::size_t begin, std::size_t end,
                             std::size_t min_chunk_size, Func&& fn) {
        if (end <= begin) return;
        const std::size_t total = end - begin;
        const std::size_t threads = thread_count();
        if (threads <= 1 || total <= min_chunk_size) {
            fn(begin, end, std::size_t{0});
            return;
        }
        const std::size_t max_chunks = std::max<std::size_t>(1, total / std::max<std::size_t>(1, min_chunk_size));
        const std::size_t num_chunks = std::min<std::size_t>(threads, max_chunks);
        if (num_chunks <= 1) {
            fn(begin, end, std::size_t{0});
            return;
        }

        Group group;
        group.begin = begin;
        group.end = end;
        group.total = total;
        group.num_chunks = num_chunks;
        // Every participant (caller + num_chunks-1 queued worker tokens) must
        // exit run_group before Group is destroyed on the caller's stack.
        group.active_participants.store(num_chunks, std::memory_order_relaxed);
        group.fn = [&](std::size_t c_begin, std::size_t c_end, std::size_t c_idx) {
            fn(c_begin, c_end, c_idx);
        };

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            for (std::size_t w = 1; w < num_chunks; ++w) {
                queue_.push_back(&group);
            }
        }
        queue_cv_.notify_all();

        // Calling thread participates immediately until all chunks are claimed.
        const bool caller_last = run_group(&group);
        if (!caller_last) {
            std::unique_lock<std::mutex> lock(group.done_mutex);
            group.done_cv.wait(lock, [&] { return group.all_done; });
        }
        if (group.exception) {
            std::rethrow_exception(group.exception);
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
        if (threads <= 1 || total <= min_chunk_size) {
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
    struct Group {
        std::size_t begin = 0;
        std::size_t end = 0;
        std::size_t total = 0;
        std::size_t num_chunks = 0;
        std::atomic<std::size_t> next_chunk{0};
        std::atomic<std::size_t> active_participants{0};
        std::function<void(std::size_t, std::size_t, std::size_t)> fn;
        std::mutex exc_mutex;
        std::exception_ptr exception;
        std::mutex done_mutex;
        std::condition_variable done_cv;
        bool all_done = false;
    };

    // Returns true iff this participant was the last to exit the group.
    static bool run_group(Group* group) noexcept {
        while (true) {
            const std::size_t idx = group->next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (idx >= group->num_chunks) break;
            const std::size_t c_begin = group->begin + (group->total * idx) / group->num_chunks;
            const std::size_t c_end = group->begin + (group->total * (idx + 1)) / group->num_chunks;
            try {
                group->fn(c_begin, c_end, idx);
            } catch (...) {
                std::lock_guard<std::mutex> lock(group->exc_mutex);
                if (!group->exception) group->exception = std::current_exception();
            }
        }
        if (group->active_participants.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lock(group->done_mutex);
            group->all_done = true;
            group->done_cv.notify_one();
            return true;
        }
        return false;
    }

    void worker_loop() {
        while (true) {
            Group* group = nullptr;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) return;
                group = queue_.front();
                queue_.pop_front();
            }
            if (group) run_group(group);
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_.clear();
            stopping_ = false;
        }
    }

    std::vector<std::thread> workers_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<Group*> queue_;
    bool stopping_ = false;
};

}  // namespace tpmshx
