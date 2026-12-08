#pragma once

#include "tpmshx/full_3d.hpp"

namespace tpmshx::detail {

// The native test bridge can observe or hold a complete boundary. A saved
// production run supplies no observer. Events have no checkpoint fields.
struct CheckpointFlowProbe {
enum class Event { launch, setup, forked, before_a, after_a, before_b, after_b, before_join,
                       handoff, joined, discard, adopt, replay_begin, replay, draft, failed };
    void (*observe)(void*, Event, std::size_t);
    void* context;
    static Full3DPhase step(Full3DRun& run, bool allow_pair, CheckpointFlowProbe& probe) {
        return run.advance_step(false,allow_pair,&probe);
    }
    static void publish(Full3DRun& run) { run.publish_checkpoint(); }
};

}  // namespace tpmshx::detail
