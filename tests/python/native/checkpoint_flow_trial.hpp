#pragma once

#include "checkpoint_flow_3d.hpp"
#include "tpmshx/full_3d_state.hpp"
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace checkpoint_flow_trial {
using namespace tpmshx;
using Probe=detail::CheckpointFlowProbe;

class BoundaryLatch {
public:
    explicit BoundaryLatch(std::size_t at):target(at) {}
    Probe probe{[](void* p,Probe::Event event,std::size_t step) {
        static_cast<BoundaryLatch*>(p)->observe(event,step);
    },this};
    std::size_t launches=0,private_steps=0,adopted=0,replayed=0;
    bool overlap=false;
private:
    const std::size_t target;
    std::mutex mutex;
    std::condition_variable changed;
    bool driver_in_a=false,worker_entered=false,released=false;
    std::thread::id driver;

    void observe(Probe::Event event,std::size_t step) {
        using Event=Probe::Event;
        std::unique_lock<std::mutex> lock(mutex);
        const auto wait=[&](auto predicate) {
            if(!changed.wait_for(lock,std::chrono::seconds(20),predicate))
                throw std::runtime_error("checkpoint flow test did not reach its boundary");
        };
        switch(event) {
        case Event::launch: ++launches;driver=std::this_thread::get_id();break;
        case Event::setup:
            if(!target)wait([&]{return released;});
            break;
        case Event::before_a:
            driver_in_a=true;
            changed.notify_all();
            if(target && !worker_entered)wait([&]{return worker_entered;});
            break;
        case Event::after_a: driver_in_a=false;break;
        case Event::before_b:
            if(!worker_entered) {
                wait([&]{return driver_in_a || released;});
                overlap=driver_in_a && std::this_thread::get_id()!=driver;
                worker_entered=true;
                changed.notify_all();
            }
            break;
        case Event::after_b:
            private_steps=step;
            changed.notify_all();
            if(step==target)wait([&]{return released;});
            break;
        case Event::before_join:
            wait([&]{return private_steps==target;});
            break;
        case Event::handoff:
        case Event::discard: released=true;changed.notify_all();break;
        case Event::adopt: adopted=step;break;
        case Event::replay: replayed+=step;break;
        case Event::draft: break;
        }
    }
};

inline void compare(const RunStateRecord& actual,const RunStateRecord& reference) {
    if(actual.size()!=reference.size())throw std::runtime_error("checkpoint field count changed");
    for(std::size_t i=0;i<actual.size();++i) {
        const auto& a=actual[i];
        const auto& b=reference[i];
        bool same=a.name==b.name && a.value.index()==b.value.index();
        if(same && a.name.find(".linear.build_seconds")==std::string::npos &&
                a.name.find(".linear.solve_seconds")==std::string::npos) {
            if(const auto* v=std::get_if<std::vector<double>>(&a.value)) {
                const auto& w=std::get<std::vector<double>>(b.value);
                same=v->size()==w.size() && (v->empty() || !std::memcmp(v->data(),w.data(),v->size()*sizeof(double)));
            } else same=a.value==b.value;
        }
        if(!same)throw std::runtime_error("checkpoint bit difference at "+a.name);
    }
}

inline Full3DResult run(const Full3DInput& input,Full3DControl c,Full3DPhase phase,
                        std::size_t handoff,std::size_t cut) {
    c.enthalpy.cpu_threads=2;
    BoundaryLatch latch(handoff);
    Full3DRun serial(input,c),paired(input,c);
    while(serial.phase()!=phase) {
        const auto position=serial.advance_step();
        if(position!=paired.advance_step() || position==Full3DPhase::completed)
            throw std::runtime_error("checkpoint test missed the A phase");
    }
    while(serial.phase()==phase)serial.advance_step();
    while(paired.phase()==phase)Probe::step(paired,true,latch.probe);
    for(std::size_t i=0;i<cut;++i) {
        serial.advance_step();
        Probe::step(paired,false,latch.probe);
    }
    Probe::publish(paired);
    compare(export_full_3d_state(input,c,paired.snapshot()),export_full_3d_state(input,c,serial.snapshot()));
    if(latch.launches!=1 || latch.private_steps!=handoff || (handoff && !latch.overlap) ||
            latch.adopted!=(cut<handoff?0:handoff) || latch.replayed!=(cut<handoff?cut:0))
        throw std::runtime_error("checkpoint handoff or replay count changed");
    while(paired.phase()!=Full3DPhase::completed)paired.advance();
    return paired.take_result();
}
}  // namespace checkpoint_flow_trial
