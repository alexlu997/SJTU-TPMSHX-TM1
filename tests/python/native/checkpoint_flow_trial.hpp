#pragma once

#include "checkpoint_flow_3d.hpp"
#include "tpmshx/full_3d_state.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace checkpoint_flow_trial {
using namespace tpmshx;
using Probe=detail::CheckpointFlowProbe;
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point start,Clock::time_point end) {
    return std::chrono::duration<double>(end-start).count();
}

class BoundaryLatch {
public:
    explicit BoundaryLatch(std::size_t at):target(at) {}
    Probe probe{[](void* p,Probe::Event event,std::size_t step) {
        static_cast<BoundaryLatch*>(p)->observe(event,step);
    },this};
    std::size_t launches=0,private_steps=0,adopted=0,replayed=0;
    bool overlap=false,failed=false;
    double fork_seconds=0,setup_seconds=0,join_seconds=0,replay_seconds=0;
private:
    const std::size_t target;
    std::mutex mutex;
    std::condition_variable changed;
    bool driver_in_a=false,worker_entered=false,released=false;
    std::thread::id driver;
    Clock::time_point setup_start,join_start,replay_start;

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
            setup_start=Clock::now();
            break;
        case Event::forked: fork_seconds=seconds(setup_start,Clock::now());break;
        case Event::before_a:
            driver_in_a=true;
            changed.notify_all();
            if(target && !worker_entered)wait([&]{return worker_entered;});
            break;
        case Event::after_a: driver_in_a=false;break;
        case Event::before_b:
            if(!worker_entered) {
                setup_seconds=seconds(setup_start,Clock::now());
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
            wait([&]{return private_steps==target || failed;});
            break;
        case Event::handoff:
            join_start=Clock::now();
            released=true;changed.notify_all();break;
        case Event::joined: join_seconds=seconds(join_start,Clock::now());break;
        case Event::discard: released=true;changed.notify_all();break;
        case Event::adopt: adopted=step;break;
        case Event::replay_begin: replay_start=Clock::now();break;
        case Event::replay: replayed+=step;replay_seconds=seconds(replay_start,Clock::now());break;
        case Event::draft: break;
        case Event::failed: failed=true;changed.notify_all();break;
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

struct CancelAtCut {
    bool requested=false;
    std::size_t polls=0;
    void install(Full3DControl& c) {
        c.cancel=[](void* context) {
            auto& r=*static_cast<CancelAtCut*>(context);
            ++r.polls;
            return r.requested;
        };
        c.context=this;
        c.progress=nullptr;
        c.outer_iteration=nullptr;
    }
};

inline Full3DResult compare_cancelled(const Full3DInput& input,const Full3DControl& c,
                                      Full3DRun& paired,Full3DRun& serial) {
    Full3DRunState a,b;
    a.phase=b.phase=Full3DPhase::cancelled;
    a.result=paired.take_result();b.result=serial.take_result();
    compare(export_full_3d_state(input,c,a),export_full_3d_state(input,c,b));
    return std::move(a.result);
}

inline Full3DResult run(const Full3DInput& input,Full3DControl c,Full3DPhase phase,
                        std::size_t handoff,std::size_t cut,bool cancel,std::vector<double>& timings) {
    CancelAtCut request;
    if(cancel)request.install(c);
    c.enthalpy.cpu_threads=std::max<std::size_t>(2,c.enthalpy.cpu_threads);
    BoundaryLatch latch(handoff);
    Full3DRun serial(input,c),paired(input,c);
    while(serial.phase()!=phase) {
        const auto position=serial.advance_step();
        if(position!=paired.advance_step() || position==Full3DPhase::completed)
            throw std::runtime_error("checkpoint test missed the A phase");
    }
    while(serial.phase()==phase)serial.advance_step();
    while(paired.phase()==phase)Probe::step(paired,true,latch.probe);
    double prefix_seconds=0;
    for(std::size_t i=0;i<cut;++i) {
        serial.advance_step();
        const auto started=Clock::now();
        Probe::step(paired,false,latch.probe);
        if(i<handoff)prefix_seconds+=seconds(started,Clock::now());
    }
    double request_seconds=0;
    if(cancel) {
        request.requested=true;
        const auto polls=request.polls;
        if(serial.advance_step()!=Full3DPhase::cancelled || request.polls!=polls+1)
            throw std::runtime_error("serial B did not cancel at the chosen fine step");
        const auto started=Clock::now();
        if(Probe::step(paired,false,latch.probe)!=Full3DPhase::cancelled || request.polls!=polls+2)
            throw std::runtime_error("checkpoint B cancel changed its logical poll");
        request_seconds=seconds(started,Clock::now());
    } else {
        const auto started=Clock::now();
        Probe::publish(paired);
        request_seconds=seconds(started,Clock::now());
        compare(export_full_3d_state(input,c,paired.snapshot()),export_full_3d_state(input,c,serial.snapshot()));
    }
    if(latch.launches!=1 || latch.private_steps!=handoff || (handoff && !latch.overlap) ||
            latch.adopted!=(cut<handoff?0:handoff) || latch.replayed!=(cut<handoff?cut:0))
        throw std::runtime_error("checkpoint handoff or replay count changed");
    timings={latch.fork_seconds,latch.setup_seconds,latch.join_seconds,prefix_seconds,latch.replay_seconds,
             request_seconds,double(latch.launches),double(latch.overlap),double(latch.adopted),double(latch.replayed)};
    if(cancel)return compare_cancelled(input,c,paired,serial);
    while(paired.phase()!=Full3DPhase::completed)paired.advance();
    return paired.take_result();
}

inline Full3DResult pressure_error(Full3DInput input,Full3DControl c,bool cancel,bool linear_failure) {
    std::vector<double> closed;
    if(!linear_failure) {
        closed.assign(input.b.outlet_opening.size,0.);
        input.b.outlet_opening={closed.data(),closed.size()};
        input.b.outlet_rectangle={0.,1e-20,0.,1e-20};
    }
    c.enthalpy.cpu_threads=2;
    CancelAtCut request;
    request.install(c);
    BoundaryLatch latch(1);
    Full3DRunState state;
    {
        Full3DRun start(input,c);
        start.advance_step();
        state=start.snapshot();
    }
    if(linear_failure) {
        // This finite layer makes the first pinned B pressure solve return a failure.
        auto& b=state.result.flow[1];
        const auto nx=b.widths[0].size(),ny=b.widths[1].size(),nz=b.widths[2].size();
        for(std::size_t i=0;i<nx;++i) {
            const auto before_outlet=(i*ny+ny-2)*nz;
            std::fill_n(b.effective_viscosity.begin()+before_outlet,nz,1e8);
        }
    }
    Full3DRun serial(input,c,state),paired(input,c,state);
    while(serial.phase()==Full3DPhase::initial_flow_a)serial.advance_step();
    while(paired.phase()==Full3DPhase::initial_flow_a)Probe::step(paired,true,latch.probe);
    const bool observed=linear_failure?(!latch.failed && latch.private_steps==1):(latch.failed && latch.private_steps==0);
    if(serial.phase()!=Full3DPhase::initial_flow_b || paired.phase()!=serial.phase() || !observed || !latch.overlap)
        throw std::runtime_error("the private B pressure error did not precede the real B step");
    request.requested=cancel;
    const auto before=request.polls;
    if(cancel) {
        if(serial.advance_step()!=Full3DPhase::cancelled || Probe::step(paired,false,latch.probe)!=serial.phase())
            throw std::runtime_error("the real B cancellation did not take priority");
    } else {
        const auto error=[&](Full3DRun& owner,bool use_pair) {
            try {
                if(use_pair)Probe::step(owner,false,latch.probe);
                else owner.advance_step();
            } catch(const std::invalid_argument& e) {
                return std::make_pair(false,std::string(e.what()));
            } catch(const std::runtime_error& e) {
                return std::make_pair(true,std::string(e.what()));
            }
            throw std::runtime_error("the first B step did not report its pressure failure");
        };
        const auto expected=error(serial,false);
        const char* detail=linear_failure?"full 3D SIMPLE pressure solve failed":"Dirichlet pin";
        if(expected.first!=linear_failure || expected.second.find(detail)==std::string::npos || error(paired,true)!=expected ||
           serial.phase()!=Full3DPhase::failed || paired.phase()!=serial.phase())
            throw std::runtime_error("the B pressure error changed");
    }
    if(request.polls!=before+2)throw std::runtime_error("the B pressure error changed its cancel poll");
    if(cancel) {
        auto partial=compare_cancelled(input,c,paired,serial);
        if(partial.flow[1].last.iterations!=0)throw std::runtime_error("the cancelled B pressure step was charged");
        return partial;
    }
    return {};
}

inline void post_a_pressure_error(Full3DInput input,Full3DControl c) {
    c.enthalpy.cpu_threads=2;
    CancelAtCut request;
    request.install(c);
    Full3DRunState state;
    {
        Full3DRun original(input,c);
        while(original.phase()!=Full3DPhase::post_flow_a) {
            if(original.advance_step()==Full3DPhase::completed)
                throw std::runtime_error("the test did not reach post-flow A");
        }
        state=original.snapshot();
    }
    // Close the A outlet in the prepared input and its matching saved state.
    auto& flow=state.result.flow[0];
    auto& closed=flow.outlet_opening;
    std::fill(closed.begin(),closed.end(),0.);
    std::fill(flow.outlet_u_fraction.begin(),flow.outlet_u_fraction.end(),0.);
    std::fill(flow.outlet_w_fraction.begin(),flow.outlet_w_fraction.end(),0.);
    auto& support=state.simple[0]->outlet;
    std::fill(support.begin(),support.end(),0);
    input.a.outlet_opening={closed.data(),closed.size()};
    input.a.outlet_rectangle={0.,1e-20,0.,1e-20};
    state.temperature[1][0]=1.; // B's next property request is outside the EOS range.
    Full3DRun serial(input,c,state),paired(input,c,state);
    compare(export_full_3d_state(input,c,serial.snapshot()),export_full_3d_state(input,c,paired.snapshot()));
    std::array<std::size_t,2> events{};
    Probe probe{[](void* ctx,Probe::Event event,std::size_t) {
        auto& counts=*static_cast<std::array<std::size_t,2>*>(ctx);
        if(event==Probe::Event::draft)++counts[0];
        if(event==Probe::Event::launch)++counts[1];
    },&events};
    const auto pressure_error_at_step=[](auto step) {
        try { step(); }
        catch(const std::invalid_argument& e) { return std::string(e.what()); }
        throw std::runtime_error("the post-flow A step did not report its missing pressure pin");
    };
    const auto before=request.polls;
    const auto expected=pressure_error_at_step([&]{serial.advance_step();});
    const auto actual=pressure_error_at_step([&]{Probe::step(paired,true,probe);});
    if(expected.find("Dirichlet pin")==std::string::npos || actual!=expected ||
       serial.phase()!=Full3DPhase::failed || paired.phase()!=serial.phase() || request.polls!=before+2 ||
       events[0]!=1 || events[1]!=0)
        throw std::runtime_error("the speculative B property error changed the post-flow A outcome");
}
}  // namespace checkpoint_flow_trial
