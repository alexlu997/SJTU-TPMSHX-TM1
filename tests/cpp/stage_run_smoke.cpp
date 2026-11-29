#include <tpmshx/stages.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
template<class Owner, class = void>
constexpr bool can_save_case = false;

template<class Owner>
constexpr bool can_save_case<Owner, std::void_t<decltype(tpmshx::stages::saved_case(std::declval<Owner>()))>> = true;

template<class Result, class = void>
constexpr bool can_request_audit = false;

template<class Result> Result audit_source();

template<class Result>
constexpr bool can_request_audit<Result, std::void_t<decltype(
    tpmshx::stages::capture_summary(audit_source<Result>(), true))>> = true;

template<class Owner> struct MemberOwner {
    Owner member;
    operator const Owner&() const {return member;}
};

template<class Owner> struct ValueSource {
    operator Owner() const;
};

template<class Borrower, class Owner, class... Args>
constexpr bool borrows_lvalues_only =
    std::is_constructible_v<Borrower, Owner&, Args...> &&
    std::is_constructible_v<Borrower, const Owner&, Args...> &&
    !std::is_constructible_v<Borrower, Owner&&, Args...> &&
    !std::is_constructible_v<Borrower, const Owner&&, Args...> &&
    !std::is_constructible_v<Borrower, MemberOwner<Owner>, Args...> &&
    !std::is_constructible_v<Borrower, ValueSource<Owner>&, Args...>;

template<class Saved, class Prepared>
constexpr bool requires_prepared_lvalue =
    borrows_lvalues_only<Saved, Prepared> && can_save_case<Prepared&> && can_save_case<const Prepared&> &&
    !can_save_case<Prepared&&> && !can_save_case<const Prepared&&> &&
    !can_save_case<MemberOwner<Prepared>> && !can_save_case<ValueSource<Prepared>&>;

void require(bool value,const char* message) {if(!value)throw std::runtime_error(message);}
int cancel(void*) {return 1;}
tpmshx::stages::CaseInput2D input() {
    tpmshx::stages::CaseInput2D value;
    value.length_m=.182;value.height_m=.042;value.requested_nx=20;value.requested_ny=40;
    value.topology=1;value.cell_length_mm=7.;value.wall_thickness_mm=.4;value.solid_conductivity_W_mK=16.;
    for(auto& side:value.sides) {side.velocity_m_s=10.;side.pressure_Pa=101325.;}
    value.sides[0].temperature_K=600.;value.sides[1].temperature_K=300.;value.sides[1].port.direction=3;
    return value;
}
void write(const std::filesystem::path& directory,const tpmshx_stage_run_result_2d_v1& result) {
    std::filesystem::create_directories(directory);
    std::ofstream index(directory/"fields.tsv");
    for(size_t i=0;i<result.evidence.field_count;++i) {
        const auto& field=result.evidence.fields[i];
        const auto& array=field.value;
        require(array.data && array.rank==2,"unexpected stage field format");
        std::ofstream output(directory/(std::string(field.name)+".bin"),std::ios::binary);
        output.write(reinterpret_cast<const char*>(array.data),
            static_cast<std::streamsize>(array.shape[0]*array.shape[1]*sizeof(double)));
        require(output.good(),"could not write stage field");
        index<<field.name<<'\t'<<array.shape[0]<<'\t'<<array.shape[1]<<'\n';
    }
    require(index.good(),"could not write stage field index");
}
void check_saved(const tpmshx::stages::PreparedUniformCase2D& calibrated,tpmshx::stages::RunControl control) {
    using namespace tpmshx::stages;
    const SavedCase2D saved(calibrated);
    const auto& prepared=calibrated.view().prepared;
    const auto cells=prepared.nx*prepared.ny;
    std::vector<double> area(cells,prepared.area_density_per_m),diameter(cells,prepared.hydraulic_diameter_m);
    std::vector<uint32_t> captured(prepared.range_count,1);
    tpmshx_stage_saved_case_2d_v6 copy=saved;
    copy.area_density_per_m={area.data(),cells};copy.hydraulic_diameter_m={diameter.data(),cells};
    copy.range_captured=captured.data();
    void* handle=nullptr;char error[4096]="preserve-saved-error";
    const auto create=[&](const tpmshx_stage_saved_case_2d_v6& value) {
        return tpmshx_stage_run_2d_create_saved_v6(&value,nullptr,&control,&handle,error,sizeof(error));
    };
    require(prepared.range_count>0,"saved smoke requires prepared ranges");
    auto malformed=copy;malformed.range_captured=reinterpret_cast<const uint32_t*>(&handle);
    require(create(malformed)==1,"saved capture flags alias output");
    require(!handle && std::strcmp(error,"preserve-saved-error")==0,"saved flag alias changed output or error");
    malformed=copy;malformed.area_density_per_m.data=reinterpret_cast<const double*>(error);
    require(create(malformed)==1,"saved geometry aliases error storage");
    require(!handle && std::strcmp(error,"preserve-saved-error")==0,"saved geometry alias changed output or error");
    malformed=copy;--malformed.hydraulic_diameter_m.size;
    require(create(malformed)==1 && !handle,"saved geometry extent mismatch accepted");
    captured[0]=2;
    require(create(copy)==1 && !handle,"saved range capture flag accepted invalid value");
    captured[0]=0;copy.inlet_recorded=0;
    // Use explicit thread counts above the default limit for both operations.
    control.cpu_threads = 12;
    auto state=[&] {
        Run2D run(copy,control);
        require(run.advance_step()==TPMSHX_FULL2D_OUTER_BOUNDARY,"saved stage initial boundary changed");
        require(run.advance_step()==TPMSHX_FULL2D_FLOW,"saved stage flow boundary changed");
        return run.snapshot();
    }();
    control.cpu_threads = 9;
    auto invalid_models=prepared;
    auto bad_side=copy;
    bad_side.prepared=&invalid_models;
    auto invalid_control=control;
    invalid_control.cpu_threads=0;
    for(const char* data:{static_cast<const char*>(error),static_cast<const char*>(nullptr)}) {
        invalid_models.models[0].side={data,1};
        std::strcpy(error,"preserve-side-storage");
        require(tpmshx_stage_run_2d_create_saved_v6(&bad_side,nullptr,&invalid_control,&handle,error,sizeof(error))==1
            && !handle && std::strcmp(error,"preserve-side-storage")==0,"saved create must check model side storage first");
        require(tpmshx_stage_run_2d_restore_saved_v6(&bad_side,nullptr,&invalid_control,state.view().fields,
            state.view().count,&handle,error,sizeof(error))==1 && !handle && std::strcmp(error,"preserve-side-storage")==0,
            "saved restore must check model side storage first");
    }
    {
        Run2D resumed(saved,control,{},&state);
        require(resumed.phase()==TPMSHX_FULL2D_FLOW,"saved v6 lost the restored phase");
        auto experiment=static_cast<tpmshx_stage_saved_case_2d_v6>(saved);
        require(!tpmshx_stage_run_2d_create_saved_v6(&experiment,nullptr,&control,&handle,error,sizeof(error))
            && handle,"saved v6 rejected the original campaign");
        const auto interrupted=[](void*) -> int {throw std::runtime_error("checkpoint callback failed");};
        require(tpmshx_stage_run_2d_drive_v1(handle,interrupted,nullptr,error,sizeof(error))==5
            && std::strcmp(error,"checkpoint callback failed")==0,"2D drive lost the callback failure");
        tpmshx_stage_run_2d_release_run_v1(&handle);
        require(!tpmshx_stage_run_2d_restore_saved_v6(&experiment,nullptr,&control,state.view().fields,
            state.view().count,&handle,error,sizeof(error)) && handle,"saved v6 rejected the matched checkpoint");
        tpmshx_stage_run_2d_release_run_v1(&handle);
        const auto rejected=[&](const char* reason,int status=1) {
            require(tpmshx_stage_run_2d_create_saved_v6(&experiment,nullptr,&control,&handle,error,sizeof(error))==status
                && !handle && std::strstr(error,reason),"saved create admitted a mismatched campaign");
            require(tpmshx_stage_run_2d_restore_saved_v6(&experiment,nullptr,&control,state.view().fields,
                state.view().count,&handle,error,sizeof(error))==status && !handle && std::strstr(error,reason),
                "saved restore admitted a mismatched campaign");
        };
        experiment.experiment.velocity_m_s[0]=100.;
        rejected("HX experiment calibration requires",8);
        experiment.experiment.velocity_m_s[0]=std::numeric_limits<double>::quiet_NaN();
        rejected("invalid saved experimental inlet velocity");
        experiment.experiment.velocity_m_s[0]=10.;
        experiment.experiment.geometry_mode=2;
        rejected("experimental calibration currently requires uniform");
        experiment.experiment.geometry_mode=0;
        experiment.experiment.domain_m[0]=.180;
        rejected("side A is HX-effective");
        experiment.experiment.fluids[0]=experiment.experiment.fluids[1]=3;
        rejected("fluids disagree");
        experiment.experiment.fluids[0]=experiment.experiment.fluids[1]=0;
        experiment.experiment.configured_flow[0]=experiment.experiment.configured_flow[1]=1;
        rejected("side A is HX-effective");
        experiment.experiment.configured_flow[0]=experiment.experiment.configured_flow[1]=0;
        experiment.experiment.wall_thickness_mm=.4;
        rejected("nominal geometry disagrees");
        experiment.experiment.domain_m[0]=std::numeric_limits<double>::quiet_NaN();
        require(tpmshx_stage_run_2d_admit_experiment_v1(&experiment.experiment,nullptr,error,sizeof(error))==1
            && std::strstr(error,"invalid saved experimental settings"),"experiment query accepted a nonfinite domain");
        experiment.experiment.domain_m[0]=.182;
        tpmshx_preparation_case_failure_v2 bad_failure{};
        require(tpmshx_stage_run_2d_admit_experiment_v1(&experiment.experiment,&bad_failure,error,sizeof(error))==1
            && std::strcmp(error,"invalid saved experiment failure storage")==0,"invalid failure storage lacks its error");
        experiment.experiment.velocity_m_s[0]=0.;
        require(tpmshx_stage_run_2d_admit_experiment_v1(&experiment.experiment,nullptr,error,sizeof(error))==1
            && std::strstr(error,"invalid saved experimental inlet velocity"),"experiment query accepted zero velocity");
        require(tpmshx_stage_port_windows_fit_2d_v1(.125,.0625,.125,.0625,.125)==1
            && tpmshx_stage_port_windows_fit_2d_v1(.125,.0625,.125,.125,.125)==0,
            "saved port windows must fit the physical cross axis");
        auto invalid=static_cast<tpmshx_stage_saved_case_2d_v6>(saved);
        invalid.resource_topology={error,2};
        std::strcpy(error,"preserve-saved-error");
        require(create(invalid)==1 && !handle && std::strcmp(error,"preserve-saved-error")==0,
            "saved v6 overwrote a borrowed string");
    }
    control.cpu_threads=1;control.callbacks.cancel=cancel;
    Run2D restored(copy,control,{},&state);
    require(restored.phase()==TPMSHX_FULL2D_FLOW,"saved restore lost its phase");
    require(restored.drive()==TPMSHX_DRIVE_CANCELLED,"cancelled 2D drive returned completion");
    restored.finish();
    require(restored.phase()==TPMSHX_FULL2D_CANCELLED,"saved restore ignored cancellation");
    try {auto result=restored.take_result();throw std::runtime_error("cancelled saved stage published a result");}
    catch(const NativeError& failure) {require(failure.status()==6,"saved cancellation status changed");}
}
void check_sdk_saved_families(tpmshx::stages::RunControl control) {
    using namespace tpmshx::stages;
    static_assert(requires_prepared_lvalue<SavedCase2D, PreparedUniformCase2D>);
    static_assert(requires_prepared_lvalue<SavedCase2D, PreparedZonedFlowCase2D>);
    static_assert(requires_prepared_lvalue<SavedCase2D, PreparedSigmoidFlowCase2D>);
    static_assert(requires_prepared_lvalue<SavedCase2D, PreparedStripeCase2D>);
    static_assert(requires_prepared_lvalue<SavedCase2D, PreparedContinuousCase2D>);
    static_assert(requires_prepared_lvalue<SavedPreparedCase3D, PreparedSpatialCase3D>);
    static_assert(requires_prepared_lvalue<SavedPreparedCase3D, PreparedContinuousCase3D>);
    static_assert(borrows_lvalues_only<SavedCase3D, SavedPreparedCase3D>);
    static_assert(!std::is_convertible_v<SavedPreparedCase3D&&, SavedCase3D>);
    static_assert(std::is_assignable_v<SavedCase3D&, const SavedPreparedCase3D&>);
    static_assert(!std::is_assignable_v<SavedCase3D&, SavedPreparedCase3D&&>);
    static_assert(!std::is_assignable_v<SavedCase3D&, const SavedPreparedCase3D&&>);
    static_assert(!std::is_assignable_v<SavedCase3D&, MemberOwner<SavedPreparedCase3D>>);
    static_assert(!std::is_assignable_v<SavedCase3D&, ValueSource<SavedPreparedCase3D>&>);
    static_assert(std::is_constructible_v<SavedCase3D, const SavedCase3D&&>);
    static_assert(std::is_assignable_v<SavedCase3D&, const SavedCase3D&&>);
    static_assert(borrows_lvalues_only<Run2D, SavedCase2D, RunControl>);
    static_assert(borrows_lvalues_only<Run2D, tpmshx_stage_saved_case_2d_v6, RunControl, RunRequest2D, const RunState*>);
    static_assert(borrows_lvalues_only<Run3D, SavedPreparedCase3D, RunControl3D>);
    static_assert(borrows_lvalues_only<Run3D, SavedCase3D, RunControl3D>);
    static_assert(borrows_lvalues_only<Run3D, tpmshx_stage_saved_case_3d_v4, RunControl3D, RunRequest3D, const RunState*>);

    PreparationOptions options;options.allow_extrapolation=1;
    RunRequest2D fast2d;
    fast2d.max_iter_simple={1,2};fast2d.max_outer_ltne={1,2};
    auto configure_tiny=[](tpmshx_preparation_case_input_2d_v1& value) {
        value.length_m=.06;value.height_m=.03;value.requested_nx=4;value.requested_ny=4;
        value.topology=1;value.cell_length_mm=7.;value.wall_thickness_mm=.4;
        value.solid_conductivity_W_mK=16.;
        for(size_t side=0;side<2;++side) {
            value.sides[side].velocity_m_s=side?6.:8.;
            value.sides[side].temperature_K=side?300.:450.;
            value.sides[side].pressure_Pa=side?120000.:200000.;
            value.sides[side].port.direction=side?3:0;
        }
    };
    auto make_region=[](double x0,double x1,double y0,double y1,double cell,double wall,const char* name=nullptr) {
        tpmshx_preparation_zone_region_v5 value{};
        if(name) {value.name={name,std::strlen(name)};}
        value.bounds[0]=x0;value.bounds[1]=x1;value.bounds[2]=y0;value.bounds[3]=y1;
        value.cell_length_mm=cell;value.wall_thickness_mm=wall;return value;
    };
    // 1. Zoned 2D (PreparedZonedFlowCase2D -> SavedCase2D -> run_case)
    {
        ZonedFlowInput2D zoned;configure_tiny(zoned.input);
        std::array<tpmshx_preparation_zone_region_v5,2> cells{{
            make_region(0.,.5,0.,1.,7.,.4),make_region(.5,1.,0.,1.,6.,.5)}};
        zoned.kind=1;zoned.regions=cells.data();zoned.region_count=cells.size();
        PreparedZonedFlowCase2D prepared=prepare_case(zoned,options);
        const SavedCase2D saved(prepared);
        control.result_id="smoke-zoned-2d";
        auto result=run_case(saved,control,fast2d);
        require(result.view().evidence.dimension==2 && result.view().raw.main.nx==4 && result.view().raw.main.ny==4,
            "zoned 2D SavedCase2D run failed");
    }
    // The one-shot 2D run transfers the result before the temporary owner expires.
    {
        SigmoidFlowInput2D sigmoid;configure_tiny(sigmoid.input);
        auto bounds=make_region(0.,1.,0.,1.,7.,.4);
        sigmoid.regions=&bounds;sigmoid.region_count=1;
        std::array<double,36> decisions{};
        for(size_t i=0;i<18;++i) {decisions[2*i]=6.5;decisions[2*i+1]=.45;}
        sigmoid.controls.decision_mm={decisions.data(),decisions.size()};
        auto lut=build_sigmoid_lut(1,2,2,16);
        sigmoid.lut={lut.view().cell_mm,lut.view().wall_mm,lut.view().porosity,
            lut.view().area_density_per_m,lut.view().porosity_fast,lut.view().area_fast};
        control.result_id="smoke-sigmoid-2d";
        auto result=run_case(prepare_case(sigmoid,options),control,fast2d);
        require(result.view().evidence.dimension==2 && result.view().raw.main.nx==4 && result.view().raw.main.ny==4,
            "sigmoid 2D SavedCase2D run failed");
    }
    // 3. Stripe 2D (PreparedStripeCase2D -> SavedCase2D -> run_case)
    {
        ZonedFlowInput2D stripe;configure_tiny(stripe.input);
        std::array<tpmshx_preparation_zone_region_v5,2> bands{{
            make_region(0.,.5,0.,0.,7.,.4,"inlet"),make_region(.5,1.,0.,0.,6.,.5,"outlet")}};
        stripe.kind=0;stripe.axis=1;stripe.regions=bands.data();stripe.region_count=bands.size();
        PreparedStripeCase2D prepared=prepare_stripe_case(stripe,options);
        const SavedCase2D saved(prepared);
        control.result_id="smoke-stripe-2d";
        auto result=run_case(saved,control,fast2d);
        require(result.view().evidence.dimension==2 && result.view().raw.main.nx==4 && result.view().raw.main.ny==4,
            "stripe 2D SavedCase2D run failed");
    }
    // The one-shot 3D run also accepts a temporary owner.
    {
        ContinuousInput3D continuous;
        auto& values=continuous.input;
        values.lengths_m[0]=.06;values.lengths_m[1]=.04;values.lengths_m[2]=.03;
        values.counts[0]=4;values.counts[1]=4;values.counts[2]=4;
        values.topology=1;values.cell_length_mm=7.;values.wall_thickness_mm=.6;
        values.solid_conductivity_W_mK=16.;
        values.sides[0].velocity_m_s=6.;values.sides[0].temperature_K=350.;values.sides[0].pressure_Pa=200000.;
        values.sides[1].fluid=1;values.sides[1].velocity_m_s=.02;
        values.sides[1].temperature_K=320.;values.sides[1].pressure_Pa=200000.;
        values.sides[1].port.direction=3;
        const double decisions[]{4.5,6.,7.5,5.4,.31,.42,.59,.36};
        continuous.controls={2,2,1,0,1,0,{4.,8.},{.3,.6},{decisions,8}};
        RunRequest3D fast3d;
        fast3d.max_iter_simple={1,2};fast3d.max_outer_ltne={1,1};
        fast3d.model_h={4,.5,1e-3};
        RunControl3D control3d;control3d.cpu_threads=2;control3d.result_id="smoke-continuous-3d";
        auto result=run_case(prepare_case(continuous,options),control3d,fast3d);
        require(result.view().raw.stop<=1 && result.view().evidence.dimension==3,
            "continuous 3D SavedPreparedCase3D run failed");
        struct CachedOrNew {
            const RunResult3D& cached;
            CachedOrNew(const RunResult3D& value):cached(value) {}
            operator const RunResult3D&() const {return cached;}
            operator RunResult3D() const {throw std::logic_error("audit query requested a new result");}
        };
        static_assert(can_request_audit<const CachedOrNew&> && !can_request_audit<CachedOrNew>);
        const CachedOrNew source{result};
        require(capture_summary(source,true).audit_outlet[0].size>0,"expected audit spans from the cached result");
        const auto scalars=capture_summary(std::move(result));
        require(scalars.model_h_cell_count==64 && !scalars.audit_outlet[0].size && !scalars.audit_outlet[1].size,
            "expected a 3D cell count without audit spans");
    }
}
}
int main(int argc,char** argv) {
    using namespace tpmshx::stages;
    static_assert(can_request_audit<RunResult3D&> && can_request_audit<const RunResult3D&>);
    static_assert(!can_request_audit<RunResult3D&&> && !can_request_audit<const RunResult3D&&>);
    static_assert(can_request_audit<MemberOwner<RunResult3D>&> && !can_request_audit<MemberOwner<RunResult3D>>);
    static_assert(!can_request_audit<ValueSource<RunResult3D>&>);
    struct ResultBox {
        RunResult3D result;
        operator const RunResult3D&() const & {return result;}
        operator const RunResult3D&() const && =delete;
    };
    static_assert(can_request_audit<const ResultBox&> && !can_request_audit<const ResultBox>);
    static_assert(std::is_same_v<decltype(capture_summary(std::declval<RunResult3D>())), tpmshx_stage_capture_3d_v1>);
    static_assert(std::is_same_v<decltype(capture_summary(std::declval<RunResult2D>(), {})), tpmshx_stage_capture_2d_v1>);
    try {
        require(tpmshx_stage_run_2d_abi_version()==TPMSHX_STAGE_RUN_ABI_VERSION_V6,
            "unexpected 2D stage run ABI version");
        auto prepared=prepare_case(input());
        const SavedCase2D saved(prepared);
        tpmshx_stage_run_result_2d_v1 failure{};
        failure.abi_version=TPMSHX_STAGE_RUN_ABI_VERSION;failure.struct_size=sizeof(failure);failure.raw.q_total=-123.;
        const auto before=failure;
        auto view=*saved.prepared;--view.total_porosity.size;
        tpmshx_stage_saved_case_2d_v6 malformed=saved;malformed.prepared=&view;
        static_assert(detail::default_cpu_threads(0) == 1);
        static_assert(detail::default_cpu_threads(4) == 4);
        static_assert(detail::default_cpu_threads(32) == 8);
        const auto expected_threads = detail::default_cpu_threads(std::thread::hardware_concurrency());
        RunControl control;
        require(control.cpu_threads == expected_threads && RunControl3D{}.cpu_threads == expected_threads,
                "unexpected default CPU thread count");
        control.result_id="stage-smoke";control.cpu_threads=2;
        char error[4096]{};
        const auto run_saved=[&](const tpmshx_stage_saved_case_2d_v6& value,const tpmshx_stage_run_request_2d_v4* request,
                                 const tpmshx_stage_run_control_v2* selected,char* message,size_t capacity) {
            return tpmshx_run_saved_case_2d_v6(&value,request,selected,&failure,message,capacity);
        };
        require(run_saved(malformed,nullptr,&control,error,sizeof(error))==1,"malformed field accepted");
        require(std::memcmp(&failure,&before,sizeof(failure))==0,"failed stage changed output");
        const std::string storage_error=error;
        require(run_saved(saved,nullptr,reinterpret_cast<const tpmshx_stage_run_control_v2*>(&failure),
            error,sizeof(error))==1,"control aliases the complete output");
        require(storage_error==error && std::memcmp(&failure,&before,sizeof(failure))==0,
                "control alias changed output or escaped boundary validation");
        view=*saved.prepared;view.dx.data=reinterpret_cast<const double*>(&failure);
        require(run_saved(malformed,nullptr,&control,error,sizeof(error))==1,
                "prepared array aliases the complete output");
        require(storage_error==error && std::memcmp(&failure,&before,sizeof(failure))==0,
                "array alias changed output or escaped boundary validation");
        control.result_id=reinterpret_cast<const char*>(&failure);
        require(run_saved(saved,nullptr,&control,error,sizeof(error))==1,"result label aliases output");
        require(storage_error==error && std::memcmp(&failure,&before,sizeof(failure))==0,
                "label alias changed output or escaped boundary validation");
        char label[128]="preserve-label";
        char original_label[sizeof(label)];std::memcpy(original_label,label,sizeof(label));
        view=*saved.prepared;view.dx.data=nullptr;
        control.result_id=label;
        require(run_saved(malformed,nullptr,&control,label,sizeof(label))==1,
                "interrupted storage check accepted invalid input");
        require(std::memcmp(label,original_label,sizeof(label))==0 && std::memcmp(&failure,&before,sizeof(failure))==0,
                "interrupted storage check changed an unvisited label");
        control.result_id="stage-smoke";
        control.callbacks.cancel=cancel;
        require(run_saved(saved,nullptr,&control,error,sizeof(error))==6,"cancellation status changed");
        require(std::memcmp(&failure,&before,sizeof(failure))==0,"cancelled stage published a result");
        const tpmshx_energy_options_v1 energy{TPMSHX_ENERGY_TEMPERATURE_SOU,1e-8};
        const tpmshx_full_2d_energy_control_v4 explicit_energy{20,1,.5,1e-6,{TPMSHX_ENERGY_TEMPERATURE_SOU,1e-8,1e-6,1e-6,0}};
        for(const auto option:{tpmshx_model_h_iteration_options_v1{5000,0.,0.},
                              tpmshx_model_h_iteration_options_v1{0,.001,0.},
                              tpmshx_model_h_iteration_options_v1{0,0.,.001}}) {
            RunRequest2D request;request.model_h=option;
            require(run_saved(saved,&request,&control,error,sizeof(error))==6,
                    "model-h controls conflict with implicit energy defaults");
            require(std::memcmp(&failure,&before,sizeof(failure))==0,"model-h cancellation changed output");
            // R1-N2 case 1: active model_h + non-null energy -> rejected (status 1).
            request.energy=&energy;
            require(run_saved(saved,&request,&control,error,sizeof(error))==1,
                    "active model_h with non-null energy was accepted");
            require(std::memcmp(&failure,&before,sizeof(failure))==0,"model_h+energy conflict changed output");
            // R1-N2 case 3: active model_h + partial energy override -> rejected (status 1).
            request.energy=nullptr;request.energy_iterations={1,3};
            require(run_saved(saved,&request,&control,error,sizeof(error))==1,
                    "active model_h with partial energy override was accepted");
            require(std::memcmp(&failure,&before,sizeof(failure))==0,"model_h+partial conflict changed output");
        }
        // R1-N2 case 2: explicit_energy + partial energy override -> rejected (status 1).
        {
            RunRequest2D request;
            request.explicit_energy=&explicit_energy;request.energy_iterations={1,3};
            require(run_saved(saved,&request,&control,error,sizeof(error))==1,
                    "explicit_energy with partial energy override was accepted");
            require(std::memcmp(&failure,&before,sizeof(failure))==0,"explicit+partial conflict changed output");
        }
        control.callbacks.cancel=nullptr;
        CaseInput2D experimental=input();
        experimental.df_mode=1;experimental.wall_thickness_mm=.6;
        auto calibrated=prepare_case(experimental);
        const double mx[4]{1.,0.,1.,0.}, my[3]{}, open[2]{1.,0.};
        const size_t xs[]{2,2}, ys[]{1,3}, mask_shape[]{2};
        const tpmshx_result_array_v2 mass[]{{mx,2,xs},{my,2,ys}};
        const tpmshx_result_array_v2 masks[]{{open,1,mask_shape},{open,1,mask_shape}};
        require(tpmshx::stages::solver_ports_complete(mass,2,0,masks),"open solver outlet");
        require(!tpmshx::stages::solver_ports_complete(mass,2,1,masks),"inward solver outlet");
        check_saved(calibrated,control);
        check_sdk_saved_families(control);
        auto run=[&] {auto local=prepare_case(input());return run_case(local,control);}();
        // The prepared owner has gone. All saved evidence must remain valid.
        const auto* records=tpmshx_stage_run_2d_records_v1(&run.view());
        require(records && records->sampling.count && records->sampling.records,"missing 2D property sampling");
        require(!tpmshx_stage_run_2d_records_v1(&failure),"invalid result published 2D records");
        const auto* executed=tpmshx_stage_run_2d_execution_view_v1(&run.view());
        require(executed && executed->execution.records==records && !std::strcmp(executed->execution.unknown,"T")
                && executed->execution.algorithm
                && executed->settings.outer_count==run.view().raw.outer_history_count,"missing 2D executed thermal settings");
        // Raw evidence queries borrow the stage result and keep their argument contract.
        const auto& raw=run.view().raw;
        tpmshx_full_2d_flow_method_v1 methods[2]{};
        tpmshx_property_sampling_v1 sampling{};
        tpmshx_full_2d_energy_evidence_v1 energy_ev{};
        tpmshx_energy_update_scale_v1 scale_ev{};
        tpmshx_full_2d_energy_effective_settings_v1 settings_ev{};
        tpmshx_full_2d_model_enthalpy_evidence_v1 model_h_ev{};
        tpmshx_range_observations_view_v1 ranges_ev{};
        tpmshx_full_2d_physical_heat_ledger_v1 ledger_ev{};
        tpmshx_model_h_iteration_records_v1 calls_ev{};
        require(tpmshx_full_2d_abi_version()==2 && tpmshx_full_2d_get_flow_methods_v1(&raw,methods)==0
                && methods[0].iterations && methods[1].iterations,"missing 2D raw flow methods");
        require(tpmshx_full_2d_get_property_sampling_v1(&raw,&sampling)==0
                && sampling.count==records->sampling.count,"2D raw sampling differs from stage records");
        require(tpmshx_full_2d_get_energy_evidence_v1(&raw,&energy_ev)==0
                && tpmshx_full_2d_get_energy_update_scale_v1(&raw,&scale_ev)==0
                && tpmshx_full_2d_get_energy_effective_settings_v1(&raw,&settings_ev)==0
                && tpmshx_full_2d_get_model_enthalpy_evidence_v1(&raw,&model_h_ev)==0
                && tpmshx_full_2d_get_last_closure_ranges_v1(&raw,&ranges_ev)==0
                && tpmshx_full_2d_get_physical_heat_ledger_v1(&raw,&ledger_ev)==0 && ledger_ev.main.available
                && tpmshx_full_2d_get_model_h_iterations_v1(&raw,&calls_ev)==0
                && calls_ev.count==executed->execution.model_h.count,"2D raw evidence query failed on live owner");
        tpmshx_stage_run_result_2d_v1 released{};
        released.abi_version=TPMSHX_STAGE_RUN_ABI_VERSION;released.struct_size=sizeof(released);
        {
            require(tpmshx_run_saved_case_2d_v6(&saved,nullptr,&control,&released,error,sizeof(error))==0 && released.owner,
                    error);
            tpmshx_stage_run_2d_release_v1(&released);
            require(!released.owner,"2D stage release kept owner");
        }
        const tpmshx_full_2d_result_v2* const bad_results[]{nullptr,&failure.raw,&released.raw};
        for(const auto* bad:bad_results) {
            methods[0].iterations=123;sampling.count=123;energy_ev.outer_count=123;scale_ev.available=99;
            settings_ev.outer_count=123;model_h_ev.main.available=99;ranges_ev.size=123;
            ledger_ev.main.available=99;calls_ev.count=123;
            require(tpmshx_full_2d_get_flow_methods_v1(bad,methods)==1 && methods[0].iterations==123
                    && tpmshx_full_2d_get_property_sampling_v1(bad,&sampling)==1 && sampling.count==123
                    && tpmshx_full_2d_get_energy_evidence_v1(bad,&energy_ev)==1 && energy_ev.outer_count==123
                    && tpmshx_full_2d_get_energy_update_scale_v1(bad,&scale_ev)==1 && scale_ev.available==99
                    && tpmshx_full_2d_get_energy_effective_settings_v1(bad,&settings_ev)==1 && settings_ev.outer_count==123
                    && tpmshx_full_2d_get_model_enthalpy_evidence_v1(bad,&model_h_ev)==1 && model_h_ev.main.available==99
                    && tpmshx_full_2d_get_last_closure_ranges_v1(bad,&ranges_ev)==1 && ranges_ev.size==123
                    && tpmshx_full_2d_get_physical_heat_ledger_v1(bad,&ledger_ev)==1 && ledger_ev.main.available==99
                    && tpmshx_full_2d_get_model_h_iterations_v1(bad,&calls_ev)==1 && calls_ev.count==123,
                    "2D raw query accepted a null, unowned or released result");
        }
        require(tpmshx_full_2d_get_flow_methods_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_property_sampling_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_energy_evidence_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_energy_update_scale_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_energy_effective_settings_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_model_enthalpy_evidence_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_last_closure_ranges_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_physical_heat_ledger_v1(&raw,nullptr)==1
                && tpmshx_full_2d_get_model_h_iterations_v1(&raw,nullptr)==1,
                "2D raw query accepted a null output pointer");
        auto performance=evaluate(run);
        require(run.view().raw.converged,"baseline stage solve did not converge");
        require(performance.view().metric_count==17,"stage metric set changed");
        if(argc>1) {
            write(argv[1],run.view());std::ofstream report(std::filesystem::path(argv[1])/"metrics.json");
            report<<performance.view().json<<'\n';require(report.good(),"could not write stage metrics");
        }
        std::cout<<"PASS: native prepare/run/evaluate, cancellation and independent result lifetime\n";
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
