#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include "tpmshx/result_stage.hpp"

namespace tpmshx::bindings {
namespace nb = nanobind;
namespace r = result;

struct Status {
    int code{};
    std::uint32_t cause{};
    std::int32_t error_number{};
    std::uint64_t token{};
    std::string message;
};

inline nb::list events(const r::Diagnostics& diagnostics) {
    nb::list rows;
    for (std::size_t i = 0; i < diagnostics.event_count; ++i) {
        const auto& event = diagnostics.events[i];
        rows.append(nb::make_tuple(event.flags, event.operation, event.scalar));
    }
    return rows;
}

template<class Work> auto compute(Status& status, r::Diagnostics& diagnostics, Work&& work) {
    using Value = decltype(work(diagnostics));
    nb::gil_scoped_release release;
    r::FloatingEnvironment environment;
    try {
        return work(diagnostics);
    } catch (const nb::python_error&) {
        throw;
    } catch (const r::NumericError& error) {
        status.code = TPMSHX_RESULT_NUMERIC;
        status.cause = error.cause;
        status.error_number = error.error_number;
        if (const auto* host = dynamic_cast<const r::stage::HostError*>(&error)) status.token = host->token;
        const auto* missing = dynamic_cast<const r::stage::Missing*>(&error);
        status.message = missing ? missing->key : error.what();
    } catch (const std::invalid_argument& error) {
        status.code = TPMSHX_RESULT_INVALID;
        status.message = error.what();
    } catch (const std::bad_alloc&) {
        status.code = TPMSHX_RESULT_ALLOCATION;
        status.message = "native result allocation failed";
    } catch (const std::exception& error) {
        status.code = TPMSHX_RESULT_RUNTIME;
        status.message = error.what();
    }
    return Value{};
}

inline nb::tuple outcome(nb::object value, const Status& status, const r::Diagnostics& diagnostics) {
    return nb::make_tuple(value, events(diagnostics), status.code, status.cause,
                          status.error_number, status.token, status.message);
}

template<class Work, class Convert> nb::tuple primitive(Work&& work, Convert&& convert) {
    Status status;
    r::Diagnostics diagnostics{};
    auto result = compute(status, diagnostics, work);
    return outcome(status.code ? nb::object(nb::none()) : nb::object(convert(result)), status, diagnostics);
}

template<class Work> nb::tuple primitive(Work&& work) {
    return primitive(work, [](const auto& value) { return nb::cast(value); });
}
}  // namespace tpmshx::bindings
