#pragma once

#include "tpmshx/result_types.hpp"

#include <array>
#include <vector>

namespace tpmshx {
struct GridView;
struct Full2DSide;
struct Full3DSide;
}

namespace tpmshx::port_check {

struct Face {
    bool non_port, closed, into_outlet;

    const char* energy_error(unsigned dimension) const {
        if (non_port) return "candidate energy mass crosses a non-port boundary";
        if (closed && (dimension == 2 || !into_outlet))
            return "candidate energy mass crosses a closed port face";
        if (into_outlet) return "candidate energy has exterior inflow without a defined inlet state";
        return nullptr;
    }
};

template<class Opening>
inline Face inspect(double outward, bool on_port_axis, bool inlet, Opening opening) {
    if (outward == 0.) return {};
    if (!on_port_axis) return {true, false, false};
    return {false, opening() == 0., !inlet && outward < 0.};
}

const char* energy_error(const GridView&, const Full2DSide&, const std::vector<double>& mass_x,
                         const std::vector<double>& mass_y);
const char* energy_error(const GridView&, const Full3DSide&, const std::array<std::vector<double>,3>& mass);

// Each image links its own copy of this entry from the balance component.
int query(const tpmshx_result_array_v2* mass, size_t dimension, uint32_t direction,
          const tpmshx_result_array_v2* openings, uint32_t* complete,
          tpmshx_result_diagnostics_v1* diagnostics, char* error, size_t capacity);

}  // namespace tpmshx::port_check
