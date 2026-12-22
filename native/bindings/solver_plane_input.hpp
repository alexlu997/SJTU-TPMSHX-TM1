#pragma once

#include "common/ndarray.hpp"
#include "../solver/stage/saved_plane.hpp"
#include <deque>

namespace tpmshx::bindings {
stages::PlaneExperiment plane_experiment(nb::dict data);

struct PlaneInput {
    tpmshx_preparation_case_2d_v1 prepared{};
    stages::SavedPlane saved{};
    stages::PlaneRequest request{};
    tpmshx_energy_options_v1 energy{};
    nb::list owners;

    PlaneInput(nb::dict data, nb::dict options);
private:
    std::deque<std::string> strings;
    std::vector<stages::PlaneDesignField> additional;
    std::vector<tpmshx_preparation_text_v1> notices;
    std::deque<std::vector<tpmshx_preparation_text_v1>> sources;
    std::deque<std::vector<size_t>> shapes;
    std::vector<tpmshx_preparation_range_v1> ranges;
    std::vector<uint32_t> captured;
    tpmshx_preparation_text_v1 text(nb::handle);
    tpmshx_preparation_array_v1 array(nb::handle);
    void side(nb::dict, size_t);
    tpmshx_preparation_sco2_nu_v2 nu(nb::handle);
    void range(nb::dict);
    void options(nb::dict);
};
}  // namespace tpmshx::bindings
