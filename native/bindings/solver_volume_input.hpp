#pragma once

#include "common/ndarray.hpp"
#include "../solver/saved_volume.hpp"
#include <deque>
#include <string>
#include <vector>

namespace tpmshx::bindings {
struct VolumeInputHolder {
    stages::VolumeInput input{};
    stages::SavedVolume saved{};
    stages::VolumeRequest request{};
    tpmshx_energy_options_v1 energy{};
    nb::list owners;
    std::vector<Input> views;
    std::vector<PyObject*> dlpack_refs;

    VolumeInputHolder(nb::dict data, nb::dict options);
private:
    std::deque<std::string> strings;
    std::vector<tpmshx_preparation_text_v1> notices;
    std::deque<std::vector<tpmshx_preparation_text_v1>> sources;
    std::deque<std::vector<size_t>> shapes;
    std::vector<tpmshx_preparation_range_v1> ranges;
    std::vector<uint32_t> captured;
    tpmshx_preparation_text_v1 text(nb::handle);
    tpmshx_preparation_array_v1 prep_array(nb::handle);
    stages::VolumeArray array(nb::handle);
    tpmshx_preparation_sco2_nu_v2 nu(nb::handle);
    void side(nb::dict, size_t);
    void axes(nb::dict, size_t);
    void range(nb::dict);
    void options(nb::dict);
};
}  // namespace tpmshx::bindings
