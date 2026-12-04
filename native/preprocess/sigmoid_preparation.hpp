#pragma once

#include "scalar_cache.hpp"

namespace tpmshx::preparation {

enum class ZonedOperation { capacities, resolve, prepare };

struct SpatialPrefix {
    PreparedZonedCase2D output;
    std::vector<std::pair<bool,std::size_t>> warning_order;
    std::vector<std::string> plain_warnings;
};

// The caller owns the prefix and releases it after finish or after an I/O failure.
struct ZonedPreparation {
    ZonedOperation operation;
    PreparationOptions options;
    ZonedInletFlow2D flow;
    std::array<std::optional<double>,2> targets{};
    bool physical_grid=false;
    bool needs_fields=true;
    SpatialPrefix prefix;
    SigmoidLUT2D requested_axes;
    TableValue table;
};

ZonedPreparation start_zoned(const ZonedFlowRequest2D&, ZonedOperation, const PreparationOptions&,
                             const PreparationCallbacks&, bool defer_missing_table);
PreparedZonedFlowCase2D finish_zoned(ZonedPreparation, const PreparationCallbacks&);
TableValue resolve_sigmoid_resume_table(const ZonedPreparation&, Topology, std::size_t resolution,
                                        const TableValue& table);
TableValue resolve_sigmoid_resume_raw(const ZonedPreparation&, Topology, std::size_t resolution,
                                      ArrayView<const double> cell_mm, ArrayView<const double> wall_mm,
                                      ArrayView<const double> porosity, ArrayView<const double> area_density,
                                      std::uint32_t porosity_fast, std::uint32_t area_fast);
TableValue default_sigmoid_table(Topology, std::size_t cell_nodes, std::size_t wall_nodes, std::size_t resolution);
SigmoidLUT2D build_sigmoid_table(Topology, SigmoidLUT2D axes, std::size_t resolution);

enum class LutOperation : std::uint32_t {
    find = 0, get_or_build = 1, import_shared = 2, import_private = 3
};

TableValue sigmoid_table(LutOperation operation, Topology topology, std::size_t resolution,
                         ArrayView<const double> cell_mm, ArrayView<const double> wall_mm,
                         ArrayView<const double> porosity = {}, ArrayView<const double> area_density = {},
                         std::uint32_t porosity_fast = 1, std::uint32_t area_fast = 1,
                         const TableFileFields* file_fields = nullptr);

std::array<std::vector<double>, 2> sample_sigmoid_table(
    ArrayView<const double> cell_mm, ArrayView<const double> wall_mm,
    ArrayView<const double> porosity, ArrayView<const double> area_density,
    std::uint32_t porosity_fast, std::uint32_t area_fast,
    ArrayView<const double> x, ArrayView<const double> y);

} // namespace tpmshx::preparation
