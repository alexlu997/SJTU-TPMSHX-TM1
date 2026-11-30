#include "tpmshx/result_balance.hpp"
#include "tpmshx/result_metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>

namespace {
using namespace tpmshx::result;
using arithmetic::Tensor;

Tensor tensor(std::vector<std::size_t> shape, std::vector<double> values) {
    Tensor result(std::move(shape));
    if (result.size() != values.size()) throw std::logic_error("invalid kernel fixture");
    result.values = std::move(values);
    return result;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, const char* message) {
    require(std::abs(actual - expected) <= 1e-13 * std::max(1., std::abs(expected)), message);
}

void signed_balances() {
    Diagnostics d{};
    auto residual = tensor({2, 3}, {2., -4., 1., -3., 2., 1.});
    const auto sums = balance::norms(residual.raw(), d);
    require(sums.cell_count == 6 && sums.signed_sum == -1. && sums.l1 == 13. && sums.cell_max == 4.,
            "signed residuals and absolute norms");
    const auto maximum = std::numeric_limits<double>::max();
    auto overflow = tensor({2}, {maximum, maximum});
    const auto large = balance::norms(overflow.raw(), d);
    require(std::isinf(large.l1) && d.event_count > 0, "overflow in the residual sum");

    const std::array<double, 6> totals{1e16, 1., -1e16, 0., 0., 0.};
    std::array<RawArray, 6> planes;
    for (std::size_t i = 0; i < totals.size(); ++i) planes[i] = {&totals[i], 0, nullptr};
    const auto aggregate = balance::plane_sums(planes.data(), planes.size(), d);
    require(std::equal(totals.begin(), totals.end(), aggregate.values) && aggregate.total == 1.,
            "compensated sum of signed planes");

    auto flow = tensor({2}, {1., 1.}), zero = tensor({2}, {0., 0.});
    const auto mass = metrics::boundary_mass_2d({flow.array(), flow.array(), zero.array(), zero.array()}, d);
    require(mass[0] == 2. && mass[1] == 2., "2D mass orientation");
    auto enthalpy = tensor({2}, {300., 320.}), exit = tensor({2}, {330., 340.});
    const std::array<Array, 6> adjacent{enthalpy.array(), exit.array(), enthalpy.array(),
                                       enthalpy.array(), enthalpy.array(), enthalpy.array()};
    const std::array<Array, 6> flux{flow.array(), flow.array(), zero.array(),
                                   zero.array(), zero.array(), zero.array()};
    require(metrics::boundary_enthalpy_duty(adjacent, flux, arithmetic::python_float(350.), d) == 30.,
            "3D enthalpy uses the prescribed inlet state");
    for (double q : {0., -0., -3., 8., maximum, std::numeric_limits<double>::infinity()}) {
        require(metrics::duty_magnitude(q) == std::abs(q) && !std::signbit(metrics::duty_magnitude(q)),
                "unsigned duty magnitude");
    }
    require(std::isnan(metrics::duty_magnitude(std::numeric_limits<double>::quiet_NaN())), "NaN duty");
}

void physical_ports() {
    for (std::size_t dimension : {2u, 3u}) {
        const std::vector<std::size_t> sizes = dimension == 2 ? std::vector<std::size_t>{2, 3}
                                                              : std::vector<std::size_t>{2, 3, 4};
        for (std::uint32_t direction = 0; direction < 2 * dimension; ++direction) {
            const auto axis = direction / 2;
            auto cross = sizes;
            cross.erase(cross.begin() + axis);
            Tensor opened(cross), closed(cross);
            std::size_t sample = 0;
            for (auto n : cross) sample = sample * n + n - 2;
            opened.values[sample] = 1.;
            std::vector<Tensor> mass;
            std::vector<RawArray> faces;
            for (std::size_t a = 0; a < dimension; ++a) {
                auto shape = sizes;
                ++shape[a];
                mass.emplace_back(shape);
            }
            for (const auto& field : mass) faces.push_back(field.raw());
            auto query = [&](const Tensor& inlet, const Tensor& outlet) {
                const std::array<RawArray, 2> masks{inlet.raw(), outlet.raw()};
                return balance::ports_complete(faces.data(), dimension, direction, masks.data());
            };
            auto set_flow = [&](double value) {
                for (std::size_t along = 0; along < mass[axis].shape[axis]; ++along) {
                    std::size_t index = 0;
                    for (std::size_t i = 0; i < dimension; ++i)
                        index = index * mass[axis].shape[i] + (i == axis ? along : sizes[i] - 2);
                    mass[axis].values[index] = value;
                }
            };
            const double sign = direction % 2 ? -1. : 1.;
            set_flow(sign);
            require(query(opened, opened) && !query(closed, opened) && !query(opened, closed),
                    "flow must pass both prescribed ports");
            set_flow(-sign);
            require(!query(opened, opened), "flow must have the prescribed sign");
            set_flow(std::numeric_limits<double>::quiet_NaN());
            require(query(opened, opened) && !query(closed, opened), "nonzero flow at reserved ports");
            set_flow(-0.);
            require(query(closed, closed), "zero flux at closed ports");
            auto wrong = cross;
            wrong.push_back(1);
            try {
                query(Tensor(wrong), opened);
                throw std::logic_error("missing physical port mask shape error");
            } catch (const std::invalid_argument& e) {
                require(std::string(e.what()) == "physical port mask shape disagrees with mass faces",
                        "physical port mask shape reason");
            }
            mass[(axis + 1) % dimension].values[0] = std::numeric_limits<double>::quiet_NaN();
            require(!query(opened, opened), "off-axis faces are impermeable");
        }
    }
}

void partial_ports() {
    Diagnostics d{};
    const auto eps = tensor({}, {.35});
    auto heat_capacity = tensor({3}, {1000., 1100., 1200.}), speed = tensor({3}, {-.5, .7, .8});
    auto width = tensor({3}, {.01, .02, .03}), inlet = tensor({3}, {.2, 1., 0.}), outlet = tensor({3}, {0., 1., .2});
    auto tin = tensor({3}, {470., 492., 503.}), tout = tensor({3}, {300., 330., 350.});
    const std::array<Array, 5> wi{eps.array(), heat_capacity.array(), speed.array(), width.array(), inlet.array()};
    const std::array<Array, 5> wo{eps.array(), heat_capacity.array(), speed.array(), width.array(), outlet.array()};
    const double w0 = .35 * 1000. * .5 * .01 * .2, w1 = .35 * 1100. * .7 * .02, w2 = .35 * 1200. * .8 * .03 * .2;
    const double capacity = w0 + w1, outlet_mean = (w1 * 330. + w2 * 350.) / (w1 + w2);
    auto prescribed = tensor({}, {500.});
    close(metrics::capacity_duty(wi, wo, prescribed.array(), tout.array(), d),
          capacity * (500. - outlet_mean), "partial port with prescribed inlet temperature");
    close(metrics::capacity_duty(wi, wo, tin.array(), tout.array(), d),
          w0 * 470. + w1 * 492. - capacity * outlet_mean, "temperature duty uses inlet capacity weights");

    const double m1 = 2. * .3 * 3. * .2 * .2, m2 = 2. * .4 * 4. * .8 * .3;
    auto opened = tensor({5}, {0., .2, .8, 1., .5}), t = tensor({5}, {999., 310., 370., 600., 800.});
    for (bool reverse : {false, true}) {
        const double sign = reverse ? -1. : 1.;
        auto m = tensor({5}, {sign * 99., sign * m1, sign * m2, -sign * .3, 0.});
        const auto saved = m.values;
        close(metrics::outlet_temperature_2d(t.array(), m.array(), opened.array(), reverse, d),
              (m1 * 310. + m2 * 370.) / (m1 + m2), "outlet excludes closed and inward faces");
        require(m.values == saved, "outlet keeps the recorded face mass");
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto unit = tensor({1}, {1.});
    for (double value : {0., -1., nan, std::numeric_limits<double>::infinity()}) {
        auto invalid = tensor({1}, {value});
        try {
            metrics::outlet_temperature_2d(unit.array(), invalid.array(), unit.array(), false, d);
            throw std::logic_error("missing outlet mass error");
        } catch (const NumericError& e) {
            require(std::string(e.what()).find("finite positive outward mass flow") != std::string::npos, "outlet mass reason");
        }
    }
    auto unavailable = tensor({1}, {nan});
    try {
        metrics::outlet_temperature_2d(unavailable.array(), unit.array(), unit.array(), false, d);
        throw std::logic_error("missing outlet temperature error");
    } catch (const NumericError& e) {
        require(std::string(e.what()).find("temperature is non-finite") != std::string::npos, "outlet temperature reason");
    }
}

void mass_broadcast() {
    Diagnostics d{};
    auto dx = tensor({2}, {1., 2.}), dy = tensor({3}, {1., 2., 3.}), density = tensor({}, {1.3});
    for (const auto& shape : std::vector<std::vector<std::size_t>>{{}, {1, 3}, {2, 1}, {2, 3}}) {
        Tensor epsilon(shape);
        std::fill(epsilon.values.begin(), epsilon.values.end(), .5);
        close(metrics::solid_mass_2d(epsilon.array(), density.array(), dx.array(), dy.array(), d),
              .5 * 1.3 * 18., "solid mass broadcasts successive widths");
    }
    auto eps = tensor({}, {.5}), density_one = tensor({}, {1.});
    auto x = tensor({2, 2}, {1., 4., 2., 8.}), y = tensor({2, 2}, {.25, 1., .5, 2.});
    require(metrics::solid_mass_2d(eps.array(), density_one.array(), x.array(), y.array(), d) == 19.125,
            "solid mass retains multidimensional width indexing");
    auto mismatch = tensor({3, 3}, std::vector<double>(9, -1.));
    auto maximum = tensor({}, {std::numeric_limits<double>::max()});
    d = {};
    try {
        metrics::solid_mass_2d(mismatch.array(), maximum.array(), dx.array(), dy.array(), d);
        throw std::logic_error("missing mass broadcast error");
    } catch (const NumericError&) {
        require(d.event_count > 0, "density overflow precedes the width mismatch");
    }
}
}  // namespace

int main() {
    using namespace tpmshx::result;
    std::array<double, 2> doubles{1.25, -3.5};
    const std::array<std::size_t, 1> shape{2};
    RawArray raw{doubles.data(), 1, shape.data()};
    Array values(raw);
    if (values.size() != 2 || values.at(0) != doubles[0] || values.at(1) != doubles[1]) return 1;
    if (arithmetic::python_float_sum({1e16, 1., -1e16}) != 1.) return 2;
    std::array<std::int32_t, 2> label_values{0, 2};
    RawLabels raw_labels{label_values.data(), 1, shape.data()};
    Labels labels(raw_labels);
    if (labels.size() != 2 || labels.at(0) != 0 || labels.at(1) != 2) return 3;
    try {
        RawArray bad{nullptr, 1, shape.data()};
        Array rejected(bad);
        (void)rejected;
        return 4;
    } catch (const std::invalid_argument&) {
    }
    try {
        RawLabels bad{nullptr, 1, shape.data()};
        Labels rejected(bad);
        (void)rejected;
        return 5;
    } catch (const std::invalid_argument&) {
    }
    physical_ports();
    signed_balances();
    partial_ports();
    mass_broadcast();
    std::cout << "PASS: independent result C++ caller for float64 arrays and int32 labels\n";
    return 0;
}
