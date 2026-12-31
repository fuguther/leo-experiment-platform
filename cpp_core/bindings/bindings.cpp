#include "leo_core/corridor_fluid.hpp"
#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/inference.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/routing.hpp"
#include "leo_core/types.hpp"

#include <pybind11/native_enum.h>
#include <numeric>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace leo_core;

namespace {

// Fixed-size BLAKE2b-64 for the actor's <4IQ> counter. The parameter block
// and padded eight-byte key block are common to the entire decision.
using BlakeState = std::array<std::uint64_t, 8>;
using BlakeBlock = std::array<std::uint64_t, 16>;
constexpr BlakeState blake_iv{
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};

void blake_compress(BlakeState& state, const BlakeBlock& m, unsigned bytes, bool last) {
    constexpr unsigned char sigma[10][16] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
        {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
        {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
        {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
        {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
        {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
        {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
        {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
        {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0}};
    BlakeBlock v;
    std::copy(state.begin(), state.end(), v.begin());
    std::copy(blake_iv.begin(), blake_iv.end(), v.begin()+8);
    v[12] ^= bytes;
    if (last) v[14] = ~v[14];
    for (unsigned round = 0; round < 12; ++round) {
        const auto& s = sigma[round % 10];
        auto mix = [&](unsigned a, unsigned b, unsigned c, unsigned d, unsigned i) {
            v[a] += v[b] + m[s[i]];
            v[d] = std::rotr(v[d] ^ v[a], 32);
            v[c] += v[d];
            v[b] = std::rotr(v[b] ^ v[c], 24);
            v[a] += v[b] + m[s[i+1]];
            v[d] = std::rotr(v[d] ^ v[a], 16);
            v[c] += v[d];
            v[b] = std::rotr(v[b] ^ v[c], 63);
        };
        for (unsigned j = 0; j < 4; ++j) mix(j, 4+j, 8+j, 12+j, 2*j);
        for (unsigned j = 0; j < 4; ++j) mix(j, 4+(j+1)%4, 8+(j+2)%4, 12+(j+3)%4, 8+2*j);
    }
    for (unsigned i = 0; i < 8; ++i) state[i] ^= v[i] ^ v[i+8];
}

py::array_t<double> corridor_keyed_uniform(std::uint64_t salt,
        py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast> keys,
        std::uint64_t epoch) {
    const auto rows = keys.unchecked<2>();
    if (rows.shape(1) != 4) throw py::value_error("expected [F,4] keys");
    auto base = blake_iv;
    base[0] ^= 0x01010808; // depth=1, fanout=1, key length=8, digest length=8
    constexpr char person[16] = "corridor-act-v2";
    for (unsigned j = 0; j < 16; ++j) base[6+j/8] ^= std::uint64_t(person[j]) << (8*(j%8));
    blake_compress(base, {salt}, 128, false);
    py::array_t<double> result(rows.shape(0));
    auto out = result.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < rows.shape(0); ++i) {
        const auto pair = [&](unsigned j) { return rows(i,j) | (std::uint64_t(rows(i,j+1)) << 32); };
        auto state = base;
        blake_compress(state, {pair(0), pair(2), epoch}, 128+24, true);
        out(i) = (state[0] >> 11) * 0x1p-53;
    }
    return result;
}

template<class T, class Output = T>
py::array readonly_array(std::span<const T> data,
                         std::initializer_list<py::ssize_t> shape) {
    std::size_t expected = 1;
    for (py::ssize_t extent : shape) {
        if (extent < 0 ||
            (extent != 0 &&
             expected > std::numeric_limits<std::size_t>::max() /
                            static_cast<std::size_t>(extent))) {
            throw std::length_error("array shape overflow");
        }
        expected *= static_cast<std::size_t>(extent);
    }
    if (expected != data.size()) {
        throw std::logic_error("array span and shape do not match");
    }
    py::array_t<Output> array(shape);
    std::copy(data.begin(), data.end(), array.mutable_data());
    array.attr("setflags")(py::arg("write") = false);
    return array;
}

[[nodiscard]] std::uint32_t strict_u32(py::handle value,
                                       const std::string& what) {
    if (PyBool_Check(value.ptr())) {
        throw py::type_error(what + " must be an int; booleans are not accepted");
    }
    if (!PyLong_CheckExact(value.ptr())) {
        throw py::type_error(
            what + " must be an exact int; int subclasses are not accepted");
    }
    int overflow = 0;
    const long long parsed = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (PyErr_Occurred()) {
        throw py::error_already_set();
    }
    if (overflow < 0) {
        throw py::value_error(what + " must be nonnegative");
    }
    if (overflow > 0) {
        throw py::value_error(what + " exceeds uint32_t");
    }
    if (parsed < 0) {
        throw py::value_error(what + " must be nonnegative");
    }
    if (parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw py::value_error(what + " exceeds uint32_t");
    }
    return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::optional<std::uint32_t> strict_optional_u32(
    py::handle value, const std::string& what) {
    if (value.is_none()) {
        return std::nullopt;
    }
    return strict_u32(value, what);
}

[[nodiscard]] Topology topology_from_python(
    py::handle adjacency_value,
    std::optional<OrbitConfig> orbit = std::nullopt) {
    if (!py::isinstance<py::list>(adjacency_value)) {
        throw py::type_error(
            "topology adjacency must be a list of per-satellite lists");
    }
    const py::list rows = py::reinterpret_borrow<py::list>(adjacency_value);
    if (rows.empty()) {
        throw py::value_error("topology adjacency must contain at least one satellite");
    }
    if (static_cast<std::uint64_t>(rows.size()) >
        std::numeric_limits<std::uint32_t>::max()) {
        throw py::value_error("topology adjacency exceeds uint32_t satellite count");
    }

    std::vector<Neighbors> adjacency;
    adjacency.reserve(static_cast<std::size_t>(rows.size()));
    const std::size_t row_count = rows.size();
    for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
        const py::handle row_value = rows[static_cast<py::ssize_t>(row_index)];
        if (!py::isinstance<py::list>(row_value)) {
            throw py::type_error(
                "topology row " + std::to_string(row_index) + " must be a list");
        }
        const py::list row = py::reinterpret_borrow<py::list>(row_value);
        if (row.size() != 4) {
            throw py::value_error(
                "topology row " + std::to_string(row_index) +
                " must contain exactly 4 slots in N,S,E,W order");
        }

        Neighbors peers{};
        for (std::size_t slot = 0; slot < peers.size(); ++slot) {
            const auto peer = strict_optional_u32(
                row[static_cast<py::ssize_t>(slot)],
                "topology row " + std::to_string(row_index) + " slot " +
                    std::to_string(slot));
            if (peer.has_value()) {
                peers[slot] = SatId{*peer};
            }
        }
        adjacency.push_back(peers);
    }
    return Topology(std::move(adjacency), std::move(orbit));
}

struct PacketTrace {
    std::vector<PacketArrival> packets;
};

[[nodiscard]] double strict_nonneg_finite_obj(PyObject* obj) {
    double value = 0.0;
    if (PyFloat_CheckExact(obj)) {
        value = PyFloat_AS_DOUBLE(obj);
    } else if (PyLong_CheckExact(obj)) {
        value = PyLong_AsDouble(obj);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            throw py::value_error("emit_time_s must be finite");
        }
    } else {
        throw py::type_error("emit_time_s must be a finite number");
    }
    if (!std::isfinite(value) || value < 0.0) {
        throw py::value_error("emit_time_s must be finite and >= 0");
    }
    return value;
}

[[nodiscard]] std::uint32_t strict_u32_obj(PyObject* obj,
                                           std::uint64_t upper_inclusive) {
    if (!PyLong_CheckExact(obj)) {
        throw py::type_error("value must be an unsigned integer");
    }
    int overflow = 0;
    const long long parsed = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error("value integer conversion failed");
    }
    if (overflow != 0 || parsed < 0 ||
        static_cast<std::uint64_t>(parsed) > upper_inclusive) {
        throw py::value_error("value out of range");
    }
    return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] Bits strict_pos_bits_obj(PyObject* obj) {
    if (!PyLong_CheckExact(obj)) {
        throw py::type_error("bits must be an unsigned integer");
    }
    int overflow = 0;
    const long long parsed = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error("bits integer conversion failed");
    }
    if (overflow != 0 || parsed <= 0 ||
        parsed > std::numeric_limits<Bits>::max()) {
        throw py::value_error("bits out of range");
    }
    return static_cast<Bits>(parsed);
}

[[nodiscard]] PacketTrace packet_trace_from_python(py::handle arrivals,
                                                   std::uint64_t cell_count) {
    const bool is_list = PyList_CheckExact(arrivals.ptr());
    const bool is_tuple = !is_list && PyTuple_CheckExact(arrivals.ptr());
    if (!is_list && !is_tuple) {
        throw py::type_error("fast PacketTrace conversion requires a list or tuple");
    }
    const py::ssize_t count = is_list ? PyList_GET_SIZE(arrivals.ptr())
                                      : PyTuple_GET_SIZE(arrivals.ptr());
    if (count > 0 && cell_count == 0) {
        throw py::value_error("cell id is outside the configured cells");
    }
    const std::uint64_t max_cell =
        cell_count == 0
            ? 0
            : std::min<std::uint64_t>(
                  cell_count - 1, std::numeric_limits<std::uint32_t>::max());
    const std::uint64_t max_u32 = std::numeric_limits<std::uint32_t>::max();

    py::str key_emit("emit_time_s");
    py::str key_src("src_cell");
    py::str key_dst("dst_cell");
    py::str key_bits("bits");
    py::str key_flow("flow_id");

    PacketTrace trace;
    trace.packets.reserve(static_cast<std::size_t>(count));
    for (py::ssize_t index = 0; index < count; ++index) {
        PyObject* row = is_list ? PyList_GET_ITEM(arrivals.ptr(), index)
                                : PyTuple_GET_ITEM(arrivals.ptr(), index);
        PyObject* emit_obj = nullptr;
        PyObject* src_obj = nullptr;
        PyObject* dst_obj = nullptr;
        PyObject* bits_obj = nullptr;
        PyObject* flow_obj = nullptr;
        if (PyDict_CheckExact(row)) {
            if (PyDict_Size(row) != 5) {
                throw py::value_error("arrival mapping must have exact 5 keys");
            }
            emit_obj = PyDict_GetItem(row, key_emit.ptr());
            src_obj = PyDict_GetItem(row, key_src.ptr());
            dst_obj = PyDict_GetItem(row, key_dst.ptr());
            bits_obj = PyDict_GetItem(row, key_bits.ptr());
            flow_obj = PyDict_GetItem(row, key_flow.ptr());
            if (!emit_obj || !src_obj || !dst_obj || !bits_obj || !flow_obj) {
                throw py::value_error("arrival mapping is missing required keys");
            }
        } else if (PyTuple_CheckExact(row)) {
            if (PyTuple_GET_SIZE(row) != 5) {
                throw py::value_error("arrival tuple must have length 5");
            }
            emit_obj = PyTuple_GET_ITEM(row, 0);
            src_obj = PyTuple_GET_ITEM(row, 1);
            dst_obj = PyTuple_GET_ITEM(row, 2);
            bits_obj = PyTuple_GET_ITEM(row, 3);
            flow_obj = PyTuple_GET_ITEM(row, 4);
        } else if (PyList_CheckExact(row)) {
            if (PyList_GET_SIZE(row) != 5) {
                throw py::value_error("arrival list must have length 5");
            }
            emit_obj = PyList_GET_ITEM(row, 0);
            src_obj = PyList_GET_ITEM(row, 1);
            dst_obj = PyList_GET_ITEM(row, 2);
            bits_obj = PyList_GET_ITEM(row, 3);
            flow_obj = PyList_GET_ITEM(row, 4);
        } else {
            throw py::type_error("unsupported arrival row type for fast path");
        }
        trace.packets.push_back(PacketArrival{
            strict_nonneg_finite_obj(emit_obj),
            CellId{strict_u32_obj(src_obj, max_cell)},
            CellId{strict_u32_obj(dst_obj, max_cell)},
            strict_pos_bits_obj(bits_obj),
            FlowId{strict_u32_obj(flow_obj, max_u32)},
        });
    }
    return trace;
}

[[nodiscard]] EphemerisTable ephemeris_table_from_array(
    double dt_s,
    py::array_t<double, py::array::c_style | py::array::forcecast> array) {
    if (!std::isfinite(dt_s) || dt_s <= 0.0) {
        throw py::value_error("ephemeris dt_s must be finite and > 0");
    }
    const auto info = array.request();
    if (info.ndim != 3 || info.shape[2] != 3) {
        throw py::value_error("ephemeris array must have shape [steps, satellites, 3]");
    }
    if (info.shape[0] < 2 || info.shape[1] < 1) {
        throw py::value_error("ephemeris array requires at least 2 steps and 1 satellite");
    }
    if (static_cast<std::uint64_t>(info.shape[0]) >
            std::numeric_limits<std::uint32_t>::max() ||
        static_cast<std::uint64_t>(info.shape[1]) >
            std::numeric_limits<std::uint32_t>::max()) {
        throw py::value_error("ephemeris array dimensions exceed uint32_t");
    }
    const std::uint32_t steps = static_cast<std::uint32_t>(info.shape[0]);
    const std::uint32_t satellites = static_cast<std::uint32_t>(info.shape[1]);
    const std::size_t rows = static_cast<std::size_t>(steps) * satellites;
    EphemerisTable table;
    table.dt_s = dt_s;
    table.steps = steps;
    table.satellites = satellites;
    table.ecef_km.resize(rows);
    const auto* data = static_cast<const double*>(info.ptr);
    for (std::size_t i = 0; i < rows; ++i) {
        const double x = data[3 * i];
        const double y = data[3 * i + 1];
        const double z = data[3 * i + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            throw py::value_error("ephemeris array contains non-finite values");
        }
        table.ecef_km[i] = Vec3{x, y, z};
    }
    return table;
}

[[nodiscard]] py::dict fate_packets_to_dict(
    const std::array<std::uint64_t, fate_count>& counts);

class PySimulation {
public:
    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 const PacketTrace& trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning)
        : simulation_(std::move(config), cells, trace.packets, outages, routing,
                      std::move(learning)) {}

    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 const PacketTrace& trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning, EphemerisTable ephemeris)
        : simulation_(std::move(config), cells, trace.packets, outages, routing,
                      std::move(learning), nullptr, nullptr,
                      std::move(ephemeris), std::nullopt) {}

    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 const PacketTrace& trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning,
                 std::optional<EphemerisTable> ephemeris,
                 std::optional<Topology> topology,
                 std::shared_ptr<const CorridorConfig> corridor = {})
        : simulation_(std::move(config), cells, trace.packets, outages, routing,
                      std::move(learning), nullptr, nullptr,
                      std::move(ephemeris), std::move(topology),
                      std::move(corridor)) {}

    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 std::vector<PacketArrival> trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning)
        : simulation_(std::move(config), cells, trace, outages, routing,
                      std::move(learning)) {}

    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 std::vector<PacketArrival> trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning, EphemerisTable ephemeris)
        : simulation_(std::move(config), cells, trace, outages, routing,
                      std::move(learning), nullptr, nullptr,
                      std::move(ephemeris), std::nullopt) {}

    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 std::vector<PacketArrival> trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning,
                 std::optional<EphemerisTable> ephemeris,
                 std::optional<Topology> topology,
                 std::shared_ptr<const CorridorConfig> corridor = {})
        : simulation_(std::move(config), cells, trace, outages, routing,
                      std::move(learning), nullptr, nullptr,
                      std::move(ephemeris), std::move(topology),
                      std::move(corridor)) {}

    void run_until(Time t) {
        OperationGuard guard(*this);
        py::gil_scoped_release release;
        simulation_.run_until(t);
    }

    py::dict run_until_corridor_epoch(bool include_critic = false) {
        OperationGuard guard(*this);
        CorridorEpochBatch batch;
        {
            py::gil_scoped_release release;
            batch = simulation_.run_until_corridor_epoch(include_critic);
        }
        return corridor_batch_to_py(batch, include_critic);
    }

    static py::dict corridor_batch_to_py(const CorridorEpochBatch& batch, bool include_critic) {
        const py::ssize_t f_cnt = static_cast<py::ssize_t>(batch.num_flows);
        const py::ssize_t m_cnt = static_cast<py::ssize_t>(batch.max_slots);

        py::array_t<float> flow_x({f_cnt, static_cast<py::ssize_t>(corridor_flow_features)});
        if (!batch.flow_x.empty()) {
            std::memcpy(flow_x.mutable_data(), batch.flow_x.data(),
                        batch.flow_x.size() * sizeof(float));
        }
        py::array_t<float> path_x({f_cnt, m_cnt, static_cast<py::ssize_t>(corridor_path_features)});
        if (!batch.path_x.empty()) {
            std::memcpy(path_x.mutable_data(), batch.path_x.data(),
                        batch.path_x.size() * sizeof(float));
        }
        py::array_t<std::uint8_t> valid({f_cnt, m_cnt});
        if (!batch.valid.empty()) {
            std::memcpy(valid.mutable_data(), batch.valid.data(), batch.valid.size());
        }
        py::array_t<std::int32_t> keep_slot(f_cnt);
        if (!batch.keep_slot.empty()) {
            std::memcpy(keep_slot.mutable_data(), batch.keep_slot.data(),
                        batch.keep_slot.size() * sizeof(std::int32_t));
        }
        py::array_t<std::uint32_t> flow_keys({f_cnt, static_cast<py::ssize_t>(4)});
        if (f_cnt > 0) {
            auto* dst = flow_keys.mutable_data();
            for (py::ssize_t i = 0; i < f_cnt; ++i) {
                for (int c = 0; c < 4; ++c) {
                    dst[i * 4 + c] = batch.flow_keys[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)];
                }
            }
        }
        py::list cand_paths;
        for (const auto& slots : batch.candidate_paths) {
            py::list row;
            for (const auto& p : slots) {
                py::list p_list;
                for (unsigned node : p) p_list.append(node);
                row.append(std::move(p_list));
            }
            cand_paths.append(std::move(row));
        }
        py::dict out;
        out["done"] = batch.done;
        out["epoch"] = batch.epoch;
        out["time_s"] = batch.time_s;
        out["num_flows"] = batch.num_flows;
        out["max_slots"] = batch.max_slots;
        out["flow_keys"] = std::move(flow_keys);
        out["flow_x"] = std::move(flow_x);
        out["path_x"] = std::move(path_x);
        out["valid"] = std::move(valid);
        out["keep_slot"] = std::move(keep_slot);
        out["candidate_paths"] = std::move(cand_paths);
        if (batch.actor) {
            const auto& a = *batch.actor;
            out["actor_schema"] = 2;
            auto pack = [&]<class T>(const char* key, const std::vector<T>& v,
                                     std::initializer_list<py::ssize_t> shape) {
                py::array_t<T> array(shape);
                if (static_cast<std::size_t>(array.size()) != v.size())
                    throw std::logic_error("actor array shape mismatch");
                std::copy(v.begin(), v.end(), array.mutable_data());
                out[key] = std::move(array);
            };
            const auto n = static_cast<py::ssize_t>(a.local_flow.size());
            const auto j = static_cast<py::ssize_t>(a.installed_flow.size());
            if (a.spatial) {
                pack("geo_flow_x", a.spatial->geo_flow_x, {f_cnt, 6});
                pack("geo_path_x", a.spatial->geo_path_x, {f_cnt, m_cnt, 6});
            }
            pack("flow_extra_x", a.flow_extra_x, {f_cnt, 2});
            pack("path_extra_x", a.path_extra_x, {f_cnt, m_cnt, 5});
            pack("candidate_path_hashes", a.candidate_path_hashes, {f_cnt, m_cnt});
            pack("present", a.present, {f_cnt, m_cnt});
            pack("reason", a.reason, {f_cnt});
            pack("episode_generation", a.episode_generation, {f_cnt});
            pack("local_flow", a.local_flow, {n});
            pack("local_slot", a.local_slot, {n});
            pack("local_edge", a.local_edge, {n});
            pack("installed_flow", a.installed_flow, {j});
            pack("installed_edge", a.installed_edge, {j});
        }
        if (include_critic) {
            py::dict critic;
            critic["epoch"] = batch.critic.epoch;
            critic["time_s"] = batch.critic.time_s;
            critic["delta_emitted"] = batch.critic.delta_emitted;
            critic["delta_delivered"] = batch.critic.delta_delivered;
            critic["delta_isl_drops"] = batch.critic.delta_isl_drops;
            critic["delta_repair_drops"] = batch.critic.delta_repair_drops;
            critic["delta_reordered"] = batch.critic.delta_reordered;
            critic["delta_switches"] = batch.critic.delta_switches;
            critic["delta_delay_sum_s"] = batch.critic.delta_delay_sum_s;
            critic["delta_max_delay_s"] = batch.critic.delta_max_delay_s;
            critic["prefix_steady_emitted"] = batch.critic.prefix_steady_emitted;
            critic["prefix_steady_delivered"] = batch.critic.prefix_steady_delivered;
            critic["prefix_steady_reordered"] = batch.critic.prefix_steady_reordered;
            critic["prefix_steady_w1_s"] = batch.critic.prefix_steady_w1_s;
            critic["delta_steady_emitted"] = batch.critic.delta_steady_emitted;
            critic["delta_steady_delivered"] = batch.critic.delta_steady_delivered;
            critic["delta_steady_isl_drops"] = batch.critic.delta_steady_isl_drops;
            critic["delta_steady_repair_drops"] = batch.critic.delta_steady_repair_drops;
            critic["delta_steady_access_drops"] = batch.critic.delta_steady_access_drops;
            critic["delta_steady_reordered"] = batch.critic.delta_steady_reordered;
            critic["delta_steady_delay_sum_s"] = batch.critic.delta_steady_delay_sum_s;
            critic["delta_steady_tail_excess_s"] = batch.critic.delta_steady_tail_excess_s;
            py::list edges;
            std::unordered_map<std::uint64_t, std::array<float, 3>> edge_stats;
            edge_stats.reserve(batch.critic.active_edges.size() * 2U + 1U);
            for (const auto& e : batch.critic.active_edges) {
                edges.append(py::make_tuple(e.u, e.v, e.util_frac, e.queue_occ, e.drop_rate));
                const std::uint64_t ekey = (static_cast<std::uint64_t>(e.u) << 20) | static_cast<std::uint64_t>(e.v);
                edge_stats.emplace(ekey, std::array<float, 3>{e.util_frac, e.queue_occ, e.drop_rate});
            }
            critic["active_edges"] = std::move(edges);

            // Fast native sparse incidence packing for HeteroResourceCritic (matches build_privileged_critic_state bit-for-bit).
            std::unordered_map<std::uint64_t, std::int32_t> edge_to_idx;
            std::vector<std::uint64_t> edge_keys;
            std::vector<double> inst_load;
            std::vector<std::int32_t> cand_cnt;
            std::vector<std::int32_t> inst_cnt;
            std::vector<std::int32_t> inc_f;
            std::vector<std::int32_t> inc_s;
            std::vector<std::int32_t> inc_e;
            const std::size_t n_f = static_cast<std::size_t>(batch.num_flows);
            const std::size_t n_m = static_cast<std::size_t>(batch.max_slots);
            for (std::size_t fi = 0; fi < n_f; ++fi) {
                const auto& slots = batch.candidate_paths[fi];
                const int cur_k = batch.keep_slot[fi];
                const double rf = std::clamp(static_cast<double>(batch.flow_x[fi * corridor_flow_features]), 0.0, 4.0);
                const std::size_t n_s = std::min(slots.size(), n_m);
                for (std::size_t si = 0; si < n_s; ++si) {
                    const bool is_cur = (static_cast<int>(si) == cur_k);
                    if (!is_cur && batch.valid[fi * n_m + si] == 0U) continue;
                    const auto& p = slots[si];
                    for (std::size_t j = 1; j < p.size(); ++j) {
                        const std::uint64_t ekey = (static_cast<std::uint64_t>(p[j - 1]) << 20) | static_cast<std::uint64_t>(p[j]);
                        auto [it, inserted] = edge_to_idx.emplace(ekey, static_cast<std::int32_t>(edge_keys.size()));
                        const std::int32_t eidx = it->second;
                        if (inserted) {
                            edge_keys.push_back(ekey);
                            inst_load.push_back(0.0);
                            cand_cnt.push_back(0);
                            inst_cnt.push_back(0);
                        }
                        inc_f.push_back(static_cast<std::int32_t>(fi));
                        inc_s.push_back(static_cast<std::int32_t>(si));
                        inc_e.push_back(eidx);
                        ++cand_cnt[static_cast<std::size_t>(eidx)];
                        if (is_cur) {
                            inst_load[static_cast<std::size_t>(eidx)] += rf;
                            ++inst_cnt[static_cast<std::size_t>(eidx)];
                        }
                    }
                }
            }
            const py::ssize_t n_e = static_cast<py::ssize_t>(edge_keys.size());
            const py::ssize_t nnz = static_cast<py::ssize_t>(inc_e.size());
            py::array_t<float> edge_x_arr({n_e, static_cast<py::ssize_t>(6)});
            auto* ex_ptr = edge_x_arr.mutable_data();
            for (py::ssize_t ei = 0; ei < n_e; ++ei) {
                const std::size_t uei = static_cast<std::size_t>(ei);
                auto sit = edge_stats.find(edge_keys[uei]);
                ex_ptr[ei * 6 + 0] = sit != edge_stats.end() ? std::min(4.0f, sit->second[0]) : 0.0f;
                ex_ptr[ei * 6 + 1] = sit != edge_stats.end() ? std::min(4.0f, sit->second[1]) : 0.0f;
                ex_ptr[ei * 6 + 2] = sit != edge_stats.end() ? std::min(4.0f, sit->second[2]) : 0.0f;
                ex_ptr[ei * 6 + 3] = static_cast<float>(std::min(4.0, inst_load[uei]));
                ex_ptr[ei * 6 + 4] = static_cast<float>(std::min(4.0, static_cast<double>(cand_cnt[uei]) / 16.0));
                ex_ptr[ei * 6 + 5] = static_cast<float>(std::min(4.0, static_cast<double>(inst_cnt[uei]) / 8.0));
            }
            py::array_t<std::int32_t> inc_f_arr(nnz);
            py::array_t<std::int32_t> inc_s_arr(nnz);
            py::array_t<std::int32_t> inc_e_arr(nnz);
            if (nnz > 0) {
                std::memcpy(inc_f_arr.mutable_data(), inc_f.data(), static_cast<std::size_t>(nnz) * sizeof(std::int32_t));
                std::memcpy(inc_s_arr.mutable_data(), inc_s.data(), static_cast<std::size_t>(nnz) * sizeof(std::int32_t));
                std::memcpy(inc_e_arr.mutable_data(), inc_e.data(), static_cast<std::size_t>(nnz) * sizeof(std::int32_t));
            }
            py::array_t<std::uint64_t> edge_keys_arr(n_e);
            if (n_e > 0) {
                std::memcpy(edge_keys_arr.mutable_data(), edge_keys.data(),
                            static_cast<std::size_t>(n_e) * sizeof(std::uint64_t));
            }
            critic["edge_x"] = std::move(edge_x_arr);
            critic["edge_keys"] = std::move(edge_keys_arr);
            critic["inc_flow"] = std::move(inc_f_arr);
            critic["inc_slot"] = std::move(inc_s_arr);
            critic["inc_edge"] = std::move(inc_e_arr);
            critic["num_edges"] = static_cast<std::uint32_t>(n_e);
            out["critic"] = std::move(critic);
        }
        return out;
    }

    static std::vector<CorridorSelection> parse_corridor_actions(py::handle actions_value) {
        if (!py::isinstance<py::sequence>(actions_value) ||
            py::isinstance<py::str>(actions_value) ||
            py::isinstance<py::bytes>(actions_value)) {
            throw py::type_error("corridor actions must be a sequence of (sat, src, dst, flow, action)");
        }
        const py::sequence rows = py::reinterpret_borrow<py::sequence>(actions_value);
        std::vector<CorridorSelection> converted;
        converted.reserve(static_cast<std::size_t>(rows.size()));
        for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(rows.size()); ++i) {
            const py::sequence row = py::cast<py::sequence>(rows[i]);
            if (row.size() != 5) {
                throw py::value_error("each corridor action must be a 5-tuple (sat, src, dst, flow, action)");
            }
            converted.push_back(CorridorSelection{
                strict_u32(row[0], "corridor.sat"),
                strict_u32(row[1], "corridor.src_cell"),
                strict_u32(row[2], "corridor.dst_cell"),
                strict_u32(row[3], "corridor.flow_id"),
                strict_u32(row[4], "corridor.action"),
            });
        }
        return converted;
    }

    void install_corridor_actions(std::uint64_t epoch, py::handle actions_value) {
        OperationGuard guard(*this);
        auto converted = parse_corridor_actions(actions_value);
        py::gil_scoped_release release;
        simulation_.install_corridor_actions(epoch, converted);
    }

    void set_probe_flows(py::handle flow_ids_value) {
        OperationGuard guard(*this);
        if (!py::isinstance<py::sequence>(flow_ids_value) ||
            py::isinstance<py::str>(flow_ids_value) ||
            py::isinstance<py::bytes>(flow_ids_value)) {
            throw py::type_error("probe flow_ids must be a sequence of integers");
        }
        const py::sequence flow_ids =
            py::reinterpret_borrow<py::sequence>(flow_ids_value);
        std::vector<FlowId> converted;
        converted.reserve(static_cast<std::size_t>(flow_ids.size()));
        const std::size_t count = static_cast<std::size_t>(flow_ids.size());
        for (std::size_t index = 0; index < count; ++index) {
            converted.push_back(
                FlowId{strict_u32(
                    flow_ids[static_cast<py::ssize_t>(index)], "probe flow_id")});
        }
        simulation_.set_probe_flows(converted);
    }

    void set_flow_classes(py::handle elephant_value, py::handle mice_value) {
        OperationGuard guard(*this);
        const auto convert = [](py::handle value, const char* label) {
            if (!py::isinstance<py::sequence>(value) ||
                py::isinstance<py::str>(value) ||
                py::isinstance<py::bytes>(value)) {
                throw py::type_error(std::string(label) + " must be a sequence of integers");
            }
            const py::sequence ids = py::reinterpret_borrow<py::sequence>(value);
            std::vector<FlowId> converted;
            converted.reserve(static_cast<std::size_t>(ids.size()));
            for (std::size_t index = 0;
                 index < static_cast<std::size_t>(ids.size()); ++index) {
                converted.push_back(FlowId{strict_u32(
                    ids[static_cast<py::ssize_t>(index)], label)});
            }
            return converted;
        };
        const std::vector<FlowId> elephant = convert(elephant_value, "elephant flow id");
        const std::vector<FlowId> mice = convert(mice_value, "mice flow id");
        simulation_.set_flow_classes(elephant, mice);
    }

    py::tuple probe_trace() {
        OperationGuard guard(*this);
        const std::span<const PacketProbeSample> samples = simulation_.probe_trace();
        py::tuple output(static_cast<py::ssize_t>(samples.size()));
        for (std::size_t index = 0; index < samples.size(); ++index) {
            output[static_cast<py::ssize_t>(index)] = py::cast(samples[index]);
        }
        return output;
    }

    std::vector<std::uint32_t> run_until_train_ready() {
        OperationGuard guard(*this);
        std::vector<SatId> ready;
        {
            py::gil_scoped_release release;
            const std::span<const SatId> view = simulation_.run_until_train_ready();
            ready.assign(view.begin(), view.end());
        }
        std::vector<std::uint32_t> output;
        output.reserve(ready.size());
        for (SatId sat : ready) {
            output.push_back(sat.value);
        }
        return output;
    }

    py::dict sample_replay(std::uint32_t agent, std::size_t count) {
        OperationGuard guard(*this);
        const ReplayBatch batch = simulation_.sample_replay(SatId{agent}, count);
        return replay_dict(batch);
    }

    static py::dict replay_dict(const ReplayBatch& batch) {
        if (batch.count == 0) {
            throw std::logic_error("sample_replay returned an empty batch");
        }
        py::dict output;
        const py::ssize_t rows = static_cast<py::ssize_t>(batch.count);
        const py::ssize_t width = static_cast<py::ssize_t>(batch.width);
        output["count"] = batch.count;
        output["width"] = batch.width;
        output["states"] = readonly_array(batch.states, {rows, width});
        output["next_states"] = readonly_array(batch.next_states, {rows, width});
        output["rewards"] = readonly_array(batch.rewards, {rows});
        output["costs"] = readonly_array(batch.costs, {rows});
        output["dt_s"] = readonly_array(batch.dt_s, {rows});
        output["decision_time_s"] = readonly_array(batch.decision_time_s, {rows});
        output["actions"] = readonly_array(batch.actions, {rows});
        output["dones"] = readonly_array(batch.dones, {rows});
        output["next_legal"] = readonly_array(batch.next_legal, {rows, 5});
        output["legal"] = readonly_array(batch.legal, {rows, 5});
        output["terminal_delivered"] = readonly_array(batch.terminal_delivered, {rows});
        output["dispatch_externality_cost"] = readonly_array(batch.dispatch_externality_cost, {rows});
        output["regime_id"] = readonly_array(batch.regime_id, {rows});
        output["episode_id"] = readonly_array(batch.episode_id, {rows});
        output["cumulative_decision_time_s"] = readonly_array(batch.cumulative_decision_time_s, {rows});
        output["global_index"] = readonly_array(batch.global_index, {rows});
        if (!batch.log_prior.empty()) {
            output["log_prior"] = readonly_array(batch.log_prior, {rows, 5});
            output["next_log_prior"] = readonly_array(batch.next_log_prior, {rows, 5});
        }
        if (!batch.edge_queue_targets.empty()) {
            output["edge_queue_targets"] = readonly_array(batch.edge_queue_targets, {rows, 4, 2});
            output["edge_queue_valid"] = readonly_array(batch.edge_queue_valid, {rows, 4});
        }
        if (!batch.next_prev_pmf.empty()) {
            output["next_has_prev"] = readonly_array(batch.next_has_prev, {rows});
            output["next_prev_action"] = readonly_array(batch.next_prev_action, {rows});
            // Keep the PR #104 float32 arrays. DDQN also needs the exact
            // dispatch inputs for strict bin boundaries and near-tied costs.
            output["next_prev_delta_s"] = readonly_array<double, float>(batch.next_prev_delta_s, {rows});
            output["next_prev_delta_s_f64"] = readonly_array(batch.next_prev_delta_s, {rows});
            output["next_prev_pmf"] = readonly_array(batch.next_prev_pmf, {rows, 17});
            output["next_edge_ext_costs"] =
                readonly_array<double, float>(batch.next_edge_ext_costs, {rows, 4});
            output["next_edge_ext_costs_f64"] =
                readonly_array(batch.next_edge_ext_costs, {rows, 4});
        }
        return output;
    }

    std::unique_ptr<RoundStore> take_round_store() {
        OperationGuard guard(*this);
        auto store = simulation_.take_round_store();
        store->digest = policy_digest_;
        return store;
    }

    py::dict edge_diagnostics() const {
        OperationGuard guard(*this);
        const auto& diagnostics = simulation_.edge_diagnostics();
        py::dict out;
        out["counts"] = diagnostics.counts;
        out["price_ticks"] = diagnostics.ticks;
        out["price_sweep"] = diagnostics.sweep;
        return out;
    }

    void set_episode_metadata(std::uint32_t episode_id, std::uint16_t regime_id, Time offset) {
        OperationGuard guard(*this);
        simulation_.set_episode_metadata(episode_id, regime_id, offset);
        collecting_ = simulation_.round_enabled();
    }

    py::list replay_counters(std::uint32_t agent) {
        OperationGuard guard(*this);
        py::list result;
        for (const auto& stats : simulation_.replay_counters(SatId{agent})) {
            py::dict row;
            row["attempted"] = stats.attempted;
            row["retained"] = stats.retained;
            row["attempted_terminal"] = stats.attempted_terminal;
            row["retained_terminal"] = stats.retained_terminal;
            row["sampled"] = stats.sampled;
            result.append(row);
        }
        return result;
    }

    void adopt_replay_from(PySimulation& other) {
        if (&other == this) {
            throw std::invalid_argument(
                "simulation cannot adopt its own replay buffers");
        }
        OperationGuard guard(*this);
        OperationGuard other_guard(other);
        simulation_.adopt_replay_from(other.simulation_);
    }

    void sync_weights(py::array_t<float, py::array::c_style> weights,
                      std::vector<std::uint32_t> sat_ids) {
        OperationGuard guard(*this);
        const auto info = weights.request();
        if (info.size < 0) {
            throw std::invalid_argument("weights have invalid size");
        }
        std::vector<SatId> ids;
        ids.reserve(sat_ids.size());
        for (std::uint32_t id : sat_ids) {
            ids.push_back(SatId{id});
        }
        simulation_.sync_weights(
            std::span<const float>(static_cast<const float*>(info.ptr),
                                   static_cast<std::size_t>(info.size)),
            ids);
        if (collecting_)
            policy_digest_ = py::module_::import("hashlib").attr("sha256")(weights)
                .attr("hexdigest")().cast<std::string>();
    }

    [[nodiscard]] Time now() const {
        OperationGuard guard(*this);
        return simulation_.now();
    }

    [[nodiscard]] bool done() const {
        OperationGuard guard(*this);
        return simulation_.done();
    }

    [[nodiscard]] RunSummary finalize_typed() {
        OperationGuard guard(*this);
        return simulation_.finalize();
    }

    py::dict finalize() {
        OperationGuard guard(*this);
        const RunSummary summary = simulation_.finalize();
        py::dict output;
        output["end_s"] = summary.end_s;
        output["events"] = summary.events;
        output["peak_live_packets"] = summary.peak_live_packets;
        output["peak_pending_events"] = summary.peak_pending_events;
        output["decisions"] = summary.decisions;
        output["transitions"] = summary.transitions;
        output["replay_insertions"] = summary.replay_insertions;
        output["replay_terminal_delivered"] = summary.replay_terminal_delivered;
        output["replay_terminal_hop_limit"] = summary.replay_terminal_hop_limit;
        output["replay_terminal_isl_drop"] = summary.replay_terminal_isl_drop;
        output["replay_terminal_other"] = summary.replay_terminal_other;
        output["replay_stored_rows"] = summary.replay_stored_rows;
        output["replay_span_s"] = summary.replay_span_s;
        output["training_batches"] = summary.training_batches;
        output["mean_delay_s"] = summary.mean_delay_s;
        output["p95_delay_s"] = summary.p95_delay_s;
        output["p99_delay_s"] = summary.p99_delay_s;
        output["max_delay_s"] = summary.max_delay_s;
        output["mean_queue_s"] = summary.mean_queue_s;
        output["mean_propagation_s"] = summary.mean_propagation_s;
        output["max_utilization"] = summary.max_utilization;
        output["mean_utilization"] = summary.mean_utilization;
        output["load_balance_jain"] = summary.load_balance_jain;
        output["mean_hops"] = summary.mean_hops;
        output["goodput_bps"] = summary.goodput_bps;
        output["reordering_rate"] = summary.reordering_rate;
        output["head_drop_evictions"] = summary.head_drop_evictions;
        output["head_drop_bits"] = summary.head_drop_bits;
        output["flowlet_reuses"] = summary.flowlet_reuses;
        output["steady_delivery_rate"] = summary.steady_delivery_rate;
        output["steady_emitted_packets"] = summary.steady_emitted_packets;
        output["steady_isl_queue_drops"] = summary.steady_isl_queue_drops;
        output["steady_access_queue_drops"] = summary.steady_access_queue_drops;
        output["steady_max_isl_utilization"] = summary.steady_max_isl_utilization;
        output["held_policy_calls"] = summary.held_policy_calls;
        output["held_policy_miss_reuses"] = summary.held_policy_miss_reuses;
        output["steady_in_system_at_stop_packets"] = summary.steady_in_system_at_stop_packets;
        output["steady_in_system_at_stop_rate"] = summary.steady_in_system_at_stop_rate;
        output["filtered_delay_s"] = summary.filtered_delay_s;
        output["filtered_delay_served_s"] = summary.filtered_delay_served_s;
        output["cvar_delay_s"] = summary.cvar_delay_s;
        output["ecn_marked_rate"] = summary.ecn_marked_rate;
        output["mean_proc_wait_s"] = summary.mean_proc_wait_s;
        output["p50_delay_s"] = summary.p50_delay_s;
        output["proc_wait_p99_s"] = summary.proc_wait_p99_s;
        output["tail200_delay_slope"] = summary.tail200_delay_slope;
        output["tail200_slope_t_stat"] = summary.tail200_slope_t_stat;
        output["mean_path_stretch"] = summary.mean_path_stretch;
        output["route_churn_per_flow_s"] = summary.route_churn_per_flow_s;
        output["rl_fallback_rate"] = summary.rl_fallback_rate;
        output["hybrid_table_decisions"] = summary.hybrid_table_decisions;
        output["rl_fallback_attempts"] = summary.rl_fallback_attempts;
        output["rl_actual_inferences"] = summary.rl_actual_inferences;
        py::dict source;
        source["emitted"] = summary.source_emitted;
        source["rejected_at_enqueue"] = summary.source_rejected;
        source["reached_satellite"] = summary.source_connected;
        output["steady_source"] = source;
        py::dict ranges;
        ranges["boundary_km"] = 6000.0;
        ranges["emitted"] = summary.range_emitted;
        ranges["delivered"] = summary.range_delivered;
        py::list tail;
        for (std::size_t i = 0; i < 2; ++i) {
            if (summary.range_delivered[i]) tail.append(summary.range_p99_s[i]);
            else tail.append(py::none());
        }
        ranges["p99_delay_s"] = tail;
        output["steady_distance"] = ranges;
        py::dict activity;
        activity["tabu_history_pushes"] = summary.module_activity[0];
        activity["asymmetric_hysteresis_checks"] = summary.module_activity[1];
        activity["extended_observations"] = summary.module_activity[2];
        activity["ddv_edge_potential_reads"] = summary.module_activity[3];
        if (summary.dead_end_enabled) {
            activity["dead_end_crankback_triggers"] = summary.module_activity[4];
        }
        output["module_activity"] = activity;
        const auto& audit = summary.edge_audit;
        if (audit.gate_count) {
            output["mean_prior_gate"] = audit.gate_sum / audit.gate_count;
        }
        if (audit.actions && audit.decisions) {
            py::dict stats;
            const double n = audit.actions;
            if (audit.gate_count) stats["mean_prior_gate"] = audit.gate_sum / audit.gate_count;
            stats["actions"] = audit.actions;
            stats["decisions"] = audit.decisions;
            stats["agreement"] = static_cast<double>(audit.agreements) / audit.decisions;
            const auto moments = [&](const std::string& name, double sum, double sq) {
                stats[py::str(name + "_mean")] = sum / n;
                stats[py::str(name + "_sd")] = std::sqrt(std::max(0.0, sq / n - (sum / n) * (sum / n)));
            };
            moments("q", audit.q_sum, audit.q_sq);
            moments("alpha_log_prior", audit.prior_sum, audit.prior_sq);
            output["edge_audit"] = stats;
        }
        const std::uint64_t kl_count = std::accumulate(
            summary.edge_kl_histogram.begin(), summary.edge_kl_histogram.end(), std::uint64_t{0});
        if (kl_count != 0) {
            py::dict kl;
            kl["count"] = kl_count;
            kl["mean"] = summary.edge_kl_sum / static_cast<double>(kl_count);
            kl["bin_edges"] = edge_kl_bin_edges;
            kl["counts"] = summary.edge_kl_histogram;
            output["edge_kl"] = kl;
        }
        output["access_handover_count"] = summary.access_handover_count;
        output["max_isl_utilization"] = summary.max_isl_utilization;
        output["isl_head_drop_evictions"] = summary.isl_head_drop_evictions;
        output["shared_gateway_queue_full"] = summary.shared_gateway_queue_full;
        output["first_isl_queue_drop_s"] = summary.first_isl_queue_drop_s;
        output["first_shared_gateway_drop_s"] = summary.first_shared_gateway_drop_s;
        output["steady_shared_gateway_queue_full"] = summary.steady_shared_gateway_queue_full;
        output["first_steady_isl_queue_drop_s"] = summary.first_steady_isl_queue_drop_s;
        output["first_steady_shared_gateway_drop_s"] = summary.first_steady_shared_gateway_drop_s;
        output["elephant_delivery_rate"] = summary.elephant_delivery_rate;
        output["elephant_mean_fct_s"] = summary.elephant_mean_fct_s;
        output["elephant_p99_delay_s"] = summary.elephant_p99_delay_s;
        output["mice_delivery_rate"] = summary.mice_delivery_rate;
        output["mice_mean_fct_s"] = summary.mice_mean_fct_s;
        output["mice_p99_delay_s"] = summary.mice_p99_delay_s;
        output["steady_fate_packets"] =
            fate_packets_to_dict(summary.steady_fate_packets);
        output["mean_queue_uplink_s"] = summary.mean_queue_uplink_s;
        output["mean_queue_isl_s"] = summary.mean_queue_isl_s;
        output["mean_queue_downlink_s"] = summary.mean_queue_downlink_s;
        output["mean_serialization_s"] = summary.mean_serialization_s;
        output["mean_held_s"] = summary.mean_held_s;
        output["tail1pct_mean_delay_s"] = summary.tail1pct_mean_delay_s;
        output["tail1pct_mean_propagation_s"] =
            summary.tail1pct_mean_propagation_s;
        output["tail1pct_mean_queue_s"] = summary.tail1pct_mean_queue_s;
        output["tail1pct_mean_serialization_s"] =
            summary.tail1pct_mean_serialization_s;
        output["tail1pct_mean_held_s"] = summary.tail1pct_mean_held_s;
        output["tail1pct_mean_proc_wait_s"] =
            summary.tail1pct_mean_proc_wait_s;
        output["steady_delivered_with_prev_in_flow"] =
            summary.steady_delivered_with_prev_in_flow;
        output["steady_path_switches"] = summary.steady_path_switches;
        output["steady_reordered_after_switch"] =
            summary.steady_reordered_after_switch;
        output["steady_reordered_same_path"] =
            summary.steady_reordered_same_path;
        output["physical_fifo_service_violations"] = summary.physical_fifo_service_violations;
        output["skylink_feedback_penalties"] = summary.skylink_feedback_penalties;
        output["steady_same_path_fifo_pairs"] =
            summary.steady_same_path_fifo_pairs;
        output["steady_same_path_fifo_violations"] =
            summary.steady_same_path_fifo_violations;
        output["same_path_fifo_violation_rate"] =
            summary.same_path_fifo_violation_rate;
        output["path_switch_rate"] = summary.path_switch_rate;
        output["reorder_given_switch_rate"] =
            summary.reorder_given_switch_rate;
        output["reorder_given_same_path_rate"] =
            summary.reorder_given_same_path_rate;
        py::dict brace_diag;
        brace_diag["decisions"] = summary.brace_diag.decisions;
        brace_diag["idle_exists_count"] =
            summary.brace_diag.idle_exists_count;
        brace_diag["mass_zero_count"] = summary.brace_diag.mass_zero_count;
        brace_diag["idle_best_no_split_count"] =
            summary.brace_diag.idle_best_no_split_count;
        brace_diag["no_port_below_a1_count"] =
            summary.brace_diag.no_port_below_a1_count;
        brace_diag["epsilon_only_selected_count"] =
            summary.brace_diag.epsilon_only_selected_count;
        brace_diag["visited_fallback_count"] =
            summary.brace_diag.visited_fallback_count;
        brace_diag["missing_adv_count"] =
            summary.brace_diag.missing_adv_count;
        output["brace_diag"] = brace_diag;
        py::dict ddv_diag;
        ddv_diag["decisions"] = summary.ddv_diag.decisions;
        ddv_diag["peer_cache_hits"] = summary.ddv_diag.peer_cache_hits;
        ddv_diag["peer_cache_misses"] = summary.ddv_diag.peer_cache_misses;
        ddv_diag["mean_local_queue_age_s"] =
            summary.ddv_diag.mean_local_queue_age_s;
        ddv_diag["p04_revisit_penalties"] =
            summary.ddv_diag.p04_revisit_penalties;
        ddv_diag["p04_stagnation_penalties"] =
            summary.ddv_diag.p04_stagnation_penalties;
        ddv_diag["p04_congestion_gated"] =
            summary.ddv_diag.p04_congestion_gated;
        ddv_diag["p04_emergency_rescues"] =
            summary.ddv_diag.p04_emergency_rescues;
        ddv_diag["p04_flow_sticky_kept"] =
            summary.ddv_diag.p04_flow_sticky_kept;
        ddv_diag["p04_flow_sticky_broken"] =
            summary.ddv_diag.p04_flow_sticky_broken;
        ddv_diag["p04_slack_pruned"] =
            summary.ddv_diag.p04_slack_pruned;
        ddv_diag["p04_slack_all_infeasible"] =
            summary.ddv_diag.p04_slack_all_infeasible;
        ddv_diag["p04_flow_progress_vetoed"] =
            summary.ddv_diag.p04_flow_progress_vetoed;
        ddv_diag["p04_revisit_changed_action"] =
            summary.ddv_diag.p04_revisit_changed_action;
        ddv_diag["p04_flow_affinity_changed_action"] =
            summary.ddv_diag.p04_flow_affinity_changed_action;
        output["ddv_diag"] = ddv_diag;
        output["steady_hop_limit_with_revisit_packets"] =
            summary.steady_hop_limit_with_revisit_packets;
        output["steady_hop_limit_mean_unique_sats"] =
            summary.steady_hop_limit_mean_unique_sats;
        output["tabu_fallback_count"] = summary.tabu_fallback_count;
        py::dict held_reason_diag;
        held_reason_diag["hold_calls"] = summary.held_reason_diag.hold_calls;
        held_reason_diag["unique_held_packets"] =
            summary.held_reason_diag.unique_held_packets;
        held_reason_diag["held_wait_s"] =
            summary.held_reason_diag.held_wait_s;
        held_reason_diag["tail1pct_held_wait_s"] =
            summary.held_reason_diag.tail1pct_held_wait_s;
        output["held_reason_diag"] = held_reason_diag;
        output["pat_started"] = summary.pat_started;
        output["pat_completed"] = summary.pat_completed;
        output["pat_aborted"] = summary.pat_aborted;

        py::dict ledger;
        ledger["emitted_packets"] = summary.ledger.emitted_packets;
        ledger["emitted_bits"] = summary.ledger.emitted_bits;
        std::vector<std::uint64_t> packets(summary.ledger.packets.begin(),
                                           summary.ledger.packets.end());
        std::vector<Bits> bits(summary.ledger.bits.begin(), summary.ledger.bits.end());
        ledger["packets"] = py::cast(packets);
        ledger["bits"] = py::cast(bits);
        output["ledger"] = ledger;

        py::dict control;
        control["generated"] = summary.control.generated;
        control["transmissions"] = summary.control.transmissions;
        control["received"] = summary.control.received;
        control["expired"] = summary.control.expired;
        control["dropped"] = summary.control.dropped;
        control["accepted_cache_updates"] = summary.control.accepted_cache_updates;
        control["valid_cache_reads"] = summary.control.valid_cache_reads;
        control["max_aoi_s"] = summary.control.max_aoi_s;
        control["emitted_control_bits"] = summary.control.emitted_control_bits;
        control["control_overhead_bps"] = summary.control.control_overhead_bps;
        output["control"] = control;
        if (summary.corridor) {
            const auto& wc = *summary.corridor;
            output["censored_cvar1_s"] = summary.censored_cvar1_s;
            output["corridor_repairs"] = wc.repairs;
            output["corridor_repair_drops"] = wc.repair_drops;
            output["corridor_revisit_packets"] = wc.revisit_packets;
            output["corridor_header_bits"] = std::llround(wc.header_bits);
            output["corridor_feedback_bits"] = std::llround(wc.feedback_bits);
            output["corridor_switches"] = wc.switches;
            output["corridor_shaped_drops"] = wc.shaped_drops;
            output["corridor_unreachable"] = wc.unreachable;
            output["corridor_feedback_received"] = wc.feedback_received;
            output["corridor_feedback_timeouts"] = wc.feedback_timeouts;
        }
        if (!simulation_.round_enabled() && !simulation_.edge_diagnostics().counts.empty()) {
            const auto& diag = simulation_.edge_diagnostics();
            output["edge_diagnostics"] = diag.counts;
            output["price_sweep"] = diag.sweep;
            output["price_ticks"] = diag.ticks;
        }
        return output;
    }

private:
    class OperationGuard {
    public:
        explicit OperationGuard(const PySimulation& owner) : owner_(owner) {
            if (owner_.busy_.test_and_set(std::memory_order_acquire)) {
                throw std::runtime_error(
                    "Simulation does not support concurrent calls");
            }
        }
        ~OperationGuard() {
            owner_.busy_.clear(std::memory_order_release);
        }
        OperationGuard(const OperationGuard&) = delete;
        OperationGuard& operator=(const OperationGuard&) = delete;
    private:
        const PySimulation& owner_;
    };

    mutable std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
    std::string policy_digest_;
    bool collecting_{};
    Kernel simulation_;
};

[[nodiscard]] py::dict fate_packets_to_dict(
    const std::array<std::uint64_t, fate_count>& counts) {
    py::dict output;
    output["delivered"] =
        counts[static_cast<std::size_t>(Fate::delivered)];
    output["isl_queue_full"] =
        counts[static_cast<std::size_t>(Fate::isl_queue_full)];
    output["access_queue_full"] =
        counts[static_cast<std::size_t>(Fate::access_queue_full)];
    output["geometry_loss_in_flight"] =
        counts[static_cast<std::size_t>(Fate::geometry_loss_in_flight)];
    output["outage_loss_in_flight"] =
        counts[static_cast<std::size_t>(Fate::outage_loss_in_flight)];
    output["hop_limit"] =
        counts[static_cast<std::size_t>(Fate::hop_limit)];
    output["in_system_at_stop"] =
        counts[static_cast<std::size_t>(Fate::in_system_at_stop)];
    return output;
}

} // namespace

PYBIND11_MODULE(_leo_core, module) {
    module.doc() = "LEO deterministic physical simulation kernel";

    py::native_enum<Direction>(module, "Direction", "enum.IntEnum")
        .value("north", Direction::north)
        .value("south", Direction::south)
        .value("east", Direction::east)
        .value("west", Direction::west)
        .finalize();
    py::native_enum<Action>(module, "Action", "enum.IntEnum")
        .value("deliver", Action::deliver)
        .value("north", Action::north)
        .value("south", Action::south)
        .value("east", Action::east)
        .value("west", Action::west)
        .finalize();
    py::native_enum<Walker>(module, "Walker", "enum.IntEnum")
        .value("delta", Walker::delta)
        .value("star", Walker::star)
        .finalize();
    py::native_enum<TopologyKind>(module, "TopologyKind", "enum.IntEnum")
        .value("grid_4isl", TopologyKind::grid_4isl)
        .value("brick_3isl", TopologyKind::brick_3isl)
        .finalize();
    py::native_enum<TieBreak>(module, "TieBreak", "enum.IntEnum")
        .value("fixed", TieBreak::fixed)
        .value("flow_hash", TieBreak::flow_hash)
        .value("sida", TieBreak::sida)
        .value("random", TieBreak::random)
        .finalize();
    py::native_enum<DropPolicy>(module, "DropPolicy", "enum.IntEnum")
        .value("drop_tail", DropPolicy::drop_tail)
        .value("head_drop", DropPolicy::head_drop)
        .finalize();
    py::native_enum<DecisionGranularity>(module, "DecisionGranularity", "enum.IntEnum")
        .value("packet", DecisionGranularity::packet)
        .value("flowlet", DecisionGranularity::flowlet)
        .finalize();
    py::native_enum<BraceSamplingMode>(module, "BraceSamplingMode", "enum.IntEnum")
        .value("flow_hash", BraceSamplingMode::flow_hash)
        .value("packet_sample", BraceSamplingMode::packet_sample)
        .finalize();
    py::native_enum<TabuHistoryMode>(module, "TabuHistoryMode", "enum.IntEnum")
        .value("ring", TabuHistoryMode::ring)
        .value("full", TabuHistoryMode::full)
        .finalize();
    py::native_enum<HoldReason>(module, "HoldReason", "enum.IntEnum")
        .value("no_physical_exit", HoldReason::no_physical_exit)
        .value("downlink_full", HoldReason::downlink_full)
        .value("sp_no_path", HoldReason::sp_no_path)
        .value("strict_progress_failed", HoldReason::strict_progress_failed)
        .value("other", HoldReason::other)
        .value("pat_acquiring", HoldReason::pat_acquiring)
        .finalize();
    py::native_enum<ControlTrigger>(module, "ControlTrigger", "enum.IntEnum")
        .value("periodic", ControlTrigger::periodic)
        .value("threshold_voi", ControlTrigger::threshold_voi)
        .finalize();
    py::native_enum<LocalTelemetryMode>(module, "LocalTelemetryMode", "enum.IntEnum")
        .value("live", LocalTelemetryMode::live)
        .value("snapshot", LocalTelemetryMode::snapshot)
        .finalize();
    py::native_enum<RateModel>(module, "RateModel", "enum.IntEnum")
        .value("constant", RateModel::constant)
        .value("dvbs2x", RateModel::dvbs2x)
        .finalize();
    py::native_enum<LinkKind>(module, "LinkKind", "enum.IntEnum")
        .value("isl", LinkKind::isl)
        .value("uplink", LinkKind::uplink)
        .value("downlink", LinkKind::downlink)
        .finalize();
    py::native_enum<OutageKind>(module, "OutageKind", "enum.IntEnum")
        .value("isl", OutageKind::isl)
        .value("node", OutageKind::node)
        .value("gsl", OutageKind::gsl)
        .finalize();
    py::enum_<FlowIngressMode>(module, "FlowIngressMode")
        .value("single_highest", FlowIngressMode::single_highest)
        .value("flow_sticky_geometry", FlowIngressMode::flow_sticky_geometry);
    py::native_enum<Fate>(module, "Fate", "enum.IntEnum")
        .value("delivered", Fate::delivered)
        .value("isl_queue_full", Fate::isl_queue_full)
        .value("access_queue_full", Fate::access_queue_full)
        .value("geometry_loss_in_flight", Fate::geometry_loss_in_flight)
        .value("outage_loss_in_flight", Fate::outage_loss_in_flight)
        .value("hop_limit", Fate::hop_limit)
        .value("in_system_at_stop", Fate::in_system_at_stop)
        .finalize();
    py::native_enum<RoutingKind>(module, "RoutingKind", "enum.IntEnum")
        .value("shortest_hop", RoutingKind::shortest_hop)
        .value("shortest_delay", RoutingKind::shortest_delay)
        .value("backpressure", RoutingKind::backpressure)
        .value("oracle", RoutingKind::oracle)
        .value("learned", RoutingKind::learned)
        .value("flowlet_ecmp", RoutingKind::flowlet_ecmp)
        .value("composite_spf", RoutingKind::composite_spf)
        .value("elb", RoutingKind::elb)
        .value("dbpr", RoutingKind::dbpr)
        .value("brace", RoutingKind::brace)
        .value("llb", RoutingKind::llb)
        .value("brace_control", RoutingKind::brace_control)
        .value("elb_periodic_control", RoutingKind::elb_periodic_control)
        .value("elb_transition_control", RoutingKind::elb_transition_control)
        .value("dbpr_ddd_control", RoutingKind::dbpr_ddd_control)
        .value("dtdr_local", RoutingKind::dtdr_local)
        .value("shortest_propagation", RoutingKind::shortest_propagation)
        .value("brace_oracle", RoutingKind::brace_oracle)
        .value("residual_bp", RoutingKind::residual_bp)
        .value("primal_cvar", RoutingKind::primal_cvar)
        .value("hybrid_table_dql", RoutingKind::hybrid_table_dql)
        .value("skylink_mab", RoutingKind::skylink_mab)
        .value("ti_lfa_srdt", RoutingKind::ti_lfa_srdt)
        .value("dtdr", RoutingKind::dtdr)
        .value("ddv", RoutingKind::ddv)
        .value("ddv_causal_pred", RoutingKind::ddv_causal_pred)
        .value("ddv_loop_escape", RoutingKind::ddv_loop_escape)
        .value("ddv_selective_escape", RoutingKind::ddv_selective_escape)
        .value("wide_corridor", RoutingKind::wide_corridor)
        .finalize();
    py::native_enum<ObservationKind>(module, "ObservationKind", "enum.IntEnum")
        .value("neighbor_1hop", ObservationKind::neighbor_1hop)
        .value("flat_mean", ObservationKind::flat_mean)
        .value("gat", ObservationKind::gat)
        .value("edge_tree", ObservationKind::edge_tree)
        .value("flat_edge_slots", ObservationKind::flat_edge_slots)
        .finalize();
    py::native_enum<AgentScope>(module, "AgentScope", "enum.IntEnum")
        .value("shared", AgentScope::shared)
        .value("per_satellite", AgentScope::per_satellite)
        .finalize();
    py::native_enum<PolicyMode>(module, "PolicyMode", "enum.IntEnum")
        .value("q_greedy", PolicyMode::q_greedy)
        .value("stochastic_logits", PolicyMode::stochastic_logits)
        .finalize();
    py::native_enum<RewardKind>(module, "RewardKind", "enum.IntEnum")
        .value("queue", RewardKind::queue)
        .value("distance_progress", RewardKind::distance_progress)
        .value("excess_delay", RewardKind::excess_delay)
        .value("delivery_prob", RewardKind::delivery_prob)
        .finalize();
    py::native_enum<LearningMode>(module, "LearningMode", "enum.IntEnum")
        .value("off", LearningMode::off)
        .value("train", LearningMode::train)
        .value("frozen", LearningMode::frozen)
        .finalize();

    py::class_<Vec3>(module, "Vec3")
        .def(py::init<>())
        .def(py::init([](double x, double y, double z) {
            return Vec3{x, y, z};
        }))
        .def_readwrite("x", &Vec3::x)
        .def_readwrite("y", &Vec3::y)
        .def_readwrite("z", &Vec3::z);
    py::class_<EphemerisTable>(module, "EphemerisTable")
        .def(py::init<>())
        .def_static("from_array", &ephemeris_table_from_array,
                    py::arg("dt_s"), py::arg("ecef_km"))
        .def_readwrite("dt_s", &EphemerisTable::dt_s)
        .def_readwrite("steps", &EphemerisTable::steps)
        .def_readwrite("satellites", &EphemerisTable::satellites)
        .def_readwrite("ecef_km", &EphemerisTable::ecef_km);
    py::class_<Topology>(module, "Topology",
                         "Reciprocal satellite adjacency as rows in N,S,E,W order")
        .def(py::init(&topology_from_python), py::arg("adjacency"),
             py::arg("orbit") = std::nullopt)
        .def_property_readonly("size", &Topology::size)
        .def("neighbors", [](const Topology& topology, py::handle satellite) {
            const std::uint32_t sat = strict_u32(satellite, "satellite id");
            const Neighbors& peers = topology.neighbors(SatId{sat});
            py::list output;
            for (const auto& peer : peers) {
                if (peer.has_value()) {
                    output.append(py::int_(peer->value));
                } else {
                    output.append(py::none());
                }
            }
            return output;
        }, py::arg("satellite"));
    py::class_<GroundPoint>(module, "GroundPoint")
        .def(py::init<>())
        .def(py::init([](double lat, double lon) {
            return GroundPoint{lat, lon};
        }))
        .def_readwrite("lat_deg", &GroundPoint::lat_deg)
        .def_readwrite("lon_deg", &GroundPoint::lon_deg);
    py::class_<PacketArrival>(module, "PacketArrival")
        .def(py::init<>())
        .def(py::init([](double emit_time_s, std::uint32_t src_cell,
                         std::uint32_t dst_cell, Bits bits,
                         std::uint32_t flow_id) {
            return PacketArrival{emit_time_s, CellId{src_cell},
                                 CellId{dst_cell}, bits, FlowId{flow_id}};
        }))
        .def_readwrite("emit_time_s", &PacketArrival::emit_time_s)
        .def_property(
            "src_cell", [](const PacketArrival& packet) {
                return packet.src_cell.value;
            }, [](PacketArrival& packet, std::uint32_t value) {
                packet.src_cell = CellId{value};
            })
        .def_property(
            "dst_cell", [](const PacketArrival& packet) {
                return packet.dst_cell.value;
            }, [](PacketArrival& packet, std::uint32_t value) {
                packet.dst_cell = CellId{value};
            })
        .def_readwrite("bits", &PacketArrival::bits)
        .def_property(
            "flow_id", [](const PacketArrival& packet) {
                return packet.flow_id.value;
            }, [](PacketArrival& packet, std::uint32_t value) {
                packet.flow_id = FlowId{value};
            });
    py::class_<PacketTrace>(module, "PacketTrace")
        .def(py::init<>())
        .def_static("from_python", &packet_trace_from_python,
                    py::arg("arrivals"), py::arg("cell_count"))
        .def("__len__", [](const PacketTrace& trace) {
            return trace.packets.size();
        })
        .def("__bool__", [](const PacketTrace& trace) {
            return !trace.packets.empty();
        })
        .def("__getitem__", [](const PacketTrace& trace, py::ssize_t index) {
            const py::ssize_t size = static_cast<py::ssize_t>(trace.packets.size());
            if (index < 0) {
                index += size;
            }
            if (index < 0 || index >= size) {
                throw py::index_error("PacketTrace index out of range");
            }
            return trace.packets[static_cast<std::size_t>(index)];
        })
        .def("__iter__", [](const PacketTrace& trace) {
            return py::make_iterator(trace.packets.begin(), trace.packets.end());
        }, py::keep_alive<0, 1>());
    py::class_<CellId>(module, "CellId")
        .def(py::init<>())
        .def(py::init<std::uint32_t>())
        .def_readwrite("value", &CellId::value);
    py::class_<FlowId>(module, "FlowId")
        .def(py::init<>())
        .def(py::init<std::uint32_t>())
        .def_readwrite("value", &FlowId::value);
    py::class_<SatId>(module, "SatId")
        .def(py::init<>())
        .def(py::init<std::uint32_t>())
        .def_readwrite("value", &SatId::value);
    py::class_<OutageEvent>(module, "OutageEvent")
        .def(py::init<>())
        .def_readwrite("kind", &OutageEvent::kind)
        .def_readwrite("target_id", &OutageEvent::target_id)
        .def_readwrite("t_start", &OutageEvent::t_start)
        .def_readwrite("t_end", &OutageEvent::t_end)
        .def_readwrite("rate_scale", &OutageEvent::rate_scale);
    py::class_<OrbitConfig>(module, "OrbitConfig")
        .def(py::init<>())
        .def_readwrite("satellites", &OrbitConfig::satellites)
        .def_readwrite("planes", &OrbitConfig::planes)
        .def_readwrite("altitude_km", &OrbitConfig::altitude_km)
        .def_readwrite("inclination_deg", &OrbitConfig::inclination_deg)
        .def_readwrite("epoch_s", &OrbitConfig::epoch_s)
        .def_readwrite("min_elevation_deg", &OrbitConfig::min_elevation_deg)
        .def_readwrite("polar_lat_threshold_deg", &OrbitConfig::polar_lat_threshold_deg)
        .def_readwrite("max_isl_intra_km", &OrbitConfig::max_isl_intra_km)
        .def_readwrite("max_isl_inter_km", &OrbitConfig::max_isl_inter_km)
        .def_readwrite("walker", &OrbitConfig::walker)
        .def_readwrite("geometry_loss", &OrbitConfig::geometry_loss)
        .def_readwrite("cross_seam_isl", &OrbitConfig::cross_seam_isl)
        .def_readwrite("topology_kind", &OrbitConfig::topology_kind)
        .def_readwrite("isl_pat_acquisition_s",
                       &OrbitConfig::isl_pat_acquisition_s)
        .def_readwrite("min_isl_clearance_km",
                       &OrbitConfig::min_isl_clearance_km);
    py::class_<RfParams>(module, "RfParams")
        .def(py::init<>())
        .def_readwrite("frequency_hz", &RfParams::frequency_hz)
        .def_readwrite("bandwidth_hz", &RfParams::bandwidth_hz)
        .def_readwrite("max_ptx_w", &RfParams::max_ptx_w)
        .def_readwrite("antenna_diameter_tx_m", &RfParams::antenna_diameter_tx_m)
        .def_readwrite("antenna_diameter_rx_m", &RfParams::antenna_diameter_rx_m)
        .def_readwrite("pointing_loss_db", &RfParams::pointing_loss_db)
        .def_readwrite("noise_figure_db", &RfParams::noise_figure_db)
        .def_readwrite("noise_temperature_k", &RfParams::noise_temperature_k)
        .def_readwrite("min_rate_bps", &RfParams::min_rate_bps);
    py::class_<LinkConfig>(module, "LinkConfig")
        .def(py::init<>())
        .def_readwrite("buffer_bits", &LinkConfig::buffer_bits)
        .def_readwrite("constant_bps", &LinkConfig::constant_bps)
        .def_readwrite("rate_model", &LinkConfig::rate_model)
        .def_readwrite("rf", &LinkConfig::rf)
        .def_readwrite("drop_policy", &LinkConfig::drop_policy)
        .def_readwrite("ecn_threshold_bits", &LinkConfig::ecn_threshold_bits);
    py::class_<SharedGatewayConfig>(module, "SharedGatewayConfig")
        .def(py::init<>())
        .def_readwrite("destination_cells", &SharedGatewayConfig::destination_cells)
        .def_readwrite("link", &SharedGatewayConfig::link);
    py::class_<AccessConfig>(module, "AccessConfig")
        .def(py::init<>())
        .def_readwrite("hysteresis_deg", &AccessConfig::hysteresis_deg)
        .def_readwrite("min_dwell_s", &AccessConfig::min_dwell_s)
        .def_readwrite("handover_blackout_s", &AccessConfig::handover_blackout_s)
        .def_readwrite("sync_handover_interval_s",
                       &AccessConfig::sync_handover_interval_s)
        .def_readwrite("shared_gateway", &AccessConfig::shared_gateway)
        .def_readwrite("flow_ingress_mode", &AccessConfig::flow_ingress_mode)
        .def_readwrite("max_ingress_beams", &AccessConfig::max_ingress_beams);
    py::class_<ControlConfig>(module, "ControlConfig")
        .def(py::init<>())
        .def_readwrite("interval_s", &ControlConfig::interval_s)
        .def_readwrite("ttl_s", &ControlConfig::ttl_s)
        .def_readwrite("packet_bits", &ControlConfig::packet_bits)
        .def_readwrite("vis_k", &ControlConfig::vis_k)
        .def_readwrite("enabled", &ControlConfig::enabled)
        .def_readwrite("trigger", &ControlConfig::trigger)
        .def_readwrite("queue_delta_ratio", &ControlConfig::queue_delta_ratio)
        .def_readwrite("min_trigger_interval_s",
                       &ControlConfig::min_trigger_interval_s)
        .def_readwrite("max_heartbeat_s", &ControlConfig::max_heartbeat_s)
        .def_readwrite("use_orbital_target_fallback", &ControlConfig::use_orbital_target_fallback)
        .def_readwrite("enable_ddv", &ControlConfig::enable_ddv)
        .def_readwrite("ddv_beta_q", &ControlConfig::ddv_beta_q)
        .def_readwrite("dtdr_avoid_ttl_s", &ControlConfig::dtdr_avoid_ttl_s)
        .def_readwrite("ddv_tau_max_s", &ControlConfig::ddv_tau_max_s)
        .def_readwrite("ddv_eta", &ControlConfig::ddv_eta)
        .def_readwrite("ddv_outage_jump_s", &ControlConfig::ddv_outage_jump_s)
        .def_readwrite("extra_aoi_lag_s", &ControlConfig::extra_aoi_lag_s)
        .def_readwrite("extra_aoi_lag_per_hop",
                       &ControlConfig::extra_aoi_lag_per_hop)
        .def_readwrite("canonical_peer_order",
                       &ControlConfig::canonical_peer_order)
        .def_readwrite("ddv_local_queue_from_adv",
                       &ControlConfig::ddv_local_queue_from_adv)
        .def_readwrite("corridor_geo_v3", &ControlConfig::corridor_geo_v3)
        .def_readwrite("advertise_visible_egress",
                       &ControlConfig::advertise_visible_egress)
        .def_readwrite("rl_use_causal_queue_pred", &ControlConfig::rl_use_causal_queue_pred)
        .def_readwrite("local_telemetry_mode",
                       &ControlConfig::local_telemetry_mode);
    py::class_<RoutingParams>(module, "RoutingParams")
        .def(py::init<>())
        .def_readwrite("hybrid_queue_threshold", &RoutingParams::hybrid_queue_threshold)
        .def_readwrite("hybrid_residual_prior", &RoutingParams::hybrid_residual_prior)
        .def_readwrite("attempt_isl_admission", &RoutingParams::attempt_isl_admission)
        .def_readwrite("skylink_snapshot_feedback", &RoutingParams::skylink_snapshot_feedback)
        .def_readwrite("multi_egress_anycast", &RoutingParams::multi_egress_anycast)
        .def_readwrite("p04_revisit_penalty_s", &RoutingParams::p04_revisit_penalty_s)
        .def_readwrite("p04_revisit_window", &RoutingParams::p04_revisit_window)
        .def_readwrite("p04_stagnation_grace", &RoutingParams::p04_stagnation_grace)
        .def_readwrite("p04_stagnation_step_s", &RoutingParams::p04_stagnation_step_s)
        .def_readwrite("p04_stagnation_cap_s", &RoutingParams::p04_stagnation_cap_s)
        .def_readwrite("p04_congestion_gate_occ", &RoutingParams::p04_congestion_gate_occ)
        .def_readwrite("p04_emergency_margin_hops", &RoutingParams::p04_emergency_margin_hops)
        .def_readwrite("p04_flow_hysteresis_s", &RoutingParams::p04_flow_hysteresis_s)
        .def_readwrite("p04_flow_break_occ", &RoutingParams::p04_flow_break_occ)
        .def_readwrite("p04_flow_idle_s", &RoutingParams::p04_flow_idle_s)
        .def_readwrite("p04_flow_adaptive_hysteresis",
                       &RoutingParams::p04_flow_adaptive_hysteresis)
        .def_readwrite("p04_flow_progress_veto",
                       &RoutingParams::p04_flow_progress_veto)
        .def_readwrite("p04_slack_feasibility",
                       &RoutingParams::p04_slack_feasibility);
    py::class_<CorridorSchedule>(module, "CorridorSchedule")
        .def(py::init<>())
        .def_readwrite("start_s", &CorridorSchedule::start_s)
        .def_readwrite("source_cell", &CorridorSchedule::source_cell)
        .def_readwrite("destination_cell", &CorridorSchedule::destination_cell)
        .def_readwrite("flow_id", &CorridorSchedule::flow_id)
        .def_readwrite("path", &CorridorSchedule::path)
        .def_readwrite("rate_bps", &CorridorSchedule::rate_bps);
    py::class_<CorridorConfig, std::shared_ptr<CorridorConfig>>(module, "CorridorConfig")
        .def(py::init<>())
        .def_readwrite("policy", &CorridorConfig::policy)
        .def_readwrite("k", &CorridorConfig::k)
        .def_readwrite("edge_penalty", &CorridorConfig::edge_penalty)
        .def_readwrite("node_penalty", &CorridorConfig::node_penalty)
        .def_readwrite("feedback_enabled", &CorridorConfig::feedback_enabled)
        .def_readwrite("repair_enabled", &CorridorConfig::repair_enabled)
        .def_readwrite("min_dwell_s", &CorridorConfig::min_dwell_s)
        .def_readwrite("actor_v2", &CorridorConfig::actor_v2)
        .def_readwrite("fluid_failure_ads", &CorridorConfig::fluid_failure_ads)
        .def_readwrite("buffer_norm_wait", &CorridorConfig::buffer_norm_wait)
        .def_readwrite("identity_salt", &CorridorConfig::identity_salt)
        .def_readwrite("schedule", &CorridorConfig::schedule);
    module.def("corridor_keyed_uniform", &corridor_keyed_uniform);
    module.def("corridor_candidates", [](OrbitConfig orbit, GroundPoint site, unsigned sat,
                                          Time at, unsigned k, double edge, double node, unsigned hops,
                                          std::optional<EphemerisTable> table,
                                          std::optional<Topology> topology) {
        py::gil_scoped_release release;
        Geometry geometry = table ? Geometry(orbit,std::move(*table)) : Geometry(orbit);
        if (!topology) topology.emplace(orbit);
        if (topology->size() != orbit.satellites)
            throw std::invalid_argument("corridor topology size mismatch");
        return corridor_candidates(public_corridor_graph(geometry,*topology,site,at),
                                   sat,{k,edge,node,hops});
    }, py::arg("orbit"), py::arg("destination"), py::arg("source_sat"), py::arg("at_s"),
       py::arg("k")=12, py::arg("edge_penalty")=10., py::arg("node_penalty")=2.,
       py::arg("max_hops")=64, py::arg("ephemeris")=py::none(), py::arg("topology")=py::none());
    py::class_<SimConfig>(module, "SimConfig")
        .def(py::init<>())
        .def_readwrite("orbit", &SimConfig::orbit)
        .def_readwrite("links", &SimConfig::links)
        .def_readwrite("access", &SimConfig::access)
        .def_readwrite("control", &SimConfig::control)
        .def_readwrite("duration_s", &SimConfig::duration_s)
        .def_readwrite("seed", &SimConfig::seed)
        .def_readwrite("max_hops", &SimConfig::max_hops)
        .def_readwrite("max_pending_events", &SimConfig::max_pending_events)
        .def_readwrite("max_processed_events", &SimConfig::max_processed_events)
        .def_readwrite("packet_pool_capacity", &SimConfig::packet_pool_capacity)
        .def_readwrite("tie_break", &SimConfig::tie_break)
        .def_readwrite("granularity", &SimConfig::granularity)
        .def_readwrite("flowlet_gap_s", &SimConfig::flowlet_gap_s)
        .def_readwrite("flowlet_max_age_s", &SimConfig::flowlet_max_age_s)
        .def_readwrite("flowlet_congestion_break_ratio",
                       &SimConfig::flowlet_congestion_break_ratio)
        .def_readwrite("flowlet_break_cooldown_s",
                       &SimConfig::flowlet_break_cooldown_s)
        .def_readwrite("dead_end_crankback_ttl_s",
                       &SimConfig::dead_end_crankback_ttl_s)
        .def_readwrite("dead_end_crankback_capacity",
                       &SimConfig::dead_end_crankback_capacity)
        .def_readwrite("dead_end_prior_penalty",
                       &SimConfig::dead_end_prior_penalty)
        .def_readwrite("tabu_history_len", &SimConfig::tabu_history_len)
        .def_readwrite("tabu_history_mode", &SimConfig::tabu_history_mode)
        .def_readwrite("brace_history_len", &SimConfig::brace_history_len)
        .def_readwrite("diag_track_packet_revisit",
                       &SimConfig::diag_track_packet_revisit)
        .def_readwrite("flowlet_asymmetric_hysteresis",
                       &SimConfig::flowlet_asymmetric_hysteresis)
        .def_readwrite("flowlet_ddv_reversal_break",
                       &SimConfig::flowlet_ddv_reversal_break)
        .def_readwrite("flowlet_ddv_reversal_margin_s",
                       &SimConfig::flowlet_ddv_reversal_margin_s)
        .def_readwrite("flowlet_detour_break_occ",
                       &SimConfig::flowlet_detour_break_occ)
        .def_readwrite("flowlet_slope_break_occ",
                       &SimConfig::flowlet_slope_break_occ)
        .def_readwrite("flowlet_slope_break_thresh",
                       &SimConfig::flowlet_slope_break_thresh)
        .def_readwrite("flowlet_detour_cooldown_s",
                       &SimConfig::flowlet_detour_cooldown_s)
        .def_readwrite("proc_delay_s", &SimConfig::proc_delay_s)
        .def_readwrite("proc_jitter_max_scale", &SimConfig::proc_jitter_max_scale)
        .def_readwrite("warmup_s", &SimConfig::warmup_s)
        .def_readwrite("filtered_fraction", &SimConfig::filtered_fraction)
        .def_readwrite("cvar_alpha", &SimConfig::cvar_alpha)
        .def_readwrite("dbpr_rect_box", &SimConfig::dbpr_rect_box)
        .def_readwrite("dbpr_progress_bits_per_km",
                       &SimConfig::dbpr_progress_bits_per_km)
        .def_readwrite("brace_kappa", &SimConfig::brace_kappa)
        .def_readwrite("brace_period_s", &SimConfig::brace_period_s)
        .def_readwrite("brace_a1", &SimConfig::brace_a1)
        .def_readwrite("brace_a2", &SimConfig::brace_a2)
        .def_readwrite("brace_chi1", &SimConfig::brace_chi1)
        .def_readwrite("brace_chi2", &SimConfig::brace_chi2)
        .def_readwrite("brace_epsilon", &SimConfig::brace_epsilon)
        .def_readwrite("brace_max_detour_hops", &SimConfig::brace_max_detour_hops)
        .def_readwrite("brace_sampling_mode", &SimConfig::brace_sampling_mode)
        .def_readwrite("brace_freeze_slow_weights",
                       &SimConfig::brace_freeze_slow_weights)
        .def_readwrite("elb_warning", &SimConfig::elb_warning)
        .def_readwrite("elb_busy", &SimConfig::elb_busy)
        .def_readwrite("elb_reduction", &SimConfig::elb_reduction)
        .def_readwrite("elb_hysteresis", &SimConfig::elb_hysteresis)
        .def_readwrite("elb_recovery_reduction",
                       &SimConfig::elb_recovery_reduction)
        .def_readwrite("routing_params", &SimConfig::routing_params);
    py::class_<ModelConfig>(module, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("observation", &ModelConfig::observation)
        .def_readwrite("scope", &ModelConfig::scope)
        .def_readwrite("hidden1", &ModelConfig::hidden1)
        .def_readwrite("hidden2", &ModelConfig::hidden2)
        .def_readwrite("gat_hidden", &ModelConfig::gat_hidden)
        .def_readwrite("gat_heads", &ModelConfig::gat_heads)
        .def_readwrite("gat_layers", &ModelConfig::gat_layers)
        .def_readwrite("policy_mode", &ModelConfig::policy_mode)
        .def_readwrite("edge_horizon_features", &ModelConfig::edge_horizon_features)
        .def_readwrite("edge_two_hop", &ModelConfig::edge_two_hop)
        .def_readwrite("edge_kl_alpha", &ModelConfig::edge_kl_alpha)
        .def_readwrite("edge_prior_floor", &ModelConfig::edge_prior_floor)
        .def_readwrite("edge_use_slack_and_slope",
                       &ModelConfig::edge_use_slack_and_slope)
        .def_readwrite("edge_sibling_mode", &ModelConfig::edge_sibling_mode)
        .def_readwrite("edge_prior_gating", &ModelConfig::edge_prior_gating)
        .def_readwrite("edge_sibling_context", &ModelConfig::edge_sibling_context)
        .def_property("edge_terminal", [](const ModelConfig& c) { return c.edge_terminal; },
            [](ModelConfig& c, py::object value) {
                if (!PyBool_Check(value.ptr())) throw py::type_error("edge_terminal requires bool");
                c.edge_terminal = value.cast<bool>();
            })
        .def_readwrite("edge_schema", &ModelConfig::edge_schema)
        .def_readwrite("edge_distributional_bins",
                       &ModelConfig::edge_distributional_bins);
    py::class_<RewardConfig>(module, "RewardConfig")
        .def(py::init<>())
        .def_readwrite("kind", &RewardConfig::kind)
        .def_readwrite("queue_weight", &RewardConfig::queue_weight)
        .def_readwrite("queue_beta_per_s", &RewardConfig::queue_beta_per_s)
        .def_readwrite("forward_penalty", &RewardConfig::forward_penalty)
        .def_readwrite("delivery_reward", &RewardConfig::delivery_reward)
        .def_readwrite("drop_reward", &RewardConfig::drop_reward)
        .def_readwrite("progress_per_km", &RewardConfig::progress_per_km);
    py::class_<LearningConfig>(module, "LearningConfig")
        .def(py::init<>())
        .def_readwrite("model", &LearningConfig::model)
        .def_readwrite("reward", &LearningConfig::reward)
        .def_readwrite("mode", &LearningConfig::mode)
        .def_readwrite("replay_capacity_per_agent",
                       &LearningConfig::replay_capacity_per_agent)
        .def_readwrite("batch_size", &LearningConfig::batch_size)
        .def_readwrite("train_every", &LearningConfig::train_every)
        .def_readwrite("epsilon_start", &LearningConfig::epsilon_start)
        .def_readwrite("epsilon_end", &LearningConfig::epsilon_end)
        .def_readwrite("epsilon_decay_s", &LearningConfig::epsilon_decay_s)
        .def_readwrite("unbounded_queue_norm_bits",
                       &LearningConfig::unbounded_queue_norm_bits)
        .def_readwrite("cost_norm_s", &LearningConfig::cost_norm_s)
        .def_readwrite("cost_include_propagation",
                       &LearningConfig::cost_include_propagation)
        .def_readwrite("force_direct_delivery",
                       &LearningConfig::force_direct_delivery)
        .def_readwrite("residual_beta", &LearningConfig::residual_beta)
        .def_readwrite("gamma", &LearningConfig::gamma)
        .def_readwrite("certified_hop_feasibility_mask", &LearningConfig::certified_hop_feasibility_mask)
        .def_readwrite("survival_kappa_per_s", &LearningConfig::survival_kappa_per_s)
        .def_readwrite("replay_insert_stride", &LearningConfig::replay_insert_stride)
        .def_readwrite("replay_retention_mode", &LearningConfig::replay_retention_mode)
        .def_readwrite("replay_retention_prob", &LearningConfig::replay_retention_prob)
        .def_readwrite("replay_strata", &LearningConfig::replay_strata)
        .def_readwrite("replay_stratum_eviction", &LearningConfig::replay_stratum_eviction)
        .def_readwrite("replay_stratum_sampling", &LearningConfig::replay_stratum_sampling)
        .def_readwrite("externality_mode", &LearningConfig::externality_mode)
        .def_readwrite("externality_time_scale_s", &LearningConfig::externality_time_scale_s)
        .def_readwrite("externality_price_per_s",
                       &LearningConfig::externality_price_per_s)
        .def_readwrite("externality_horizon_s",
                       &LearningConfig::externality_horizon_s)
        .def_readwrite("edge_aux_weight", &LearningConfig::edge_aux_weight)
        .def_readwrite("edge_switch_penalty", &LearningConfig::edge_switch_penalty)
        .def_readwrite("edge_switch_detour_weight", &LearningConfig::edge_switch_detour_weight)
        .def_readwrite("edge_switch_detour_norm_s", &LearningConfig::edge_switch_detour_norm_s)
        .def_readwrite("edge_recent_hops", &LearningConfig::edge_recent_hops)
        .def_readwrite("edge_pbrs_weight", &LearningConfig::edge_pbrs_weight)
        .def_readwrite("edge_delta_q", &LearningConfig::edge_delta_q)
        .def_readwrite("edge_kl_diagnostics", &LearningConfig::edge_kl_diagnostics)
        .def_readwrite("edge_outage_aware_reward",
                       &LearningConfig::edge_outage_aware_reward)
        .def_readwrite("edge_clean_reward",
                       &LearningConfig::edge_clean_reward)
        .def_readwrite("edge_mask_broken_prev_action",
                       &LearningConfig::edge_mask_broken_prev_action)
        .def_readwrite("sdsrl_utility_kind", &LearningConfig::sdsrl_utility_kind)
        .def_readwrite("sdsrl_deadline_s", &LearningConfig::sdsrl_deadline_s)
        .def_readwrite("sdsrl_tail_tau_s", &LearningConfig::sdsrl_tail_tau_s)
        .def_readwrite("sdsrl_tail_lambda", &LearningConfig::sdsrl_tail_lambda)
        .def_readwrite("sdsrl_cvar_alpha", &LearningConfig::sdsrl_cvar_alpha)
        .def_readwrite("sdsrl_overtaking_weight",
                       &LearningConfig::sdsrl_overtaking_weight)
        .def_property("edge_capacity_price", [](const LearningConfig& c) { return c.edge_capacity_price; },
            [](LearningConfig& c, py::object value) {
                if (!PyBool_Check(value.ptr())) throw py::type_error("edge_capacity_price requires bool");
                c.edge_capacity_price = value.cast<bool>();
            })
        .def_property("edge_flow_marks", [](const LearningConfig& c) { return c.edge_flow_marks; },
            [](LearningConfig& c, py::object value) {
                if (!PyBool_Check(value.ptr())) throw py::type_error("edge_flow_marks requires bool");
                c.edge_flow_marks = value.cast<bool>();
            })
        .def_property("edge_round_replay", [](const LearningConfig& c) { return c.edge_round_replay; },
            [](LearningConfig& c, py::object value) {
                if (!PyBool_Check(value.ptr())) throw py::type_error("edge_round_replay requires bool");
                c.edge_round_replay = value.cast<bool>();
            })
        .def_readwrite("sdsrl_overtaking_gate", &LearningConfig::sdsrl_overtaking_gate);

    py::class_<FateLedger>(module, "FateLedger")
        .def_readonly("emitted_packets", &FateLedger::emitted_packets)
        .def_readonly("emitted_bits", &FateLedger::emitted_bits)
        .def_readonly("packets", &FateLedger::packets)
        .def_readonly("bits", &FateLedger::bits);
    py::class_<ControlStats>(module, "ControlStats")
        .def_readonly("generated", &ControlStats::generated)
        .def_readonly("transmissions", &ControlStats::transmissions)
        .def_readonly("received", &ControlStats::received)
        .def_readonly("expired", &ControlStats::expired)
        .def_readonly("dropped", &ControlStats::dropped)
        .def_readonly("accepted_cache_updates", &ControlStats::accepted_cache_updates)
        .def_readonly("valid_cache_reads", &ControlStats::valid_cache_reads)
        .def_readonly("max_aoi_s", &ControlStats::max_aoi_s)
        .def_readonly("emitted_control_bits", &ControlStats::emitted_control_bits)
        .def_readonly("control_overhead_bps", &ControlStats::control_overhead_bps);
    py::class_<BraceDiagnostics>(module, "BraceDiagnostics")
        .def_readonly("decisions", &BraceDiagnostics::decisions)
        .def_readonly("idle_exists_count", &BraceDiagnostics::idle_exists_count)
        .def_readonly("mass_zero_count", &BraceDiagnostics::mass_zero_count)
        .def_readonly("idle_best_no_split_count",
                      &BraceDiagnostics::idle_best_no_split_count)
        .def_readonly("no_port_below_a1_count",
                      &BraceDiagnostics::no_port_below_a1_count)
        .def_readonly("epsilon_only_selected_count",
                      &BraceDiagnostics::epsilon_only_selected_count)
        .def_readonly("visited_fallback_count",
                      &BraceDiagnostics::visited_fallback_count)
        .def_readonly("missing_adv_count",
                      &BraceDiagnostics::missing_adv_count);
    py::class_<DdvDiagnostics>(module, "DdvDiagnostics")
        .def_readonly("decisions", &DdvDiagnostics::decisions)
        .def_readonly("peer_cache_hits", &DdvDiagnostics::peer_cache_hits)
        .def_readonly("peer_cache_misses", &DdvDiagnostics::peer_cache_misses)
        .def_readonly("mean_local_queue_age_s",
                      &DdvDiagnostics::mean_local_queue_age_s)
        .def_readonly("p04_revisit_penalties", &DdvDiagnostics::p04_revisit_penalties)
        .def_readonly("p04_stagnation_penalties", &DdvDiagnostics::p04_stagnation_penalties)
        .def_readonly("p04_congestion_gated", &DdvDiagnostics::p04_congestion_gated)
        .def_readonly("p04_emergency_rescues", &DdvDiagnostics::p04_emergency_rescues)
        .def_readonly("p04_flow_sticky_kept", &DdvDiagnostics::p04_flow_sticky_kept)
        .def_readonly("p04_flow_sticky_broken", &DdvDiagnostics::p04_flow_sticky_broken)
        .def_readonly("p04_slack_pruned",
                       &DdvDiagnostics::p04_slack_pruned)
        .def_readonly("p04_slack_all_infeasible",
                       &DdvDiagnostics::p04_slack_all_infeasible)
        .def_readonly("p04_flow_progress_vetoed",
                       &DdvDiagnostics::p04_flow_progress_vetoed)
        .def_readonly("p04_revisit_changed_action",
                       &DdvDiagnostics::p04_revisit_changed_action)
        .def_readonly("p04_flow_affinity_changed_action",
                       &DdvDiagnostics::p04_flow_affinity_changed_action);
    py::class_<HeldReasonDiagnostics>(module, "HeldReasonDiagnostics")
        .def_readonly("hold_calls", &HeldReasonDiagnostics::hold_calls)
        .def_readonly("unique_held_packets",
                      &HeldReasonDiagnostics::unique_held_packets)
        .def_readonly("held_wait_s", &HeldReasonDiagnostics::held_wait_s)
        .def_readonly("tail1pct_held_wait_s",
                      &HeldReasonDiagnostics::tail1pct_held_wait_s);
    py::class_<RunSummary>(module, "RunSummary")
        .def_readonly("end_s", &RunSummary::end_s)
        .def_readonly("events", &RunSummary::events)
        .def_readonly("peak_live_packets", &RunSummary::peak_live_packets)
        .def_readonly("peak_pending_events", &RunSummary::peak_pending_events)
        .def_readonly("decisions", &RunSummary::decisions)
        .def_readonly("transitions", &RunSummary::transitions)
        .def_readonly("replay_insertions", &RunSummary::replay_insertions)
        .def_readonly("replay_terminal_delivered", &RunSummary::replay_terminal_delivered)
        .def_readonly("replay_terminal_hop_limit", &RunSummary::replay_terminal_hop_limit)
        .def_readonly("replay_terminal_isl_drop", &RunSummary::replay_terminal_isl_drop)
        .def_readonly("replay_terminal_other", &RunSummary::replay_terminal_other)
        .def_readonly("replay_stored_rows", &RunSummary::replay_stored_rows)
        .def_readonly("replay_span_s", &RunSummary::replay_span_s)
        .def_readonly("training_batches", &RunSummary::training_batches)
        .def_readonly("ledger", &RunSummary::ledger)
        .def_readonly("control", &RunSummary::control)
        .def_readonly("mean_delay_s", &RunSummary::mean_delay_s)
        .def_readonly("p95_delay_s", &RunSummary::p95_delay_s)
        .def_readonly("p99_delay_s", &RunSummary::p99_delay_s)
        .def_readonly("max_delay_s", &RunSummary::max_delay_s)
        .def_readonly("mean_queue_s", &RunSummary::mean_queue_s)
        .def_readonly("mean_propagation_s", &RunSummary::mean_propagation_s)
        .def_readonly("max_utilization", &RunSummary::max_utilization)
        .def_readonly("mean_utilization", &RunSummary::mean_utilization)
        .def_readonly("load_balance_jain", &RunSummary::load_balance_jain)
        .def_readonly("mean_hops", &RunSummary::mean_hops)
        .def_readonly("goodput_bps", &RunSummary::goodput_bps)
        .def_readonly("reordering_rate", &RunSummary::reordering_rate)
        .def_readonly("head_drop_evictions", &RunSummary::head_drop_evictions)
        .def_readonly("head_drop_bits", &RunSummary::head_drop_bits)
        .def_readonly("flowlet_reuses", &RunSummary::flowlet_reuses)
        .def_readonly("steady_delivery_rate", &RunSummary::steady_delivery_rate)
        .def_readonly("steady_emitted_packets", &RunSummary::steady_emitted_packets)
        .def_readonly("steady_isl_queue_drops", &RunSummary::steady_isl_queue_drops)
        .def_readonly("steady_access_queue_drops", &RunSummary::steady_access_queue_drops)
        .def_readonly("steady_max_isl_utilization", &RunSummary::steady_max_isl_utilization)
        .def_readonly("held_policy_calls", &RunSummary::held_policy_calls)
        .def_readonly("held_policy_miss_reuses", &RunSummary::held_policy_miss_reuses)
        .def_readonly("steady_in_system_at_stop_packets", &RunSummary::steady_in_system_at_stop_packets)
        .def_readonly("steady_in_system_at_stop_rate", &RunSummary::steady_in_system_at_stop_rate)
        .def_readonly("filtered_delay_s", &RunSummary::filtered_delay_s)
        .def_readonly("filtered_delay_served_s", &RunSummary::filtered_delay_served_s)
        .def_readonly("cvar_delay_s", &RunSummary::cvar_delay_s)
        .def_readonly("ecn_marked_rate", &RunSummary::ecn_marked_rate)
        .def_readonly("mean_proc_wait_s", &RunSummary::mean_proc_wait_s)
        .def_readonly("p50_delay_s", &RunSummary::p50_delay_s)
        .def_readonly("proc_wait_p99_s", &RunSummary::proc_wait_p99_s)
        .def_readonly("tail200_delay_slope", &RunSummary::tail200_delay_slope)
        .def_readonly("tail200_slope_t_stat", &RunSummary::tail200_slope_t_stat)
        .def_readonly("mean_path_stretch", &RunSummary::mean_path_stretch)
        .def_readonly("route_churn_per_flow_s", &RunSummary::route_churn_per_flow_s)
        .def_readonly("rl_fallback_rate", &RunSummary::rl_fallback_rate)
        .def_readonly("hybrid_table_decisions", &RunSummary::hybrid_table_decisions)
        .def_readonly("rl_fallback_attempts", &RunSummary::rl_fallback_attempts)
        .def_readonly("rl_actual_inferences", &RunSummary::rl_actual_inferences)
        .def_readonly("access_handover_count", &RunSummary::access_handover_count)
        .def_readonly("max_isl_utilization", &RunSummary::max_isl_utilization)
        .def_readonly("isl_head_drop_evictions", &RunSummary::isl_head_drop_evictions)
        .def_readonly("shared_gateway_queue_full", &RunSummary::shared_gateway_queue_full)
        .def_readonly("first_isl_queue_drop_s", &RunSummary::first_isl_queue_drop_s)
        .def_readonly("first_shared_gateway_drop_s", &RunSummary::first_shared_gateway_drop_s)
        .def_readonly("steady_shared_gateway_queue_full",
                      &RunSummary::steady_shared_gateway_queue_full)
        .def_readonly("first_steady_isl_queue_drop_s",
                      &RunSummary::first_steady_isl_queue_drop_s)
        .def_readonly("first_steady_shared_gateway_drop_s",
                      &RunSummary::first_steady_shared_gateway_drop_s)
        .def_readonly("elephant_delivery_rate", &RunSummary::elephant_delivery_rate)
        .def_readonly("elephant_mean_fct_s", &RunSummary::elephant_mean_fct_s)
        .def_readonly("elephant_p99_delay_s", &RunSummary::elephant_p99_delay_s)
        .def_readonly("mice_delivery_rate", &RunSummary::mice_delivery_rate)
        .def_readonly("mice_mean_fct_s", &RunSummary::mice_mean_fct_s)
        .def_readonly("mice_p99_delay_s", &RunSummary::mice_p99_delay_s)
        .def_property_readonly("steady_fate_packets", [](const RunSummary& summary) {
            return fate_packets_to_dict(summary.steady_fate_packets);
        })
        .def_readonly("mean_queue_uplink_s", &RunSummary::mean_queue_uplink_s)
        .def_readonly("mean_queue_isl_s", &RunSummary::mean_queue_isl_s)
        .def_readonly("mean_queue_downlink_s",
                      &RunSummary::mean_queue_downlink_s)
        .def_readonly("mean_serialization_s", &RunSummary::mean_serialization_s)
        .def_readonly("mean_held_s", &RunSummary::mean_held_s)
        .def_readonly("tail1pct_mean_delay_s",
                      &RunSummary::tail1pct_mean_delay_s)
        .def_readonly("censored_cvar1_s",
                      &RunSummary::censored_cvar1_s)
        .def_readonly("tail1pct_mean_propagation_s",
                      &RunSummary::tail1pct_mean_propagation_s)
        .def_readonly("tail1pct_mean_queue_s",
                      &RunSummary::tail1pct_mean_queue_s)
        .def_readonly("tail1pct_mean_serialization_s",
                      &RunSummary::tail1pct_mean_serialization_s)
        .def_readonly("tail1pct_mean_held_s",
                      &RunSummary::tail1pct_mean_held_s)
        .def_readonly("tail1pct_mean_proc_wait_s",
                      &RunSummary::tail1pct_mean_proc_wait_s)
        .def_readonly("steady_delivered_with_prev_in_flow",
                      &RunSummary::steady_delivered_with_prev_in_flow)
        .def_readonly("steady_path_switches",
                      &RunSummary::steady_path_switches)
        .def_readonly("steady_reordered_after_switch",
                      &RunSummary::steady_reordered_after_switch)
        .def_readonly("steady_reordered_same_path",
                      &RunSummary::steady_reordered_same_path)
        .def_readonly("physical_fifo_service_violations", &RunSummary::physical_fifo_service_violations)
        .def_readonly("skylink_feedback_penalties", &RunSummary::skylink_feedback_penalties)
        .def_readonly("steady_same_path_fifo_pairs",
                      &RunSummary::steady_same_path_fifo_pairs)
        .def_readonly("steady_same_path_fifo_violations",
                      &RunSummary::steady_same_path_fifo_violations)
        .def_readonly("same_path_fifo_violation_rate",
                      &RunSummary::same_path_fifo_violation_rate)
        .def_readonly("path_switch_rate", &RunSummary::path_switch_rate)
        .def_readonly("reorder_given_switch_rate",
                      &RunSummary::reorder_given_switch_rate)
        .def_readonly("reorder_given_same_path_rate",
                      &RunSummary::reorder_given_same_path_rate)
        .def_readonly("brace_diag", &RunSummary::brace_diag)
        .def_readonly("ddv_diag", &RunSummary::ddv_diag)
        .def_readonly("steady_hop_limit_with_revisit_packets",
                      &RunSummary::steady_hop_limit_with_revisit_packets)
        .def_readonly("steady_hop_limit_mean_unique_sats",
                      &RunSummary::steady_hop_limit_mean_unique_sats)
        .def_readonly("tabu_fallback_count",
                      &RunSummary::tabu_fallback_count)
        .def_readonly("held_reason_diag", &RunSummary::held_reason_diag)
        .def_readonly("pat_started", &RunSummary::pat_started)
        .def_readonly("pat_completed", &RunSummary::pat_completed)
        .def_readonly("pat_aborted", &RunSummary::pat_aborted);

    py::class_<PacketProbeSample>(module, "PacketProbeSample")
        .def_property_readonly("emit_time_s", [](const PacketProbeSample& sample) {
            return sample.emit_time_s;
        })
        .def_property_readonly("flow_id", [](const PacketProbeSample& sample) {
            return sample.flow_id.value;
        })
        .def_property_readonly("flow_sequence", [](const PacketProbeSample& sample) {
            return sample.flow_sequence;
        })
        .def_property_readonly("fate", [](const PacketProbeSample& sample) {
            return sample.fate;
        })
        .def_property_readonly("one_way_delay_s", [](const PacketProbeSample& sample) {
            return sample.one_way_delay_s.has_value()
                       ? py::cast(*sample.one_way_delay_s)
                       : py::none();
        })
        .def_property_readonly("reordered", [](const PacketProbeSample& sample) {
            return sample.reordered;
        });

    module.def("terminal_utility", &terminal_utility);
    module.def("edge_fold", [](std::uint64_t seed, std::vector<std::uint64_t> fields) {
        for (auto f : fields) seed = edge_fold(seed, {f});
        return seed;
    });
    py::class_<TerminalChoice>(module, "TerminalChoice")
        .def_property_readonly("action", [](const TerminalChoice& c){ return int(c.action); })
        .def_property_readonly("proposal", [](const TerminalChoice& c){ return int(c.proposal); })
        .def_readonly("marks", &TerminalChoice::marks)
        .def_readonly("probability", &TerminalChoice::probability)
        .def_readonly("explored", &TerminalChoice::explored)
        .def_readonly("sigma", &TerminalChoice::sigma)
        .def_readonly("charge", &TerminalChoice::charge)
        .def_readonly("score", &TerminalChoice::score);
    module.def("terminal_choice", &terminal_choice);
    py::class_<RoundStore>(module, "RoundStore")
        .def_readonly("policy_digest", &RoundStore::digest)
        .def_readonly("episode", &RoundStore::episode)
        .def_readonly("regime", &RoundStore::regime)
        .def_readonly("seed", &RoundStore::seed)
        .def_readonly("emissions", &RoundStore::emissions)
        .def_readonly("eligible", &RoundStore::eligible)
        .def_property_readonly("round", [](const RoundStore& r){ return r.episode / 4; })
        .def_property_readonly("terminal", [](const RoundStore& r){ return !r.replay; })
        .def_property_readonly("packet_traces", [](const RoundStore& r) {
            if (!r.replay) throw py::value_error("terminal packets use ledger");
            return r.replay->packet_traces();
        })
        .def_property_readonly("counters", [](const RoundStore& r) {
            py::dict counters;
            counters["eligible"] = r.eligible.size();
            counters["emissions"] = r.emissions;
            if (r.replay) {
                const auto& c = r.replay->counters().front();
                counters["attempted"] = c.attempted;
                counters["retained"] = c.retained;
                counters["sampled"] = c.sampled;
            } else {
                std::array<std::size_t, 4> states{};
                std::array<std::size_t, fate_count> fates{};
                std::size_t H = 0, k = 0;
                for (const auto& s : r.samples) {
                    ++states.at(s.y.state);
                    ++fates.at(s.y.fate);
                    H += s.y.H;
                    k += s.y.k;
                }
                counters["states"] = states;
                counters["fates"] = fates;
                counters["H"] = H;
                counters["k"] = k;
            }
            return counters;
        })
        .def_property_readonly("ledger", [](const RoundStore& r) {
            py::list labels;
            for (const auto& sample : r.samples) {
                const auto& y = sample.y;
                labels.append(py::make_tuple(y.trace, y.emit_s, y.H, y.k, y.state, y.fate, y.R, y.T_s));
            }
            return labels;
        })
        .def("gather", [](RoundStore& r, const std::vector<std::size_t>& indices,
                          const std::vector<std::size_t>& slots) {
            if (!r.closed || indices.empty()) throw py::value_error("unavailable round rows");
            if (r.replay) {
                if (!slots.empty()) throw py::value_error("unexpected slots");
                return PySimulation::replay_dict(r.replay->sample(indices));
            }
            if (slots.size() != indices.size()) throw py::value_error("missing terminal slots");
            const py::ssize_t n = indices.size();
            py::array_t<float> states({n, py::ssize_t(204)});
            py::array_t<std::uint8_t> legal({n, py::ssize_t(5)}), actions(n), state(n), R(n), explored(n);
            py::array_t<double> T_s(n), age_s(n), p_exec(n);
            py::array_t<std::uint32_t> episode(n), trace(n), H(n), h(n);
            py::array_t<std::uint16_t> regime(n);
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& sample = r.samples.at(indices[i]);
                const auto& y = sample.y;
                if ((y.state != 1 && y.state != 2) || slots[i] >= y.k)
                    throw py::value_error("untrainable sample or slot");
                const auto& d = sample.d[slots[i]];
                std::copy_n(d.x, 204, states.mutable_data(i, 0));
                for (unsigned a = 0; a < 5; ++a) legal.mutable_at(i,a) = (d.mask >> a) & 1;
                actions.mutable_at(i) = d.a;
                state.mutable_at(i) = y.state;
                R.mutable_at(i) = y.R;
                explored.mutable_at(i) = d.explored;
                T_s.mutable_at(i) = y.T_s;
                age_s.mutable_at(i) = d.age_s;
                p_exec.mutable_at(i) = d.p_exec;
                episode.mutable_at(i) = y.episode;
                trace.mutable_at(i) = y.trace;
                H.mutable_at(i) = y.H;
                h.mutable_at(i) = d.h;
                regime.mutable_at(i) = y.regime;
            }
            py::dict result;
            result["states"] = states;
            result["legal"] = legal;
            result["actions"] = actions;
            result["state"] = state;
            result["R"] = R;
            result["explored"] = explored;
            result["T_s"] = T_s;
            result["age_s"] = age_s;
            result["p_exec"] = p_exec;
            result["episode"] = episode;
            result["trace"] = trace;
            result["H"] = H;
            result["h"] = h;
            result["regime"] = regime;
            return result;
        }, py::arg("indices"), py::arg("slots") = std::vector<std::size_t>{});

    py::class_<PySimulation>(module, "Simulation")
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      const PacketTrace&, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("routing_kind"),
             py::arg("learning_config") = LearningConfig{})
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      const PacketTrace&, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig, EphemerisTable>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages"), py::arg("routing_kind"),
             py::arg("learning_config"), py::arg("ephemeris"))
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      const PacketTrace&, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig,
                      std::optional<EphemerisTable>, std::optional<Topology>,
                      std::shared_ptr<const CorridorConfig>>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("routing_kind"),
             py::arg("learning_config") = LearningConfig{},
             py::arg("ephemeris") = std::nullopt,
             py::arg("topology") = std::nullopt,
             py::arg("corridor") = std::shared_ptr<const CorridorConfig>{})
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      std::vector<PacketArrival>, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("routing_kind"),
             py::arg("learning_config") = LearningConfig{})
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      std::vector<PacketArrival>, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig, EphemerisTable>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages"), py::arg("routing_kind"),
             py::arg("learning_config"), py::arg("ephemeris"))
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      std::vector<PacketArrival>, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig,
                      std::optional<EphemerisTable>, std::optional<Topology>,
                      std::shared_ptr<const CorridorConfig>>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("routing_kind"),
             py::arg("learning_config") = LearningConfig{},
             py::arg("ephemeris") = std::nullopt,
             py::arg("topology") = std::nullopt,
             py::arg("corridor") = std::shared_ptr<const CorridorConfig>{})
        .def("run_until", &PySimulation::run_until)
        .def("run_until_corridor_epoch", &PySimulation::run_until_corridor_epoch,
             py::arg("include_critic") = false)
        .def("install_corridor_actions", &PySimulation::install_corridor_actions,
             py::arg("epoch"), py::arg("actions"))
        .def("set_probe_flows", &PySimulation::set_probe_flows,
             py::arg("flow_ids"))
        .def("set_flow_classes", &PySimulation::set_flow_classes,
             py::arg("elephant"), py::arg("mice"))
        .def("probe_trace", &PySimulation::probe_trace)
        .def("run_until_train_ready", &PySimulation::run_until_train_ready)
        .def("set_episode_metadata", &PySimulation::set_episode_metadata,
             py::arg("episode_id") = 0, py::arg("regime_id") = 0, py::arg("clock_offset_s") = 0.0)
        .def("replay_counters", &PySimulation::replay_counters)
        .def("take_round_store", &PySimulation::take_round_store)
        .def("edge_diagnostics", &PySimulation::edge_diagnostics)
        .def("sample_replay", &PySimulation::sample_replay)
        .def("adopt_replay_from", &PySimulation::adopt_replay_from)
        .def("sync_weights", &PySimulation::sync_weights,
             py::arg("weights").noconvert(),
             py::arg("sat_ids") = std::vector<std::uint32_t>{})
        .def("now", &PySimulation::now)
        .def("done", &PySimulation::done)
        .def("finalize", &PySimulation::finalize)
        .def("finalize_typed", &PySimulation::finalize_typed);

    struct PyCorridorFluidSim {
        bool approximate_ads;
        CorridorFluidSim sim;
        std::atomic<bool> in_use{false};

        struct Guard {
            std::atomic<bool>& flag;
            explicit Guard(std::atomic<bool>& f) : flag(f) {
                bool expected = false;
                if (!flag.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
                    throw std::runtime_error("concurrent access to CorridorFluidSim is not allowed");
                }
            }
            ~Guard() { flag.store(false, std::memory_order_release); }
        };

        PyCorridorFluidSim(SimConfig config, std::span<const GroundPoint> cells,
                           std::span<const PacketArrival> trace, std::span<const OutageEvent> outages,
                           std::optional<EphemerisTable> ephemeris, std::optional<Topology> topology,
                           std::shared_ptr<const CorridorConfig> corridor, double step_ms)
            : approximate_ads(corridor && corridor->fluid_failure_ads),
              sim(std::move(config), cells, trace, outages, std::move(ephemeris),
                  std::move(topology), std::move(corridor), step_ms) {}

        PyCorridorFluidSim(bool approx, CorridorFluidSim s)
            : approximate_ads(approx), sim(std::move(s)) {}

        static py::dict pack_decision_fates(const std::vector<DecisionFate>& rows) {
            const auto n = static_cast<py::ssize_t>(rows.size());
            py::array_t<std::uint64_t> epoch(n);
            py::array_t<std::uint64_t> path_hash(n);
            py::array_t<std::uint32_t> flow_key({n, static_cast<py::ssize_t>(4)});
            py::array_t<std::uint32_t> flow_idx_at_epoch(n);
            py::array_t<std::uint32_t> install_version(n);
            py::array_t<std::uint8_t> kind(n);
            py::array_t<std::uint8_t> steady(n);
            py::array_t<std::uint64_t> emitted(n);
            py::array_t<std::uint64_t> delivered(n);
            py::array_t<std::uint64_t> isl_drops(n);
            py::array_t<std::uint64_t> repair_drops(n);
            py::array_t<std::uint64_t> access_drops(n);
            py::array_t<std::uint64_t> unresolved(n);
            py::array_t<std::uint64_t> reordered(n);
            py::array_t<double> delay_sum_s(n);
            auto* ep = epoch.mutable_data();
            auto* ph = path_hash.mutable_data();
            auto* fk = flow_key.mutable_data();
            auto* fi = flow_idx_at_epoch.mutable_data();
            auto* iv = install_version.mutable_data();
            auto* kd = kind.mutable_data();
            auto* st = steady.mutable_data();
            auto* em = emitted.mutable_data();
            auto* dl = delivered.mutable_data();
            auto* id = isl_drops.mutable_data();
            auto* rd = repair_drops.mutable_data();
            auto* ad = access_drops.mutable_data();
            auto* un = unresolved.mutable_data();
            auto* ro = reordered.mutable_data();
            auto* ds = delay_sum_s.mutable_data();
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& r = rows[static_cast<std::size_t>(i)];
                ep[i] = r.epoch;
                ph[i] = r.path_hash;
                for (int c = 0; c < 4; ++c) fk[i * 4 + c] = r.flow_key[static_cast<std::size_t>(c)];
                fi[i] = r.flow_idx_at_epoch;
                iv[i] = r.install_version;
                kd[i] = static_cast<std::uint8_t>(r.kind);
                st[i] = r.steady ? 1U : 0U;
                em[i] = r.emitted_pkts;
                dl[i] = r.delivered_pkts;
                id[i] = r.isl_dropped_pkts;
                rd[i] = r.repair_dropped_pkts;
                ad[i] = r.access_dropped_pkts;
                un[i] = r.unresolved_pkts;
                ro[i] = r.reordered_pkts;
                ds[i] = r.delay_sum_s;
            }
            py::dict d;
            d["epoch"] = std::move(epoch);
            d["path_hash"] = std::move(path_hash);
            d["flow_key"] = std::move(flow_key);
            d["flow_idx_at_epoch"] = std::move(flow_idx_at_epoch);
            d["install_version"] = std::move(install_version);
            d["kind"] = std::move(kind);
            d["steady"] = std::move(steady);
            d["emitted_pkts"] = std::move(emitted);
            d["delivered_pkts"] = std::move(delivered);
            d["isl_dropped_pkts"] = std::move(isl_drops);
            d["repair_dropped_pkts"] = std::move(repair_drops);
            d["access_dropped_pkts"] = std::move(access_drops);
            d["unresolved_pkts"] = std::move(unresolved);
            d["reordered_pkts"] = std::move(reordered);
            d["delay_sum_s"] = std::move(delay_sum_s);
            return d;
        }

        static py::dict pack_edge_fates(const std::vector<EdgeFate>& rows) {
            const auto n = static_cast<py::ssize_t>(rows.size());
            py::array_t<std::uint64_t> epoch(n);
            py::array_t<std::uint32_t> u(n);
            py::array_t<std::uint32_t> v(n);
            py::array_t<std::uint64_t> edge_key(n);
            py::array_t<double> offered_bits(n);
            py::array_t<double> admitted_bits(n);
            py::array_t<double> served_bits(n);
            py::array_t<double> dropped_bits(n);
            py::array_t<double> max_queue_bits(n);
            py::array_t<double> eff_cap_bps(n);
            py::array_t<double> overflow_ms(n);
            py::array_t<double> detached_bits(n);
            py::array_t<double> open_queue_bits(n);
            py::array_t<double> close_queue_bits(n);
            auto* ep = epoch.mutable_data();
            auto* up = u.mutable_data();
            auto* vp = v.mutable_data();
            auto* ek = edge_key.mutable_data();
            auto* ob = offered_bits.mutable_data();
            auto* ab = admitted_bits.mutable_data();
            auto* sb = served_bits.mutable_data();
            auto* db = dropped_bits.mutable_data();
            auto* mq = max_queue_bits.mutable_data();
            auto* ec = eff_cap_bps.mutable_data();
            auto* om = overflow_ms.mutable_data();
            auto* dt = detached_bits.mutable_data();
            auto* oq = open_queue_bits.mutable_data();
            auto* cq = close_queue_bits.mutable_data();
            for (py::ssize_t i = 0; i < n; ++i) {
                const auto& r = rows[static_cast<std::size_t>(i)];
                ep[i] = r.epoch;
                up[i] = r.u;
                vp[i] = r.v;
                ek[i] = (static_cast<std::uint64_t>(r.u) << 20) | static_cast<std::uint64_t>(r.v);
                ob[i] = r.offered_bits;
                ab[i] = r.admitted_bits;
                sb[i] = r.served_bits;
                db[i] = r.dropped_bits;
                mq[i] = r.max_queue_bits;
                ec[i] = r.eff_cap_bps;
                om[i] = r.overflow_ms;
                dt[i] = r.detached_bits;
                oq[i] = r.open_queue_bits;
                cq[i] = r.close_queue_bits;
            }
            py::dict d;
            d["epoch"] = std::move(epoch);
            d["u"] = std::move(u);
            d["v"] = std::move(v);
            d["edge_key"] = std::move(edge_key);
            d["offered_bits"] = std::move(offered_bits);
            d["admitted_bits"] = std::move(admitted_bits);
            d["served_bits"] = std::move(served_bits);
            d["dropped_bits"] = std::move(dropped_bits);
            d["max_queue_bits"] = std::move(max_queue_bits);
            d["eff_cap_bps"] = std::move(eff_cap_bps);
            d["overflow_ms"] = std::move(overflow_ms);
            d["detached_bits"] = std::move(detached_bits);
            d["open_queue_bits"] = std::move(open_queue_bits);
            d["close_queue_bits"] = std::move(close_queue_bits);
            return d;
        }

        std::unique_ptr<PyCorridorFluidSim> clone(bool keep_attribution) {
            Guard g(in_use);
            py::gil_scoped_release release;
            return std::make_unique<PyCorridorFluidSim>(approximate_ads, sim.clone(keep_attribution));
        }

        void enable_attribution() {
            Guard g(in_use);
            sim.enable_attribution();
        }

        py::dict take_attribution() {
            Guard g(in_use);
            FluidAttributionChunk chunk;
            {
                py::gil_scoped_release release;
                chunk = sim.take_attribution();
            }
            py::dict out;
            out["window_epoch"] = chunk.window_epoch;
            out["window_start_s"] = chunk.window_start_s;
            out["window_end_s"] = chunk.window_end_s;
            out["decision_deltas"] = pack_decision_fates(chunk.decision_deltas);
            out["edge_windows"] = pack_edge_fates(chunk.edge_windows);
            return out;
        }

        py::dict reconciliation() {
            Guard g(in_use);
            FluidReconciliation rec;
            {
                py::gil_scoped_release release;
                rec = sim.reconciliation();
            }
            py::dict out;
            out["decision_totals"] = pack_decision_fates(rec.decision_totals);
            out["steady_emitted_packets"] = rec.steady_emitted_packets;
            out["steady_delivered_packets"] = rec.steady_delivered_packets;
            out["steady_isl_queue_drops"] = rec.steady_isl_queue_drops;
            out["steady_repair_drops"] = rec.steady_repair_drops;
            out["steady_access_drops"] = rec.steady_access_drops;
            out["steady_in_system_packets"] = rec.steady_in_system_packets;
            out["steady_reordered_packets"] = rec.steady_reordered_packets;
            out["steady_delay_sum_s"] = rec.steady_delay_sum_s;
            out["conservation_residual"] = rec.conservation_residual;
            out["sentinel_steady_emitted"] = rec.sentinel_steady_emitted;
            return out;
        }

        void run_until(Time t) {
            Guard g(in_use);
            py::gil_scoped_release release;
            sim.run_until(t);
        }

        py::dict run_until_corridor_epoch(bool include_critic) {
            Guard g(in_use);
            CorridorEpochBatch batch;
            {
                py::gil_scoped_release release;
                batch = sim.run_until_corridor_epoch(include_critic);
            }
            return PySimulation::corridor_batch_to_py(batch, include_critic);
        }

        void install_corridor_actions(std::uint64_t epoch, py::handle actions_value) {
            Guard g(in_use);
            auto converted = PySimulation::parse_corridor_actions(actions_value);
            py::gil_scoped_release release;
            sim.install_corridor_actions(epoch, converted);
        }

        bool done() {
            Guard g(in_use);
            return sim.done();
        }

        Time now() {
            Guard g(in_use);
            return sim.now();
        }

        py::dict finalize() {
            Guard g(in_use);
            CorridorFluidSummary fs;
            {
                py::gil_scoped_release release;
                fs = sim.finalize();
            }
            py::dict out;
            if (approximate_ads) out["fluid_failure_ads_approximate"] = true;
            out["steady_delivery_rate"] = fs.steady_delivery_rate;
            out["mean_delay_s"] = fs.mean_delay_s;
            out["p99_delay_s"] = fs.p99_delay_s;
            out["tail1pct_mean_delay_s"] = fs.tail1pct_mean_delay_s;
            out["censored_cvar1_s"] = fs.censored_cvar1_s;
            out["reordering_rate"] = fs.reordering_rate;
            out["mean_hops"] = fs.mean_hops;
            out["steady_emitted_packets"] = fs.steady_emitted_packets;
            out["steady_delivered_packets"] = fs.steady_delivered_packets;
            out["steady_isl_queue_drops"] = fs.steady_isl_queue_drops;
            out["steady_repair_drops"] = fs.steady_repair_drops;
            out["steady_access_drops"] = fs.steady_access_drops;
            out["steady_in_system_packets"] = fs.steady_in_system_packets;
            out["corridor_repairs"] = fs.corridor_repairs;
            out["corridor_switches"] = fs.corridor_switches;
            out["corridor_shaped_drops"] = fs.corridor_shaped_drops;
            out["corridor_feedback_received"] = fs.corridor_feedback_received;
            out["corridor_feedback_timeouts"] = fs.corridor_feedback_timeouts;
            out["conservation_residual"] = fs.conservation_residual;
            return out;
        }
    };

    py::class_<PyCorridorFluidSim>(module, "CorridorFluidSim")
        .def(py::init([](SimConfig config, std::vector<GroundPoint> cells,
                         const PacketTrace& trace, std::vector<OutageEvent> outages,
                         std::optional<EphemerisTable> ephemeris,
                         std::optional<Topology> topology,
                         std::shared_ptr<const CorridorConfig> corridor,
                         double step_ms) {
                 py::gil_scoped_release release;
                 return std::make_unique<PyCorridorFluidSim>(
                     std::move(config), cells, trace.packets, outages,
                     std::move(ephemeris), std::move(topology),
                     std::move(corridor), step_ms);
             }),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("ephemeris") = std::nullopt,
             py::arg("topology") = std::nullopt,
             py::arg("corridor") = std::shared_ptr<const CorridorConfig>{},
             py::arg("step_ms") = 1.0)
        .def(py::init([](SimConfig config, std::vector<GroundPoint> cells,
                         std::vector<PacketArrival> trace, std::vector<OutageEvent> outages,
                         std::optional<EphemerisTable> ephemeris,
                         std::optional<Topology> topology,
                         std::shared_ptr<const CorridorConfig> corridor,
                         double step_ms) {
                 py::gil_scoped_release release;
                 return std::make_unique<PyCorridorFluidSim>(
                     std::move(config), cells, trace, outages,
                     std::move(ephemeris), std::move(topology),
                     std::move(corridor), step_ms);
             }),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("ephemeris") = std::nullopt,
             py::arg("topology") = std::nullopt,
             py::arg("corridor") = std::shared_ptr<const CorridorConfig>{},
             py::arg("step_ms") = 1.0)
        .def("run_until", &PyCorridorFluidSim::run_until)
        .def("run_until_corridor_epoch", &PyCorridorFluidSim::run_until_corridor_epoch,
             py::arg("include_critic") = false)
        .def("install_corridor_actions", &PyCorridorFluidSim::install_corridor_actions,
             py::arg("epoch"), py::arg("actions"))
        .def("done", &PyCorridorFluidSim::done)
        .def("now", &PyCorridorFluidSim::now)
        .def("finalize", &PyCorridorFluidSim::finalize)
        .def("clone", &PyCorridorFluidSim::clone, py::arg("keep_attribution") = false)
        .def("enable_attribution", &PyCorridorFluidSim::enable_attribution)
        .def("take_attribution", &PyCorridorFluidSim::take_attribution)
        .def("reconciliation", &PyCorridorFluidSim::reconciliation);

    module.def("advance_branches", [](py::sequence branches_seq,
                                      py::sequence epochs_seq,
                                      py::sequence selections_seq,
                                      bool include_critic,
                                      py::ssize_t max_workers) -> py::list {
        const std::size_t n = py::len(branches_seq);
        if (py::len(epochs_seq) != n || py::len(selections_seq) != n) {
            throw std::invalid_argument("advance_branches: branches, epochs, and selections must have equal length");
        }
        if (n == 0) return py::list();
        // Outlive guards even for temporary sequence elements and GIL-free execution.
        std::vector<py::object> owners;
        owners.reserve(n);
        std::vector<PyCorridorFluidSim*> sims;
        std::vector<std::uint64_t> epochs;
        std::vector<std::vector<CorridorSelection>> sels;
        sims.reserve(n);
        epochs.reserve(n);
        sels.reserve(n);
        std::unordered_set<PyCorridorFluidSim*> seen;
        seen.reserve(n * 2U + 1U);
        for (std::size_t i = 0; i < n; ++i) {
            owners.emplace_back(branches_seq[i]);
            auto* ptr = owners.back().cast<PyCorridorFluidSim*>();
            if (!ptr || !seen.insert(ptr).second) {
                throw std::invalid_argument("advance_branches requires distinct CorridorFluidSim instances");
            }
            sims.push_back(ptr);
            epochs.push_back(epochs_seq[i].cast<std::uint64_t>());
            sels.push_back(PySimulation::parse_corridor_actions(selections_seq[i]));
        }

        // Acquire per-instance non-reentrant guards before releasing GIL.
        std::vector<std::unique_ptr<PyCorridorFluidSim::Guard>> guards;
        guards.reserve(n);
        for (auto* ptr : sims) {
            guards.push_back(std::make_unique<PyCorridorFluidSim::Guard>(ptr->in_use));
        }

        std::vector<CorridorEpochBatch> results(n);
        std::vector<std::exception_ptr> errors(n);
        {
            py::gil_scoped_release release;
            const std::size_t workers = max_workers <= 0
                ? std::min<std::size_t>(n, 8)
                : std::min(n, static_cast<std::size_t>(max_workers));
            if (workers <= 1U || n == 1U) {
                for (std::size_t i = 0; i < n; ++i) {
                    try {
                        sims[i]->sim.install_corridor_actions(epochs[i], sels[i]);
                        results[i] = sims[i]->sim.run_until_corridor_epoch(include_critic);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
            } else {
                std::atomic<std::size_t> next_idx{0U};
                struct JoiningThreads {
                    std::vector<std::thread> list;
                    ~JoiningThreads() {
                        for (auto& th : list) {
                            if (th.joinable()) th.join();
                        }
                    }
                };
                // Join all started workers before next_idx dies, even on partial creation failure,
                // without pulling libstdc++ GLIBCXX_3.4.35 symbols from std::jthread.
                JoiningThreads threads;
                threads.list.reserve(workers);
                for (std::size_t w = 0; w < workers; ++w) {
                    threads.list.emplace_back([&]() {
                        while (true) {
                            const std::size_t i = next_idx.fetch_add(1U, std::memory_order_relaxed);
                            if (i >= n) break;
                            try {
                                sims[i]->sim.install_corridor_actions(epochs[i], sels[i]);
                                results[i] = sims[i]->sim.run_until_corridor_epoch(include_critic);
                            } catch (...) {
                                errors[i] = std::current_exception();
                            }
                        }
                    });
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (errors[i]) std::rethrow_exception(errors[i]);
        }
        py::list out;
        for (std::size_t i = 0; i < n; ++i) {
            out.append(PySimulation::corridor_batch_to_py(results[i], include_critic));
        }
        return out;
    }, py::arg("branches"), py::arg("epochs"), py::arg("selections"),
       py::arg("include_critic") = false, py::arg("max_workers") = 0);

    py::class_<InferenceEngine>(module, "InferenceEngine")
        .def(py::init<ModelConfig, std::uint32_t>(), py::arg("config"),
             py::arg("satellites"))
        .def("sync", [](InferenceEngine& engine,
                        py::array_t<float, py::array::c_style> weights) {
            const auto info = weights.request();
            engine.sync(std::span<const float>(
                static_cast<const float*>(info.ptr),
                static_cast<std::size_t>(info.size)));
        }, py::arg("weights"))
        .def("weights", [](const InferenceEngine& engine) {
            auto w = engine.weights();
            return readonly_array(w, {static_cast<py::ssize_t>(w.size())});
        })
        .def("forward_terminal", [](InferenceEngine& engine, std::uint32_t sat,
                py::array_t<float, py::array::c_style> input, const ActionMask& legal) {
            const auto y = engine.forward_terminal(SatId{sat},
                {input.data(), static_cast<std::size_t>(input.size())}, legal);
            py::array_t<float> out({5, 36});
            for (int i = 0; i < 5; ++i) std::copy_n(y[i].data(), 36, out.mutable_data(i, 0));
            return out;
        })
        .def("forward_distributional",
             [](InferenceEngine& engine, std::uint32_t sat,
                py::array_t<float, py::array::c_style> input,
                py::object legal_obj) {
            const auto info = input.request();
            ActionMask mask{};
            const ActionMask* legal = nullptr;
            if (!legal_obj.is_none()) {
                auto legal_array = py::array_t<bool, py::array::c_style |
                    py::array::forcecast>::ensure(legal_obj);
                if (!legal_array) {
                    throw py::type_error("legal mask must be a boolean array");
                }
                const auto legal_info = legal_array.request();
                if (legal_info.size != 5) {
                    throw py::value_error("legal mask must have 5 entries");
                }
                const bool* values =
                    static_cast<const bool*>(legal_info.ptr);
                for (std::size_t i = 0; i < 5; ++i) {
                    mask[i] = values[i];
                }
                legal = &mask;
            }
            const SdsrlLogits logits = engine.forward_distributional(
                SatId{sat}, std::span<const float>(
                    static_cast<const float*>(info.ptr),
                    static_cast<std::size_t>(info.size)),
                nullptr, legal);
            py::array_t<float> output({5, 17});
            float* out = output.mutable_data();
            for (std::size_t action_index = 0; action_index < 5; ++action_index) {
                for (std::size_t atom = 0; atom < 17; ++atom) {
                    out[action_index * 17 + atom] =
                        logits[action_index][atom];
                }
            }
            return output;
        }, py::arg("sat"), py::arg("input"), py::arg("legal") = py::none())
        .def("choose_sdsrl",
             [](InferenceEngine& engine, std::uint32_t sat,
                py::array_t<float, py::array::c_style> input,
                py::array_t<bool, py::array::c_style | py::array::forcecast> legal,
                const std::string& utility_kind, double survival_kappa_per_s,
                double deadline_s, double tail_tau_s, double tail_lambda,
                double cvar_alpha, double overtaking_weight, bool has_prev,
                std::uint8_t prev_action, double delta_s,
                py::array_t<double, py::array::c_style | py::array::forcecast> prev_pmf,
                py::array_t<double, py::array::c_style | py::array::forcecast> ext_costs,
                const std::string& overtaking_gate) {
            const auto input_info = input.request();
            const auto legal_info = legal.request();
            const auto prev_info = prev_pmf.request();
            const auto ext_info = ext_costs.request();
            if (legal_info.size != 5) {
                throw py::value_error("legal mask must have 5 entries");
            }
            if (prev_info.size != 17) {
                throw py::value_error("prev_pmf must have 17 entries");
            }
            if (ext_info.size != 4) {
                throw py::value_error("ext_costs must have 4 entries for actions 1..4");
            }
            ActionMask mask{};
            const bool* legal_data = static_cast<const bool*>(legal_info.ptr);
            for (std::size_t i = 0; i < 5; ++i) {
                mask[i] = legal_data[i];
            }
            SdsrlFlowContext flow_context;
            flow_context.has_prev = has_prev;
            flow_context.prev_action = prev_action;
            flow_context.delta_s = delta_s;
            const double* prev_data =
                static_cast<const double*>(prev_info.ptr);
            for (std::size_t i = 0; i < 17; ++i) {
                flow_context.prev_pmf[i] = prev_data[i];
            }
            std::array<double, 5> ext{};
            const double* ext_data = static_cast<const double*>(ext_info.ptr);
            for (std::size_t i = 0; i < 4; ++i) {
                ext[i + 1] = ext_data[i];
            }
            SdsrlUtilityConfig utility;
            utility.utility_kind = utility_kind;
            utility.survival_kappa_per_s = survival_kappa_per_s;
            utility.deadline_s = deadline_s;
            utility.tail_tau_s = tail_tau_s;
            utility.tail_lambda = tail_lambda;
            utility.cvar_alpha = cvar_alpha;
            utility.overtaking_weight = overtaking_weight;
            utility.overtaking_gate = overtaking_gate;
            const SdsrlChooseResult result = engine.choose_sdsrl(
                SatId{sat},
                std::span<const float>(
                    static_cast<const float*>(input_info.ptr),
                    static_cast<std::size_t>(input_info.size)),
                mask, utility, flow_context, ext);
            py::dict output;
            output["action"] = static_cast<int>(index(result.action));
            py::array_t<double> pmf(17);
            std::copy(result.pmf.begin(), result.pmf.end(), pmf.mutable_data());
            output["pmf"] = pmf;
            output["utility"] = result.utility;
            return output;
        }, py::arg("sat"), py::arg("input"), py::arg("legal"),
           py::arg("utility_kind"), py::arg("survival_kappa_per_s"),
           py::arg("deadline_s"), py::arg("tail_tau_s"),
           py::arg("tail_lambda"), py::arg("cvar_alpha"),
           py::arg("overtaking_weight"), py::arg("has_prev"),
           py::arg("prev_action"), py::arg("delta_s"),
           py::arg("prev_pmf"), py::arg("ext_costs"),
           py::arg("overtaking_gate") = "none");

    module.def("sdsrl_softmax",
               [](py::array_t<float, py::array::c_style | py::array::forcecast> logits) {
        const auto info = logits.request();
        const SdsrlPmf pmf = sdsrl_softmax(std::span<const float>(
            static_cast<const float*>(info.ptr),
            static_cast<std::size_t>(info.size)));
        py::array_t<double> output(17);
        std::copy(pmf.begin(), pmf.end(), output.mutable_data());
        return output;
    }, py::arg("logits"));
    module.def("sdsrl_base_utility",
               [](py::array_t<double, py::array::c_style | py::array::forcecast> pmf,
                  const std::string& utility_kind, double survival_kappa_per_s,
                  double deadline_s, double tail_tau_s, double tail_lambda,
                  double cvar_alpha) {
        const auto info = pmf.request();
        if (info.size != 17) {
            throw py::value_error("pmf must have 17 entries");
        }
        SdsrlPmf values{};
        const double* data = static_cast<const double*>(info.ptr);
        for (std::size_t i = 0; i < 17; ++i) {
            values[i] = data[i];
        }
        SdsrlUtilityConfig config;
        config.utility_kind = utility_kind;
        config.survival_kappa_per_s = survival_kappa_per_s;
        config.deadline_s = deadline_s;
        config.tail_tau_s = tail_tau_s;
        config.tail_lambda = tail_lambda;
        config.cvar_alpha = cvar_alpha;
        return sdsrl_base_utility(values, config);
    }, py::arg("pmf"), py::arg("utility_kind") = "deadline_hinge",
       py::arg("survival_kappa_per_s") = 0.0, py::arg("deadline_s") = 0.120,
       py::arg("tail_tau_s") = 0.150, py::arg("tail_lambda") = 1.0,
       py::arg("cvar_alpha") = 0.01);
    module.def("sdsrl_overtake_probability",
               [](py::array_t<double, py::array::c_style | py::array::forcecast> candidate,
                  py::array_t<double, py::array::c_style | py::array::forcecast> previous,
                  bool has_prev, std::uint8_t prev_action,
                  std::uint8_t candidate_action, double delta_s) {
        const auto candidate_info = candidate.request();
        const auto previous_info = previous.request();
        if (candidate_info.size != 17 || previous_info.size != 17) {
            throw py::value_error("candidate and previous PMFs must have 17 entries");
        }
        return sdsrl_overtake_probability(
            std::span<const double>(
                static_cast<const double*>(candidate_info.ptr), 17),
            has_prev, prev_action, candidate_action, delta_s,
            std::span<const double>(
                static_cast<const double*>(previous_info.ptr), 17));
    }, py::arg("candidate_pmf"), py::arg("prev_pmf"), py::arg("has_prev"),
       py::arg("prev_action"), py::arg("candidate_action"),
       py::arg("delta_s"));
}
