#include "leo_core/inference.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/routing.hpp"
#include "leo_core/types.hpp"

#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace leo_core;

namespace {

template<class T>
py::array readonly_array(const T* data, std::size_t count,
                         std::initializer_list<py::ssize_t> shape,
                         std::initializer_list<py::ssize_t> strides,
                         py::handle owner) {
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
    if (expected != count) {
        throw std::logic_error("array span and shape do not match");
    }
    py::array array(py::dtype::of<T>(), shape, strides, data, owner);
    array.attr("setflags")(py::arg("write") = false);
    return array;
}

class PySimulation {
public:
    PySimulation(SimConfig config, std::vector<GroundPoint> cells,
                 std::vector<PacketArrival> trace,
                 std::vector<OutageEvent> outages, RoutingKind routing,
                 LearningConfig learning)
        : simulation_(std::move(config), cells, trace, outages, routing,
                      std::move(learning)) {}

    void run_until(Time t) {
        OperationGuard guard(*this);
        py::gil_scoped_release release;
        simulation_.run_until(t);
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
        if (batch.count == 0) {
            throw std::logic_error("sample_replay returned an empty batch");
        }
        py::object owner = py::cast(this);
        py::dict output;
        const py::ssize_t rows = static_cast<py::ssize_t>(batch.count);
        const py::ssize_t width = static_cast<py::ssize_t>(batch.width);
        output["count"] = batch.count;
        output["width"] = batch.width;
        output["states"] = readonly_array(
            batch.states.data(), batch.states.size(), {rows, width},
            {width * static_cast<py::ssize_t>(sizeof(float)), sizeof(float)}, owner);
        output["next_states"] = readonly_array(
            batch.next_states.data(), batch.next_states.size(), {rows, width},
            {width * static_cast<py::ssize_t>(sizeof(float)), sizeof(float)}, owner);
        output["rewards"] = readonly_array(
            batch.rewards.data(), batch.rewards.size(), {rows},
            {static_cast<py::ssize_t>(sizeof(float))}, owner);
        output["actions"] = readonly_array(
            batch.actions.data(), batch.actions.size(), {rows},
            {static_cast<py::ssize_t>(sizeof(std::uint8_t))}, owner);
        output["dones"] = readonly_array(
            batch.dones.data(), batch.dones.size(), {rows},
            {static_cast<py::ssize_t>(sizeof(std::uint8_t))}, owner);
        output["next_legal"] = readonly_array(
            batch.next_legal.data(), batch.next_legal.size(), {rows, 5},
            {5 * static_cast<py::ssize_t>(sizeof(std::uint8_t)),
             static_cast<py::ssize_t>(sizeof(std::uint8_t))},
            owner);
        return output;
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
    }

    [[nodiscard]] Time now() const {
        OperationGuard guard(*this);
        return simulation_.now();
    }

    [[nodiscard]] bool done() const {
        OperationGuard guard(*this);
        return simulation_.done();
    }

    py::dict finalize() {
        OperationGuard guard(*this);
        const RunSummary summary = simulation_.finalize();
        py::dict output;
        output["end_s"] = summary.end_s;
        output["events"] = summary.events;
        output["decisions"] = summary.decisions;
        output["transitions"] = summary.transitions;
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
        output["control"] = control;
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
    Kernel simulation_;
};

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
        .finalize();
    py::native_enum<ObservationKind>(module, "ObservationKind", "enum.IntEnum")
        .value("neighbor_1hop", ObservationKind::neighbor_1hop)
        .value("flat_mean", ObservationKind::flat_mean)
        .value("gat", ObservationKind::gat)
        .finalize();
    py::native_enum<AgentScope>(module, "AgentScope", "enum.IntEnum")
        .value("shared", AgentScope::shared)
        .value("per_satellite", AgentScope::per_satellite)
        .finalize();
    py::native_enum<RewardKind>(module, "RewardKind", "enum.IntEnum")
        .value("queue", RewardKind::queue)
        .value("distance_progress", RewardKind::distance_progress)
        .finalize();
    py::native_enum<LearningMode>(module, "LearningMode", "enum.IntEnum")
        .value("off", LearningMode::off)
        .value("train", LearningMode::train)
        .value("frozen", LearningMode::frozen)
        .finalize();

    py::class_<GroundPoint>(module, "GroundPoint")
        .def(py::init<>())
        .def(py::init([](double lat, double lon) {
            return GroundPoint{lat, lon};
        }))
        .def_readwrite("lat_deg", &GroundPoint::lat_deg)
        .def_readwrite("lon_deg", &GroundPoint::lon_deg);
    py::class_<PacketArrival>(module, "PacketArrival")
        .def(py::init<>())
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
        .def_readwrite("cross_seam_isl", &OrbitConfig::cross_seam_isl);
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
        .def_readwrite("rf", &LinkConfig::rf);
    py::class_<AccessConfig>(module, "AccessConfig")
        .def(py::init<>())
        .def_readwrite("hysteresis_deg", &AccessConfig::hysteresis_deg)
        .def_readwrite("min_dwell_s", &AccessConfig::min_dwell_s)
        .def_readwrite("handover_blackout_s", &AccessConfig::handover_blackout_s)
        .def_readwrite("sync_handover_interval_s",
                       &AccessConfig::sync_handover_interval_s);
    py::class_<ControlConfig>(module, "ControlConfig")
        .def(py::init<>())
        .def_readwrite("interval_s", &ControlConfig::interval_s)
        .def_readwrite("ttl_s", &ControlConfig::ttl_s)
        .def_readwrite("packet_bits", &ControlConfig::packet_bits)
        .def_readwrite("vis_k", &ControlConfig::vis_k)
        .def_readwrite("enabled", &ControlConfig::enabled);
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
        .def_readwrite("packet_pool_capacity", &SimConfig::packet_pool_capacity);
    py::class_<ModelConfig>(module, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("observation", &ModelConfig::observation)
        .def_readwrite("scope", &ModelConfig::scope)
        .def_readwrite("hidden1", &ModelConfig::hidden1)
        .def_readwrite("hidden2", &ModelConfig::hidden2)
        .def_readwrite("gat_hidden", &ModelConfig::gat_hidden)
        .def_readwrite("gat_heads", &ModelConfig::gat_heads);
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
                       &LearningConfig::unbounded_queue_norm_bits);

    py::class_<PySimulation>(module, "Simulation")
        .def(py::init<SimConfig, std::vector<GroundPoint>,
                      std::vector<PacketArrival>, std::vector<OutageEvent>,
                      RoutingKind, LearningConfig>(),
             py::arg("config"), py::arg("cells"), py::arg("trace"),
             py::arg("outages") = std::vector<OutageEvent>{},
             py::arg("routing_kind"),
             py::arg("learning_config") = LearningConfig{})
        .def("run_until", &PySimulation::run_until)
        .def("run_until_train_ready", &PySimulation::run_until_train_ready)
        .def("sample_replay", &PySimulation::sample_replay)
        .def("sync_weights", &PySimulation::sync_weights,
             py::arg("weights").noconvert(),
             py::arg("sat_ids") = std::vector<std::uint32_t>{})
        .def("now", &PySimulation::now)
        .def("done", &PySimulation::done)
        .def("finalize", &PySimulation::finalize);
}
