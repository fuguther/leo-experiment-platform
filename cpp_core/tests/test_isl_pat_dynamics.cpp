#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

EphemerisTable static_ephemeris(Time duration_s,
                                const std::vector<Vec3>& positions) {
    EphemerisTable table{duration_s, 2,
                         static_cast<std::uint32_t>(positions.size()), {}};
    for (std::uint32_t step = 0; step < table.steps; ++step) {
        for (const Vec3& position : positions) {
            table.ecef_km.push_back(position);
        }
    }
    return table;
}

SimConfig base_config(std::uint32_t satellites) {
    SimConfig config;
    config.orbit.satellites = satellites;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = 1.2;
    config.max_hops = 12;
    config.max_pending_events = 10'000;
    config.max_processed_events = 1'000'000;
    config.packet_pool_capacity = 128;
    config.links[0].constant_bps = 120'000'000.0;
    config.links[0].buffer_bits = 480'000;
    config.links[1].constant_bps = 120'000'000.0;
    config.links[1].buffer_bits = 48'000;
    config.links[2].constant_bps = 120'000'000.0;
    config.links[2].buffer_bits = 48'000;
    return config;
}

std::vector<Neighbors> link_topology() {
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    return adjacency;
}

std::vector<OutageEvent> link_outage(Time start, Time end) {
    return {
        OutageEvent{OutageKind::isl, 0, start, end, 0.0},
        OutageEvent{OutageKind::isl, 5, start, end, 0.0},
    };
}

std::uint64_t fate_packets(const RunSummary& summary, Fate fate) {
    return summary.ledger.packets[static_cast<std::size_t>(fate)];
}

void require_conservation(const RunSummary& summary,
                          std::uint64_t packets, Bits bits) {
    require(summary.ledger.emitted_packets == packets,
            "emitted packet count mismatch");
    require(summary.ledger.emitted_bits == bits,
            "emitted bit count mismatch");
    std::uint64_t conserved_packets = 0;
    Bits conserved_bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        conserved_packets += summary.ledger.packets[i];
        conserved_bits += summary.ledger.bits[i];
    }
    require(conserved_packets == packets,
            "packet fate conservation failed");
    require(conserved_bits == bits,
            "bit fate conservation failed");
}

void test_undirected_pat_blackout_and_recovery() {
    const std::vector<Vec3> positions{
        Vec3{7000.0, 0.0, 0.0},
        Vec3{-7000.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{11}},
        PacketArrival{0.25, CellId{1}, CellId{0}, 12'000, FlowId{12}},
    };
    SimConfig config = base_config(2);
    config.orbit.isl_pat_acquisition_s = 0.5;
    config.duration_s = 1.2;
    Kernel kernel(config, cells, trace, link_outage(0.0, 0.2),
                  RoutingKind::shortest_hop, LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions),
                  Topology(link_topology()));
    const std::array probe_flows{FlowId{11}, FlowId{12}};
    kernel.set_probe_flows(probe_flows);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();

    require(summary.pat_started >= 1,
            "undirected recovery did not start PAT acquisition");
    require(summary.pat_completed >= 1,
            "undirected PAT acquisition did not complete");
    require(summary.pat_aborted == 0,
            "uninterrupted acquisition aborted");
    require(fate_packets(summary, Fate::delivered) == 2,
            "packets did not traverse both ISL directions after acquisition");
    require_conservation(summary, 2, 24'000);

    const auto probes = kernel.probe_trace();
    require(probes.size() == 2, "probe trace size mismatch");
    bool saw_forward = false;
    bool saw_reverse = false;
    for (const PacketProbeSample& sample : probes) {
        require(sample.fate == Fate::delivered,
                "probe packet was not delivered");
        require(sample.one_way_delay_s.has_value(),
                "delivered probe packet has no delay");
        require(*sample.one_way_delay_s >= 0.45,
                "packet crossed the acquiring ISL before PAT completion");
        if (sample.flow_id.value == 11) {
            saw_forward = true;
        } else if (sample.flow_id.value == 12) {
            saw_reverse = true;
        }
    }
    require(saw_forward && saw_reverse,
            "both directed packets were not observed");
}

void test_interrupted_pat_acquisition_aborts() {
    const std::vector<Vec3> positions{
        Vec3{7000.0, 0.0, 0.0},
        Vec3{-7000.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{21}},
    };
    {
        SimConfig config = base_config(2);
        config.orbit.isl_pat_acquisition_s = 0.5;
        config.duration_s = 0.85;
        std::vector<OutageEvent> outages = link_outage(0.0, 0.2);
        const auto second = link_outage(0.5, 0.9);
        outages.insert(outages.end(), second.begin(), second.end());
        Kernel kernel(config, cells, trace, outages,
                      RoutingKind::shortest_hop, LearningConfig{}, nullptr,
                      nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(link_topology()));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require(summary.pat_started >= 1,
                "initial recovery did not start PAT acquisition");
        require(summary.pat_aborted >= 1,
                "interrupted acquisition was not aborted");
        require(summary.pat_completed == 0,
                "interrupted acquisition locked prematurely");
        require(fate_packets(summary, Fate::delivered) == 0,
                "packet crossed an aborted acquisition");
        require_conservation(summary, 1, 12'000);
    }
    {
        SimConfig config = base_config(2);
        config.orbit.isl_pat_acquisition_s = 0.5;
        config.duration_s = 0.8;
        std::vector<OutageEvent> outages = link_outage(0.0, 0.2);
        const auto at_ready = link_outage(0.7, 0.9);
        outages.insert(outages.end(), at_ready.begin(), at_ready.end());
        Kernel kernel(config, cells, trace, outages,
                      RoutingKind::shortest_hop, LearningConfig{}, nullptr,
                      nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(link_topology()));
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require(summary.pat_aborted >= 1,
                "same-instant outage at ready_at did not abort");
        require(summary.pat_completed == 0,
                "same-instant outage at ready_at still locked");
    }
}

void test_polar_crossing_triggers_pat_acquisition() {
    SimConfig config;
    config.orbit.satellites = 12;
    config.orbit.planes = 1;
    config.orbit.altitude_km = 1200.0;
    config.orbit.inclination_deg = 87.9;
    config.orbit.polar_lat_threshold_deg = 68.0;
    config.orbit.isl_pat_acquisition_s = 1.0;
    config.control.enabled = false;
    config.duration_s = 30.0;
    config.max_hops = 12;
    config.max_pending_events = 100'000;
    config.max_processed_events = 1'000'000;
    config.packet_pool_capacity = 128;

    const double radius_km = earth_radius_km + config.orbit.altitude_km;
    const double period_s =
        2.0 * std::numbers::pi *
        std::sqrt(std::pow(radius_km, 3.0) / 398'600.4418);
    const double sin_threshold =
        std::sin(config.orbit.polar_lat_threshold_deg * std::numbers::pi / 180.0);
    const double sin_inclination =
        std::sin(config.orbit.inclination_deg * std::numbers::pi / 180.0);
    const double exit_phase =
        std::numbers::pi - std::asin(sin_threshold / sin_inclination);
    const double start_phase =
        exit_phase - 0.5 * std::numbers::pi / 180.0;
    config.orbit.epoch_s = start_phase / (2.0 * std::numbers::pi) * period_s;

    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array<PacketArrival, 0> trace{};
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{});
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.pat_started > 0,
            "real polar exit did not trigger PAT acquisition");
    require(summary.pat_completed > 0,
            "real polar exit acquisition never completed");
}

void test_pat_acquiring_hold_reason_attribution() {
    const std::vector<Vec3> positions{
        Vec3{7000.0, 0.0, 0.0},
        Vec3{-7000.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.2, CellId{0}, CellId{1}, 12'000, FlowId{31}},
    };
    SimConfig config = base_config(2);
    config.orbit.isl_pat_acquisition_s = 0.5;
    config.duration_s = 0.4;
    Kernel kernel(config, cells, trace, link_outage(0.0, 0.1),
                  RoutingKind::shortest_hop, LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions),
                  Topology(link_topology()));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    const std::size_t reason =
        static_cast<std::size_t>(HoldReason::pat_acquiring);
    const auto& diag = summary.held_reason_diag;
    require(diag.hold_calls[reason] >= 1,
            "PAT blackout hold was not attributed to pat_acquiring");
    require(diag.unique_held_packets[reason] >= 1,
            "pat_acquiring unique held packet count was zero");
    require(diag.held_wait_s[reason] > 0.0,
            "pat_acquiring held wait was not attributed");
    require(fate_packets(summary, Fate::delivered) == 0,
            "held packet was delivered during acquisition");
    require_conservation(summary, 1, 12'000);
}

void test_zero_pat_is_bit_exact_and_inactive() {
    const std::vector<Vec3> positions{
        Vec3{7000.0, 0.0, 0.0},
        Vec3{-7000.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{41}},
        PacketArrival{0.25, CellId{1}, CellId{0}, 12'000, FlowId{42}},
    };
    const auto run = [&]() {
        SimConfig config = base_config(2);
        config.orbit.isl_pat_acquisition_s = 0.0;
        config.duration_s = 1.2;
        Kernel kernel(config, cells, trace, link_outage(0.0, 0.2),
                      RoutingKind::shortest_hop, LearningConfig{}, nullptr,
                      nullptr,
                      static_ephemeris(config.duration_s, positions),
                      Topology(link_topology()));
        kernel.run_until(config.duration_s);
        RunSummary summary = kernel.finalize();
        require(summary.pat_started == 0 && summary.pat_completed == 0 &&
                    summary.pat_aborted == 0,
                "disabled PAT produced nonzero counters");
        return summary;
    };
    const RunSummary first = run();
    const RunSummary second = run();
    require(first.ledger.emitted_packets == second.ledger.emitted_packets &&
                first.ledger.emitted_bits == second.ledger.emitted_bits &&
                first.ledger.packets == second.ledger.packets &&
                first.ledger.bits == second.ledger.bits,
            "disabled PAT ledger was not deterministic");
    require(first.events == second.events &&
                first.decisions == second.decisions &&
                first.mean_delay_s == second.mean_delay_s &&
                first.p95_delay_s == second.p95_delay_s &&
                first.mean_hops == second.mean_hops,
            "disabled PAT summary was not deterministic");
    require(fate_packets(first, Fate::delivered) == 2,
            "disabled PAT failed to deliver baseline packets");
    require_conservation(first, 2, 24'000);
}

void test_parallel_undirected_ports_share_pat() {
    // A 2-sat ring has parallel reciprocal ports (north/south) between the same
    // satellite pair. Both parallel ports must share one canonical undirected
    // PAT state and respect outages on either side.
    std::vector<Neighbors> adjacency(2);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[0][index(Direction::south)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{0};
    const std::vector<Vec3> positions{
        Vec3{7000.0, 0.0, 0.0},
        Vec3{-7000.0, 0.0, 0.0},
    };
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{51}},
        PacketArrival{0.25, CellId{1}, CellId{0}, 12'000, FlowId{52}},
    };
    // Outage ONLY on sat 1's north port (resource 1*4 + 0 = 4) must take down
    // the shared undirected PAT pair until recovery + acquisition completes.
    const std::vector<OutageEvent> outages{
        OutageEvent{OutageKind::isl, 4, 0.0, 0.2, 0.0},
    };
    SimConfig config = base_config(2);
    config.orbit.isl_pat_acquisition_s = 0.5;
    config.duration_s = 1.2;
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr,
                  static_ephemeris(config.duration_s, positions),
                  Topology(adjacency));
    const std::array probe_flows{FlowId{51}, FlowId{52}};
    kernel.set_probe_flows(probe_flows);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();

    require(summary.pat_started == 1,
            "parallel ports did not start exactly one shared PAT");
    require(summary.pat_completed == 1,
            "parallel ports did not complete shared PAT");
    require(summary.pat_aborted == 0,
            "unexpected PAT abort on parallel link pair");
    require(fate_packets(summary, Fate::delivered) == 2,
            "both directions should deliver after shared PAT lock");
    const auto probes = kernel.probe_trace();
    require(probes.size() == 2, "parallel probe trace size mismatch");
    for (const PacketProbeSample& sample : probes) {
        require(sample.fate == Fate::delivered &&
                    sample.one_way_delay_s.has_value() &&
                    *sample.one_way_delay_s >= 0.45,
                "parallel port delivered before shared PAT lock");
    }
    require_conservation(summary, 2, 24'000);
}

} // namespace

int main() {
    try {
        test_undirected_pat_blackout_and_recovery();
        test_interrupted_pat_acquisition_aborts();
        test_polar_crossing_triggers_pat_acquisition();
        test_pat_acquiring_hold_reason_attribution();
        test_zero_pat_is_bit_exact_and_inactive();
        test_parallel_undirected_ports_share_pat();
        std::cout << "isl_pat_dynamics=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "isl_pat_dynamics=fail: " << error.what() << '\n';
        return 1;
    }
}
