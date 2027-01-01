#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Vec3 spherical(double lat_deg, double lon_deg, double radius_km = 6921.0) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    const double lat = lat_deg * pi / 180.0;
    const double lon = lon_deg * pi / 180.0;
    return {radius_km * std::cos(lat) * std::cos(lon),
            radius_km * std::cos(lat) * std::sin(lon),
            radius_km * std::sin(lat)};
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

std::vector<Neighbors> empty_topology(std::uint32_t satellites) {
    return std::vector<Neighbors>(satellites);
}

std::vector<Neighbors> diamond_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    adjacency[2][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::north)] = SatId{2};
    return adjacency;
}

std::vector<double> collect_steady_delays(const Kernel& kernel) {
    std::vector<double> delays;
    for (const PacketProbeSample& sample : kernel.probe_trace()) {
        if (sample.fate == Fate::delivered && sample.one_way_delay_s.has_value()) {
            delays.push_back(*sample.one_way_delay_s);
        }
    }
    return delays;
}

SimConfig diamond_config() {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = 1.0;
    config.max_hops = 8;
    config.packet_pool_capacity = 512;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000.0;
        link.buffer_bits = 480'000;
    }
    return config;
}

EphemerisTable diamond_ephemeris(Time duration_s) {
    const double z2 = std::sqrt(6921.0 * 6921.0 - 2000.0 * 2000.0
                                - 4000.0 * 4000.0);
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0},
         Vec3{0.0, 6921.0, 0.0},
         Vec3{2000.0, 4000.0, z2},
         Vec3{-6921.0, 0.0, 0.0}});
}

void run_diamond(bool packet_sample, bool tight_emission,
                 RunSummary& summary, std::vector<double>& delays) {
    SimConfig config = diamond_config();
    config.brace_sampling_mode = packet_sample
                                     ? BraceSamplingMode::packet_sample
                                     : BraceSamplingMode::flow_hash;
    std::vector<PacketArrival> trace;
    trace.reserve(200);
    const Time spacing = tight_emission ? 0.0004 : 0.002;
    for (std::uint32_t i = 0; i < 200; ++i) {
        trace.push_back(PacketArrival{
            0.010 + spacing * static_cast<Time>(i),
            CellId{0}, CellId{1}, 800, FlowId{0}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::brace_control,
                  LearningConfig{}, nullptr, nullptr,
                  diamond_ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    const std::array flow_ids{FlowId{0}};
    kernel.set_probe_flows(flow_ids);
    kernel.run_until(config.duration_s);
    summary = kernel.finalize();
    delays = collect_steady_delays(kernel);
}

void test_brace_packet_sample_vs_flow_hash() {
    RunSummary fixed_summary{};
    std::vector<double> fixed_delays;
    run_diamond(false, false, fixed_summary, fixed_delays);
    require(fixed_summary.steady_emitted_packets == 200,
            "flow_hash diamond fixture did not emit 200 steady packets");
    require(fixed_summary.ledger.packets[
                static_cast<std::size_t>(Fate::delivered)] == 200,
            "flow_hash diamond fixture did not deliver 200 packets");
    require(fixed_summary.steady_path_switches == 0,
            "flow_hash sampling switched paths for a single flow");
    require(fixed_delays.size() == 200,
            "flow_hash diamond probe did not record all deliveries");

    RunSummary sampled_summary{};
    std::vector<double> sampled_delays;
    run_diamond(true, false, sampled_summary, sampled_delays);
    require(sampled_summary.steady_emitted_packets == 200,
            "packet_sample diamond fixture did not emit 200 steady packets");
    require(sampled_summary.steady_path_switches > 0,
            "packet_sample sampling did not switch exits");
    require(sampled_delays.size() == 200,
            "packet_sample diamond probe did not record all deliveries");

    const auto [low, high] =
        std::minmax_element(sampled_delays.begin(), sampled_delays.end());
    const double threshold = 0.5 * (*low + *high);
    std::size_t lower_count = 0;
    for (double delay : sampled_delays) {
        if (delay < threshold) {
            ++lower_count;
        }
    }
    const double lower_fraction =
        static_cast<double>(lower_count) /
        static_cast<double>(sampled_delays.size());
    require(lower_fraction >= 0.30 && lower_fraction <= 0.70,
            "packet_sample did not split traffic across both exits between 30% and 70%");
}

void test_brace_kappa_epsilon_detour_counterexample() {
    const Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 1000, 0.01, true};
    }
    links[index(Direction::north)].waiting_bits = 250;
    links[index(Direction::south)].waiting_bits = 0;
    RouteView view{
        .sat = SatId{0}, .dst = CellId{0}, .now = 1.0, .packet_bits = 100,
        .direct_delivery = false, .previous = std::nullopt, .links = links,
        .topology = topology, .cache = cache};
    std::vector<std::array<double, 4>> table{
        {infinity, infinity, infinity, infinity},
        {0.01, 0.01, infinity, 0.01},
        {0.01, 0.01, infinity, 0.01},
        {infinity, infinity, infinity, infinity}};
    table[0][index(Direction::north)] = 0.01;
    table[0][index(Direction::south)] = 0.01;
    table[3][index(Direction::south)] = 0.01;
    table[3][index(Direction::north)] = 0.01;
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 1.0;
    view.brace_kappa = 4.0;
    view.brace_frozen_slow_weights =
        std::array<double, 4>{0.5, 1e-8, 0.0, 0.0};
    BraceDiagnostics diag{};
    view.brace_diag = &diag;
    RouteScratch scratch(4, 1);
    const ActionMask legal = legal_actions(view);

    std::size_t primary_selected = 0;
    for (std::uint32_t i = 0; i < 64; ++i) {
        view.flow_id = FlowId{i};
        view.flowlet_id = i;
        const auto selected =
            scratch.select(RoutingKind::brace_control, view, legal);
        require(selected.has_value(), "kappa=4 BRACE decision was missing");
        if (*selected == action(Direction::north)) {
            ++primary_selected;
        }
    }
    require(primary_selected == 64,
            "kappa=4 did not keep the 0.5-weight primary port dominant");

    view.brace_kappa = 128.0;
    std::size_t detour_selected = 0;
    for (std::uint32_t i = 0; i < 64; ++i) {
        view.flow_id = FlowId{i};
        view.flowlet_id = i;
        const auto selected =
            scratch.select(RoutingKind::brace_control, view, legal);
        require(selected.has_value(), "kappa=128 BRACE decision was missing");
        if (*selected == action(Direction::south)) {
            ++detour_selected;
        }
    }
    require(detour_selected > 0,
            "kappa=128 did not select the epsilon-only detour port");
    require(diag.epsilon_only_selected_count > 0,
            "BRACE diagnostics missed the epsilon-only detour selection");
    require(diag.decisions == 128,
            "BRACE diagnostics did not count every forwarding decision");
}

void test_brace_freeze_slow_weights_and_period_boundary() {
    const Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 1000, 0.01, true};
    }
    RouteView view{
        .sat = SatId{0}, .dst = CellId{0}, .now = 1.0, .packet_bits = 100,
        .direct_delivery = false, .previous = std::nullopt, .links = links,
        .topology = topology, .cache = cache};
    std::vector<std::array<double, 4>> table(4);
    for (auto& row : table) {
        row.fill(infinity);
    }
    table[0][index(Direction::north)] = 0.01;
    table[0][index(Direction::south)] = 0.01;
    table[1][index(Direction::south)] = 0.01;
    table[1][index(Direction::north)] = 0.01;
    table[2][index(Direction::south)] = 0.01;
    table[2][index(Direction::north)] = 0.01;
    table[3][index(Direction::south)] = 0.01;
    table[3][index(Direction::north)] = 0.01;
    view.orbital_destination_sat = SatId{3};
    view.orbital_link_delay_s = table;
    view.orbital_snapshot_at = 1.0;
    view.brace_kappa = 4.0;
    view.brace_max_detour_hops = 2;
    view.brace_epsilon = 1e-8;
    RouteScratch scratch(4, 1);

    // Period start: no cached neighbor load yet -> equal slow weights.
    const auto initial_weights =
        scratch.brace_slow_weights(view);
    require(std::abs(initial_weights[index(Direction::north)] - 0.5) < 1e-12 &&
                std::abs(initial_weights[index(Direction::south)] - 0.5) < 1e-12,
            "period-start slow weights were not symmetric");
    view.brace_frozen_slow_weights = initial_weights;

    // Mid-period cached neighbor loads change; frozen slow weights must stay in place.
    std::array<std::uint64_t, 1> mid_words{0ULL};
    Advertisement peer1_ad{};
    peer1_ad.origin = SatId{1};
    peer1_ad.generated_at = 1.0;
    peer1_ad.expires_at = 3.0;
    peer1_ad.delay_s.fill(0.01);
    peer1_ad.serve_cells = mid_words;
    peer1_ad.period_mean_occupancy.fill(0.0F);
    peer1_ad.has_period_mean_occupancy = true;
    require(cache.receive(peer1_ad, 1.0, 1U),
            "mid-period peer1 advertisement was rejected");
    Advertisement peer2_ad{};
    peer2_ad.origin = SatId{2};
    peer2_ad.generated_at = 1.0;
    peer2_ad.expires_at = 3.0;
    peer2_ad.delay_s.fill(0.01);
    peer2_ad.serve_cells = mid_words;
    peer2_ad.period_mean_occupancy.fill(0.5F);
    peer2_ad.has_period_mean_occupancy = true;
    require(cache.receive(peer2_ad, 1.0, 1U),
            "mid-period peer2 advertisement was rejected");

    // Frozen slow weights keep the initial split despite the mid-period cache update.
    const ActionMask legal = legal_actions(view);
    std::array<std::uint64_t, 2> frozen_counts{};
    for (std::uint32_t i = 0; i < 128; ++i) {
        view.flow_id = FlowId{i};
        view.flowlet_id = i;
        const auto selected =
            scratch.select(RoutingKind::brace_control, view, legal);
        require(selected.has_value(), "frozen BRACE decision was missing");
        const Direction direction = static_cast<Direction>(index(*selected) - 1U);
        ++frozen_counts[index(direction)];
    }
    const double frozen_north_fraction =
        static_cast<double>(frozen_counts[index(Direction::north)]) / 128.0;
    require(frozen_north_fraction >= 0.35 && frozen_north_fraction <= 0.65,
            "frozen slow weights absorbed a mid-period cached load change");

    // Recomputing slow weights at the next period must reflect the updated neighbor load.
    view.brace_frozen_slow_weights.reset();
    const auto updated_weights = scratch.brace_slow_weights(view);
    require(std::abs(updated_weights[index(Direction::north)] -
                     initial_weights[index(Direction::north)]) > 0.05,
            "slow weights did not update when recomputed at the next period");
    // Fast local utilization changes selection immediately with frozen weights.
    view.brace_frozen_slow_weights = initial_weights;
    view.links[index(Direction::north)].waiting_bits = 750;
    std::size_t fast_detour = 0;
    for (std::uint32_t i = 0; i < 128; ++i) {
        view.flow_id = FlowId{i};
        view.flowlet_id = i;
        const auto selected =
            scratch.select(RoutingKind::brace_control, view, legal);
        require(selected.has_value(), "fast-reweighted BRACE decision was missing");
        if (*selected == action(Direction::south)) {
            ++fast_detour;
        }
    }
    require(fast_detour > 64,
            "fast local utilization did not shift weights immediately");

    SimConfig config = diamond_config();
    config.duration_s = 1.0;
    config.brace_freeze_slow_weights = true;
    config.brace_sampling_mode = BraceSamplingMode::packet_sample;
    std::vector<PacketArrival> trace;
    for (std::uint32_t i = 0; i < 40; ++i) {
        trace.push_back(PacketArrival{
            0.01 + 0.02 * static_cast<Time>(i),
            CellId{0}, CellId{1}, 800, FlowId{0}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, RoutingKind::brace_control,
                  LearningConfig{}, nullptr, nullptr,
                  diamond_ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.steady_emitted_packets == 40,
            "frozen kernel fixture did not emit all steady packets");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 40,
            "frozen kernel fixture did not deliver all packets");
    require(summary.steady_path_switches > 0,
            "frozen kernel fixture did not sample both exits");
    require(summary.brace_diag.decisions > 0,
            "frozen kernel fixture did not report BRACE diagnostics");
}

void test_steady_fate_and_delay_segments() {
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.26;
    config.warmup_s = 0.02;
    config.packet_pool_capacity = 256;
    config.max_hops = 4;
    config.links[0].constant_bps = 1'000'000.0;
    config.links[0].buffer_bits = 24'000;
    config.links[1].constant_bps = 1'000'000.0;
    config.links[1].buffer_bits = 24'000;
    config.links[2].constant_bps = 100'000'000.0;
    config.links[2].buffer_bits = 480'000;
    std::vector<PacketArrival> trace;
    for (std::uint32_t i = 0; i < 100; ++i) {
        trace.push_back(PacketArrival{
            0.05 + 0.002 * static_cast<Time>(i),
            CellId{0}, CellId{0}, 12'000, FlowId{static_cast<std::uint32_t>(i % 3U)}});
    }
    const std::array cells{GroundPoint{0.0, 0.0}};
    EphemerisTable ephemeris =
        static_ephemeris(config.duration_s, {spherical(0.0, 0.0)});
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(1)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();

    std::uint64_t fate_sum = 0;
    for (std::uint64_t count : summary.steady_fate_packets) {
        fate_sum += count;
    }
    require(fate_sum == summary.steady_emitted_packets,
            "steady fate breakdown does not conserve emitted packets");
    require(summary.steady_fate_packets[static_cast<std::size_t>(Fate::delivered)] > 0,
            "congested fixture delivered no packets");
    require(summary.steady_fate_packets[static_cast<std::size_t>(Fate::access_queue_full)] > 0,
            "congested fixture produced no access drops");
    require(summary.steady_fate_packets[static_cast<std::size_t>(Fate::in_system_at_stop)] > 0,
            "congested fixture had no in-system packets at stop");
    require(std::abs(summary.mean_queue_uplink_s + summary.mean_queue_isl_s +
                     summary.mean_queue_downlink_s - summary.mean_queue_s) < 1e-12,
            "segmented queue means do not sum to mean_queue_s");
    require(summary.mean_serialization_s > 0.0,
            "delivered packets had no serialization segment");
    require(std::isfinite(summary.tail1pct_mean_delay_s),
            "tail-1% delay mean is not finite for a nonempty delivered cohort");
    require(summary.tail1pct_mean_delay_s >= summary.p99_delay_s - 1e-12,
            "tail-1% delay mean fell below p99 delay");
    require(std::abs(summary.tail1pct_mean_propagation_s +
                     summary.tail1pct_mean_queue_s +
                     summary.tail1pct_mean_serialization_s +
                     summary.tail1pct_mean_held_s +
                     summary.tail1pct_mean_proc_wait_s -
                     summary.tail1pct_mean_delay_s) < 1e-6,
            "tail delay segments do not add up to tail delay");
}

void test_path_switch_and_reordering_decomposition() {
    RunSummary fixed_summary{};
    std::vector<double> fixed_delays;
    run_diamond(false, false, fixed_summary, fixed_delays);
    require(fixed_summary.steady_path_switches == 0,
            "single-path run reported path switches");
    require(fixed_summary.path_switch_rate == 0.0,
            "single-path run reported a nonzero path switch rate");
    require(std::isnan(fixed_summary.reorder_given_switch_rate),
            "single-path run did not report NaN reorder-given-switch rate");
    require(fixed_summary.steady_delivered_with_prev_in_flow > 0,
            "single-path run had no consecutive delivered flow pairs");

    RunSummary sampled_summary{};
    std::vector<double> sampled_delays;
    run_diamond(true, true, sampled_summary, sampled_delays);
    require(sampled_summary.steady_path_switches > 0,
            "packet_sample run had no path switches");
    require(sampled_summary.path_switch_rate > 0.0,
            "packet_sample run had zero path switch rate");
    require(sampled_summary.steady_reordered_after_switch > 0,
            "two-path asymmetric run had no reordering after path switches");
    require(sampled_summary.steady_reordered_after_switch +
                sampled_summary.steady_reordered_same_path <=
            sampled_summary.steady_delivered_with_prev_in_flow,
            "reordering decomposition exceeded consecutive flow pairs");
}

void test_zero_delivery_edge_case() {
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.duration_s = 0.1;
    config.warmup_s = 0.0;
    config.packet_pool_capacity = 16;
    config.links[1].buffer_bits = 1;
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.01, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    const std::array cells{GroundPoint{0.0, 0.0}};
    EphemerisTable ephemeris =
        static_ephemeris(config.duration_s, {spherical(0.0, 0.0)});
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, nullptr, nullptr, std::move(ephemeris),
                  Topology(empty_topology(1)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.steady_emitted_packets == 2,
            "zero-delivery fixture did not emit steady packets");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 0,
            "zero-delivery fixture delivered packets");
    std::uint64_t fate_sum = 0;
    for (std::uint64_t count : summary.steady_fate_packets) {
        fate_sum += count;
    }
    require(fate_sum == summary.steady_emitted_packets,
            "zero-delivery steady fate breakdown did not conserve packets");
    require(std::isnan(summary.tail1pct_mean_delay_s) &&
                std::isnan(summary.tail1pct_mean_propagation_s) &&
                std::isnan(summary.tail1pct_mean_queue_s) &&
                std::isnan(summary.tail1pct_mean_serialization_s) &&
                std::isnan(summary.tail1pct_mean_held_s) &&
                std::isnan(summary.tail1pct_mean_proc_wait_s),
            "zero-delivery tail means were not NaN");
    require(std::isnan(summary.reorder_given_switch_rate) &&
                std::isnan(summary.reorder_given_same_path_rate),
            "zero-delivery reorder-conditioned rates were not NaN");
    require(summary.path_switch_rate == 0.0,
            "zero-delivery path switch rate was not zero");
}

} // namespace

int main() {
    try {
        test_brace_packet_sample_vs_flow_hash();
        test_brace_kappa_epsilon_detour_counterexample();
        test_brace_freeze_slow_weights_and_period_boundary();
        test_steady_fate_and_delay_segments();
        test_path_switch_and_reordering_decomposition();
        test_zero_delivery_edge_case();
        std::cout << "wave2p5c_diagnostics=pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "wave2p5c_diagnostics=fail: " << error.what() << '\n';
        return 1;
    }
}
