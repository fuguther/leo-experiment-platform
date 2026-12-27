#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/routing.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace leo_core;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::array<LinkState, 4> available_links(double propagation_s = 0.01,
                                         double rate_bps = 1e6,
                                         Bits buffer_bits = 1'000'000) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, buffer_bits, propagation_s, true, 0,
                         DropPolicy::drop_tail, rate_bps, propagation_s};
    }
    return links;
}

Advertisement make_advertisement(SatId origin, Time generated_at,
                                 std::span<const std::uint64_t> serve_cells,
                                 std::span<const float> potential) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = generated_at + 100.0;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(infinity);
    advertisement.position_km = Vec3{1.0, 2.0, 3.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = serve_cells;
    advertisement.buffer_bits.fill(1'000'000);
    advertisement.cell_potential = potential;
    return advertisement;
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

// Triangle cycle 0-1-2-0 plus strict-progress exit 0->3.
std::vector<Neighbors> trap_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{1};
    adjacency[0][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{0};
    return adjacency;
}

std::vector<std::array<double, 4>> trap_orbital() {
    std::vector<std::array<double, 4>> orbital(4);
    for (auto& row : orbital) {
        row.fill(infinity);
    }
    const auto set_edge = [&](SatId from, Direction direction, double delay) {
        orbital[from.value][index(direction)] = delay;
    };
    set_edge(SatId{0}, Direction::north, 0.001);
    set_edge(SatId{1}, Direction::south, 0.001);
    set_edge(SatId{0}, Direction::south, 0.001);
    set_edge(SatId{2}, Direction::north, 0.001);
    set_edge(SatId{1}, Direction::east, 0.002);
    set_edge(SatId{2}, Direction::west, 0.002);
    set_edge(SatId{0}, Direction::east, 0.04);
    set_edge(SatId{3}, Direction::west, 0.04);
    return orbital;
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

EphemerisTable symmetric_diamond_ephemeris(Time duration_s) {
    return static_ephemeris(
        duration_s,
        {Vec3{6921.0, 0.0, 0.0},
         Vec3{0.0, 6921.0, 0.0},
         Vec3{0.0, -6921.0, 0.0},
         Vec3{-6921.0, 0.0, 0.0}});
}

RouteView make_view(SatId sat, Time now, const Topology& topology,
                    const LocalCache& cache,
                    std::array<LinkState, 4> links) {
    RouteView view{
        sat, CellId{0}, now, 1000, false, std::nullopt, links,
        topology, cache, FlowId{}, 0U, TieBreak::fixed, 0U,
        GroundPoint{}, GroundPoint{}, GroundPoint{}, std::nullopt,
        false, 100.0, 4.0};
    view.tie_break = TieBreak::fixed;
    view.beta_q = 2.0;
    view.beta_tau_max_s = 0.015;
    return view;
}

struct TrapContext {
    Topology topology{trap_topology()};
    std::array<std::uint64_t, 1> served{1};
    LocalCache cache{4, 4, true};
    std::vector<std::array<double, 4>> orbital{trap_orbital()};
    float progress_potential;

    explicit TrapContext(float progress_potential)
        : progress_potential(progress_potential) {
        std::array<float, 4> cycle{};
        cycle.fill(0.0F);
        std::array<float, 4> progress{};
        progress.fill(progress_potential);
        require(cache.receive(
                    make_advertisement(SatId{1}, 0.0, served, cycle),
                    0.0, 1),
                "trap north ad rejected");
        require(cache.receive(
                    make_advertisement(SatId{2}, 0.0, served, cycle),
                    0.0, 1),
                "trap south ad rejected");
        require(cache.receive(
                    make_advertisement(SatId{3}, 0.0, served, progress),
                    0.0, 1),
                "trap progress ad rejected");
    }

    RouteView view() const {
        auto links = available_links(0.001, 1e9, 1'000'000);
        RouteView result =
            make_view(SatId{0}, 1.0, topology, cache, links);
        result.orbital_destination_sat = SatId{3};
        result.orbital_link_delay_s = orbital;
        result.orbital_snapshot_at = 1.0;
        result.max_hops = 32;
        result.p04_params.p04_revisit_penalty_s = 0.0;
        result.p04_params.p04_stagnation_grace = 4;
        result.p04_params.p04_stagnation_step_s = 0.008;
        result.p04_params.p04_stagnation_cap_s = 0.120;
        result.p04_params.p04_congestion_gate_occ = 0.85;
        result.p04_params.p04_flow_hysteresis_s = 0.0;
        return result;
    }
};

SimConfig burst_config() {
    SimConfig config;
    config.orbit.satellites = 4;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.links[0].buffer_bits = 60'000;
    config.links[0].constant_bps = 1'000'000.0;
    config.links[1].buffer_bits = 1'000'000;
    config.links[1].constant_bps = 1'000'000'000.0;
    config.links[2].buffer_bits = 1'000'000;
    config.links[2].constant_bps = 1'000'000'000.0;
    config.control.enabled = true;
    config.control.enable_ddv = true;
    config.control.interval_s = 0.05;
    config.control.ttl_s = 10.0;
    config.control.vis_k = 2;
    config.control.local_telemetry_mode = LocalTelemetryMode::snapshot;
    config.duration_s = 0.2;
    config.max_hops = 16;
    config.tie_break = TieBreak::fixed;
    config.max_pending_events = 200'000;
    config.max_processed_events = 2'000'000;
    config.packet_pool_capacity = 256;
    return config;
}

RunSummary run_burst(RoutingKind routing, const SimConfig& config,
                     const std::vector<PacketArrival>& trace) {
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    Kernel kernel(config, cells, trace, {}, routing, LearningConfig{},
                  nullptr, nullptr,
                  symmetric_diamond_ephemeris(config.duration_s),
                  Topology(diamond_topology()));
    kernel.run_until(config.duration_s);
    return kernel.finalize();
}

void require_same_double(double lhs, double rhs, const char* message) {
    if (!(lhs == rhs || (std::isnan(lhs) && std::isnan(rhs)))) {
        throw std::runtime_error(message);
    }
}

void compare_summaries(const RunSummary& lhs, const RunSummary& rhs) {
    require(lhs.ledger.emitted_packets == rhs.ledger.emitted_packets &&
                lhs.ledger.emitted_bits == rhs.ledger.emitted_bits,
            "ablation emission accounting differs");
    for (std::size_t i = 0; i < fate_count; ++i) {
        require(lhs.ledger.packets[i] == rhs.ledger.packets[i] &&
                    lhs.ledger.bits[i] == rhs.ledger.bits[i] &&
                    lhs.steady_fate_packets[i] ==
                        rhs.steady_fate_packets[i],
                "ablation fate counts differ");
    }
    require(lhs.decisions == rhs.decisions &&
                lhs.events == rhs.events &&
                lhs.head_drop_evictions == rhs.head_drop_evictions &&
                lhs.head_drop_bits == rhs.head_drop_bits &&
                lhs.flowlet_reuses == rhs.flowlet_reuses &&
                lhs.module_activity == rhs.module_activity,
            "ablation summary counters differ");
    require_same_double(lhs.end_s, rhs.end_s, "ablation end_s differs");
    require_same_double(lhs.mean_delay_s, rhs.mean_delay_s,
                        "ablation mean delay differs");
    require_same_double(lhs.p99_delay_s, rhs.p99_delay_s,
                        "ablation p99 delay differs");
    require_same_double(lhs.mean_queue_s, rhs.mean_queue_s,
                        "ablation mean queue differs");
    require_same_double(lhs.mean_hops, rhs.mean_hops,
                        "ablation mean hops differs");
    require_same_double(lhs.goodput_bps, rhs.goodput_bps,
                        "ablation goodput differs");
    require_same_double(lhs.reordering_rate, rhs.reordering_rate,
                        "ablation reordering differs");
    require(lhs.ddv_diag.decisions == rhs.ddv_diag.decisions &&
                lhs.ddv_diag.peer_cache_hits ==
                    rhs.ddv_diag.peer_cache_hits &&
                lhs.ddv_diag.peer_cache_misses ==
                    rhs.ddv_diag.peer_cache_misses &&
                lhs.ddv_diag.p04_revisit_penalties == 0 &&
                lhs.ddv_diag.p04_stagnation_penalties == 0 &&
                lhs.ddv_diag.p04_congestion_gated == 0 &&
                lhs.ddv_diag.p04_emergency_rescues == 0 &&
                lhs.ddv_diag.p04_flow_sticky_kept == 0 &&
                lhs.ddv_diag.p04_flow_sticky_broken == 0,
            "ablation ddv diagnostics differ");
}

void test_ablation_identity() {
    SimConfig causal_config = burst_config();
    causal_config.routing_params.p04_revisit_penalty_s = 0.0;
    causal_config.routing_params.p04_stagnation_step_s = 0.0;
    causal_config.routing_params.p04_flow_hysteresis_s = 0.0;
    causal_config.routing_params.p04_emergency_margin_hops = 0;
    SimConfig escape_config = causal_config;
    std::vector<PacketArrival> trace;
    for (std::uint32_t i = 0; i < 10; ++i) {
        trace.push_back(PacketArrival{
            0.06 + 0.002 * static_cast<double>(i), CellId{0}, CellId{1},
            12'000, FlowId{i % 2U}});
    }
    const RunSummary causal =
        run_burst(RoutingKind::ddv_causal_pred, causal_config, trace);
    const RunSummary escape =
        run_burst(RoutingKind::ddv_selective_escape, escape_config, trace);
    require(causal.ledger.emitted_packets == 10 &&
                escape.ledger.emitted_packets == 10,
            "ablation emitted packet count mismatch");
    compare_summaries(causal, escape);
}

void test_m2a_soft_revisit() {
    const Topology topology(diamond_topology());
    const std::array<std::uint64_t, 1> served{1};
    LocalCache cache(4, 4, true);
    std::array<float, 4> potential{};
    potential.fill(0.1F);
    require(cache.receive(
                make_advertisement(SatId{1}, 0.0, served, potential),
                0.0, 1),
            "m2a north ad rejected");
    require(cache.receive(
                make_advertisement(SatId{2}, 0.0, served, potential),
                0.0, 1),
            "m2a south ad rejected");
    auto links = available_links();
    RouteView view = make_view(SatId{0}, 1.0, topology, cache, links);
    view.p04_params.p04_revisit_penalty_s = 0.030;
    view.p04_params.p04_revisit_window = 8;
    view.p04_params.p04_stagnation_step_s = 0.0;
    view.p04_params.p04_flow_hysteresis_s = 0.0;
    const std::array<SatId, 3> recent{SatId{3}, SatId{1}, SatId{0}};
    view.recent_sats = std::span<const SatId>(recent);
    view.tabu_history_len = 0;
    RouteScratch scratch(4, 4);

    DdvDiagnostics penalized_diag{};
    view.ddv_diag = &penalized_diag;
    const auto avoided =
        scratch.select(RoutingKind::ddv_selective_escape, view,
                       legal_actions(view));
    require(avoided.has_value() && *avoided == Action::south,
            "M2a revisit penalty did not avoid the revisited peer");
    require(penalized_diag.p04_revisit_penalties == 1,
            "M2a revisit diagnostic did not increment once");

    view.links[index(Direction::south)].available = false;
    DdvDiagnostics only_diag{};
    view.ddv_diag = &only_diag;
    const auto forced =
        scratch.select(RoutingKind::ddv_selective_escape, view,
                       legal_actions(view));
    require(forced.has_value() && *forced == Action::north,
            "M2a revisit penalty hard-masked the only legal port");
    require(only_diag.p04_revisit_penalties == 1,
            "M2a only-legal revisit diagnostic mismatch");
}

void test_m2b_scale_invariance() {
    TrapContext context(0.004F);
    RouteScratch scratch(4, 4);

    RouteView steady = context.view();
    steady.hop_count = 25;
    steady.p04_stagnation_hops = 0;
    DdvDiagnostics steady_diag{};
    steady.ddv_diag = &steady_diag;
    const auto steady_choice =
        scratch.select(RoutingKind::ddv_selective_escape, steady,
                       legal_actions(steady));
    require(steady_choice.has_value() && *steady_choice == Action::north,
            "steady long-path progress was wrongly penalized");
    require(steady_diag.p04_stagnation_penalties == 0 &&
                steady_diag.p04_emergency_rescues == 0,
            "steady long-path progress triggered stagnation diagnostics");

    RouteView stagnant = context.view();
    stagnant.hop_count = 5;
    stagnant.p04_stagnation_hops = 6;
    DdvDiagnostics stagnant_diag{};
    stagnant.ddv_diag = &stagnant_diag;
    const auto stagnant_choice =
        scratch.select(RoutingKind::ddv_selective_escape, stagnant,
                       legal_actions(stagnant));
    require(stagnant_choice.has_value() &&
                *stagnant_choice == Action::east,
            "stagnation penalty did not engage at short hop count");
    require(stagnant_diag.p04_stagnation_penalties == 1,
            "stagnation diagnostic did not increment once");
}

void test_m2b_congestion_gating() {
    TrapContext context(0.004F);
    RouteScratch scratch(4, 4);

    RouteView uncongested = context.view();
    uncongested.hop_count = 5;
    uncongested.p04_stagnation_hops = 8;
    uncongested.ddv_predicted_waiting_bits[index(Direction::east)] =
        100'000;
    DdvDiagnostics uncongested_diag{};
    uncongested.ddv_diag = &uncongested_diag;
    const auto progress_choice =
        scratch.select(RoutingKind::ddv_selective_escape, uncongested,
                       legal_actions(uncongested));
    require(progress_choice.has_value() &&
                *progress_choice == Action::east,
            "uncongested progress port lost under stagnation penalty");
    require(uncongested_diag.p04_stagnation_penalties == 1 &&
                uncongested_diag.p04_congestion_gated == 0,
            "uncongested gating diagnostics mismatch");

    RouteView saturated = context.view();
    saturated.hop_count = 5;
    saturated.p04_stagnation_hops = 8;
    saturated.ddv_predicted_waiting_bits[index(Direction::east)] =
        900'000;
    DdvDiagnostics saturated_diag{};
    saturated.ddv_diag = &saturated_diag;
    const auto detour_choice =
        scratch.select(RoutingKind::ddv_selective_escape, saturated,
                       legal_actions(saturated));
    require(detour_choice.has_value() && *detour_choice == Action::north,
            "saturated progress port prevented the uncongested detour");
    require(saturated_diag.p04_stagnation_penalties == 1 &&
                saturated_diag.p04_congestion_gated == 1,
            "saturated gating diagnostics mismatch");
}

void test_m2b_emergency_rescue() {
    TrapContext context(0.5F);
    RouteScratch scratch(4, 4);
    RouteView view = context.view();
    view.hop_count = 25;
    view.max_hops = 32;
    view.p04_stagnation_hops = 4;
    view.p04_params.p04_emergency_margin_hops = 12;
    view.ddv_predicted_waiting_bits[index(Direction::east)] = 100'000;
    DdvDiagnostics diag{};
    view.ddv_diag = &diag;
    const auto rescued =
        scratch.select(RoutingKind::ddv_selective_escape, view,
                       legal_actions(view));
    require(rescued.has_value() && *rescued == Action::east,
            "emergency rescue did not select the strict-progress port");
    require(diag.p04_emergency_rescues == 1,
            "emergency rescue diagnostic did not increment");
}

void test_m3_causal_flow_hysteresis() {
    const Topology topology(diamond_topology());
    const std::array<std::uint64_t, 1> served{1};
    LocalCache cache(4, 4, true);
    std::array<float, 4> north_potential{};
    north_potential.fill(0.020F);
    std::array<float, 4> south_potential{};
    south_potential.fill(0.0F);
    require(cache.receive(
                make_advertisement(SatId{1}, 0.0, served, north_potential),
                0.0, 1),
            "m3 north ad rejected");
    require(cache.receive(
                make_advertisement(SatId{2}, 0.0, served, south_potential),
                0.0, 1),
            "m3 south ad rejected");
    auto links = available_links();
    RouteView view = make_view(SatId{0}, 1.0, topology, cache, links);
    view.p04_params.p04_revisit_penalty_s = 0.0;
    view.p04_params.p04_stagnation_step_s = 0.0;
    view.p04_params.p04_flow_hysteresis_s = 0.030;
    view.p04_params.p04_flow_break_occ = 0.65;
    view.p04_params.p04_flow_idle_s = 0.025;
    view.p04_flow_preferred_valid = true;
    view.p04_flow_preferred_dir = Direction::north;
    view.ddv_predicted_waiting_bits.fill(0);
    RouteScratch scratch(4, 4);

    DdvDiagnostics kept_diag{};
    view.ddv_diag = &kept_diag;
    const auto kept =
        scratch.select(RoutingKind::ddv_selective_escape, view,
                       legal_actions(view));
    require(kept.has_value() && *kept == Action::north,
            "flow hysteresis did not stick to the preferred port");
    require(kept_diag.p04_flow_sticky_kept == 1 &&
                kept_diag.p04_flow_sticky_broken == 0,
            "flow hysteresis keep diagnostics mismatch");

    view.ddv_predicted_waiting_bits[index(Direction::north)] = 700'000;
    DdvDiagnostics broken_diag{};
    view.ddv_diag = &broken_diag;
    const auto broken =
        scratch.select(RoutingKind::ddv_selective_escape, view,
                       legal_actions(view));
    require(broken.has_value() && *broken == Action::south,
            "flow hysteresis did not break on high predicted occupancy");
    require(broken_diag.p04_flow_sticky_broken == 1 &&
                broken_diag.p04_flow_sticky_kept == 0,
            "flow hysteresis break diagnostics mismatch");
}

std::optional<Action> select_escape(RouteScratch& scratch, RouteView& view,
                                    DdvDiagnostics& diag) {
    diag = {};
    view.ddv_diag = &diag;
    return scratch.select(RoutingKind::ddv_selective_escape, view, legal_actions(view));
}

void test_eight_previous_and_action_diagnostics() {
    TrapContext context(0.5F);
    auto view = context.view();
    RouteScratch scratch(4, 4);
    DdvDiagnostics diag;
    const std::array<SatId, 9> history{
        SatId{1}, SatId{3}, SatId{0}, SatId{3}, SatId{0},
        SatId{3}, SatId{0}, SatId{3}, SatId{0}};
    view.recent_sats = history;
    view.p04_params.p04_revisit_penalty_s = 0.030;
    require(select_escape(scratch, view, diag) == Action::south &&
                diag.p04_revisit_penalties == 1 && diag.p04_revisit_changed_action == 1,
            "eighth previous satellite was lost to trailing self");
    view.p04_params.p04_revisit_window = 7;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_revisit_changed_action == 0,
            "revisit window included an older satellite");
    view.recent_sats = std::span{history}.first(8);
    view.p04_params.p04_revisit_window = 8;
    require(select_escape(scratch, view, diag) == Action::south,
            "history without trailing self lost an entry");
    view.p04_params.p04_revisit_window = 1;
    view.recent_sats = std::span{history}.first(1);
    view.tie_break = TieBreak::random;
    std::mt19937_64 actual(42), reference(42);
    const auto legal = legal_actions(view);
    view.ddv_diag = nullptr;
    const auto choice = scratch.select(RoutingKind::ddv_selective_escape, view,
                                       legal, nullptr, &reference);
    view.ddv_diag = &diag;
    diag = {};
    require(scratch.select(RoutingKind::ddv_selective_escape, view, legal,
                           nullptr, &actual) == choice && actual == reference,
            "counterfactual tie break perturbed the PRNG");
    view.p04_params.p04_revisit_penalty_s = 0.0;
    std::mt19937_64 replay(42);
    view.ddv_diag = nullptr;
    const auto baseline = scratch.select(RoutingKind::ddv_selective_escape, view,
                                         legal, nullptr, &replay);
    require(diag.p04_revisit_changed_action == (choice != baseline),
            "random tie counterfactual used a different draw");
}

void test_emergency_filters_progress_ports() {
    TrapContext context(0.5F);
    auto view = context.view();
    // Two strict-progress egresses. North is much cheaper even when saturated.
    const std::array<SatId, 2> targets{SatId{1}, SatId{3}};
    view.orbital_destination_sats = targets;
    view.hop_count = 30;
    view.p04_stagnation_hops = 4;
    view.ddv_predicted_waiting_bits[index(Direction::north)] = 990'000;
    DdvDiagnostics diag;
    RouteScratch scratch(4, 4);
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_emergency_rescues == 1,
            "cheaper progress port at 99% won rescue");
    view.ddv_predicted_waiting_bits[index(Direction::east)] = 1'000'000;
    require(select_escape(scratch, view, diag) == Action::south &&
                diag.p04_emergency_rescues == 0,
            "all-congested rescue did not fall back to ordinary scoring");
    view.ddv_predicted_waiting_bits[index(Direction::north)] = 989'999;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_emergency_rescues == 1,
            "progress below the emergency threshold was excluded");
}

void test_adaptive_affinity_and_progress_veto() {
    TrapContext context(0.0F);
    auto view = context.view();
    RouteScratch scratch(4, 4);
    DdvDiagnostics diag;
    auto& params = view.p04_params;
    require(!params.p04_flow_adaptive_hysteresis && !params.p04_flow_progress_veto &&
                !params.p04_slack_feasibility, "v2 must be opt-in");
    view.links[index(Direction::south)].available = false;
    view.beta_q = 0.0;
    view.p04_flow_preferred_valid = true;
    view.p04_flow_preferred_dir = Direction::north;
    params.p04_flow_hysteresis_s = 0.005;
    auto& north = view.links[index(Direction::north)];
    north.propagation_s = 0.004;
    auto& occupancy = view.ddv_predicted_waiting_bits[index(Direction::north)];
    occupancy = 325'000;
    view.hop_count = view.max_hops - 1;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_flow_affinity_changed_action == 1 &&
                diag.p04_flow_progress_vetoed == 0 && diag.p04_slack_pruned == 0,
            "legacy step affinity or opt-in defaults changed");
    params.p04_flow_adaptive_hysteresis = true;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_flow_affinity_changed_action == 0,
            "half-strength affinity incorrectly covered a 3 ms gap");
    north.propagation_s = 0.0035;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_flow_affinity_changed_action == 1,
            "2.5 ms attenuated bonus did not reach the fixed-order tie");
    north.propagation_s += 1e-8;
    require(select_escape(scratch, view, diag) == Action::east,
            "half-occupancy bonus exceeded 2.5 ms");
    occupancy = 0;
    require(select_escape(scratch, view, diag) == Action::north,
            "empty preferred port lost full bonus");
    occupancy = 650'000;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_flow_sticky_broken == 1, "threshold did not break affinity");
    params.p04_flow_break_occ = 0.0;
    require(select_escape(scratch, view, diag) == Action::north,
            "disabled break threshold did not preserve full affinity");
    const std::array<SatId, 2> recent{SatId{1}, SatId{0}};
    view.recent_sats = recent;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_flow_sticky_broken == 1 && diag.p04_revisit_changed_action == 0,
            "adaptive affinity rewarded a revisit with zero penalty");
    view.recent_sats = {};
    params.p04_flow_progress_veto = true;
    auto& east = view.ddv_predicted_waiting_bits[index(Direction::east)];
    east = occupancy;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_flow_progress_vetoed == 1 && diag.p04_flow_sticky_broken == 1 &&
                diag.p04_flow_affinity_changed_action == 0,
            "equal-occupancy progress did not veto affinity exactly once");
    ++east;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_flow_progress_vetoed == 0,
            "more congested progress vetoed affinity");
    east = 0;
    view.links[index(Direction::east)].available = false;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_flow_progress_vetoed == 0 &&
                diag.p04_flow_affinity_changed_action == 0,
            "illegal progress vetoed or changed a forced action");
    view.links[index(Direction::east)].available = true;
    view.p04_flow_preferred_dir = Direction::east;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_flow_progress_vetoed == 0 && diag.p04_flow_sticky_kept == 1 &&
                diag.p04_flow_affinity_changed_action == 0,
            "progress preference was vetoed or credited for an unchanged action");

    view.p04_flow_preferred_dir = Direction::north;
    // One extra bit makes progress strictly busier by 5e-13.
    north.buffer_bits = view.links[index(Direction::east)].buffer_bits = 2'000'000'000'000;
    occupancy = 0;
    east = 1;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_flow_progress_vetoed == 0 &&
                diag.p04_flow_affinity_changed_action == 1,
            "sub-epsilon occupancy increase incorrectly vetoed affinity");
}

void test_slack_filter_and_fallback() {
    TrapContext context(0.5F);
    auto view = context.view();
    RouteScratch scratch(4, 4);
    DdvDiagnostics diag;
    view.p04_params.p04_slack_feasibility = true;
    const auto delays = scratch.orbital_delays(view);
    const auto hops = scratch.orbital_hops(view);
    require(hops.size() == 4 && hops[1] == 2 && hops[3] == 0 &&
                scratch.orbital_delays(view).data() == delays.data(),
            "orbital hop and delay fields unavailable");
    view.hop_count = 29;
    require(select_escape(scratch, view, diag) == Action::north && !diag.p04_slack_pruned,
            "zero slack detour was excluded");
    view.hop_count = 31;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_slack_pruned == 1 && diag.p04_slack_all_infeasible == 0,
            "two infeasible detours must count as one pruning decision");
    view.links[index(Direction::east)].effective_rate_bps = 0.0;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_slack_all_infeasible == 1 && !diag.p04_slack_pruned,
            "unevaluable feasible port suppressed all-infeasible fallback");
    view.links[index(Direction::east)].effective_rate_bps = 1e9;
    view.links[index(Direction::east)].available = false;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_slack_all_infeasible == 1 && !diag.p04_slack_pruned,
            "illegal feasible port suppressed all-infeasible fallback");
    view.links[index(Direction::east)].available = true;
    view.hop_count = view.max_hops;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_slack_all_infeasible == 1,
            "exhausted budget underflowed instead of falling back");
    view.max_hops = 64;
    view.hop_count = 63;
    view.orbital_destination_sat.reset();
    require(scratch.orbital_hops(view).empty() &&
                select_escape(scratch, view, diag) == Action::north &&
                diag.p04_slack_all_infeasible == 1 && !diag.p04_slack_pruned,
            "missing orbital field must count one legal-set fallback");
    view.orbital_destination_sat = SatId{3};
    context.orbital[1].fill(infinity);
    require(scratch.orbital_hops(view)[1] == 2,
            "hop field was recomputed within the cached snapshot");
    view.orbital_snapshot_at = view.now = 2.0;
    view.links[index(Direction::south)].available = false;
    const auto updated = scratch.orbital_hops(view);
    require(updated.size() == 4 && updated[1] == UINT32_MAX && updated[3] == 0 &&
                select_escape(scratch, view, diag) == Action::east &&
                diag.p04_slack_pruned == 1 && !diag.p04_slack_all_infeasible,
            "unreachable north beat the feasible direct destination");
    view.links[index(Direction::south)].available = true;
    view.links[index(Direction::east)].available = false;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_slack_all_infeasible == 1 && !diag.p04_slack_pruned,
            "unreachable and negative-slack peers must trigger one fallback");
}

void test_slack_precedes_emergency_and_affinity() {
    // North is the fastest geometric path, but only east can finish in one hop.
    auto adjacency = diamond_topology();
    adjacency[0][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{0};
    const Topology topology(adjacency);
    LocalCache cache(4, 4, true);
    auto view = make_view(SatId{0}, 1.0, topology, cache, available_links());
    std::array<std::array<double, 4>, 4> orbital{};
    for (auto& row : orbital) {
        row.fill(0.001);
    }
    orbital[0][index(Direction::east)] = 0.1;
    view.orbital_link_delay_s = orbital;
    view.orbital_destination_sat = SatId{3};
    view.hop_count = 31;
    view.max_hops = 32;
    view.p04_stagnation_hops = 4;
    view.p04_flow_preferred_valid = true;
    view.p04_flow_preferred_dir = Direction::north;
    view.p04_params.p04_flow_hysteresis_s = 0.005;
    view.ddv_predicted_waiting_bits[index(Direction::east)] = 990'000;
    RouteScratch scratch(4, 4);
    DdvDiagnostics diag;
    require(select_escape(scratch, view, diag) == Action::north &&
                diag.p04_emergency_rescues == 1, "legacy rescue control mismatch");
    view.p04_params.p04_slack_feasibility = true;
    require(select_escape(scratch, view, diag) == Action::east &&
                diag.p04_slack_pruned == 1 && diag.p04_emergency_rescues == 0 &&
                diag.p04_flow_affinity_changed_action == 0 &&
                diag.p04_flow_sticky_broken == 1,
            "rescue or affinity reintroduced infeasible progress");
}

void test_strict_snapshot_causality_and_conservation() {
    const Topology topology(diamond_topology());
    const std::array<std::uint64_t, 1> served{1};
    LocalCache cache(4, 4, true);
    std::array<float, 4> potential{};
    potential.fill(0.1F);
    require(cache.receive(
                make_advertisement(SatId{1}, 0.0, served, potential),
                0.0, 1),
            "causality north ad rejected");
    require(cache.receive(
                make_advertisement(SatId{2}, 0.0, served, potential),
                0.0, 1),
            "causality south ad rejected");
    auto links = available_links();
    RouteView view_a = make_view(SatId{0}, 1.0, topology, cache, links);
    view_a.p04_params.p04_flow_hysteresis_s = 0.030;
    view_a.p04_params.p04_revisit_penalty_s = 0.030;
    view_a.p04_params.p04_stagnation_step_s = 0.008;
    view_a.ddv_predicted_waiting_bits.fill(0);
    RouteView view_b = view_a;
    view_b.links[index(Direction::north)].waiting_bits = 90'000;
    view_b.links[index(Direction::north)].waiting_control_bits = 5'000;
    RouteScratch scratch(4, 4);
    const auto causal_a =
        scratch.select(RoutingKind::ddv_selective_escape, view_a,
                       legal_actions(view_a));
    const auto causal_b =
        scratch.select(RoutingKind::ddv_selective_escape, view_b,
                       legal_actions(view_b));
    require(causal_a.has_value() && causal_a == causal_b,
            "ddv_selective_escape changed under live queue perturbation");

    SimConfig config = burst_config();
    config.routing_params.p04_flow_hysteresis_s = 0.030;
    config.routing_params.p04_flow_break_occ = 0.65;
    config.routing_params.p04_flow_idle_s = 0.025;
    std::vector<PacketArrival> trace;
    for (std::uint32_t i = 0; i < 10; ++i) {
        trace.push_back(PacketArrival{
            0.06 + 0.002 * static_cast<double>(i), CellId{0}, CellId{1},
            12'000, FlowId{i % 2U}});
    }
    const RunSummary summary =
        run_burst(RoutingKind::ddv_selective_escape, config, trace);
    require(summary.ledger.emitted_packets == 10 &&
                summary.ledger.emitted_bits == 120'000,
            "snapshot kernel emission accounting mismatch");
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += summary.ledger.packets[i];
        bits += summary.ledger.bits[i];
    }
    require(packets == summary.ledger.emitted_packets &&
                bits == summary.ledger.emitted_bits,
            "snapshot kernel violated packet/bit conservation");
    require(summary.ddv_diag.decisions > 0,
            "snapshot kernel did not make ddv decisions");
}

} // namespace

int main() {
    try {
        test_ablation_identity();
        test_m2a_soft_revisit();
        test_m2b_scale_invariance();
        test_m2b_congestion_gating();
        test_m2b_emergency_rescue();
        test_m3_causal_flow_hysteresis();
        test_eight_previous_and_action_diagnostics();
        test_emergency_filters_progress_ports();
        test_adaptive_affinity_and_progress_veto();
        test_slack_filter_and_fallback();
        test_slack_precedes_emergency_and_affinity();
        test_strict_snapshot_causality_and_conservation();
    } catch (const std::exception& error) {
        std::cerr << "test_p04_selective_escape=fail: " << error.what() << '\n';
        return 1;
    }
    std::cout << "test_p04_selective_escape=ok\n";
    return 0;
}
