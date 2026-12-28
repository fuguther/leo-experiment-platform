#include "leo_core/kernel.hpp"

#include <bit>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace leo_core;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}

constexpr ActionMask pair_mask{false, true, true, false, false};

void terminal_conservation() {
    // Admission and eviction share a physical fate. Queued, held and in-flight
    // labels all stay open until the horizon, with different decision counts.
    const Fate fates[]{Fate::access_queue_full, Fate::isl_queue_full, Fate::isl_queue_full,
        Fate::hop_limit, Fate::geometry_loss_in_flight, Fate::outage_loss_in_flight,
        Fate::delivered, Fate::in_system_at_stop, Fate::in_system_at_stop, Fate::in_system_at_stop};
    std::vector<PacketArrival> trace(std::size(fates), {.125, CellId{0}, CellId{1}, 800, FlowId{3}});
    RoundStore store;
    store.select(trace, 0, 2);
    std::array<float, 204> x{};
    for (unsigned i = 0; i < trace.size(); ++i) {
        auto& sample = *store.find(i);
        if (i && i != 7) {
            store.record(sample, .25, x, pair_mask, Action::north, .99, false);
            CHECK(sample.d[0].age_s == .125 && sample.d[0].mask == 6);
        }
        if (i == 3) for (int h = 1; h < 50; ++h)
            store.record(sample, .25 + h*.001, x, pair_mask, Action::south, .01, true);
        if (fates[i] != Fate::in_system_at_stop) {
            store.settle(sample, fates[i], 2, false);
            rejects([&] { store.settle(sample, fates[i], 2, false); });
        }
    }
    store.close();
    store.close();
    CHECK(store.eligible.size() == 6);
    unsigned counts[4]{};
    for (const auto& sample : store.samples) {
        ++counts[sample.y.state];
        CHECK(sample.y.k == std::min(4U, sample.y.H));
        CHECK(sample.y.T_s == (sample.y.state == 1 ? 1.875 : 0));
    }
    CHECK(!counts[0] && counts[1] == 1 && counts[2] == 6 && counts[3] == 3);
    CHECK(store.find(3)->y.H == 50 && store.find(6)->y.H == 1 && !store.find(0)->y.H);
    CHECK(store.find(9)->y.fate == static_cast<unsigned>(Fate::in_system_at_stop));

    // Real pool reuse, forced downlink, and a pending packet at stop.
    SimConfig c;
    c.duration_s = 2;
    c.orbit.satellites = 6;
    c.orbit.planes = 1;
    c.orbit.inclination_deg = c.orbit.min_elevation_deg = 0;
    c.orbit.max_isl_intra_km = c.orbit.max_isl_inter_km = 20000;
    c.orbit.geometry_loss = false;
    c.packet_pool_capacity = 1;
    c.control.local_telemetry_mode = LocalTelemetryMode::snapshot;
    c.control.rl_use_causal_queue_pred = c.control.enable_ddv = true;
    c.control.ddv_beta_q = 4;
    for (auto& link : c.links) { link.constant_bps = 120e6; link.buffer_bits = 480000; }
    LearningConfig l;
    l.model.observation = ObservationKind::edge_tree;
    l.model.edge_schema = "edge_tree_v2";
    l.mode = LearningMode::train;
    l.edge_round_replay = l.model.edge_terminal = true;
    l.edge_recent_hops = 8;
    l.certified_hop_feasibility_mask = l.model.edge_horizon_features = true;
    l.batch_size = 256;
    l.replay_strata = 4;
    l.replay_capacity_per_agent = 65536;
    l.replay_retention_mode = "unbiased_equal_prob";
    l.replay_retention_prob = 1;
    l.epsilon_start = l.epsilon_end = .02F;
    trace.resize(3);
    trace[1].emit_time_s = .9;
    trace[2].emit_time_s = 1.99999;
    const GroundPoint cells[]{{0, 0}, {0, 180}};
    Kernel kernel(c, cells, trace, {}, RoutingKind::learned, l);
    kernel.set_episode_metadata(0, 0, 0);
    kernel.sync_weights(std::vector<float>(weights_per_agent(l.model)));
    kernel.run_until(2);
    const auto summary = kernel.finalize();
    CHECK(kernel.finalize().ledger.packets == summary.ledger.packets);
    auto result = kernel.take_round_store();
    CHECK(result->samples.size() == 3 && result->find(2)->y.state == 3);
    CHECK(result->find(0)->y.H == 3 && result->find(1)->y.H == 3);
    CHECK(result->find(0)->y.state == 1 && result->find(1)->y.state == 1);
    CHECK((result->find(0)->y.R + result->find(1)->y.R)/2. == summary.reordering_rate);
    rejects([&] { (void)kernel.take_round_store(); });
}

void receiver_order() {
    ReceiverOrder receiver;
    CHECK(!receiver.observe(7, 4, false));
    CHECK(!receiver.observe(9, 9, true));
    CHECK(!receiver.observe(7, 2, true)); // unsampled
    RoundStore store;
    Sample sample;
    sample.y.emit_s = .125;
    store.settle(sample, Fate::delivered, .875, receiver.observe(7, 1, true));
    CHECK(sample.y.R == 1 && sample.y.T_s == .75);
    CHECK(!receiver.observe(7, 2, true));
    CHECK(!receiver.observe(8, 1, true));
}

TerminalChoice choose(double price, double delta = .03) {
    TerminalLogits z{};
    z[1][35] = delta;
    return terminal_choice(z, pair_mask, {100,100,0,0}, {}, {}, {price,0,0,0},
                           100, 12000, true, true, false, 1, 2, 3, 4, 1);
}

void price_causal_only() {
    struct Stream {
        bool hidden;
        int reads{};
        bool privileged() { ++reads; throw std::logic_error("hidden state"); }
        double observed_rate() const { return 100; }
    };
    auto replay = [](Stream stream) {
        Price p;
        p.observe(stream.observed_rate(), 5);
        p.dispatch(40);
        p.advance(.2);
        CHECK(p.lambda == .25 && p.L == 25);
        p.observe(100, 1);
        CHECK(p.L == 25);
        const auto score = choose(p.lambda).score;
        p.advance(.4);
        CHECK(p.lambda == 0);
        for (int k = 3; k <= 22; ++k) { p.dispatch(80); p.advance(k / 5.); }
        CHECK(p.lambda == 4);
        p.advance(4.5);
        p.observe(0, 0);
        const auto before = p.L;
        p.advance(4.9);
        CHECK(p.lambda == 4 && p.L == before);
        p.observe(100, 0);
        p.advance(5);
        CHECK(p.lambda == 4);
        p.advance(5.2);
        CHECK(p.lambda == 3.75);
        p.advance(10);
        CHECK(p.lambda == 0 && stream.reads == 0);
        return std::array{before, p.L, p.lambda, score[0], score[1]};
    };
    CHECK(replay({false}) == replay({true}));
    Price p;
    rejects([&] { p.advance(NAN); });
    rejects([&] { p.observe(INFINITY, 0); });
}

void no_fast_price_reversal() {
    for (int step : {10, 50}) {
        Price p;
        p.observe(100, 0);
        p.dispatch(50);
        int previous = -200, changes = 0;
        auto action = choose(0).action;
        for (int ms = step; ms <= 2000; ms += step) {
            p.advance(ms / 1000.);
            if (ms % 400 == 0) p.dispatch(50); // after the old tick closes
            const auto next = choose(p.lambda).action;
            if (next != action) {
                CHECK(ms - previous >= 200 && ms % 200 == 0);
                previous = ms;
                ++changes;
            }
            action = next;
        }
        CHECK(changes == 10);
        p.advance(4.051);
        CHECK(p.tick == 21);
    }
    // A changing queue input can reverse the actor at constant price.
    for (int ms = 0; ms < 100; ms += 10)
        CHECK(choose(0, ms % 20 ? -.001 : .001).action ==
              (ms % 20 ? Action::south : Action::north));
}

void v2_mask_rows() {
    std::vector<Neighbors> graph(3);
    graph[0][0] = SatId{1}; graph[1][1] = SatId{0};
    graph[0][1] = SatId{2}; graph[2][0] = SatId{0};
    Topology topology(graph);
    LocalCache cache(3, 1, true);
    RouteView route{SatId{0}, CellId{0}, 1., 1, false, std::nullopt, {}, topology, cache,
                    FlowId{}, 0, TieBreak::fixed, 0, {}, {}, {}, std::nullopt};
    route.max_hops = 8;
    for (int d : {0,1})
        route.links[d] = LinkState{200, 1000, .0125, true, 100, DropPolicy::drop_tail, 10000, .0125};
    std::array<float,1> own{.25F}, suffix{.125F};
    route.cell_potential = own;
    route.ddv_predicted_waiting_bits[0] = 100;
    std::array<std::uint32_t,3> hops{1, 2, 8};
    EdgeHistory ring;
    for (unsigned i = 0; i < 10; ++i) ring.push(SatId{i == 2 || i == 9 ? 1U : 0U});
    CHECK(ring.visits(SatId{1}) == std::make_pair(2U, 1U));
    const auto physical = legal_actions(route);
    CHECK(physical == pair_mask);
    const ActionMask north{false,true,false,false,false};
    CHECK(certified_edges(physical, graph[0], hops, 8) == north);
    CHECK(certified_edges(physical, graph[0], hops, 2) == physical);
    route.previous = SatId{1};
    CHECK(!legal_actions(route)[1]);
    route.previous.reset();
    ObservationView v{route, {}, {}, {7000,0,0}, 0, 0, 1, 2, 2, 1000};
    v.history = &ring;
    v.edge_peer_positions.fill(v.position_km);
    v.edge_legal = north;
    v.edge_two_hop = v.use_predicted_queue = true;
    v.nominal_isl_rate_bps = 10000;
    v.orbital_hops = hops;
    v.edge_tau_s = {.1,.05,0,0};
    v.ddv_tau_max_s = .015;
    v.age_s = 8;
    v.prices[0] = 2;
    v.edge_queue_slope[0] = -.5F;
    v.edge_previous_action = Action::north;
    ObservationBuilder builder(3);
    std::array<float,204> x{}, golden{};
    golden[0] = golden[6] = golden[13] = golden[14] = golden[18] = golden[26] =
        golden[27] = golden[50] = golden[23] = 1;
    golden[4] = golden[28] = .5;
    golden[5] = .1F; golden[15] = -.5;
    golden[19] = .625; golden[20] = 2.5; golden[21] = 5;
    golden[22] = 3.025F; golden[25] = .25;
    builder.build(ObservationKind::edge_tree, v, x);
    CHECK(x == golden);
    Advertisement ad{};
    ad.origin = SatId{1}; ad.expires_at = 2;
    ad.delay_s.fill(infinity);
    std::array<std::uint64_t,1> served{1};
    ad.serve_cells = served;
    ad.cell_potential = suffix;
    CHECK(cache.receive(ad, .5, 1));
    golden[1] = golden[10] = golden[24] = 1;
    golden[11] = .5; golden[21] = 1.25; golden[22] = -.725F;
    golden[14] = golden[50] = 0;
    builder.build(ObservationKind::edge_tree, v, x);
    CHECK(x == golden);
    ring = {};
    CHECK(ring.visits(SatId{1}).first == 0);
    v.edge_legal = pair_mask;
    route.links[1].effective_rate_bps = 0;
    builder.build(ObservationKind::edge_tree, v, x);
    CHECK(x[25] == 0 && x[26] == 0 && x[51] == 0);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string name = argc > 1 ? argv[1] : "";
        if (name == "terminal_conservation" || name.empty()) terminal_conservation();
        if (name == "receiver_order" || name.empty()) receiver_order();
        if (name == "price_causal_only" || name.empty()) price_causal_only();
        if (name == "no_fast_price_reversal" || name.empty()) no_fast_price_reversal();
        if (name == "v2_mask_rows" || name.empty()) v2_mask_rows();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
