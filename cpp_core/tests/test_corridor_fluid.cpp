#include "leo_core/corridor_fluid.hpp"
#include "leo_core/kernel.hpp"

#include "leo_core/corridor_ads.hpp"
#include <cmath>
#include <iostream>
#include <future>
#include <map>
#include <stdexcept>

using namespace leo_core;

static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static SimConfig fluid_ring_cfg(double duration_s = 1.0, double isl_bps = 100e6) {
    SimConfig c{};
    c.duration_s = duration_s;
    c.warmup_s = 0.0;
    c.seed = 7;
    c.max_hops = 64;
    c.packet_pool_capacity = 512;
    c.orbit.satellites = 6;
    c.orbit.planes = 1;
    c.orbit.inclination_deg = 0.0;
    c.orbit.geometry_loss = false;
    c.orbit.min_elevation_deg = 0.0;
    c.orbit.max_isl_intra_km = 20000.0;
    c.orbit.max_isl_inter_km = 20000.0;
    for (auto& link : c.links) {
        link.constant_bps = isl_bps;
        link.buffer_bits = 1'000'000;
    }
    c.control.enabled = false;
    return c;
}

static void ad_transport() {
    // 0 -> 1 -> 2. The first wave contains an alarm on a separate origin port.
    for (unsigned mode = 0; mode < 7; ++mode) {
        auto c = fluid_ring_cfg(.05, 1e6);
        c.control.enabled = mode != 5;
        c.control.packet_bits = 1000;
        c.control.extra_aoi_lag_s = .001;
        c.control.extra_aoi_lag_per_hop = mode == 1;
        if (mode == 4) c.control.ttl_s = .005;
        std::vector<unsigned> peers(12, UINT32_MAX);
        peers[0] = 1;
        peers[1] = 2;
        peers[4] = 2;
        unsigned tick = 0;
        CorridorAds ads(c, {}, peers, 0, .001,
            [&](unsigned e) {
                if (e == 1 || (e == 4 && (mode == 2 || (mode == 6 && tick == 6)))) return 0.;
                return 1e6;
            },
            [&](unsigned e) { return mode == 3 && e == 4 ? 999500. : 0.; },
            [](unsigned e) { return e != 1; }, [](unsigned, Time) { return .002; });
        unsigned first = 0, second = 0;
        ads.on_arrival = [&](CorridorReceipt r, Time raw) {
            if (r.origin != 0) return;
            const unsigned expected = r.receiver == 1 ? 4 : (mode == 1 ? 8 : 7);
            check(tick == expected && std::abs(raw - .001*expected) < 1e-12, "exact arrival");
            ++(r.receiver == 1 ? first : second);
        };
        for (; tick <= 10; ++tick) {
            ads.boundary(tick, tick*.001);
            ads.boundary(tick, tick*.001);
            ads.serialize(tick*.001, (tick+1)*.001);
            check(ads.known_failures(2, tick*.001).contains({0,2}) == (second > 0),
                  "no remote alarm before physical receipt");
        }
        check(first == (mode != 5) && second == (mode < 2), "blocked/overflow/expired/disabled relay");
    }
}

static void receipt_parity() {
    auto c = fluid_ring_cfg(.16);
    c.control.enabled = true;
    auto cfg = std::make_shared<CorridorConfig>();
    cfg->policy = "learned";
    cfg->actor_v2 = cfg->fluid_failure_ads = true;
    cfg->min_dwell_s = 0;
    std::vector<CorridorReceipt> trace;
    cfg->receipt_observer = [&](auto r) { trace.push_back(r); };
    const std::vector<GroundPoint> cells{{0,0},{0,180}};
    const std::vector<PacketArrival> arrivals{{.01,{0},{1},12000,{7}}};
    const std::vector<OutageEvent> outages{{OutageKind::node,2,0,.16,0}};
    Kernel kernel(c, cells, arrivals, outages, RoutingKind::wide_corridor, {},
                  nullptr, nullptr, std::nullopt, std::nullopt, cfg);
    const auto k = kernel.run_until_corridor_epoch();
    check(!trace.empty() && k.num_flows == 1, "packet receipt fixture");
    cfg->injected_receipts = trace;
    cfg->receipt_observer = {};
    CorridorFluidSim fluid(c, cells, arrivals, outages, {}, {}, cfg);
    const auto f = fluid.run_until_corridor_epoch();
    check(k.flow_keys == f.flow_keys && k.candidate_paths == f.candidate_paths &&
          k.valid == f.valid && k.actor->reason == f.actor->reason, "equal inbox mask parity");

    // Autonomous transport has a distinct service calendar. Measure it separately.
    cfg->injected_receipts.reset();
    std::vector<CorridorReceipt> autonomous;
    cfg->receipt_observer = [&](auto r) { autonomous.push_back(r); };
    CorridorFluidSim live(c, cells, arrivals, outages, {}, {}, cfg);
    const auto b = live.run_until_corridor_epoch();
    check(b.candidate_paths == k.candidate_paths, "comparable live candidate set");
    unsigned false_valid = 0, false_invalid = 0, common = 0;
    double max_skew = 0;
    for (unsigned i = 0; i < k.valid.size(); ++i) {
        false_valid += b.valid[i] && !k.valid[i];
        false_invalid += !b.valid[i] && k.valid[i];
    }
    for (auto r : trace) {
        for (auto a : autonomous) {
            if (r.receiver == a.receiver && r.origin == a.origin && r.generated == a.generated) {
                ++common;
                max_skew = std::max(max_skew, std::abs(a.received - r.received));
            }
        }
    }
    check(common > 0, "matched control receipts");
    std::cout << "ring autonomous false_valid=" << false_valid << " false_invalid=" << false_invalid
              << " matched=" << common << " max_abs_skew_s=" << max_skew << '\n';
}

int main() {
    ad_transport();
    receipt_parity();
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    // 1. Exact conservation & parity against real packet-level Kernel under light & congested load.
    {
        std::vector<PacketArrival> trace;
        for (unsigned i = 0; i < 400; ++i) {
            trace.push_back({0.002 * i, CellId{0}, CellId{1}, 12000, FlowId{1}});
        }
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "C0";
        cc->k = 4;
        cc->feedback_enabled = true;
        cc->repair_enabled = true;

        // Congested 4 Mbps link (offered = 6 Mbps -> ~66% DR).
        const SimConfig cfg = fluid_ring_cfg(1.0, 4e6);
        Kernel exact(cfg, cells, trace, {}, RoutingKind::wide_corridor, {},
                     nullptr, nullptr, std::nullopt, std::nullopt, cc);
        exact.run_until(1.0);
        const auto s_exact = exact.finalize();

        CorridorFluidSim fluid(cfg, cells, trace, {}, std::nullopt, std::nullopt, cc, 1.0);
        fluid.run_until(1.0);
        const auto s_fluid = fluid.finalize();

        check(s_fluid.conservation_residual == 0, "fluid exact packet conservation");
        check(s_fluid.steady_emitted_packets == 400, "all 400 packets accounted");
        check(std::abs(s_fluid.steady_delivery_rate - s_exact.steady_delivery_rate) < 0.05,
              "congested DR parity vs packet Kernel within 5 pp");
    }

    // 2. Outage repair parity and learned epoch stepping with exact conservation.
    {
        std::vector<PacketArrival> trace;
        for (unsigned i = 0; i < 60; ++i) {
            trace.push_back({0.01 + 0.01 * i, CellId{0}, CellId{1}, 12000, FlowId{3}});
        }
        std::vector<OutageEvent> outages{{OutageKind::node, 1, 0.2, 0.5, 0.0}};
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.2;

        CorridorFluidSim fluid(fluid_ring_cfg(0.9, 100e6), cells, trace, outages,
                               std::nullopt, std::nullopt, cc, 1.0);
        unsigned epochs = 0;
        while (true) {
            auto b = fluid.run_until_corridor_epoch(true);
            if (b.done) break;
            ++epochs;
            std::vector<CorridorSelection> acts;
            for (unsigned i = 0; i < b.num_flows; ++i) {
                unsigned pick = 0;
                for (unsigned s = 0; s < b.max_slots; ++s) {
                    if (b.valid[i * b.max_slots + s]) { pick = s; break; }
                }
                acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], pick});
            }
            fluid.install_corridor_actions(b.epoch, acts);
        }
        const auto sf = fluid.finalize();
        check(epochs == 17, "0.9s at 50ms -> 17 decision epochs strictly before horizon");
        check(sf.conservation_residual == 0, "learned fluid conservation");
        check(sf.steady_delivery_rate > 0.95, "learned fluid outage repair recovery");
    }

    // 3. Regression P0-1 & P0-2: Empty candidate pools excluded & atomic action install.
    {
        std::vector<PacketArrival> trace{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;
        SimConfig c = fluid_ring_cfg(0.2, 100e6);
        c.max_hops = 1;
        CorridorFluidSim fluid(c, cells, trace, {}, std::nullopt, std::nullopt, cc, 1.0);
        while (true) {
            auto b = fluid.run_until_corridor_epoch(false);
            if (b.done) break;
            check(b.num_flows == 0, "fluid must exclude empty-candidate flows");
            fluid.install_corridor_actions(b.epoch, {});
        }
        check(fluid.finalize().conservation_residual == 0, "empty pool conservation");
    }

    // 4. Regression P0-3: Future packet prepended to unsorted trace must NOT alter 50ms flow_x[:,4] or path_x!
    {
        std::vector<PacketArrival> base{
            {0.01, CellId{0}, CellId{1}, 12000, FlowId{1}},
            {0.02, CellId{0}, CellId{1}, 12000, FlowId{2}},
        };
        std::vector<PacketArrival> with_future{
            {0.45, CellId{0}, CellId{1}, 12000, FlowId{2}}, // Future packet prepended!
            {0.01, CellId{0}, CellId{1}, 12000, FlowId{1}},
            {0.02, CellId{0}, CellId{1}, 12000, FlowId{2}},
        };
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;
        CorridorFluidSim f1(fluid_ring_cfg(0.6), cells, base, {}, std::nullopt, std::nullopt, cc, 1.0);
        CorridorFluidSim f2(fluid_ring_cfg(0.6), cells, with_future, {}, std::nullopt, std::nullopt, cc, 1.0);
        auto b1 = f1.run_until_corridor_epoch(false);
        auto b2 = f2.run_until_corridor_epoch(false);
        check(b1.num_flows == 2 && b2.num_flows == 2, "both have 2 flows at 50ms");
        check(b1.flow_x == b2.flow_x, "P0-3: unsorted future packet must not leak into flow_x");
        check(b1.path_x == b2.path_x, "P0-3: unsorted future packet must not leak into path_x");
    }

    // 5. Regression P0-4: Full ephemeris identity cache prevents cross-episode collisions on interior timestamps!
    {
        const SimConfig cfg = fluid_ring_cfg(1.0);
        Geometry ref_g(cfg.orbit);
        EphemerisTable eph_a{0.25, 5, 6, {}};
        eph_a.ecef_km.reserve(5 * 6);
        for (unsigned st = 0; st < 5; ++st) {
            for (unsigned s = 0; s < 6; ++s) {
                eph_a.ecef_km.push_back(ref_g.ecef(SatId{s}, 0.25 * st));
            }
        }
        EphemerisTable eph_b = eph_a;
        // Perturb interior timestamp t=0.25s (step 1) for sat 1 ONLY (t=0, 0.5, 1.0 identical!).
        eph_b.ecef_km[1 * 6 + 1].z += 400.0;

        std::vector<PacketArrival> trace{{0.26, CellId{0}, CellId{1}, 12000, FlowId{1}}};
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;

        CorridorFluidSim fa(cfg, cells, trace, {}, eph_a, std::nullopt, cc, 1.0);
        CorridorFluidSim fb(cfg, cells, trace, {}, eph_b, std::nullopt, cc, 1.0);
        CorridorEpochBatch ba, bb;
        for (int ep = 0; ep < 6; ++ep) {
            ba = fa.run_until_corridor_epoch(false);
            bb = fb.run_until_corridor_epoch(false);
            std::vector<CorridorSelection> aa, ab;
            for (unsigned i = 0; i < ba.num_flows; ++i)
                aa.push_back({ba.flow_keys[i][0], ba.flow_keys[i][1], ba.flow_keys[i][2], ba.flow_keys[i][3], 0});
            for (unsigned i = 0; i < bb.num_flows; ++i)
                ab.push_back({bb.flow_keys[i][0], bb.flow_keys[i][1], bb.flow_keys[i][2], bb.flow_keys[i][3], 0});
            fa.install_corridor_actions(ba.epoch, aa);
            fb.install_corridor_actions(bb.epoch, ab);
        }
        check(ba.path_x != bb.path_x, "P0-4: distinct interior ephemeris must not collide in cache");
    }

    // 6. Regression P0-5: Reverse directed ISL failure MUST block ECN feedback even when forward path is healthy!
    {
        std::vector<PacketArrival> trace;
        for (unsigned i = 0; i < 20; ++i) {
            trace.push_back({0.01 + 0.01 * i, CellId{0}, CellId{1}, 12000, FlowId{5}});
        }
        // Destination sat is 3 (at 180 deg). Disable ALL 4 outgoing ISLs of sat 3 (reverse direction!), leaving forward intact!
        std::vector<OutageEvent> rev_outages;
        for (unsigned d = 0; d < 4; ++d) {
            rev_outages.push_back({OutageKind::isl, 3 * 4 + d, 0.0, 0.5, 0.0});
        }
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->feedback_enabled = true;
        cc->min_dwell_s = 0.0;
        CorridorFluidSim fluid(fluid_ring_cfg(0.3), cells, trace, rev_outages,
                               std::nullopt, std::nullopt, cc, 1.0);
        int ep = 0;
        while (true) {
            auto b = fluid.run_until_corridor_epoch(false);
            if (b.done) break;
            if (ep == 3 && b.num_flows > 0) {
                // path_x[0, 0, 28] (feedback valid) MUST be 0 because reverse ISLs from sat 3 are down!
                check(b.path_x[28] == 0.0f, "P0-5: reverse ISL outage must block ECN feedback return");
            }
            std::vector<CorridorSelection> acts;
            for (unsigned i = 0; i < b.num_flows; ++i)
                acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
            fluid.install_corridor_actions(b.epoch, acts);
            ++ep;
        }
        const auto sf = fluid.finalize();
        check(sf.corridor_feedback_received == 0, "P0-5: zero feedback received when reverse edges down");
        check(sf.steady_delivery_rate > 0.9, "P0-5: forward delivery still intact");
    }

    // 7. Regression P0-6: Sub-tick outage (30.5ms), exact-epoch outage (50.0ms), and GSL outage MUST take effect!
    {
        std::vector<PacketArrival> trace;
        for (unsigned i = 0; i < 20; ++i) {
            trace.push_back({0.01 + 0.01 * i, CellId{0}, CellId{1}, 12000, FlowId{1}});
        }
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;

        // 7a. Sub-tick node outage at 30.5ms visible at 50ms.
        std::vector<OutageEvent> out_sub{{OutageKind::node, 1, 0.0305, 0.5, 0.0}};
        CorridorFluidSim f_sub(fluid_ring_cfg(0.2), cells, trace, out_sub, std::nullopt, std::nullopt, cc, 1.0);
        auto b_sub = f_sub.run_until_corridor_epoch(false);
        check(b_sub.num_flows == 1, "expected 1 flow");
        for (unsigned s = 0; s < b_sub.candidate_paths[0].size(); ++s) {
            if (b_sub.candidate_paths[0][s].size() >= 2 && b_sub.candidate_paths[0][s][1] == 1) {
                check(b_sub.valid[s] == 0U, "P0-6: 30.5ms outage must invalidate sat-1 path at 50ms");
            }
        }

        // 7b. Exact 50.0ms node outage visible at 50ms.
        std::vector<OutageEvent> out_50{{OutageKind::node, 1, 0.050, 0.5, 0.0}};
        CorridorFluidSim f_50(fluid_ring_cfg(0.2), cells, trace, out_50, std::nullopt, std::nullopt, cc, 1.0);
        auto b_50 = f_50.run_until_corridor_epoch(false);
        for (unsigned s = 0; s < b_50.candidate_paths[0].size(); ++s) {
            if (b_50.candidate_paths[0][s].size() >= 2 && b_50.candidate_paths[0][s][1] == 1) {
                check(b_50.valid[s] == 0U, "P0-6: exact 50.0ms outage must be visible at 50ms");
            }
        }

        // 7c. Full destination GSL outage -> DR must be 0.0!
        std::vector<OutageEvent> out_gsl{{OutageKind::gsl, 1, 0.0, 0.5, 0.0}};
        auto cc_c0 = std::make_shared<CorridorConfig>();
        cc_c0->policy = "C0";
        cc_c0->k = 4;
        CorridorFluidSim f_gsl(fluid_ring_cfg(0.3), cells, trace, out_gsl, std::nullopt, std::nullopt, cc_c0, 1.0);
        f_gsl.run_until(0.3);
        const auto s_gsl = f_gsl.finalize();
        check(s_gsl.steady_delivery_rate == 0.0, "P0-6: full destination GSL outage must yield DR=0");
        check(s_gsl.conservation_residual == 0, "P0-6: GSL outage exact conservation");
    }

    // 8. Regression BLOCKER 111-A/B/C: Walker Delta vs Star cache isolation, strict causal ECN lower bound,
    //    partial source GSL attenuation, non-divisor step_ms & negative bits rejection!
    {
        // 8a. Reject negative packet bits and non-divisor step_ms=3.0.
        bool neg_rej = false;
        try {
            std::vector<PacketArrival> neg{{0.01, CellId{0}, CellId{1}, -12000, FlowId{1}}};
            auto cc = std::make_shared<CorridorConfig>();
            cc->policy = "C0";
            CorridorFluidSim bad(fluid_ring_cfg(0.2), cells, neg, {}, std::nullopt, std::nullopt, cc, 1.0);
        } catch (const std::invalid_argument&) {
            neg_rej = true;
        }
        check(neg_rej, "111-C: negative packet bits must be rejected");

        bool step_rej = false;
        try {
            std::vector<PacketArrival> tr{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};
            auto cc = std::make_shared<CorridorConfig>();
            cc->policy = "C0";
            CorridorFluidSim bad(fluid_ring_cfg(0.2), cells, tr, {}, std::nullopt, std::nullopt, cc, 3.0);
        } catch (const std::invalid_argument&) {
            step_rej = true;
        }
        check(step_rej, "111-B: step_ms=3.0 not dividing 50ms must be rejected");

        // 8b. BLOCKER 111-A: Walker Delta vs Star must NOT contaminate each other in PublicFluidCache.
        SimConfig c_delta = fluid_ring_cfg(0.2);
        c_delta.orbit.satellites = 18;
        c_delta.orbit.planes = 3;
        c_delta.orbit.inclination_deg = 53.0;
        c_delta.orbit.walker = Walker::delta;
        SimConfig c_star = c_delta;
        c_star.orbit.walker = Walker::star;
        Topology shared_topo(c_delta.orbit);
        std::vector<GroundPoint> cells18{{0.0, 0.0}, {0.0, 120.0}};
        std::vector<PacketArrival> tr18{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};
        auto cc_l = std::make_shared<CorridorConfig>();
        cc_l->policy = "learned";
        cc_l->k = 4;
        cc_l->min_dwell_s = 0.0;
        CorridorFluidSim fd(c_delta, cells18, tr18, {}, std::nullopt, shared_topo, cc_l, 1.0);
        CorridorFluidSim fs(c_star, cells18, tr18, {}, std::nullopt, shared_topo, cc_l, 1.0);
        auto bd = fd.run_until_corridor_epoch(false);
        auto bs = fs.run_until_corridor_epoch(false);
        check(bd.candidate_paths != bs.candidate_paths || bd.path_x != bs.path_x,
              "111-A: Walker Delta vs Star must not collide in geometry cache");

        // 8c. BLOCKER 111-B: Packet emitted at 11.9ms must NOT expose ECN feedback at 150.0ms (< 150.4ms RTT)!
        std::vector<PacketArrival> tr_b{{0.0119, CellId{0}, CellId{1}, 12000, FlowId{1}}};
        CorridorFluidSim fb(fluid_ring_cfg(0.2), cells, tr_b, {}, std::nullopt, std::nullopt, cc_l, 1.0);
        for (int ep = 1; ep <= 3; ++ep) {
            auto b = fb.run_until_corridor_epoch(false);
            if (b.done) break;
            if (ep == 3 && b.num_flows > 0) {
                check(b.path_x[28] == 0.0f, "111-B: ECN must not arrive before physical RTT lower bound");
            }
            std::vector<CorridorSelection> acts;
            for (unsigned i = 0; i < b.num_flows; ++i)
                acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
            fb.install_corridor_actions(b.epoch, acts);
        }

        // 8d. BLOCKER 111-C: Partial source GSL attenuation (scale=0.0001 -> 10kbps) must throttle uplink!
        std::vector<PacketArrival> tr_up;
        for (unsigned i = 0; i < 10; ++i) {
            tr_up.push_back({0.01, CellId{0}, CellId{1}, 12000, FlowId{1}});
        }
        std::vector<OutageEvent> out_up{{OutageKind::gsl, 0, 0.0, 1.0, 0.0001}};
        auto cc_c0 = std::make_shared<CorridorConfig>();
        cc_c0->policy = "C0";
        cc_c0->k = 4;
        CorridorFluidSim fup(fluid_ring_cfg(0.6), cells, tr_up, out_up, std::nullopt, std::nullopt, cc_c0, 1.0);
        fup.run_until(0.6);
        const auto sup = fup.finalize();
        check(sup.steady_delivery_rate == 0.0, "111-C: 10kbps attenuated source uplink must deliver 0 in 0.6s");
        check(sup.conservation_residual == 0, "111-C: attenuated uplink exact conservation");

        // 8e. BLOCKER 111-A2: Evicted alive Delta simulator MUST NOT contaminate subsequent Star simulator!
        {
            SimConfig c_a = c_delta;
            c_a.duration_s = 0.4;
            c_a.orbit.altitude_km = 550.0;
            std::vector<PacketArrival> tr_270{{0.27, CellId{0}, CellId{1}, 12000, FlowId{1}}};
            std::vector<CorridorPath> fresh_star_paths;
            {
                SimConfig c_b = c_star;
                c_b.duration_s = 0.4;
                c_b.orbit.altitude_km = 560.0;
                CorridorFluidSim f_ref(c_b, cells18, tr_270, {}, std::nullopt, std::nullopt, cc_l, 1.0);
                for (int k = 0; k < 6; ++k) {
                    auto b = f_ref.run_until_corridor_epoch(false);
                    if (b.done) break;
                    if (b.num_flows > 0) fresh_star_paths = b.candidate_paths[0];
                    std::vector<CorridorSelection> acts;
                    for (unsigned i = 0; i < b.num_flows; ++i)
                        acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
                    f_ref.install_corridor_actions(b.epoch, acts);
                }
            }
            {
                std::vector<OutageEvent> no_out;
                auto f_a = std::make_unique<CorridorFluidSim>(c_a, cells18, tr_270, no_out, std::nullopt, std::nullopt, cc_l, 1.0);
                // Evict f_a from global LRU by constructing 4 distinct Star altitudes.
                for (int j = 0; j < 4; ++j) {
                    SimConfig c_ev = c_star;
                    c_ev.duration_s = 0.4;
                    c_ev.orbit.altitude_km = 650.0 + static_cast<double>(j);
                    CorridorFluidSim ev(c_ev, cells18, tr_270, {}, std::nullopt, std::nullopt, cc_l, 1.0);
                    (void)ev.done();
                }
                // Advance evicted f_a through 0.25s geometry epoch, then destroy it.
                for (int k = 0; k < 6; ++k) {
                    auto b = f_a->run_until_corridor_epoch(false);
                    if (b.done) break;
                    std::vector<CorridorSelection> acts;
                    for (unsigned i = 0; i < b.num_flows; ++i)
                        acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
                    f_a->install_corridor_actions(b.epoch, acts);
                }
                f_a.reset();
                // Fresh Star B must match reference exactly!
                SimConfig c_b = c_star;
                c_b.duration_s = 0.4;
                c_b.orbit.altitude_km = 560.0;
                CorridorFluidSim f_b(c_b, cells18, tr_270, {}, std::nullopt, std::nullopt, cc_l, 1.0);
                std::vector<CorridorPath> post_paths;
                for (int k = 0; k < 6; ++k) {
                    auto b = f_b.run_until_corridor_epoch(false);
                    if (b.done) break;
                    if (b.num_flows > 0) post_paths = b.candidate_paths[0];
                    std::vector<CorridorSelection> acts;
                    for (unsigned i = 0; i < b.num_flows; ++i)
                        acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
                    f_b.install_corridor_actions(b.epoch, acts);
                }
                check(post_paths == fresh_star_paths, "111-A2: evicted Delta must not contaminate Star B");
            }
        }

        // 8f. BLOCKER 111-B2: Zero-hop packet at 599ms with 0.13 source scale MUST NOT deliver past 600ms horizon!
        {
            std::vector<GroundPoint> near_cells{{0.0, 0.0}, {0.0, 1.0}};
            std::vector<PacketArrival> tr_599{{0.599, CellId{0}, CellId{1}, 12000, FlowId{1}}};
            std::vector<OutageEvent> out_13{{OutageKind::gsl, 0, 0.0, 0.6, 0.13}};
            CorridorFluidSim f599(fluid_ring_cfg(0.6), near_cells, tr_599, out_13, std::nullopt, std::nullopt, cc_c0, 1.0);
            f599.run_until(0.6);
            const auto s599 = f599.finalize();
            check(s599.steady_delivered_packets == 0, "111-B2: packet completing at 600.04ms must NOT deliver before 600ms horizon");
            check(s599.steady_in_system_packets == 1 && s599.conservation_residual == 0, "111-B2: in-system conservation");

            // Fractional horizon 0.0501s MUST still emit the 50ms decision epoch!
            std::vector<PacketArrival> tr_01{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};
            CorridorFluidSim f501(fluid_ring_cfg(0.0501), near_cells, tr_01, {}, std::nullopt, std::nullopt, cc_l, 1.0);
            auto b501 = f501.run_until_corridor_epoch(false);
            check(!b501.done && std::abs(b501.time_s - 0.05) < 1e-9, "111-B2: duration=0.0501s must emit 50ms epoch");
        }

        // 8g. BLOCKER 111-C2: Same-flow 2-packet burst at scale=0.0003 MUST release 1 completed packet (not strand both)!
        {
            std::vector<PacketArrival> tr_sf{
                {0.01, CellId{0}, CellId{1}, 12000, FlowId{7}},
                {0.01, CellId{0}, CellId{1}, 12000, FlowId{7}},
            };
            std::vector<OutageEvent> out_sf{{OutageKind::gsl, 0, 0.0, 0.6, 0.0003}};
            CorridorFluidSim fsf(fluid_ring_cfg(0.6), cells, tr_sf, out_sf, std::nullopt, std::nullopt, cc_c0, 1.0);
            fsf.run_until(0.6);
            const auto ssf = fsf.finalize();
            check(ssf.steady_delivered_packets == 1 && ssf.steady_in_system_packets == 1 && ssf.conservation_residual == 0,
                  "111-C2: same-flow slow uplink burst must serialize packet-by-packet");
        }

        // 8h. BLOCKER 111-C3: Unattenuated (1.0) vs attenuated (0.999) uplink buffer admission MUST match Kernel (3/10)!
        {
            SimConfig c_buf = fluid_ring_cfg(0.6);
            c_buf.links[1].buffer_bits = 25000;
            std::vector<PacketArrival> tr_10;
            for (int i = 0; i < 10; ++i) tr_10.push_back({0.01, CellId{0}, CellId{1}, 12000, FlowId{7}});
            CorridorFluidSim f100(c_buf, cells, tr_10, {}, std::nullopt, std::nullopt, cc_c0, 1.0);
            f100.run_until(0.6);
            const auto s100 = f100.finalize();
            std::vector<OutageEvent> out_999{{OutageKind::gsl, 0, 0.0, 0.6, 0.999}};
            CorridorFluidSim f999(c_buf, cells, tr_10, out_999, std::nullopt, std::nullopt, cc_c0, 1.0);
            f999.run_until(0.6);
            const auto s999 = f999.finalize();
            check(s100.steady_delivered_packets == 3 && s100.steady_access_drops == 7,
                  "111-C3: scale=1.0 must enforce in_service + 25kb waiting buffer -> 3 delivered");
            check(s999.steady_delivered_packets == 3 && s999.steady_access_drops == 7,
                  "111-C3: scale=0.999 must match scale=1.0 -> 3 delivered");
        }

        // 8i. Zero-hop 6-packet burst at 599ms and 595ms: same-flow MUST match distinct-flow AND Kernel timing!
        {
            std::vector<GroundPoint> near_cells{{0.0, 0.0}, {0.0, 1.0}};
            std::vector<PacketArrival> same_599, diff_599, same_595, diff_595;
            for (unsigned i = 0; i < 6; ++i) {
                same_599.push_back({0.599, CellId{0}, CellId{1}, 12000, FlowId{1}});
                diff_599.push_back({0.599, CellId{0}, CellId{1}, 12000, FlowId{1 + i}});
                same_595.push_back({0.595, CellId{0}, CellId{1}, 12000, FlowId{1}});
                diff_595.push_back({0.595, CellId{0}, CellId{1}, 12000, FlowId{1 + i}});
            }
            CorridorFluidSim f_s599(fluid_ring_cfg(0.6), near_cells, same_599, {}, std::nullopt, std::nullopt, cc_c0, 1.0);
            CorridorFluidSim f_d599(fluid_ring_cfg(0.6), near_cells, diff_599, {}, std::nullopt, std::nullopt, cc_c0, 1.0);
            f_s599.run_until(0.6); f_d599.run_until(0.6);
            const auto ss599 = f_s599.finalize();
            const auto sd599 = f_d599.finalize();
            check(ss599.steady_delivered_packets == 0 && sd599.steady_delivered_packets == 0,
                  "8i: 599ms zero-hop burst must deliver 0/6 matching Kernel GSL propagation");
            check(ss599.conservation_residual == 0 && sd599.conservation_residual == 0, "8i: exact conservation");

            CorridorFluidSim f_s595(fluid_ring_cfg(0.6), near_cells, same_595, {}, std::nullopt, std::nullopt, cc_c0, 1.0);
            CorridorFluidSim f_d595(fluid_ring_cfg(0.6), near_cells, diff_595, {}, std::nullopt, std::nullopt, cc_c0, 1.0);
            f_s595.run_until(0.6); f_d595.run_until(0.6);
            const auto ss595 = f_s595.finalize();
            const auto sd595 = f_d595.finalize();
            check(ss595.steady_delivered_packets == sd595.steady_delivered_packets && ss595.steady_delivered_packets == 6,
                  "8i: 595ms zero-hop burst same-flow must match distinct-flow (6/6)");
        }
    }

    // 9. Stage 1B v2 (PR #115): branch_identity, branch_mutation, partition, edge_ledger.
    {
        auto cc_v2 = std::make_shared<CorridorConfig>();
        cc_v2->policy = "learned";
        cc_v2->k = 4;
        cc_v2->min_dwell_s = 0.0;
        cc_v2->actor_v2 = true;
        cc_v2->fluid_failure_ads = true;

        std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}, {0.0, 1.0}};
        std::vector<PacketArrival> tr;
        // Mix warmup (<0.2s) and steady (>=0.2s), zero-hop (0->2), long-haul (0->1),
        // idle gap (>0.25s), uplink burst, and final sub-tick late arrival (0.9999s).
        for (int i = 0; i < 38; ++i) {
            const double t = 0.01 + 0.025 * i;
            if (t > 0.35 && t < 0.65) continue; // >0.25s idle restart gap
            tr.push_back({t, CellId{0}, CellId{1}, 12000, FlowId{1}});
            tr.push_back({t + 0.0005, CellId{0}, CellId{1}, 12000, FlowId{2}});
        }
        // Uplink burst to trigger uplink tail-drop + zero-hop flow.
        for (int i = 0; i < 8; ++i) {
            tr.push_back({0.21, CellId{0}, CellId{2}, 12000, FlowId{3}});
        }
        for (unsigned flow : {1U, 2U})
            tr.push_back({0.218, CellId{0}, CellId{1}, 12000, FlowId{flow}});
        tr.push_back({0.9999, CellId{0}, CellId{1}, 12000, FlowId{1}}); // late final sub-tick

        SimConfig cfg_v2 = fluid_ring_cfg(1.0);
        cfg_v2.warmup_s = 0.2;
        cfg_v2.links[0].constant_bps = 5e6; // splitting flows changes serialization
        cfg_v2.links[0].buffer_bits = 40000; // induce ISL tail drops
        cfg_v2.links[1].buffer_bits = 36000; // induce uplink tail drops
        std::vector<OutageEvent> outs{
            {OutageKind::isl, 0, 0.25, 0.30, 0.0},   // exact half-window outage + detach
            {OutageKind::node, 2, 0.70, 0.80, 0.0},  // repair/drop event
        };

        // 9a. branch_identity & branch_mutation
        {
            auto parent = std::make_unique<CorridorFluidSim>(
                cfg_v2, cells, tr, outs, std::nullopt, std::nullopt, cc_v2, 1.0);
            // Pre-observation clone must fail loudly.
            bool threw_pre = false;
            try { auto bad = parent->clone(); (void)bad; } catch (const std::logic_error&) { threw_pre = true; }
            check(threw_pre, "branch_mutation: pre-observation clone must throw");

            parent->enable_attribution();
            CorridorEpochBatch root_b;
            for (int ep = 0; ep < 4; ++ep) {
                auto b = parent->run_until_corridor_epoch(true);
                (void)parent->take_attribution();
                if (b.done) break;
                if (ep == 3) {
                    root_b = b;
                    break;
                }
                std::vector<CorridorSelection> acts;
                for (unsigned i = 0; i < b.num_flows; ++i) {
                    unsigned chosen = 0;
                    for (unsigned s = 0; s < b.max_slots; ++s) {
                        if (b.valid[i * b.max_slots + s]) { chosen = s; break; }
                    }
                    acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], chosen});
                }
                parent->install_corridor_actions(b.epoch, acts);
            }
            check(!root_b.done && root_b.num_flows > 0, "branch_identity: expected active flows at fork epoch");

            // Invalid selection must leave pending batch & state intact.
            bool threw_inv = false;
            try {
                std::vector<CorridorSelection> bad_acts;
                for (unsigned i = 0; i < root_b.num_flows; ++i) {
                    bad_acts.push_back({root_b.flow_keys[i][0], root_b.flow_keys[i][1], root_b.flow_keys[i][2], root_b.flow_keys[i][3], 999U});
                }
                parent->install_corridor_actions(root_b.epoch, bad_acts);
            } catch (const std::invalid_argument&) {
                threw_inv = true;
            }
            check(threw_inv, "branch_mutation: invalid selection must throw without mutating pending batch");

            auto fork = std::async(std::launch::async, [&] { return parent->clone(true); });
            auto stripped = parent->clone(false);
            CorridorFluidSim clone_same = fork.get();
            CorridorFluidSim clone_alt = parent->clone();

            auto run_to_end = [](CorridorFluidSim& sim, const CorridorEpochBatch& first_b, bool alt_first, bool attributed) {
                auto pick = [&](const CorridorEpochBatch& b, bool pick_alt) {
                    std::vector<CorridorSelection> acts;
                    for (unsigned i = 0; i < b.num_flows; ++i) {
                        unsigned chosen = 0;
                        bool found = false;
                        for (unsigned s = 0; s < b.max_slots; ++s) {
                            if (b.valid[i * b.max_slots + s]) {
                                chosen = s;
                                if (!found) {
                                    found = true;
                                    if (!pick_alt || i != 0) break;
                                } else if (pick_alt) {
                                    break;
                                }
                            }
                        }
                        acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], chosen});
                    }
                    return acts;
                };
                sim.install_corridor_actions(first_b.epoch, pick(first_b, alt_first));
                while (true) {
                    auto b = sim.run_until_corridor_epoch(true);
                    if (attributed) (void)sim.take_attribution();
                    if (b.done) {
                        const auto summary = sim.finalize();
                        check(b.critic.prefix_steady_emitted == summary.steady_emitted_packets &&
                              b.critic.prefix_steady_delivered == summary.steady_delivered_packets &&
                              std::abs(b.critic.prefix_steady_w1_s - summary.tail1pct_mean_delay_s) < 1e-12,
                              "terminal causal prefix agrees with physical summary");
                        return summary;
                    }
                    sim.install_corridor_actions(b.epoch, pick(b, false));
                }
            };

            const auto s_parent = run_to_end(*parent, root_b, false, true);
            // Finalized clone must throw.
            bool threw_fin = false;
            try { auto bad = parent->clone(); (void)bad; } catch (const std::logic_error&) { threw_fin = true; }
            check(threw_fin, "branch_mutation: finalized clone must throw");

            const auto r_parent = parent->reconciliation();
            // Destroy parent BEFORE consuming clones (verifies shared world lifetime!).
            parent.reset();

            const auto s_alt = run_to_end(clone_alt, root_b, true, false);
            const auto s_same = run_to_end(clone_same, root_b, false, true);
            const auto r_same = clone_same.reconciliation();
            check(s_parent == s_same && s_same == run_to_end(stripped, root_b, false, false),
                  "retained and stripped clones must preserve every summary field");
            check(s_alt.steady_delivered_packets != s_same.steady_delivered_packets ||
                  s_alt.mean_delay_s != s_same.mean_delay_s || s_alt.mean_hops != s_same.mean_hops,
                  "alternate path must change physical outcomes");

            check(s_parent.steady_delivered_packets == s_same.steady_delivered_packets &&
                  s_parent.steady_isl_queue_drops == s_same.steady_isl_queue_drops &&
                  s_parent.steady_repair_drops == s_same.steady_repair_drops &&
                  s_parent.steady_access_drops == s_same.steady_access_drops &&
                  s_parent.steady_in_system_packets == s_same.steady_in_system_packets &&
                  s_parent.corridor_switches == s_same.corridor_switches &&
                  s_parent.conservation_residual == 0 && s_same.conservation_residual == 0 &&
                  std::abs(s_parent.mean_delay_s - s_same.mean_delay_s) <= 1e-12 &&
                  std::abs(s_parent.tail1pct_mean_delay_s - s_same.tail1pct_mean_delay_s) <= 1e-12,
                  "branch_identity: cloned simulator with identical actions must match parent exactly");
            check(r_parent.decision_totals.size() == r_same.decision_totals.size() &&
                  r_parent.steady_reordered_packets == r_same.steady_reordered_packets &&
                  std::abs(r_parent.steady_delay_sum_s - r_same.steady_delay_sum_s) <= 1e-12,
                  "branch_identity: reconciliation must match exactly after parent destroyed");

            // 9b. partition: exact per-row conservation & steady reconciliation
            std::uint64_t sum_em = 0, sum_dl = 0, sum_id = 0, sum_rd = 0, sum_ad = 0, sum_un = 0, sum_ro = 0;
            double sum_dly = 0.0;
            for (const auto& row : r_same.decision_totals) {
                const std::uint64_t acc = row.delivered_pkts + row.isl_dropped_pkts + row.repair_dropped_pkts
                                        + row.access_dropped_pkts + row.unresolved_pkts;
                check(row.emitted_pkts == acc, "partition: per-row exact conservation E = D+I+R+A+U");
                check(row.reordered_pkts <= row.delivered_pkts, "partition: 0 <= reordered <= delivered");
                if (row.steady) {
                    sum_em += row.emitted_pkts;
                    sum_dl += row.delivered_pkts;
                    sum_id += row.isl_dropped_pkts;
                    sum_rd += row.repair_dropped_pkts;
                    sum_ad += row.access_dropped_pkts;
                    sum_un += row.unresolved_pkts;
                    sum_ro += row.reordered_pkts;
                    sum_dly += row.delay_sum_s;
                }
            }
            check(r_same.conservation_residual == 0, "partition: conservation_residual == 0");
            check(sum_em == r_same.steady_emitted_packets, "partition: steady emitted exact match");
            check(sum_dl == r_same.steady_delivered_packets, "partition: steady delivered exact match");
            check(sum_id == r_same.steady_isl_queue_drops, "partition: steady isl drops exact match");
            check(sum_rd == r_same.steady_repair_drops, "partition: steady repair drops exact match");
            check(sum_ad == r_same.steady_access_drops, "partition: steady access drops exact match");
            check(sum_un == r_same.steady_in_system_packets, "partition: steady unresolved exact match");
            check(sum_ro == r_same.steady_reordered_packets, "partition: steady reordered exact match");
            check(std::abs(sum_dly - r_same.steady_delay_sum_s) <= 1e-9 + 1e-11 * std::abs(r_same.steady_delay_sum_s),
                  "partition: steady delay sum exact match");
        }

        {
            CorridorFluidSim plain(cfg_v2, cells, tr, outs, {}, {}, cc_v2);
            CorridorFluidSim recorded(cfg_v2, cells, tr, outs, {}, {}, cc_v2);
            recorded.enable_attribution();
            bool early = false;
            try { (void)recorded.finalize(); } catch (const std::logic_error&) { early = true; }
            check(early, "premature finalize rejected");
            auto key = [](const DecisionFate& f) {
                return std::tuple{f.epoch, f.flow_key, f.path_hash, f.install_version, f.kind, f.steady};
            };
            using Counts = std::array<std::uint64_t, 7>;
            auto counts = [](const DecisionFate& f) -> Counts {
                return {f.emitted_pkts, f.delivered_pkts, f.isl_dropped_pkts, f.repair_dropped_pkts,
                        f.access_dropped_pkts, f.unresolved_pkts, f.reordered_pkts};
            };
            std::map<decltype(key(DecisionFate{})), Counts> stream;
            for (;;) {
                const auto a = plain.run_until_corridor_epoch(true);
                const auto b = recorded.run_until_corridor_epoch(true);
                check(a.valid == b.valid && a.critic.prefix_steady_w1_s == b.critic.prefix_steady_w1_s,
                      "attribution does not affect observations");
                if (b.epoch == 7 && !b.done) {
                    check(b.critic.prefix_steady_delivered > 0, "nonempty delay prefix before fork");
                    auto fork = std::async(std::launch::async, [&] { return recorded.clone(); });
                    auto retained = recorded.clone(true);
                    auto stripped = fork.get();
                    check(retained.take_attribution().window_end_s == b.time_s, "clone owns pending window");
                    check(stripped.now() == retained.now(), "concurrent clone boundary");
                }
                if (!b.done) {
                    std::vector<CorridorSelection> acts;
                    for (unsigned i = 0; i < b.num_flows; ++i) {
                        const auto& k = b.flow_keys[i];
                        unsigned slot = 0;
                        while (!b.valid[i * b.max_slots + slot]) ++slot;
                        acts.push_back({k[0], k[1], k[2], k[3], slot});
                    }
                    plain.install_corridor_actions(a.epoch, acts);
                    recorded.install_corridor_actions(b.epoch, acts);
                    bool blocked = false;
                    try { (void)recorded.run_until_corridor_epoch(); }
                    catch (const std::logic_error&) { blocked = true; }
                    check(blocked, "cannot overwrite undrained chunk");
                }
                for (const auto& row : recorded.take_attribution().decision_deltas) {
                    auto& dst = stream[key(row)];
                    auto src = counts(row);
                    for (unsigned i = 0; i < src.size(); ++i) dst[i] += src[i];
                }
                if (b.done) break;
            }
            const auto expected = plain.finalize();
            check(expected == recorded.finalize() && expected == recorded.finalize(), "attribution parity");
            const auto rec = recorded.reconciliation();
            check(rec.decision_totals.size() == stream.size(), "stream key coverage");
            for (const auto& row : rec.decision_totals)
                check(stream.at(key(row)) == counts(row), "no terminal drift");
            check(recorded.take_attribution().decision_deltas.empty(), "no post-flush deltas");

            auto observed = std::make_shared<CorridorConfig>(*cc_v2);
            observed->receipt_observer = [](CorridorReceipt) {};
            CorridorFluidSim external(cfg_v2, cells, tr, outs, {}, {}, observed);
            (void)external.run_until_corridor_epoch();
            bool rejected = false;
            try { (void)external.clone(); } catch (const std::logic_error&) { rejected = true; }
            check(rejected, "external observer cannot alias a branch");
        }

        // 9c. edge_ledger: offered == admitted + dropped, queue balance, overflow_ms == 1.0, half-window outage
        {
            SimConfig cfg_e = fluid_ring_cfg(0.15);
            cfg_e.control.enabled = false; // zero control debit for exact nominal rate check
            cfg_e.links[0].constant_bps = 10e6; // 10 Mbps -> 10,000 bits/ms
            cfg_e.links[0].buffer_bits = 26000; // fits 2 packets of 12,320 wire bits, drops rest in 1 tick
            std::vector<GroundPoint> ec{{0.0, 0.0}, {0.0, 180.0}};
            std::vector<PacketArrival> etr;
            for (int i = 0; i < 6; ++i) {
                etr.push_back({0.01, CellId{0}, CellId{1}, 12000, FlowId{1 + static_cast<unsigned>(i)}});
            }
            // Outage on edge 0 for exact half of window [0.05, 0.10): [0.075, 0.100)
            std::vector<OutageEvent> eout{{OutageKind::isl, 0, 0.075, 0.100, 0.0}};
            auto cc_e = std::make_shared<CorridorConfig>();
            cc_e->policy = "learned";
            cc_e->k = 2;
            cc_e->actor_v2 = true;
            CorridorFluidSim fe(cfg_e, ec, etr, eout, std::nullopt, std::nullopt, cc_e, 1.0);
            fe.enable_attribution();

            bool saw_overflow = false;
            bool saw_half_cap = false;
            while (true) {
                auto b = fe.run_until_corridor_epoch(true);
                const auto chunk = fe.take_attribution();
                for (const auto& ef : chunk.edge_windows) {
                    const double offer_err = std::abs(ef.offered_bits - (ef.admitted_bits + ef.dropped_bits));
                    check(offer_err <= 1e-6 + 1e-12 * ef.offered_bits, "edge_ledger: offered == admitted + dropped");
                    const double q_rhs = ef.open_queue_bits + ef.admitted_bits - ef.served_bits - ef.detached_bits;
                    const double q_err = std::abs(ef.close_queue_bits - q_rhs);
                    check(q_err <= 1e-6 + 1e-12 * (ef.open_queue_bits + ef.admitted_bits),
                          "edge_ledger: Qclose == Qopen + admitted - served - detached");
                    if (ef.dropped_bits > 0.0) {
                        saw_overflow = true;
                        check(std::abs(ef.overflow_ms - 1.0) <= 1e-9, "exactly one overflow tick");
                    }
                    if (chunk.window_epoch == 1U && ef.u == 0U && ef.v == 1U) {
                        // Half of [0.05, 0.10) has 0 capacity -> eff_cap == 0.5 * 10 Mbps!
                        if (std::abs(ef.eff_cap_bps - 5e6) <= 1e-6) saw_half_cap = true;
                    }
                }
                if (b.done) break;
                std::vector<CorridorSelection> acts;
                for (unsigned i = 0; i < b.num_flows; ++i) {
                    acts.push_back({b.flow_keys[i][0], b.flow_keys[i][1], b.flow_keys[i][2], b.flow_keys[i][3], 0});
                }
                fe.install_corridor_actions(b.epoch, acts);
            }
            (void)fe.finalize();
            check(saw_overflow, "edge_ledger: expected at least one ISL overflow window");
            check(saw_half_cap, "edge_ledger: expected exact half-window zero-capacity eff_cap_bps");
        }
    }

    return 0;
}
