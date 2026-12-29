#include "leo_core/corridor_fluid.hpp"
#include "leo_core/kernel.hpp"

#include <cmath>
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

int main() {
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
    }

    return 0;
}
