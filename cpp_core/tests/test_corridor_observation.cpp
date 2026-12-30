#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/corridor_fluid.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

using namespace leo_core;

static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static SimConfig base_ring_cfg(double duration_s = 0.6) {
    SimConfig c{};
    c.duration_s = duration_s;
    c.warmup_s = 0.0;
    c.seed = 7;
    c.max_hops = 64;
    c.packet_pool_capacity = 128;
    c.orbit.satellites = 6;
    c.orbit.planes = 1;
    c.orbit.inclination_deg = 0.0;
    c.orbit.geometry_loss = false;
    c.orbit.min_elevation_deg = 0.0;
    c.orbit.max_isl_intra_km = 20000.0;
    c.orbit.max_isl_inter_km = 20000.0;
    for (auto& link : c.links) {
        link.constant_bps = 100e6;
        link.buffer_bits = 1'000'000;
    }
    c.control.enabled = true;
    c.control.interval_s = 0.05;
    c.control.ttl_s = 0.5;
    c.control.vis_k = 2;
    c.control.enable_ddv = true;
    c.control.local_telemetry_mode = LocalTelemetryMode::snapshot;
    return c;
}

static void causal_features() {
    auto c = base_ring_cfg(.8);
    c.control.enabled = false;
    c.control.enable_ddv = false;
    c.control.local_telemetry_mode = LocalTelemetryMode::live;
    auto cfg = std::make_shared<CorridorConfig>();
    cfg->policy = "learned";
    cfg->actor_v2 = true;
    const std::vector<GroundPoint> cells{{0,0},{0,180}};
    const PacketArrival a{.01,{0},{1},12000,{7}};
    auto prefix = [&](Time start, bool extra) {
        std::vector<PacketArrival> trace{a};
        if (extra) trace.push_back({.2,{0},{1},12000,{8}});
        const std::vector<OutageEvent> outages{{OutageKind::node,2,start,.7,0}};
        Kernel k(c,cells,trace,outages,RoutingKind::wide_corridor,{},nullptr,nullptr,{},{},cfg);
        return k.run_until_corridor_epoch();
    };
    const auto b = prefix(.6,false);
    for (auto other : {prefix(.2,true), prefix(0,true)}) {
        check(b.num_flows == 1 && b.valid == other.valid && b.flow_x == other.flow_x &&
              b.path_x == other.path_x && b.actor->path_extra_x == other.actor->path_extra_x &&
              b.actor->flow_extra_x == other.actor->flow_extra_x &&
              b.actor->candidate_path_hashes == other.actor->candidate_path_hashes &&
              b.actor->reason == other.actor->reason, "identical causal prefix and hidden failure");
    }
    check(!legal_from_ingress({0}, true, {}) && legal_from_ingress({0}, false, {}), "exit alarm");
    Geometry geometry(c.orbit);
    Topology topology(c.orbit);
    auto probe = [&](bool repaired, bool timeout, bool blocked) {
        CorridorForwarding fw(c,geometry,topology,cells,cfg);
        check(fw.enter({0},0,a,.01), "provisional install");
        fw.admitted({0},a,.01);
        auto& packet = fw.packets[0];
        packet.mark_wait(.01);
        if (repaired) packet.wire[CorridorPacketState::flags] |= CorridorPacketState::repaired;
        if (timeout) {
            check(fw.enter({1},0,a,.55), "idle restart");
        } else {
            fw.receive(CorridorFeedback::reply(topology, packet, .02), 0, .03);
        }
        return fw.begin_learned_epoch(timeout ? .6 : .05, [&](unsigned, unsigned) {
            CorridorLocal local;
            if (blocked) local.failed = {{0,1},{0,5}};
            return local;
        });
    };
    auto good = probe(false,false,false);
    check((good.actor->reason[0]&1) && std::abs(good.actor->path_extra_x[0]-.1) < 1e-6 &&
          good.actor->path_extra_x[1] == 1, "causal localized wait");
    auto repaired = probe(true,false,false);
    check((repaired.actor->reason[0]&9) == 8 && repaired.actor->path_extra_x[4] > 0 &&
          repaired.actor->path_extra_x[3] == 0, "repaired evidence unlocks keep");
    auto expired = probe(false,true,false);
    check(expired.actor->episode_generation[0] == 2 && expired.actor->path_extra_x[4] == .5f &&
          expired.valid[0] && !(expired.actor->reason[0]&4), "timeout is not a failed edge");
    auto fallback = probe(false,false,true);
    check((fallback.actor->reason[0]&7) == 6 && fallback.valid[0], "all-invalid fallback");
}

static void public_geometry() {
    auto c = base_ring_cfg();
    c.orbit.inclination_deg = 53.;
    const std::vector<GroundPoint> cells{{0,0},{0,180}};
    const std::vector<PacketArrival> trace{{.01,{0},{1},12000,{7}}};
    const auto cfg = std::make_shared<CorridorConfig>();
    cfg->policy = "learned";
    cfg->min_dwell_s = 0;
    auto epoch = [&](bool fluid) {
        if (fluid) {
            CorridorFluidSim sim(c, cells, trace, {}, {}, {}, cfg);
            return sim.run_until_corridor_epoch();
        }
        Kernel sim(c, cells, trace, {}, RoutingKind::wide_corridor, {},
                   nullptr, nullptr, {}, {}, cfg);
        return sim.run_until_corridor_epoch();
    };
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size()*sizeof(float));
    };
    for (bool fluid : {false, true}) {
        cfg->actor_v2 = false;
        const auto legacy = epoch(fluid);
        c.control.corridor_geo_v3 = false;
        cfg->actor_v2 = true;
        const auto v2 = epoch(fluid);
        check(!legacy.actor && !v2.actor->spatial && legacy.num_flows == 1 &&
              same(legacy.flow_x, v2.flow_x) && same(legacy.path_x, v2.path_x) &&
              legacy.valid == v2.valid && legacy.candidate_paths == v2.candidate_paths,
              "disabled geometry preserves legacy observation bits");
    }
    c.control.corridor_geo_v3 = true;
    const auto packet = epoch(false), fluid = epoch(true);
    const auto& k = packet.actor->spatial.value();
    const auto& f = fluid.actor->spatial.value();
    check(packet.candidate_paths == fluid.candidate_paths && packet.valid == fluid.valid &&
          packet.num_flows == 1 && packet.candidate_paths[0].size() > 1 &&
          same(k.geo_flow_x, f.geo_flow_x) && same(k.geo_path_x, f.geo_path_x),
          "packet/fluid geometry parity");
    check(k.geo_flow_x.size() == 6 && k.geo_path_x.size() == 6*packet.max_slots &&
          k.geo_flow_x[0] > 0 && k.geo_flow_x[2] > 0, "current epoch positions");
    for (float x : k.geo_flow_x) check(std::isfinite(x), "finite flow");
    for (float x : k.geo_path_x) check(std::isfinite(x), "finite path");
    c.seed = 123;
    for (bool use_fluid : {false, true}) {
        const auto other = epoch(use_fluid);
        check(other.candidate_paths == packet.candidate_paths, "seed-independent candidates");
        for (unsigned j = 31; j < packet.path_x.size(); j += corridor_path_features)
            check(other.path_x[j] == packet.path_x[j], "seed-independent role");
    }

    // Two opposite detours, an illegal path, padding, antipodes and bad norms.
    CorridorEpochBatch b;
    b.num_flows = 4;
    b.max_slots = 4;
    b.candidate_paths = {{{0,2,1},{0,3,1},{0,1}}, {{0,4,5},{0,5}}, {{6,1}}, {{0,7}}};
    b.valid = {1,1,0,0, 1,1,0,0, 1,0,0,0, 1,0,0,0};
    init_actor(b, true);
    const std::vector<Vec3> eci{{2,0,0},{0,3,0},{0,0,1},{0,0,-1},{0,1,0},
                                {-1,0,0},{0,0,0},{NAN,INFINITY,0}};
    append_corridor_geometry(b, eci);
    const auto& geo = b.actor->spatial.value();
    const auto& x = geo.geo_path_x;
    const double z = 1./std::sqrt(3.);
    check(geo.geo_flow_x[3] == 1 && geo.geo_flow_x[4] == 1 &&
          std::abs(x[0]-z) < 1e-6 && x[1] == x[0] && std::abs(x[2]) < 1e-6 && x[3] == 1 &&
          x[4] == x[0] && x[5] == 0 && x[10] == -x[4] && std::abs(x[11]-z) < 1e-6,
          "normalized midpoint, signed side and reference separation");
    check(x[26] == 1 && std::abs(x[27]) < 1e-6 && x[28] == 0, "antipodal chord and cross");
    for (unsigned i = 0; i < x.size(); ++i)
        if ((i >= 12 && i < 24) || i >= 30) check(x[i] == 0, "invalid or degenerate geometry");
    for (unsigned i = 12; i < geo.geo_flow_x.size(); ++i)
        check(geo.geo_flow_x[i] == 0, "invalid endpoint");

    // Flipping batch.valid on slot 0 must NOT alter geo_flow_x or still-valid slot 1 geometry.
    const auto flow_before = geo.geo_flow_x;
    const auto path_before = geo.geo_path_x;
    b.valid[0] = 0;
    b.valid[2] = 1;
    init_actor(b, true);
    append_corridor_geometry(b, eci);
    const auto& masked_flow = b.actor->spatial->geo_flow_x;
    const auto& masked = b.actor->spatial->geo_path_x;
    check(masked_flow == flow_before, "geo_flow_x invariant to batch.valid mask");
    for (unsigned j = 0; j < 6; ++j) {
        check(masked[j] == 0, "masked slot zeroed");
        check(masked[6 + j] == path_before[6 + j], "valid slot geometry invariant to sibling mask");
    }
    check(masked[17] > 0, "unmasked slot 2 retains separation from fixed HSP reference");
}

int main() {
    public_geometry();
    causal_features();
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}, {0.0, 120.0}};
    std::vector<PacketArrival> trace;
    for (unsigned i = 0; i < 20; ++i) {
        trace.push_back({0.01 + 0.025 * i, CellId{0}, CellId{1}, 12000, FlowId{7}});
    }

    // 1. Verify learned epoch stepping, dwell-time pre-sampling mask, and atomic install.
    {
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->feedback_enabled = true;
        cc->repair_enabled = true;
        cc->min_dwell_s = 0.2;

        Kernel sim(base_ring_cfg(0.55), cells, trace, {}, RoutingKind::wide_corridor, {},
                   nullptr, nullptr, std::nullopt, std::nullopt, cc);

        // Calling run_until directly on learned mode must fail fast.
        bool rejected_run_until = false;
        try {
            sim.run_until(0.1);
        } catch (const std::logic_error&) {
            rejected_run_until = true;
        }
        check(rejected_run_until, "run_until must reject policy=learned");

        // Fresh kernel for clean epoch stepping (duration 0.70s leaves >200ms drain margin after 0.485s).
        Kernel sim2(base_ring_cfg(0.70), cells, trace, {}, RoutingKind::wide_corridor, {},
                    nullptr, nullptr, std::nullopt, std::nullopt, cc);
        unsigned epochs = 0;
        bool saw_dwell_lock = false;
        bool saw_dwell_unlock = false;
        while (true) {
            auto batch = sim2.run_until_corridor_epoch(/*include_critic=*/true);
            if (batch.done) break;
            ++epochs;
            std::vector<CorridorSelection> actions;
            actions.reserve(batch.num_flows);
            for (unsigned f = 0; f < batch.num_flows; ++f) {
                for (unsigned j = 0; j < corridor_flow_features; ++j) {
                    const float v = batch.flow_x[f * corridor_flow_features + j];
                    check(std::isfinite(v) && v >= -4.0f && v <= 4.0f, "flow_x finite and bounded");
                }
                unsigned valid_cnt = 0;
                unsigned pick = 0;
                for (unsigned s = 0; s < batch.max_slots; ++s) {
                    if (batch.valid[f * batch.max_slots + s]) {
                        ++valid_cnt;
                        pick = s;
                    }
                    for (unsigned j = 0; j < corridor_path_features; ++j) {
                        const float v = batch.path_x[(f * batch.max_slots + s) * corridor_path_features + j];
                        check(std::isfinite(v) && v >= -4.0f && v <= 4.0f, "path_x finite and bounded");
                    }
                }
                check(valid_cnt >= 1, "at least one valid slot");
                if (batch.epoch == 1 && batch.keep_slot[f] >= 0) {
                    // Installed at t=0.01s; at t=0.05s dwell=0.04s < 0.2s -> locked to keep_slot.
                    check(valid_cnt == 1 && pick == static_cast<unsigned>(batch.keep_slot[f]),
                          "dwell must lock flow to keep_slot before min_dwell_s");
                    saw_dwell_lock = true;
                }
                if (batch.epoch >= 5 && valid_cnt >= 2) {
                    // At t >= 0.25s dwell >= 0.24s >= 0.2s -> unlocked.
                    saw_dwell_unlock = true;
                }
                actions.push_back({batch.flow_keys[f][0], batch.flow_keys[f][1],
                                   batch.flow_keys[f][2], batch.flow_keys[f][3], pick});
            }
            // Reject epoch mismatch.
            bool rejected_epoch = false;
            try {
                sim2.install_corridor_actions(batch.epoch + 99, actions);
            } catch (const std::invalid_argument&) {
                rejected_epoch = true;
            }
            check(rejected_epoch, "must reject mismatched epoch");
            sim2.install_corridor_actions(batch.epoch, actions);
        }
        check(epochs == 13, "0.70s at 50ms cadence must produce 13 decision epochs strictly before horizon");
        check(saw_dwell_lock && saw_dwell_unlock, "must observe both dwell lock and unlock");
        const auto summary = sim2.finalize();
        check(summary.steady_delivery_rate > 0.99, "learned ring delivery rate");
        check(summary.corridor && summary.corridor->revisit_packets == 0, "zero revisits");
        check(summary.decisions == 0, "zero per-packet NN decisions");
    }

    // 2. Strict causal isolation: injecting remote traffic on sat 3 (3 hops away, no causal info by t=0.05s)
    //    must leave flow_x and path_x of flow 7 at sat 0 BIT-FOR-BIT IDENTICAL!
    {
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;

        std::vector<PacketArrival> base_trace{{0.01, CellId{0}, CellId{1}, 12000, FlowId{7}}};
        std::vector<PacketArrival> perturbed_trace = base_trace;
        // Inject heavy remote traffic at cell 2 (far side of ring) at t=0.03s -> cannot reach sat 0 by t=0.05s.
        for (unsigned k = 0; k < 20; ++k) {
            perturbed_trace.push_back({0.03 + 0.0005 * k, CellId{2}, CellId{1}, 12000, FlowId{99}});
        }

        Kernel s_base(base_ring_cfg(0.2), cells, base_trace, {}, RoutingKind::wide_corridor, {},
                      nullptr, nullptr, std::nullopt, std::nullopt, cc);
        Kernel s_pert(base_ring_cfg(0.2), cells, perturbed_trace, {}, RoutingKind::wide_corridor, {},
                      nullptr, nullptr, std::nullopt, std::nullopt, cc);

        auto b1 = s_base.run_until_corridor_epoch(false);
        auto b2 = s_pert.run_until_corridor_epoch(false);
        check(b1.num_flows == 1 && b2.num_flows >= 1, "expected flow 7 in epoch 1");
        unsigned f2 = 0;
        bool found = false;
        for (unsigned i = 0; i < b2.num_flows; ++i) {
            if (b2.flow_keys[i][3] == 7) { f2 = i; found = true; break; }
        }
        check(found, "flow 7 present in perturbed run");
        for (unsigned j = 0; j < corridor_flow_features; ++j) {
            check(b1.flow_x[j] == b2.flow_x[f2 * corridor_flow_features + j],
                  "causal isolation violated on flow_x");
        }
        for (unsigned s = 0; s < b1.max_slots; ++s) {
            check(b1.valid[s] == b2.valid[f2 * b2.max_slots + s],
                  "causal isolation violated on valid mask");
            for (unsigned j = 0; j < corridor_path_features; ++j) {
                const float v1 = b1.path_x[s * corridor_path_features + j];
                const float v2 = b2.path_x[(f2 * b2.max_slots + s) * corridor_path_features + j];
                check(v1 == v2, "causal isolation violated on path_x");
            }
        }
    }

    // 3. Outage immediately unlocks dwell mask on affected path.
    {
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 1.0; // Long dwell that would otherwise lock.
        std::vector<OutageEvent> outages{{OutageKind::node, 1, 0.03, 0.5, 0.0}};
        Kernel sim(base_ring_cfg(0.2), cells, trace, outages, RoutingKind::wide_corridor, {},
                   nullptr, nullptr, std::nullopt, std::nullopt, cc);
        auto b = sim.run_until_corridor_epoch(false);
        check(b.num_flows == 1, "expected active flow");
        // Sat 1 went down at t=0.03s -> any path using sat 1 is invalid, dwell unlocks healthy detour!
        unsigned valid_cnt = 0;
        for (unsigned s = 0; s < b.max_slots; ++s) {
            if (b.valid[s]) {
                ++valid_cnt;
                for (unsigned node : b.candidate_paths[0][s]) {
                    check(node != 1, "healthy slot must avoid locally known failed sat 1");
                }
            }
        }
        check(valid_cnt >= 1, "outage must unlock healthy alternative despite long min_dwell_s");
    }

    // 4. Regression P0-1: Empty candidate pools (e.g., max_hops=1 on opposite endpoints) must NOT
    //    expose all-invalid rows or deadlock learned execution.
    {
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;
        SimConfig c = base_ring_cfg(0.2);
        c.max_hops = 1;
        Kernel sim(c, cells, trace, {}, RoutingKind::wide_corridor, {},
                   nullptr, nullptr, std::nullopt, std::nullopt, cc);
        while (true) {
            auto b = sim.run_until_corridor_epoch(false);
            if (b.done) break;
            check(b.num_flows == 0, "unreachable flows must be excluded from actionable batch");
            sim.install_corridor_actions(b.epoch, {});
        }
        const auto s = sim.finalize();
        check(s.steady_delivery_rate == 0.0, "unreachable packets dropped cleanly");
    }

    // 5. Regression P0-2: Atomic action installation (invalid second entry must NOT mutate first flow)
    //    and immediate rejection of run_until() while awaiting learned actions.
    {
        auto cc = std::make_shared<CorridorConfig>();
        cc->policy = "learned";
        cc->k = 4;
        cc->min_dwell_s = 0.0;
        std::vector<PacketArrival> two_flows{
            {0.01, CellId{0}, CellId{1}, 12000, FlowId{1}},
            {0.015, CellId{0}, CellId{1}, 12000, FlowId{2}},
        };
        Kernel sim(base_ring_cfg(0.2), cells, two_flows, {}, RoutingKind::wide_corridor, {},
                   nullptr, nullptr, std::nullopt, std::nullopt, cc);
        auto b = sim.run_until_corridor_epoch(false);
        check(b.num_flows == 2, "expected 2 active flows");
        // run_until(0.09) AND run_until_train_ready() must be rejected immediately WITHOUT advancing time!
        bool rejected_mid = false;
        try {
            sim.run_until(0.09);
        } catch (const std::logic_error&) {
            rejected_mid = true;
        }
        check(rejected_mid, "run_until must be rejected while awaiting learned actions");
        bool rejected_train = false;
        try {
            (void)sim.run_until_train_ready();
        } catch (const std::logic_error&) {
            rejected_train = true;
        }
        check(rejected_train, "run_until_train_ready must be rejected while awaiting learned actions");
        check(std::abs(sim.now() - b.time_s) < 1e-12, "rejected advancement must not advance simulation clock");

        // Submit [1, 99] (second invalid) -> must throw WITHOUT switching flow 0!
        std::vector<CorridorSelection> bad{
            {b.flow_keys[0][0], b.flow_keys[0][1], b.flow_keys[0][2], b.flow_keys[0][3], 1U},
            {b.flow_keys[1][0], b.flow_keys[1][1], b.flow_keys[1][2], b.flow_keys[1][3], 99U},
        };
        bool rejected_bad = false;
        try {
            sim.install_corridor_actions(b.epoch, bad);
        } catch (const std::invalid_argument&) {
            rejected_bad = true;
        }
        check(rejected_bad, "invalid action slot must be rejected");

        // Retry keeping original slot [keep0, keep1] -> must succeed with 0 switches!
        std::vector<CorridorSelection> keep{
            {b.flow_keys[0][0], b.flow_keys[0][1], b.flow_keys[0][2], b.flow_keys[0][3],
             static_cast<unsigned>(std::max(0, b.keep_slot[0]))},
            {b.flow_keys[1][0], b.flow_keys[1][1], b.flow_keys[1][2], b.flow_keys[1][3],
             static_cast<unsigned>(std::max(0, b.keep_slot[1]))},
        };
        sim.install_corridor_actions(b.epoch, keep);
        while (true) {
            auto nb = sim.run_until_corridor_epoch(false);
            if (nb.done) break;
            std::vector<CorridorSelection> acts;
            for (unsigned f = 0; f < nb.num_flows; ++f) {
                unsigned pick = static_cast<unsigned>(std::max(0, nb.keep_slot[f]));
                acts.push_back({nb.flow_keys[f][0], nb.flow_keys[f][1], nb.flow_keys[f][2], nb.flow_keys[f][3], pick});
            }
            sim.install_corridor_actions(nb.epoch, acts);
        }
        const auto s = sim.finalize();
        check(s.corridor && s.corridor->switches == 0, "failed batch must not partially mutate flow 0");
        // Post-finalize install must be rejected cleanly (BLOCKER 110-B).
        bool rejected_post_fin = false;
        try {
            sim.install_corridor_actions(999, {});
        } catch (const std::logic_error&) {
            rejected_post_fin = true;
        }
        check(rejected_post_fin, "install_corridor_actions must reject after finalize");
    }

    return 0;
}
