#include "leo_core/corridor_fluid.hpp"
#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/kernel.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace leo_core;
using H = CorridorPacketState;

static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static void add_link(std::vector<Neighbors>& adj, unsigned u, unsigned v) {
    for (unsigned d = 0; d < 4U; ++d) {
        const unsigned od = d ^ 1U;
        if (!adj[u][d] && !adj[v][od]) {
            adj[u][d] = SatId{v};
            adj[v][od] = SatId{u};
            return;
        }
    }
    throw std::runtime_error("no free topology direction");
}

static EphemerisTable static_equatorial_ephemeris(unsigned sats, double radius_km = 8000.0) {
    EphemerisTable eph{1.0, 2, sats, {}};
    eph.ecef_km.reserve(static_cast<std::size_t>(2U) * sats);
    for (unsigned step = 0; step < 2U; ++step) {
        for (unsigned i = 0; i < sats; ++i) {
            const double lon = 2.0 * std::numbers::pi * static_cast<double>(i) / sats;
            eph.ecef_km.push_back({radius_km * std::cos(lon), radius_km * std::sin(lon), 0.0});
        }
    }
    return eph;
}

static SimConfig two_sat_config(double duration_s, double isl_bps, Bits isl_buf_bits,
                                double up_bps = 100e6, double down_bps = 100e6) {
    SimConfig c{};
    c.duration_s = duration_s;
    c.warmup_s = 0.0;
    c.seed = 7;
    c.max_hops = 8;
    c.packet_pool_capacity = 512;
    c.orbit.satellites = 2;
    c.orbit.planes = 1;
    c.orbit.inclination_deg = 0.0;
    c.orbit.geometry_loss = false;
    c.orbit.min_elevation_deg = 0.0;
    c.orbit.max_isl_intra_km = 25000.0;
    c.orbit.max_isl_inter_km = 25000.0;
    c.links[0].constant_bps = isl_bps;
    c.links[0].buffer_bits = isl_buf_bits;
    c.links[1].constant_bps = up_bps;
    c.links[1].buffer_bits = 10'000'000;
    c.links[2].constant_bps = down_bps;
    c.links[2].buffer_bits = 10'000'000;
    c.control.enabled = false;
    return c;
}

static void frr_prefix_conflict_fallback() {
    std::vector<Neighbors> adj(7);
    add_link(adj, 2, 1);
    add_link(adj, 1, 4);
    add_link(adj, 1, 3);
    add_link(adj, 1, 0);
    add_link(adj, 3, 6);
    const Topology topology(adj);

    CorridorGraph g(7);
    auto add_edge = [&](unsigned u, unsigned v, double seconds) {
        g.edges[u].push_back({v, seconds});
        g.edges[v].push_back({u, seconds});
    };
    add_edge(2, 1, 1.0);
    add_edge(1, 4, 0.5);
    add_edge(1, 3, 1.0);
    add_edge(1, 0, 1.0);
    add_edge(3, 6, 1.0);
    g.exits[0] = 0.0;
    g.exits[4] = 0.0;

    CorridorLocal alarm;
    alarm.failed.emplace(1, 3);
    CorridorRepair repair;

    H first;
    first.install(topology, {2, 1, 3});
    first.wire[H::cursor] = 1;
    check(repair.repair(first, topology, g, 1, 0, alarm, 3, 0.0),
          "prefix-conflict setup: first packet repairs");
    const unsigned first_hops = first.get(H::hops, 1);
    const auto first_path = first.reconstruct(topology, first_hops);
    check(first_path == CorridorPath{2, 1, 4}, "first packet caches suffix through node 4");

    H second;
    second.install(topology, {4, 1, 3, 6});
    second.wire[H::cursor] = 1;
    const unsigned repairs_before = second.wire[H::repairs];
    check(repair.repair(second, topology, g, 1, 0, alarm, 3, 0.01),
          "prefix-conflict fallback finds loop-free suffix");
    const unsigned second_hops = second.get(H::hops, 1);
    const auto second_path = second.reconstruct(topology, second_hops);
    check(second_path == CorridorPath{4, 1, 0}, "fallback suffix avoids packet visited prefix");
    check(second.wire[H::repairs] == repairs_before + 1U, "fallback counts one repair");
}

static void fluid_subtick_propagation() {
    constexpr unsigned n = 16;
    std::vector<Neighbors> adj(n);
    for (unsigned i = 0; i + 1U < n; ++i) add_link(adj, i, i + 1U);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(n);
    const double dst_lon = 360.0 * static_cast<double>(n - 1U) / static_cast<double>(n);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, dst_lon}};
    const std::vector<PacketArrival> trace{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};

    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = false;
    cc->min_dwell_s = 0.0;

    SimConfig c{};
    c.duration_s = 0.5;
    c.warmup_s = 0.0;
    c.seed = 7;
    c.max_hops = 64;
    c.packet_pool_capacity = 128;
    c.orbit.satellites = n;
    c.orbit.planes = 1;
    c.orbit.inclination_deg = 0.0;
    c.orbit.geometry_loss = false;
    c.orbit.min_elevation_deg = 30.0;
    c.orbit.max_isl_intra_km = 25000.0;
    c.orbit.max_isl_inter_km = 25000.0;
    for (auto& link : c.links) {
        link.constant_bps = 1e9;
        link.buffer_bits = 10'000'000;
    }
    c.control.enabled = false;

    Kernel kernel(c, cells, trace, {}, RoutingKind::wide_corridor, {}, nullptr, nullptr,
                  eph, topology, cc);
    kernel.run_until(c.duration_s);
    const auto ks = kernel.finalize();
    CorridorFluidSim fluid(c, cells, trace, {}, eph, topology, cc, 1.0);
    fluid.run_until(c.duration_s);
    const auto fs = fluid.finalize();
    check(fs.steady_delivered_packets == 1U && fs.conservation_residual == 0,
          "sub-tick propagation: delivered with conservation");
    check(ks.steady_delivery_rate == 1.0, "sub-tick propagation: kernel delivered");
    check(fs.mean_delay_s > 0.10, "sub-tick propagation: long multi-hop path");
    check(std::abs(fs.mean_delay_s - ks.mean_delay_s) <= 0.002,
          "sub-tick propagation: fluid matches continuous delay within 2ms");
}

static void fluid_shared_downlink_payload_wire() {
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2);
    const std::vector<GroundPoint> cells{{0.0, 180.0}, {0.0, 5.0}, {0.0, -5.0}};
    std::vector<PacketArrival> trace;
    for (unsigned i = 0; i < 10U; ++i) {
        const double t = 0.01 + 0.0005 * i;
        trace.push_back({t, CellId{0}, CellId{1}, 12000, FlowId{1}});
        trace.push_back({t, CellId{0}, CellId{2}, 12000, FlowId{2}});
    }
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = false;
    cc->repair_enabled = true;

    const SimConfig c = two_sat_config(0.6, 1e9, 10'000'000, 1e9, 1e6);
    Kernel kernel(c, cells, trace, {}, RoutingKind::wide_corridor, {}, nullptr, nullptr,
                  eph, topology, cc);
    kernel.run_until(c.duration_s);
    const auto ks = kernel.finalize();
    CorridorFluidSim fluid(c, cells, trace, {}, eph, topology, cc, 1.0);
    fluid.run_until(c.duration_s);
    const auto fs = fluid.finalize();
    check(fs.steady_delivered_packets == 20U && fs.conservation_residual == 0,
          "shared downlink: all packets delivered");
    check(ks.steady_delivery_rate == 1.0, "shared downlink: kernel delivered");
    check(std::abs(fs.mean_delay_s - ks.mean_delay_s) < 0.001,
          "shared downlink: parity for shared per-sat payload queue");
}

static void fluid_probe_admission() {
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    const std::vector<PacketArrival> trace{{0.01, CellId{0}, CellId{1}, 12000, FlowId{1}}};
    const std::vector<OutageEvent> outages{{OutageKind::isl, 0U, 0.0, 0.7, 0.0}};
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = true;
    cc->repair_enabled = true;

    const SimConfig c = two_sat_config(0.7, 1e8, 10'000'000);
    CorridorFluidSim fluid(c, cells, trace, outages, eph, topology, cc, 1.0);
    fluid.run_until(c.duration_s);
    const auto fs = fluid.finalize();
    check(fs.steady_emitted_packets == 1U && fs.steady_repair_drops == 1U,
          "probe admission: hop-0 drop accounted");
    check(fs.conservation_residual == 0, "probe admission: conservation");
    check(fs.corridor_feedback_timeouts == 0,
          "probe admission: dropped first hop registers no phantom probe");
}

static SimConfig ring_cfg(double duration_s = 0.2) {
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
    c.control.enabled = false;
    return c;
}

static CorridorEpochBatch packet_buffer_norm_batch(bool enabled) {
    const SimConfig c = ring_cfg(0.12);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    const Geometry geometry(c.orbit);
    const Topology topology(c.orbit);
    auto cfg = std::make_shared<CorridorConfig>();
    cfg->policy = "learned";
    cfg->actor_v2 = true;
    cfg->k = 4;
    cfg->min_dwell_s = 0.0;
    cfg->feedback_enabled = true;
    cfg->repair_enabled = true;
    cfg->buffer_norm_wait = enabled;
    CorridorForwarding fw(c, geometry, topology, cells, cfg);
    const PacketArrival a{.01, CellId{0}, CellId{1}, 12000, FlowId{7}};
    check(fw.enter({0}, 0, a, .01), "buffer norm packet: enter");
    fw.admitted({0}, a, .01);
    auto& packet = fw.packets[0];
    packet.wire[H::queue_code] = 100U; // 0.01 s = nominal full ISL drain time
    packet.wire[H::bottleneck] = 1U;
    fw.receive(CorridorFeedback::reply(topology, packet, .02), 0, .03);
    return fw.begin_learned_epoch(.05, [](unsigned, unsigned) {
        CorridorLocal local;
        local.waits.fill(.01);
        return local;
    });
}

static void buffer_norm_wait_packet() {
    const auto legacy = packet_buffer_norm_batch(false);
    const auto scaled = packet_buffer_norm_batch(true);
    check(legacy.num_flows == 1U && scaled.num_flows == 1U, "buffer norm packet: active flow");
    check(legacy.max_slots == scaled.max_slots, "buffer norm packet: slot count");
    const std::size_t slots = legacy.candidate_paths[0].size();
    check(slots == scaled.candidate_paths[0].size() && slots <= legacy.max_slots,
          "buffer norm packet: candidate count");
    bool checked = false, checked_feedback = false, checked_extra = false;
    for (std::size_t s = 0; s < slots; ++s) {
        if (legacy.candidate_paths[0][s].size() < 2U) continue;
        const float l15 = legacy.path_x[s * corridor_path_features + 15];
        const float l24 = legacy.path_x[s * corridor_path_features + 24];
        const float s15 = scaled.path_x[s * corridor_path_features + 15];
        const float s24 = scaled.path_x[s * corridor_path_features + 24];
        check(std::abs(l15 - corridor_clip_feature(.01 / .1)) < 1e-6f,
              "buffer norm packet: default px15 / 0.1");
        check(std::abs(s15 - 1.0f) < 1e-5f, "buffer norm packet: normalized px15 ~= 1.0");
        if (l24 > 0.0f) {
            check(std::abs(l24 - corridor_clip_feature(.01 / .1)) < 1e-6f,
                  "buffer norm packet: default px24 / 0.1");
            check(std::abs(s24 - 1.0f) < 1e-5f,
                  "buffer norm packet: normalized px24 ~= 1.0");
            checked_feedback = true;
        }
        const float lx = legacy.actor->path_extra_x[s * 5];
        const float sx = scaled.actor->path_extra_x[s * 5];
        if (lx > 0.0f) {
            check(std::abs(lx - corridor_clip_feature(.01 / .1)) < 1e-6f,
                  "buffer norm packet: default extra wait / 0.1");
            check(std::abs(sx - 1.0f) < 1e-5f, "buffer norm packet: normalized extra wait ~= 1.0");
            checked_extra = true;
        }
        checked = true;
    }
    check(checked && checked_feedback && checked_extra,
          "buffer norm packet: found multi-hop candidate with feedback");
}

static float fluid_first_wait_feature(bool enabled, Bits packet_bits, double emit_time) {
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    const std::vector<PacketArrival> trace{{emit_time, CellId{0}, CellId{1}, packet_bits, FlowId{1}}};
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "learned";
    cc->k = 4;
    cc->min_dwell_s = 0.0;
    cc->feedback_enabled = false;
    cc->repair_enabled = true;
    cc->buffer_norm_wait = enabled;
    const SimConfig c = two_sat_config(0.055, 100e3, 1'000'000);
    CorridorFluidSim fluid(c, cells, trace, {}, eph, topology, cc, 1.0);
    const auto batch = fluid.run_until_corridor_epoch(false);
    check(batch.num_flows == 1U, "buffer norm fluid: active flow at 50ms");
    for (std::size_t s = 0; s < batch.candidate_paths[0].size(); ++s) {
        if (batch.candidate_paths[0][s].size() < 2U) continue;
        return batch.path_x[s * corridor_path_features + 15];
    }
    throw std::runtime_error("buffer norm fluid: no multi-hop candidate");
}

static void buffer_norm_wait_fluid() {
    const float legacy = fluid_first_wait_feature(false, 12'000, 0.044);
    const float scaled = fluid_first_wait_feature(true, 12'000, 0.044);
    check(legacy > 0.0f && legacy < 4.0f, "buffer norm fluid: default unclipped wait");
    check(std::abs(scaled - legacy * (0.1f / 10.0f)) < 1e-4f,
          "buffer norm fluid: true rescales by nominal buffer wait");

    const float full_scaled = fluid_first_wait_feature(true, 1'000'000 - 256, 0.034);
    check(std::abs(full_scaled - 1.0f) < 0.01f,
          "buffer norm fluid: nominal full ISL wait maps to ~1.0");
}

static void fluid_short_prop_cross_source_fifo() {
    // Codex R2 CRITICAL #1 reproducer: 2 sats 6 deg apart (~2.8ms ISL prop), dt=5ms,
    // shared downlink buffer = 12,000 bits, 1Mbps downlink.
    // Packet A via ISL arrives earlier than direct uplink packet B within the same 5ms tick:
    // ISL packet A must win the shared downlink FIFO (not be reversed by tick rounding).
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    EphemerisTable eph{1.0, 2, 2, {}};
    const double r = 8000.0;
    const double a1 = 6.0 * std::numbers::pi / 180.0;
    for (unsigned step = 0; step < 2U; ++step) {
        eph.ecef_km.push_back({r, 0.0, 0.0});
        eph.ecef_km.push_back({r * std::cos(a1), r * std::sin(a1), 0.0});
    }
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 22.0}};
    SimConfig c = two_sat_config(0.10, 100e6, 1'000'000, 100e6, 1e6);
    c.links[2].buffer_bits = 12'000;
    // Cell 0 at 0 deg (GSL prop to sat 0 = 5.43ms), Cell 1 at 22 deg (16 deg from sat 1 -> GSL prop = 8.59ms).
    // All emitted at 10ms (tick [10,15)ms):
    //   A via ISL 0->1 arrives sat 1 at ~18.47ms;
    //   B direct at sat 1 arrives at ~18.71ms;
    //   C direct at sat 1 arrives at ~18.83ms.
    // ALL THREE land inside the SAME 5ms tick [15, 20)ms!
    // Buffer (in_service + 1 waiting) drops C, and ISL packet A + direct packet B are delivered (mean_hops == 0.5).
    const std::vector<PacketArrival> trace{
        {0.010, CellId{0}, CellId{1}, 12'000, FlowId{1}},
        {0.010, CellId{1}, CellId{1}, 12'000, FlowId{2}},
        {0.010, CellId{1}, CellId{1}, 12'000, FlowId{3}},
    };
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "O1-path";
    cc->k = 4;
    cc->feedback_enabled = false;
    cc->repair_enabled = true;
    cc->schedule = {
        {0.0, 0U, 1U, 1U, {0U, 1U}, 0.0},
        {0.0, 1U, 1U, 2U, {1U}, 0.0},
        {0.0, 1U, 1U, 3U, {1U}, 0.0},
    };
    Kernel kernel(c, cells, trace, {}, RoutingKind::wide_corridor, {}, nullptr, nullptr,
                  eph, topology, cc);
    kernel.run_until(c.duration_s);
    const auto ks = kernel.finalize();
    CorridorFluidSim f5(c, cells, trace, {}, eph, topology, cc, 5.0);
    CorridorFluidSim f1(c, cells, trace, {}, eph, topology, cc, 1.0);
    f5.run_until(c.duration_s);
    f1.run_until(c.duration_s);
    const auto s5 = f5.finalize();
    const auto s1 = f1.finalize();
    check(s1.conservation_residual == 0 && s5.conservation_residual == 0,
          "short prop FIFO: conservation");
    check(s1.steady_delivered_packets == 2U && s5.steady_delivered_packets == 2U,
          "short prop FIFO: both dt=1ms and dt=5ms deliver in_service + 1 waiting");
    check(std::abs(ks.mean_hops - 0.5) < 1e-6 &&
          std::abs(s1.mean_hops - 0.5) < 1e-6 &&
          std::abs(s5.mean_hops - 0.5) < 1e-6,
          "short prop FIFO: ISL packet A wins FIFO at dt=1ms, dt=5ms, and Kernel");

    // Codex R3 C1 reproducer: adversarial floating-point residual (~1e-9 bits) must NEVER infinite-loop!
    SimConfig c_fp = two_sat_config(0.10, 1007795877.7503974, 1'000'000, 2635000.0, 100e6);
    const std::vector<PacketArrival> trace_fp{{0.010, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
    auto cc_fp = std::make_shared<CorridorConfig>();
    cc_fp->policy = "O1-path";
    cc_fp->k = 4;
    cc_fp->feedback_enabled = false;
    cc_fp->repair_enabled = true;
    cc_fp->schedule = {{0.0, 0U, 1U, 1U, {0U, 1U}, 0.0}};
    CorridorFluidSim f_fp(c_fp, cells, trace_fp, {}, eph, topology, cc_fp, 5.0);
    f_fp.run_until(c_fp.duration_s);
    const auto s_fp = f_fp.finalize();
    check(s_fp.steady_delivered_packets == 1U && s_fp.conservation_residual == 0,
          "C1 floating-point residual: terminates and delivers cleanly");

    // Codex R5 HIGH #2 reproducer: 1 Gbps ISL at emit=15ms, dt=5ms must not leave 1.3e-9 bit ULP residual
    // that reverses FIFO against direct arrivals!
    SimConfig c_1g = two_sat_config(0.10, 1e9, 1'000'000, 100e6, 1e6);
    c_1g.links[2].buffer_bits = 12'000;
    const std::vector<PacketArrival> trace_1g{
        {0.015, CellId{0}, CellId{1}, 12'000, FlowId{1}},
        {0.015, CellId{1}, CellId{1}, 12'000, FlowId{2}},
        {0.015, CellId{1}, CellId{1}, 12'000, FlowId{3}},
    };
    CorridorFluidSim f5_1g(c_1g, cells, trace_1g, {}, eph, topology, cc, 5.0);
    f5_1g.run_until(c_1g.duration_s);
    const auto s5_1g = f5_1g.finalize();
    check(s5_1g.steady_delivered_packets == 2U && std::abs(s5_1g.mean_hops - 0.5) < 1e-6,
          "R5 HIGH #2: 1Gbps ULP residual does not reverse dt=5ms FIFO");
}

static void fluid_downlink_purge_and_in_service_buffer() {
    // Codex R2 CRITICAL #2, HIGH #4, R3 H2 & M1 reproducers:
    // 1) Two healthy dst cells sharing 1 egress sat with 12kbit waiting buffer + 1Mbps downlink,
    //    packets 1ms apart: pkt 1 is in_service (not consuming waiting_bits), pkt 2 waits -> 100% delivery.
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 1.0}};
    SimConfig c = two_sat_config(0.10, 100e6, 1'000'000, 100e6, 1e6);
    c.links[2].buffer_bits = 12'000;
    const std::vector<PacketArrival> trace_healthy{
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        {0.011, CellId{0}, CellId{1}, 12'000, FlowId{2}},
    };
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = false;
    cc->repair_enabled = true;
    CorridorFluidSim f_healthy(c, cells, trace_healthy, {}, eph, topology, cc, 1.0);
    f_healthy.run_until(c.duration_s);
    const auto sh = f_healthy.finalize();
    check(sh.conservation_residual == 0, "downlink in_service: conservation");
    check(sh.steady_delivered_packets == 2U && sh.steady_access_drops == 0U,
          "downlink in_service excluded from waiting buffer: 100% delivery");

    // 2) Head dst cell 0 fills BOTH in_service (arr ~15.55ms) AND waiting buffer (arr ~15.75ms) BEFORE
    //    outage [16, 25)ms, then healthy dst cell 1 arrives at ~16.55ms:
    //    Failed head+waiter MUST be purged before dst cell 1 arrives, else cell 1 would be dropped!
    const std::vector<PacketArrival> trace_mixed{
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        {0.0102, CellId{0}, CellId{0}, 12'000, FlowId{2}},
        {0.011, CellId{0}, CellId{1}, 12'000, FlowId{3}},
    };
    const std::vector<OutageEvent> outages{{OutageKind::gsl, 0, 0.016, 0.025, 0.0}};
    CorridorFluidSim f_mixed(c, cells, trace_mixed, outages, eph, topology, cc, 1.0);
    f_mixed.run_until(c.duration_s);
    const auto sm = f_mixed.finalize();
    check(sm.conservation_residual == 0, "downlink purge: conservation");
    check(sm.steady_delivered_packets == 1U && sm.steady_access_drops == 0U && sm.steady_repair_drops == 2U,
          "downlink outage purges failed head+waiter before healthy arrival admission");

    // 3) Codex R3 H2: 5ms tick, 100Mbps up/down, 12kbit downlink buffer, 3 simultaneous 12kbit direct packets:
    //    advancing downlink service up to each packet's arrival time delivers 3/3 matching Kernel!
    SimConfig c_h2 = two_sat_config(0.10, 100e6, 1'000'000, 100e6, 100e6);
    c_h2.links[2].buffer_bits = 12'000;
    const std::vector<PacketArrival> trace_h2{
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{2}},
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{3}},
    };
    CorridorFluidSim f_h2(c_h2, cells, trace_h2, {}, eph, topology, cc, 5.0);
    f_h2.run_until(c_h2.duration_s);
    const auto sh2 = f_h2.finalize();
    check(sh2.steady_delivered_packets == 3U && sh2.steady_access_drops == 0U && sh2.conservation_residual == 0,
          "H2 intra-tick downlink advancement delivers 3/3");

    // 4) Codex R3 M1 & R4 HIGH #4: oversized 12kbit packet rejected even when sharing same flow+tick with 8kbit packet.
    SimConfig c_m1 = two_sat_config(0.10, 100e6, 1'000'000, 100e6, 100e6);
    c_m1.links[2].buffer_bits = 10'000;
    const std::vector<PacketArrival> trace_m1{
        {0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        {0.010, CellId{0}, CellId{0}, 8'000, FlowId{1}},
    };
    CorridorFluidSim f_m1(c_m1, cells, trace_m1, {}, eph, topology, cc, 1.0);
    f_m1.run_until(c_m1.duration_s);
    const auto sm1 = f_m1.finalize();
    check(sm1.steady_delivered_packets == 1U && sm1.steady_access_drops == 1U && sm1.conservation_residual == 0,
          "M1 oversized packet rejected even alongside smaller same-flow packet");
}

static void fluid_noninteger_horizon_no_future_leak() {
    // Codex R2 HIGH #3 & R3/R4 H1 reproducers:
    // 1) Arrival at ~69.0466ms lands strictly inside (69.02ms, 70.0ms) for duration_s = 69.02ms:
    //    floor(69.0466 / 1.0) == 69 < total_ticks_=70, yet MUST stay in_system (past_horizon_), NOT drop!
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2); // 16,000km chord -> ~53.37ms ISL prop
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    SimConfig c = two_sat_config(0.06902, 100e6, 1'000'000, 100e6, 100e6);
    const std::vector<PacketArrival> trace{{0.010, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
    const std::vector<OutageEvent> outages{{OutageKind::gsl, 1, 0.060, 0.072, 0.0}};
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = false;
    cc->repair_enabled = true;
    CorridorFluidSim fluid(c, cells, trace, outages, eph, topology, cc, 1.0);
    fluid.run_until(c.duration_s);
    const auto s = fluid.finalize();
    check(s.conservation_residual == 0, "fractional horizon: conservation");
    check(s.steady_repair_drops == 0U && s.steady_delivered_packets == 0U && s.steady_in_system_packets == 1U,
          "fractional horizon: post-horizon arrival inside final tick stays in_system without future leak");

    // 2) Codex R3/R4 H1: intermediate run_until(21.05ms) on duration=21.4ms must NOT advance past 21.0ms,
    //    while run_until(21.4ms) completes the final fractional tick with exact conservation!
    SimConfig c_h1 = two_sat_config(0.0214, 100e6, 1'000'000, 100e6, 100e6);
    const std::vector<PacketArrival> trace_h1{{0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}}};
    CorridorFluidSim f_h1(c_h1, cells, trace_h1, {}, eph, topology, cc, 1.0);
    f_h1.run_until(0.02105);
    check(!f_h1.done() && f_h1.now() <= 0.02105 + 1e-12, "H1 intermediate run_until does not overshoot target");
    f_h1.run_until(c_h1.duration_s);
    check(f_h1.done(), "H1 run_until full fractional horizon completes final tick");
    const auto sh1 = f_h1.finalize();
    check(sh1.conservation_residual == 0 && sh1.steady_emitted_packets == 1U,
          "H1 fractional horizon: exact conservation");

    // 3) Codex R4 HIGH #3: half-open [0, 0.016) GSL outage must NOT drop a packet arriving at exact t = 0.016s!
    SimConfig c_bnd = two_sat_config(0.10, 100e6, 1'000'000, 100e6, 100e6);
    const std::vector<OutageEvent> bnd_outage{{OutageKind::gsl, 1, 0.0, 0.016, 0.0}};
    EphemerisTable eph_bnd{1.0, 2, 2, {}};
    // Choose sat 1 angle so ISL arrival from sat 0 emitted at 10ms lands at exact 16.000000ms.
    const double r = 8000.0;
    const double ang = 0.6949812202803999 * std::numbers::pi / 180.0;
    for (unsigned step = 0; step < 2U; ++step) {
        eph_bnd.ecef_km.push_back({r, 0.0, 0.0});
        eph_bnd.ecef_km.push_back({r * std::cos(ang), r * std::sin(ang), 0.0});
    }
    const std::vector<GroundPoint> cells_bnd{{0.0, 0.0}, {0.0, 0.6949812202803999}};
    auto cc_bnd = std::make_shared<CorridorConfig>();
    cc_bnd->policy = "O1-path";
    cc_bnd->k = 4;
    cc_bnd->feedback_enabled = false;
    cc_bnd->repair_enabled = true;
    cc_bnd->schedule = {{0.0, 0U, 1U, 1U, {0U, 1U}, 0.0}};
    CorridorFluidSim f_bnd(c_bnd, cells_bnd, trace, bnd_outage, eph_bnd, topology, cc_bnd, 1.0);
    f_bnd.run_until(c_bnd.duration_s);
    const auto sbnd = f_bnd.finalize();
    check(sbnd.steady_delivered_packets == 1U && sbnd.steady_repair_drops == 0U && sbnd.conservation_residual == 0,
          "half-open outage boundary: arrival at exact end time delivers cleanly");

    // 4) Codex R5 HIGH #3 reproducer: exact decimal boundary 0.145 / 0.005 = 28.999999999999996 in IEEE-754
    //    must schedule into tick 29 (post-outage) rather than tick 28 (pre-outage)!
    SimConfig c_bnd5 = two_sat_config(0.20, 100e6, 1'000'000, 100e6, 100e6);
    const std::vector<OutageEvent> bnd5_outage{{OutageKind::gsl, 1, 0.0, 0.145, 0.0}};
    EphemerisTable eph_bnd5{1.0, 2, 2, {}};
    const double ang5 = 20.12217692873235 * std::numbers::pi / 180.0;
    for (unsigned step = 0; step < 2U; ++step) {
        eph_bnd5.ecef_km.push_back({r, 0.0, 0.0});
        eph_bnd5.ecef_km.push_back({r * std::cos(ang5), r * std::sin(ang5), 0.0});
    }
    const std::vector<GroundPoint> cells_bnd5{{0.0, 0.0}, {0.0, 20.12217692873235}};
    const std::vector<PacketArrival> trace_bnd5{{0.130, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
    CorridorFluidSim f_bnd5(c_bnd5, cells_bnd5, trace_bnd5, bnd5_outage, eph_bnd5, topology, cc_bnd, 5.0);
    f_bnd5.run_until(c_bnd5.duration_s);
    const auto sbnd5 = f_bnd5.finalize();
    check(sbnd5.steady_delivered_packets == 1U && sbnd5.steady_repair_drops == 0U && sbnd5.conservation_residual == 0,
          "R5 HIGH #3: decimal boundary 0.145s at dt=5ms lands in post-outage tick 29");
}

static void fluid_probe_feedback_on_downlink_admission_and_zero_cap() {
    // Codex R2 HIGH #5 reproducer: slow 10kbps downlink (1.2s serialization) with 0.7s horizon;
    // probe admitted to downlink immediately emits reverse ECN feedback (received=1, timeout=0).
    std::vector<Neighbors> adj(2);
    add_link(adj, 0, 1);
    const Topology topology(adj);
    const auto eph = static_equatorial_ephemeris(2);
    const std::vector<GroundPoint> cells{{0.0, 0.0}, {0.0, 180.0}};
    SimConfig c = two_sat_config(0.70, 100e6, 1'000'000, 100e6, 10e3);
    const std::vector<PacketArrival> trace{{0.010, CellId{0}, CellId{0}, 12'000, FlowId{1}}};
    auto cc = std::make_shared<CorridorConfig>();
    cc->policy = "C0";
    cc->k = 4;
    cc->feedback_enabled = true;
    cc->repair_enabled = true;
    CorridorFluidSim fluid(c, cells, trace, {}, eph, topology, cc, 1.0);
    fluid.run_until(c.duration_s);
    const auto s = fluid.finalize();
    check(s.conservation_residual == 0, "probe feedback on admission: conservation");
    check(s.corridor_feedback_received == 1U && s.corridor_feedback_timeouts == 0U,
          "probe ECN feedback fires immediately on downlink admission");

    // Codex R2 MEDIUM #6: zero ISL capacity must be rejected by CorridorFluidSim.
    SimConfig bad = two_sat_config(0.10, 0.0, 525'000);
    bool threw = false;
    try {
        CorridorFluidSim bad_sim(bad, cells, trace, {}, eph, topology, cc, 1.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "CorridorFluidSim rejects zero ISL constant_bps");
}

int main() {
    frr_prefix_conflict_fallback();
    fluid_subtick_propagation();
    fluid_shared_downlink_payload_wire();
    fluid_probe_admission();
    buffer_norm_wait_packet();
    buffer_norm_wait_fluid();
    fluid_short_prop_cross_source_fifo();
    fluid_downlink_purge_and_in_service_buffer();
    fluid_noninteger_horizon_no_future_leak();
    fluid_probe_feedback_on_downlink_admission_and_zero_cap();
    std::cout << "corridor audit fixes ok\n";
    return 0;
}
