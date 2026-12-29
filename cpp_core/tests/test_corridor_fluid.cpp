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
        check(epochs == 18, "0.9s at 50ms -> 18 epochs");
        check(sf.conservation_residual == 0, "learned fluid conservation");
        check(sf.steady_delivery_rate > 0.95, "learned fluid outage repair recovery");
    }
    return 0;
}
