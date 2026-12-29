#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/kernel.hpp"

#include <cmath>
#include <stdexcept>

using namespace leo_core;
using H = CorridorPacketState;
static_assert(sizeof(H)==32);
static_assert(static_cast<int>(RoutingKind::ddv_selective_escape)==27);
static_assert(static_cast<int>(RoutingKind::wide_corridor)==28);

static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

int main() {
    H header;
    header.put(H::version,0x12345678,4);
    header.put(H::token,65535);
    for (unsigned i=0;i<64;++i) header.set_direction(i,directions[i%4]);
    for (unsigned i=0;i<64;++i) check(header.direction(i)==directions[i%4],"2-bit direction");
    check(header.wire[0]==0xe4 && header.get(H::version,4)==0x12345678 &&
          header.get(H::token)==65535,"wire layout");

    SimConfig c;
    c.orbit.satellites=6;
    c.orbit.planes=1;
    c.orbit.inclination_deg=0;
    c.orbit.geometry_loss=false;
    c.orbit.min_elevation_deg=0;
    c.orbit.max_isl_intra_km=20000;
    c.duration_s=.5;
    c.control.enabled=false;
    c.packet_pool_capacity=10;
    for (auto& link:c.links) link.constant_bps=100e6;
    auto corr=std::make_shared<CorridorConfig>();
    corr->policy="O1-path";
    corr->schedule={{0,0,1,7,{0,1,2,3}}, {.025,0,1,7,{0,5,4,3}}};
    const std::array<GroundPoint,2> cells{{{0,0},{0,180}}};
    const std::array<PacketArrival,2> trace{{{.01,{0},{1},12000,{7}}, {.03,{0},{1},12000,{7}}}};
    Geometry geometry(c.orbit);
    Topology topology(c.orbit);
    CorridorForwarding f(c,geometry,topology,cells,corr);
    check(f.enter({0},0,trace[0],.012) && f.enter({1},0,trace[1],.032),"assignment");
    check(f.packets[0].reconstruct(topology,3)==CorridorPath{0,1,2,3} &&
          f.packets[0].get(H::version,4)==1 && f.packets[1].get(H::version,4)==2,"pin");

    auto run = [&](RoutingKind kind, std::shared_ptr<const CorridorConfig> cfg = {}) {
        Kernel k(c,cells,trace,{},kind,{},nullptr,nullptr,std::nullopt,std::nullopt,std::move(cfg));
        k.run_until(c.duration_s);
        return k.finalize();
    };
    const auto result = run(RoutingKind::wide_corridor, corr);
    check(result.ledger.bits[0]==24000 && result.corridor->switches==1,"payload and switch");
    check(std::abs(result.mean_serialization_s-(2*12000+3*12256)/100e6)<1e-12,"wire length");
    check(result.corridor->header_bits==1536 && result.decisions==0 &&
          !result.transitions && !result.training_batches,"header and no inference");
    c.links[0].buffer_bits=12255;
    check(run(RoutingKind::wide_corridor, corr).ledger.packets[1]==2,"wire buffer check");
    c.links[0].buffer_bits=12256;
    check(run(RoutingKind::wide_corridor, corr).ledger.packets[0]==2,"exact fit");
    c.control.enabled=true;
    c.control.enable_ddv=true;
    const auto off = run(RoutingKind::ddv_selective_escape, corr);
    const auto legacy = run(RoutingKind::ddv_selective_escape, {});
    check(!off.corridor && off.ledger.packets==legacy.ledger.packets && off.events==legacy.events &&
          off.mean_delay_s==legacy.mean_delay_s &&
          off.control.emitted_control_bits==legacy.control.emitted_control_bits,"legacy off");
}
