#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/kernel.hpp"

#include "leo_core/control_cache.hpp"
#include "leo_core/corridor_ads.hpp"
#include <stdexcept>

using namespace leo_core;
using H = CorridorPacketState;
static void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static void receipt_boundary() {
    SimConfig config{};
    CorridorConfig cfg;
    cfg.injected_receipts = std::vector<CorridorReceipt>{
        {0,1,.02,.05,.10,1}, {0,1,.01,.06,.10,0}, {0,1,.02,.07,.10,0}};
    std::vector<unsigned> peers(12, UINT32_MAX);
    peers[4] = 2;
    peers[9] = 1;
    auto make = [&] {
        return CorridorAds(config, cfg, peers, 0, .001, [](unsigned){ return 1.; },
                           [](unsigned){ return 0.; }, [](unsigned){ return true; },
                           [](unsigned, Time){ return .002; });
    };
    auto ads = make();
    LocalCache kernel(3, 0);
    Advertisement ad{};
    ad.origin = SatId{1};
    ad.generated_at = .02;
    ad.expires_at = .10;
    auto verify = [&](unsigned tick, Time t, bool down) {
        ads.boundary(tick, t);
        auto hit = kernel.lookup(SatId{1}, t);
        const bool failed = hit && !std::isfinite(hit->advertisement.propagation_s[0]);
        auto inbox = ads.known_failures(0, t);
        check(failed == down && legal_from_ingress({1,2}, false, inbox) == !failed,
              "kernel/fluid receipt boundary");
        check(legal_from_ingress({2,1}, false, inbox), "reverse must stay healthy");
    };
    verify(0, std::nextafter(.05, -infinity), false);
    check(kernel.receive(ad, .05, 1), "first failure");
    verify(1, .05, true);
    ad.propagation_s[0] = .002;
    ad.generated_at = .01;
    check(!kernel.receive(ad, .06, 1), "older ignored");
    ad.generated_at = .02;
    check(!kernel.receive(ad, .07, 1), "equal ignored");
    verify(2, .10, true);
    verify(3, std::nextafter(.10, infinity), false);
    cfg.injected_receipts->push_back({0,1,.03,.08,.10,0});
    auto cleared = make();
    cleared.boundary(0, .08);
    ad.generated_at = .03;
    check(kernel.receive(ad, .08, 1) && cleared.known_failures(0, .08).empty(),
          "new healthy mask clears");
}

int main() {
    receipt_boundary();
    CorridorGraph g(5);
    std::vector<Neighbors> adj(5);
    auto connect = [&](unsigned u, unsigned v, unsigned d) {
        adj[u][d]=SatId{v};
        adj[v][d^1]=SatId{u};
        g.edges[u].push_back({v,1});
        g.edges[v].push_back({u,1});
    };
    connect(0,1,0); connect(1,2,0); connect(1,3,2); connect(3,4,2);
    g.exits[0]=g.exits[2]=g.exits[4]=0;
    const Topology topology(adj);
    H p;
    p.install(topology,{0,1,2});
    p.wire[H::cursor]=1;
    CorridorLocal alarm;
    alarm.failed.emplace(1,2);
    CorridorRepair repair;
    check(!repair.repair(p,topology,g,1,0,alarm,2,0),"insufficient remaining budget");
    check(repair.repair(p,topology,g,1,0,alarm,3,0),"repair suffix");
    check(p.reconstruct(topology,3)==CorridorPath{0,1,3,4},"exclude cheaper visited exit");
    H collision;
    collision.install(topology,{3,1,2});
    collision.wire[H::cursor]=1;
    check(repair.repair(collision,topology,g,1,0,alarm,3,.01),"cached prefix conflict fallback");
    check(collision.reconstruct(topology,2)==CorridorPath{3,1,0},"loop-free fallback suffix");
    // Verify genuine 50 ms cache reuse vs expiry by changing graph exit cost:
    // at .01s cache still returns cached {0,1,3,4}; at .051s cache expires and picks cheaper {0,1,3}.
    auto g_updated = g;
    g_updated.exits[3] = 0;
    H cached_hit;
    cached_hit.install(topology,{0,1,2});
    cached_hit.wire[H::cursor]=1;
    check(repair.repair(cached_hit,topology,g_updated,1,0,alarm,3,.01),"cache hit before 50ms");
    check(cached_hit.wire[H::hops]==3 && cached_hit.reconstruct(topology,3)==CorridorPath{0,1,3,4},
          "cache hit preserves cached 3-hop suffix");
    H expired;
    expired.install(topology,{0,1,2});
    expired.wire[H::cursor]=1;
    check(repair.repair(expired,topology,g_updated,1,0,alarm,3,.051),"cache expiry recomputes");
    check(expired.wire[H::hops]==2 && expired.reconstruct(topology,2)==CorridorPath{0,1,3},
          "post-expiry picks newly cheaper 2-hop exit");
    p.wire[H::repairs]=2;
    check(!repair.repair(p,topology,g,1,0,alarm,3,.1),"repair cap");
    p.wire[H::flags]|=H::probe;
    p.mark_wait(.026);
    check(p.wire[H::queue_code]==255 && (p.wire[H::flags]&H::saturated),"ECN saturation");
    auto fb=CorridorFeedback::reply(topology,p,.08);
    // Verify multi-axis reciprocal return path: 0--east(2)-->1--south(1)-->2 returns 2--north(0)-->1--west(3)-->0
    std::vector<Neighbors> perm_adj(3);
    perm_adj[0][2]=SatId{1}; perm_adj[1][3]=SatId{0};
    perm_adj[1][1]=SatId{2}; perm_adj[2][0]=SatId{1};
    const Topology perm_topo(perm_adj);
    H perm_pkt;
    perm_pkt.install(perm_topo,{0,1,2});
    auto perm_fb=CorridorFeedback::reply(perm_topo,perm_pkt,.08);
    check(perm_fb.header.direction(0)==directions[0] && perm_fb.header.direction(1)==directions[3],
          "multi-axis reciprocal reverse feedback");
    CorridorFeedbackCache cache;
    check(!cache.accept(fb,.07) && cache.estimate(.07).missing,"no future feedback");
    check(cache.accept(fb,.15) && !cache.estimate(.15).missing,"feedback receipt");
    check(!cache.accept(fb,.16) && cache.estimate(.51).missing &&
          cache.estimate(.51).seconds==.002,"replay and expiry");

    SimConfig c;
    c.duration_s=.13;
    c.orbit.planes=1;
    c.orbit.satellites=6;
    c.orbit.inclination_deg=0;
    c.orbit.geometry_loss=false;
    c.orbit.max_isl_intra_km=20000;
    c.packet_pool_capacity=4;
    c.control.enabled=false;
    for (auto& l:c.links) l.constant_bps=100e6;
    const std::array<GroundPoint,2> cells{{{0,0},{0,180}}};
    const std::array<PacketArrival,1> trace{{{.01,{0},{1},12000,{7}}}};
    auto run = [&](std::span<const OutageEvent> failures) {
        Kernel k(c,cells,trace,failures,RoutingKind::wide_corridor);
        k.run_until(c.duration_s);
        return k.finalize();
    };
    auto before=run({});
    check(before.corridor->feedback_bits>0 && !before.corridor->feedback_received,"reverse delay");
    c.duration_s=.7;
    auto clean=run({});
    check(clean.corridor->feedback_received==1 &&
          clean.control.emitted_control_bits==3*384,"physical feedback billing");
    // No announcements. A remote failed node cannot change the ingress choice.
    // The selected path hits the alarm at sat 1 after exactly one paid ISL.
    const std::array<OutageEvent,1> hidden{{{OutageKind::node,2,0,.5,0}}};
    auto failed=run(hidden);
    check(failed.corridor->header_bits==256 && failed.corridor->repair_drops==1 &&
          failed.corridor->feedback_timeouts==1,"hidden outage and probe timeout");

    // Regression (PR #113): Queued corridor ECN return task on a failing ISL must detach cleanly
    // without throwing "control task absent from its resource queue" in release_control_task().
    {
        SimConfig c_q = c;
        c_q.duration_s = 0.5;
        c_q.packet_pool_capacity = 64;
        // Normal 100 Mbps forward; reverse return feedbacks arrive at exit sat 3 around ~0.083s.
        // Throttle sat 2 (or reverse ISL) to 0.0001 (10 kbps -> 38.4 ms per 384-bit feedback!) on [0.08, 0.10]
        // so feedbacks 2..6 are guaranteed QUEUED in r.control_head, then fail sat 2 completely at 0.10s!
        std::vector<PacketArrival> burst;
        for (unsigned fid = 1; fid <= 6; ++fid) {
            burst.push_back({0.01, {0}, {1}, 12000, {fid}});
        }
        // Fail the reverse return ISL (3 -> 2) by throttling node 3 to 0.0001 on [0.080, 0.100], then failing node 2 at 0.100!
        const std::array<OutageEvent, 2> mid_fail{{
            {OutageKind::node, 3, 0.080, 0.100, 0.0001},
            {OutageKind::node, 2, 0.100, 0.500, 0.0},
        }};
        Kernel k_q(c_q, cells, burst, mid_fail, RoutingKind::wide_corridor);
        k_q.run_until(c_q.duration_s);
        const auto sq = k_q.finalize();
        check(sq.control.dropped >= 2, "queued corridor return control task dropped cleanly on ISL failure");
    }
}
