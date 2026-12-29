#include "leo_core/corridor_path.hpp"
#include <set>
#include <stdexcept>

using namespace leo_core;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("corridor path contract");
}

int main() {
    CorridorGraph chain(66);
    for (unsigned i = 0; i < 65; ++i) chain.edges[i].push_back({i+1,1});
    chain.exits[65] = 0;
    check(corridor_hsp(chain,0,64).empty());
    check(corridor_hsp(chain,1,64).size() == 65);
    // The unconstrained cheapest path violates H. Exact DP must recover
    // the expensive feasible route, even though it shares the last vertex.
    chain.edges[0].push_back({2,10});
    auto bounded = corridor_hsp(chain,0,64);
    check(bounded.size()==65 && bounded[1]==2);
    check(corridor_hsp(chain,65,0)==CorridorPath{65});
    chain.edges[0][0].seconds = 0;
    try {
        (void)corridor_hsp(chain,0,64);
        check(false);
    } catch (const std::invalid_argument&) {}

    OrbitConfig o;
    o.satellites = 4;
    o.planes = 1;
    o.geometry_loss = false;
    o.max_isl_intra_km = 20000;
    o.min_elevation_deg = 10;
    // Sat 1 lies farther from the destination than sat 0.
    const std::vector<Vec3> positions{{0,6921,0},{-6921,0,0},{6921,0,0},{0,-6921,0}};
    Geometry geometry(o,EphemerisTable{1,2,4,{positions[0],positions[1],positions[2],positions[3],
                                              positions[0],positions[1],positions[2],positions[3]}});
    std::vector<Neighbors> neighbors(4);
    neighbors[0][0]=SatId{1}; neighbors[1][1]=SatId{0};
    neighbors[1][0]=SatId{2}; neighbors[2][1]=SatId{1};
    auto paths = [&](unsigned k) {
        auto g = public_corridor_graph(geometry,Topology(neighbors),{0,0},.23);
        return corridor_candidates(g,0,{k});
    };
    check(paths(12)==CorridorPool{{0,1,2}});
    neighbors[0][2]=SatId{3}; neighbors[3][3]=SatId{0};
    neighbors[3][2]=SatId{2}; neighbors[2][3]=SatId{3};
    const auto original = paths(12);
    check(original.size()==2 && paths(1).front()==original.front());
    for (auto& row : neighbors) {
        std::swap(row[0],row[2]);
        std::swap(row[1],row[3]);
    }
    check(paths(12)==original);

    CorridorGraph cut(13);
    for (unsigned u=1; u<=4; ++u) {
        cut.edges[0].push_back({u,1});
        for (unsigned v : {2*u+3,2*u+4}) {
            cut.edges[u].push_back({v,1});
            cut.exits[v] = 0;
        }
    }
    std::set<unsigned> ports;
    const auto pool = corridor_candidates(cut,0);
    for (const auto& p : pool) ports.insert(p[1]);
    check(pool.size()==8 && ports.size()==4);
}
