#include "leo_core/corridor_forwarding.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace leo_core {
namespace {
using H = CorridorPacketState;

std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

auto role_descriptor(const CorridorGraph& g, const CorridorPath& p) {
    double high = -1, low = 1, offset = 0, first = 0, last = 0;
    for (unsigned j = 0; j < p.size(); ++j) {
        const auto [x,y,z] = g.positions[p[j]];
        const double lat = z/std::hypot(x,y,z);
        high = std::max(high, lat);
        low = std::min(low, lat);
        const double lon = std::atan2(y,x);
        if (j) offset += std::remainder(lon-last, 2*std::numbers::pi);
        if (j == 1) first = offset;
        last = lon;
    }
    return std::tuple{high, low, offset, first, p.size()};
}
} // namespace

CorridorForwarding::CorridorForwarding(const SimConfig& c, const Geometry& geometry,
                                       const Topology& topology, std::span<const GroundPoint> cells,
                                       std::shared_ptr<const CorridorConfig> corridor)
    : topology_(topology), geometry_(geometry), cells_(cells),
      cfg_(corridor ? *corridor : CorridorConfig{}),
      generator_{cfg_.k, cfg_.edge_penalty, cfg_.node_penalty, c.max_hops},
      seed_(c.seed), geo_v3_(c.control.corridor_geo_v3), capacity_(c.links[0].constant_bps),
      isl_buffer_bits_(static_cast<double>(c.links[0].buffer_bits)),
      min_elev_rad_(c.orbit.min_elevation_deg * (std::numbers::pi / 180.0)),
      horizon_(c.duration_s),
      strict_paper_mode_(c.strict_paper_mode),
      epoch_s_((c.strict_paper_mode && cfg_.policy != "learned" &&
                c.control.enabled && c.control.interval_s > 0.0)
                   ? c.control.interval_s
                   : 0.05),
      packets(c.packet_pool_capacity) {
    if (geo_v3_) cfg_.actor_v2 = true;
    if ((cfg_.actor_v2 || cfg_.fluid_failure_ads) && !is_learned())
        throw std::invalid_argument("v2 corridor flags require learned policy");
    generator_.validate();
    const bool oracle = cfg_.policy == "O1-path" || cfg_.policy == "O1-shaped";
    const bool is_c0 = cfg_.policy == "C0" || cfg_.policy == "C0_plus" ||
                       cfg_.policy == "WCMP_EWMA" || cfg_.policy == "WCMP_CONG";
    if ((!oracle && cfg_.policy != "H" && !is_c0 && cfg_.policy != "learned") ||
        oracle != !cfg_.schedule.empty() || topology.size() > 65536 || !(capacity_ > 0) ||
        !std::isfinite(cfg_.min_dwell_s) || cfg_.min_dwell_s < 0.0)
        throw std::invalid_argument("invalid corridor config or schedule");
    for (const auto& row : cfg_.schedule) {
        const auto& p = row.path;
        if (!std::isfinite(row.start_s) || row.start_s < 0 || row.start_s > horizon_ ||
            row.source_cell >= cells.size() || row.destination_cell >= cells.size() ||
            p.empty() || p.size()-1 > generator_.hops || !std::isfinite(row.rate_bps) ||
            row.rate_bps < 0 || std::set<unsigned>(p.begin(),p.end()).size() != p.size())
            throw std::invalid_argument("invalid corridor schedule row");
        H{}.install(topology, p);
        auto& rows = schedules_[{p.front(), {row.source_cell, row.destination_cell, row.flow_id}}];
        if (!rows.empty() && rows.back().start_s >= row.start_s)
            throw std::invalid_argument("unsorted corridor schedule");
        rows.push_back(row);
    }
}

const CorridorGraph& CorridorForwarding::graph(unsigned dst, Time now) {
    const auto epoch = unsigned(now*4);
    if (geometry_epoch_ != epoch) {
        geometry_epoch_ = epoch;
        graphs_.clear();
        pools_.clear();
    }
    if (!graphs_.contains(dst))
        graphs_.emplace(dst, public_corridor_graph(geometry_,topology_,cells_[dst],now));
    return graphs_.at(dst);
}

const CorridorPool& CorridorForwarding::candidates(unsigned sat, unsigned dst, Time now) {
    const auto& g = graph(dst,now);
    const auto key = std::pair{sat,dst};
    if (!pools_.contains(key)) pools_[key] = corridor_candidates(g,sat,generator_);
    return pools_.at(key);
}

void CorridorForwarding::install(Flow& f, const CorridorPath& p, Time now) {
    if (p == f.installed) return;
    if (!f.installed.empty()) {
        ++stats.switches;
        if (std::isfinite(now)) f.last_switch_at = now;
    }
    if (std::isfinite(now)) f.installed_at = now;
    f.installed = p;
    ++f.version;
    f.version_hash[f.version] = corridor_path_hash(p);
    f.pinned = {};
    if (p.empty()) return;
    if (cfg_.actor_v2) memory_[p.front()].remember(f.version_hash.at(f.version), p);
    f.pinned.install(topology_, p);
    f.pinned.put(H::version, f.version, 4);
    f.pinned.put(H::token, f.token);
}

double CorridorForwarding::lifetime(const CorridorPath& p, unsigned dst, Time now) const {
    // Only public orbit predictions, never extrapolate a finite ephemeris.
    for (Time t = (std::floor(4*now)+1)/4; t < now+1 && t <= horizon_; t += .25) {
        if (!geometry_.ground_look(SatId{p.back()}, cells_[dst], t).visible) return t-now;
        for (unsigned i = 1; i < p.size(); ++i)
            if (!geometry_.available_isl_range(SatId{p[i-1]}, SatId{p[i]}, t)) return t-now;
    }
    return 1;
}

bool CorridorForwarding::enter(PacketId id, unsigned sat, const PacketArrival& a, Time now) {
    auto& flows = ingress_[sat];
    const Key key{a.src_cell.value, a.dst_cell.value, a.flow_id.value};
    auto& f = flows[key];
    if (!f.token) {
        if (flows.size() > 65535) throw std::length_error("corridor flow tokens exhausted");
        f.token = flows.size();
    }
    if (!schedules_.empty()) {
        auto it = schedules_.find({sat,key});
        if (it == schedules_.end() || now < it->second.front().start_s) {
            ++stats.unreachable;
            return false;
        }
        auto& rows = it->second;
        const auto& row = *std::prev(std::ranges::upper_bound(rows,now,{},&CorridorSchedule::start_s));
        if (f.scheduled != &row) {
            const auto& pool = candidates(sat,key.dst,row.start_s);
            if (std::ranges::find(pool,row.path) == pool.end())
                throw std::invalid_argument("O1 path outside public candidate pool at scheduled start");
            install(f,row.path);
            f.scheduled = &row;
            f.credit = row.rate_bps > 0 ? a.bits : 0;
            f.refill_at = now;
        }
        if (cfg_.policy == "O1-shaped") {
            f.credit = std::min(std::max(double(a.bits), row.rate_bps*.05),
                                f.credit + (now-f.refill_at)*row.rate_bps);
            f.refill_at = now;
            if (f.credit < a.bits) { ++stats.shaped_drops; return false; }
            f.credit -= a.bits;
        }
    } else if (now-f.last > .25) {
        ++f.episode_generation;
        f.rate = f.bits = f.recent_bits = 0;
        const auto& pool = candidates(sat,key.dst,now);
        const auto hash = mix(mix(mix(seed_^key.src)^key.dst)^key.flow);
        if (pool.empty()) install(f,{},now);
        else if (cfg_.policy == "WCMP_EWMA" || cfg_.policy == "WCMP_CONG") {
            const auto hash = mix(mix(mix(seed_^a.src_cell.value)^a.dst_cell.value)^a.flow_id.value);
            install(f, pool[hash % pool.size()], now);
        } else install(f,pool[cfg_.policy == "H" ? hash%pool.size() : 0],now);
    }
    f.last = now;
    f.bits += a.bits+256;
    f.recent_bits += a.bits+256;
    if (f.installed.empty()) { ++stats.unreachable; return false; }
    auto& packet = packets.at(id.value);
    packet = f.pinned;
    const auto raw_epoch = unsigned(std::floor((now + 1e-12) / epoch_s_));
    packet.put(H::epoch, raw_epoch & 65535U);
    return true;
}

void CorridorForwarding::refresh(Time now, const Local& observe) {
    ++tick;
    if (!schedules_.empty()) return;
    const double rate_scale = 1.0 / epoch_s_;
    const double rate_alpha = 1.0 - std::exp(-epoch_s_ * (std::numbers::ln2 / 0.05));
    const bool c0_plus = cfg_.policy == "C0_plus";
    const bool wcmp_ewma = cfg_.policy == "WCMP_EWMA" || cfg_.policy == "WCMP_CONG";
    const bool wcmp_no_prop = cfg_.policy == "WCMP_CONG";
    const bool use_path_fb = c0_plus || wcmp_ewma;
    const double buf_drain_s = isl_buffer_bits_ / capacity_;
    for (auto& [sat,flows] : ingress_) {
        const double rtt_ref = sat_rtt_ewma_.contains(sat) ? sat_rtt_ewma_.at(sat) : 0.15;
        const double probe_timeout_s = wcmp_ewma
            ? std::clamp(std::max(0.45, 2.5 * rtt_ref), 0.45, 1.0)
            : (c0_plus ? 0.25 : 0.5);
        std::vector<Key> active;
        std::map<std::pair<unsigned,unsigned>,double> loads;
        auto account = [&](const CorridorPath& p, double rate) {
            for (unsigned i = 1; i < p.size(); ++i) loads[{p[i-1],p[i]}] += rate;
        };
        std::map<std::pair<unsigned,unsigned>,std::vector<unsigned>> ranks;
        auto& sat_fb = ingress_path_fb_[sat];
        for (auto& [key,f] : flows) {
            while (!f.pending.empty() && now-f.pending.begin()->second.first > probe_timeout_s) {
                const unsigned timed_ver = f.pending.begin()->second.second;
                f.pending.erase(f.pending.begin());
                ++stats.feedback_timeouts;
                if (use_path_fb) {
                    f.timeout_ewma = 0.6 * f.timeout_ewma + 0.4;
                    if (auto vh = f.version_hash.find(timed_ver); vh != f.version_hash.end()) {
                        auto& pf = sat_fb[vh->second];
                        pf.timeout_ewma = 0.6 * pf.timeout_ewma + 0.4;
                        pf.ewma_wait = std::max(pf.ewma_wait, buf_drain_s);
                        pf.last_update = now;
                    }
                }
            }
            if (now-f.last > .25) continue;
            f.rate = f.rate ? (1.0 - rate_alpha)*f.rate + (rate_alpha*rate_scale)*f.bits
                            : rate_scale*f.bits;
            f.bits = 0;
            active.push_back(key);
            ranks[{key.src,key.dst}].push_back(key.flow);
            account(f.installed,f.rate);
        }
        std::ranges::sort(active, [&](Key a, Key b){
            return std::pair{-flows.at(a).rate,a} < std::pair{-flows.at(b).rate,b};
        });
        if (wcmp_ewma) {
            // Intermediate honest baseline: proportional delay-weighted WCMP with
            // 256-slot exact minimal-migration (Total-Variation) mapping per (sat, dst).
            std::map<unsigned, std::vector<Key>> by_dst;
            for (auto key : active) by_dst[key.dst].push_back(key);
            for (auto& [dst, dkeys] : by_dst) {
                const auto& pool = candidates(sat, dst, now);
                const auto& g = graph(dst, now);
                const auto local = observe(sat, dst);
                std::vector<const CorridorPath*> legal_paths;
                std::vector<std::uint64_t> legal_hashes;
                std::vector<double> costs;
                double min_cost = infinity;
                for (const auto& p : pool) {
                    if (p.size() == 1 && local.exit_down) continue;
                    bool broken = false;
                    for (unsigned j = 1; j < p.size(); ++j) {
                        if (local.failed.contains({p[j - 1], p[j]})) { broken = true; break; }
                    }
                    if (broken) continue;
                    const double wait = p.size() == 1 ? 0.0
                        : local.waits[index(corridor_port(topology_, sat, p[1]))];
                    const std::uint64_t ph = corridor_path_hash(p);
                    double fb_wait = 0.0, fb_to = 0.0;
                    if (cfg_.feedback_enabled) {
                        if (auto it = sat_fb.find(ph); it != sat_fb.end() &&
                            std::isfinite(it->second.last_update) &&
                            now >= it->second.last_update &&
                            now - it->second.last_update <= 1.0) {
                            const double decay = std::exp(-(now - it->second.last_update) / 0.5);
                            fb_wait = decay * it->second.ewma_wait;
                            fb_to = decay * it->second.timeout_ewma * 0.05;
                        }
                    }
                    const double c = (wcmp_no_prop ? 0.0 : g.cost(p)) + 4.0 * wait + 2.0 * fb_wait + 2.0 * fb_to;
                    legal_paths.push_back(&p);
                    legal_hashes.push_back(ph);
                    costs.push_back(c);
                    min_cost = std::min(min_cost, c);
                }
                if (legal_paths.empty()) continue;
                const std::size_t L = legal_paths.size();
                auto& tbl = slot_tables_[{sat, dst}];
                std::vector<double> w(L, 0.0);
                double wsum = 0.0;
                constexpr double temp_s = 0.04;
                for (std::size_t i = 0; i < L; ++i) {
                    const double raw_w = std::exp(-std::min(20.0, (costs[i] - min_cost) / temp_s));
                    w[i] = raw_w;
                    wsum += raw_w;
                }
                for (double& v : w) v /= std::max(1e-12, wsum);
                // Smooth EWMA on weights across epochs to damp probe jitter
                const double blend = 1.0 - std::exp(-epoch_s_ / 0.15);
                if (!tbl.weights.empty()) {
                    double bsum = 0.0;
                    for (std::size_t i = 0; i < L; ++i) {
                        const auto it = tbl.weights.find(legal_hashes[i]);
                        const double prev = (it != tbl.weights.end()) ? it->second : (1.0 / double(L));
                        w[i] = (1.0 - blend) * prev + blend * w[i];
                        bsum += w[i];
                    }
                    for (double& v : w) v /= std::max(1e-12, bsum);
                }
                tbl.weights.clear();
                for (std::size_t i = 0; i < L; ++i) tbl.weights[legal_hashes[i]] = w[i];

                // Exact integer slot counts summing to M=256 (largest-remainder)
                constexpr unsigned M = SlotTable::kSlots;
                std::vector<unsigned> target(L, 0);
                std::vector<std::pair<double, std::size_t>> rems(L);
                unsigned used = 0;
                for (std::size_t i = 0; i < L; ++i) {
                    const double exact = w[i] * double(M);
                    target[i] = static_cast<unsigned>(std::floor(exact));
                    used += target[i];
                    rems[i] = {exact - double(target[i]), i};
                }
                std::sort(rems.begin(), rems.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                for (unsigned r = 0; used < M && r < L; ++r, ++used) {
                    ++target[rems[r].second];
                }

                // Update 256-slot table with exact maximal coupling (0 collateral migration)
                std::map<std::uint64_t, std::size_t> hash_to_idx;
                for (std::size_t i = 0; i < L; ++i) hash_to_idx[legal_hashes[i]] = i;
                if (!tbl.initialized) {
                    unsigned pos = 0;
                    for (std::size_t i = 0; i < L; ++i) {
                        for (unsigned c = 0; c < target[i]; ++c) tbl.slots[pos++] = legal_hashes[i];
                    }
                    // Deterministic stride shuffle so consecutive flow_ids spread across slots
                    std::array<std::uint64_t, M> shuffled{};
                    for (unsigned i = 0; i < M; ++i) {
                        shuffled[(i * 73U) & (M - 1U)] = tbl.slots[i];
                    }
                    tbl.slots = shuffled;
                    tbl.initialized = true;
                } else {
                    std::vector<unsigned> cur(L, 0);
                    for (unsigned i = 0; i < M; ++i) {
                        if (auto it = hash_to_idx.find(tbl.slots[i]); it != hash_to_idx.end()) {
                            ++cur[it->second];
                        }
                    }
                    std::vector<std::uint64_t> deficit;
                    deficit.reserve(M);
                    for (std::size_t i = 0; i < L; ++i) {
                        for (unsigned c = cur[i]; c < target[i]; ++c) deficit.push_back(legal_hashes[i]);
                    }
                    std::size_t dpos = 0;
                    for (unsigned i = 0; i < M && dpos < deficit.size(); ++i) {
                        auto it = hash_to_idx.find(tbl.slots[i]);
                        if (it == hash_to_idx.end()) {
                            tbl.slots[i] = deficit[dpos++];
                        } else if (cur[it->second] > target[it->second]) {
                            --cur[it->second];
                            tbl.slots[i] = deficit[dpos++];
                        }
                    }
                }

                // O(1) stateless slot lookup for every active flow to dst
                for (auto key : dkeys) {
                    auto& f = flows.at(key);
                    const std::uint64_t cur_h = f.installed.empty() ? 0ULL : corridor_path_hash(f.installed);
                    const bool cur_legal = !f.installed.empty() && hash_to_idx.contains(cur_h);
                    const bool expiring = !f.installed.empty() && lifetime(f.installed, key.dst, now) < 0.25;
                    const bool dwell_ok = !strict_paper_mode_ || !(cfg_.min_dwell_s > 0.0) ||
                        expiring || !std::isfinite(f.installed_at) ||
                        (now - f.installed_at >= cfg_.min_dwell_s - 1e-12);
                    const unsigned slot = unsigned(mix(mix(mix(seed_ ^ key.src) ^ key.dst) ^ key.flow) & (M - 1U));
                    const std::uint64_t want_h = tbl.slots[slot];
                    if (auto it = hash_to_idx.find(want_h); it != hash_to_idx.end()) {
                        if (!cur_legal || (dwell_ok && want_h != cur_h)) {
                            install(f, *legal_paths[it->second], now);
                        }
                    }
                }
            }
            continue;
        }
        for (auto key : active) {
            auto& f = flows.at(key);
            const auto& pool = candidates(sat,key.dst,now);
            if (cfg_.policy == "H") {
                const auto hash = mix(mix(mix(seed_^key.src)^key.dst)^key.flow);
                install(f, pool.empty() ? CorridorPath{} : pool[hash%pool.size()]);
                continue;
            }
            const auto& g = graph(key.dst,now);
            const auto local = observe(sat,key.dst);
            account(f.installed,-f.rate);
            const auto& ids = ranks.at({key.src,key.dst});
            const double rank = (std::ranges::find(ids,key.flow)-ids.begin()+.5)/ids.size();
            const double shift = (mix(mix(seed_^key.src)^key.dst)>>11)*0x1p-53;
            const auto role = std::size_t(std::fmod(rank+shift,1.)*pool.size());
            std::vector<std::pair<decltype(role_descriptor(g,f.installed)),CorridorPath>> ordered;
            for (const auto& p : pool) ordered.emplace_back(role_descriptor(g,p),p);
            std::ranges::sort(ordered);
            double best = infinity, old = infinity;
            CorridorPath chosen;
            for (unsigned k = 0; k < ordered.size(); ++k) {
                const auto& p = ordered[k].second;
                if (p.size()==1 && local.exit_down) continue;
                double rho = 0;
                for (unsigned j = 1; j < p.size(); ++j) {
                    const auto edge = std::pair{p[j-1],p[j]};
                    if (local.failed.contains(edge)) { rho = infinity; break; }
                    rho = std::max(rho,(loads[edge]+f.rate)/capacity_);
                }
                if (!std::isfinite(rho)) continue;
                const double wait = p.size()==1 ? 0 : local.waits[index(corridor_port(topology_,sat,p[1]))];
                const bool same = p == f.installed;
                double fb_wait = 0.0;
                double fb_timeout_pen = 0.0;
                if (c0_plus && cfg_.feedback_enabled) {
                    const std::uint64_t ph = corridor_path_hash(p);
                    if (auto it = sat_fb.find(ph); it != sat_fb.end() &&
                        std::isfinite(it->second.last_update) &&
                        now >= it->second.last_update &&
                        now - it->second.last_update <= 1.0) {
                        const double decay = std::exp(-(now - it->second.last_update) / 0.5);
                        fb_wait = decay * it->second.ewma_wait;
                        fb_timeout_pen = decay * it->second.timeout_ewma * 0.05;
                    }
                } else {
                    const auto feedback = same && cfg_.feedback_enabled
                        ? f.feedback[f.version].estimate(now) : CorridorEstimate{};
                    fb_wait = feedback.seconds;
                }
                const double excess = std::max(0.,rho-.85);
                const double cost = g.cost(p) + 4*wait + 2*fb_wait + 2*fb_timeout_pen
                                  + .1*excess*excess + .01*(k != role) + .005*(!same);
                if (same) old = cost;
                if (cost < best || (cost == best && p < chosen)) { best = cost; chosen = p; }
            }
            const bool expiring = !f.installed.empty() &&
                lifetime(f.installed, key.dst, now) < 0.25;
            const bool dwell_ok = !strict_paper_mode_ || !(cfg_.min_dwell_s > 0.0) ||
                expiring || !std::isfinite(f.installed_at) ||
                (now - f.installed_at >= cfg_.min_dwell_s - 1e-12);
            if (!std::isfinite(old) ||
                (dwell_ok && (old-best)*lifetime(chosen,key.dst,now) > .005))
                install(f,chosen,now);
            account(f.installed,f.rate);
        }
    }
}

bool CorridorForwarding::repair(PacketId id, unsigned sat, unsigned dst,
                                const CorridorLocal& local, Time now, bool steady) {
    if (cfg_.repair_enabled && repair_.repair(packets.at(id.value), topology_, graph(dst,now),
                                              sat,dst,local,generator_.hops,now)) {
        ++stats.repairs;
        return true;
    }
    ++stats.repair_drops;
    if (steady) ++stats.steady_repair_drops;
    return false;
}

void CorridorForwarding::admitted(PacketId id, const PacketArrival& a, Time now) {
    auto& packet = packets[id.value];
    if (!cfg_.feedback_enabled || (cfg_.policy != "C0" && cfg_.policy != "C0_plus" && cfg_.policy != "WCMP_EWMA" && cfg_.policy != "WCMP_CONG" && cfg_.policy != "learned") || packet.wire[H::cursor]) return;
    auto& f = ingress_.at(packet.get(H::source)).at({a.src_cell.value,a.dst_cell.value,a.flow_id.value});
    const auto raw_epoch = unsigned(std::floor((now + 1e-12) / epoch_s_));
    if (f.last_probe >= raw_epoch * epoch_s_ - 1e-12) return;
    const auto seq = packet.get(H::epoch);
    f.last_probe = now;
    const unsigned ver = packet.get(H::version,4);
    f.pending[seq] = {now,ver};
    if (auto vh = f.version_hash.find(ver); vh != f.version_hash.end()) {
        ++f.path_telemetry[vh->second].probes_sent;
    }
    packet.wire[H::flags] |= H::probe;
}

void CorridorForwarding::receive(const CorridorFeedback& fb, unsigned sat, Time now) {
    if (fb.header.get(H::source) != sat) return;
    const auto version = fb.header.get(H::version,4);
    for (auto& [key,f] : ingress_.at(sat)) {
        if (f.token != fb.header.get(H::token)) continue;
        auto it = f.pending.find(fb.sequence);
        if (it == f.pending.end() || it->second.second != version) return;
        auto sample = fb;
        sample.sent = it->second.first;
        auto& fc = f.feedback[version];
        if (fc.accept(sample,now,wait_quantum_s())) {
            ++stats.feedback_received;
            f.last_feedback_at = now;
            f.timeout_ewma *= 0.7;
            if (auto vh = f.version_hash.find(version); vh != f.version_hash.end()) {
                auto& pt = f.path_telemetry[vh->second];
                pt.ewma_wait = fc.ewma;
                pt.slope = fc.slope;
                pt.bottleneck_frac = fc.bottleneck_fraction;
                pt.sampled = fc.sampled;
                pt.received = fc.received;
                pt.repaired = fc.repaired;
                pt.localized_wait = fc.maximum > 0;
                pt.timeout_ewma *= 0.7;
                ++pt.probes_received;
                if (cfg_.policy == "C0_plus" || cfg_.policy == "WCMP_EWMA" || cfg_.policy == "WCMP_CONG") {
                    auto& pf = ingress_path_fb_[sat][vh->second];
                    pf.ewma_wait = std::isfinite(pf.last_update)
                        ? 0.5 * (pf.ewma_wait + fc.maximum) : fc.maximum;
                    pf.timeout_ewma *= 0.6;
                    pf.last_update = now;
                    const double rtt = std::max(0.0, now - sample.sent);
                    if (rtt > 0.0 && rtt < 2.0) {
                        auto it_r = sat_rtt_ewma_.find(sat);
                        sat_rtt_ewma_[sat] = (it_r == sat_rtt_ewma_.end())
                            ? rtt : (0.8 * it_r->second + 0.2 * rtt);
                    }
                }
            }
        }
        f.pending.erase(it);
        return;
    }
}

} // namespace leo_core
