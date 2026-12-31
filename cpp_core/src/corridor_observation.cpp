#include "leo_core/corridor_forwarding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace leo_core {

namespace {

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

auto path_role_descriptor(const CorridorGraph& g, const CorridorPath& p) {
    double high = -1.0, low = 1.0, offset = 0.0, first = 0.0, last = 0.0;
    for (unsigned j = 0; j < p.size(); ++j) {
        const auto [x, y, z] = g.positions[p[j]];
        const double lat = z / std::max(1e-9, std::hypot(x, y, z));
        high = std::max(high, lat);
        low = std::min(low, lat);
        const double lon = std::atan2(y, x);
        if (j) offset += std::remainder(lon - last, 2.0 * std::numbers::pi);
        if (j == 1) first = offset;
        last = lon;
    }
    return std::tuple{high, low, offset, first, p.size()};
}

} // namespace

std::uint64_t corridor_path_hash(const CorridorPath& path) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto node : path) {
        h ^= static_cast<std::uint64_t>(node) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return splitmix64(h ^ static_cast<std::uint64_t>(path.size()));
}

float corridor_clip_feature(double value) noexcept {
    if (!std::isfinite(value)) return 0.0f;
    return static_cast<float>(std::clamp(value, -4.0, 4.0));
}

bool legal_from_ingress(const CorridorPath& p, bool exit_down, const FailedEdges& failed) {
    if (p.empty()) return false;
    if (p.size() == 1) return !exit_down;
    for (std::size_t j = 1; j < p.size(); ++j)
        if (failed.contains({p[j-1], p[j]})) return false;
    return true;
}

void IngressMemory::remember(std::uint64_t hash, const CorridorPath& path) {
    if (path.empty()) throw std::invalid_argument("empty actor path");
    const auto [it, fresh] = paths.try_emplace(hash, path);
    if (!fresh) {
        if (it->second != path) throw std::logic_error("corridor path hash collision");
        return;
    }
    std::set<unsigned> nodes;
    for (auto node : path)
        if (node > 65535U || !nodes.insert(node).second)
            throw std::invalid_argument("actor requires simple uint16 paths");
}

void IngressMemory::snapshot(unsigned src, unsigned dst, unsigned flow,
                             const std::map<std::uint64_t, CorridorPathTelemetry>& samples,
                             Time now) {
    for (const auto& [hash, pt] : samples) {
        if ((pt.received <= now && now - pt.sampled <= .5) ||
            (pt.last_timeout <= now && now - pt.last_timeout <= 1.))
            reports[{src, dst, flow, hash}] = pt;
    }
}

double corridor_role_shift(std::uint64_t seed, unsigned src, unsigned dst) noexcept {
    return static_cast<double>(splitmix64(splitmix64(seed ^ src) ^ dst) >> 11) * 0x1p-53;
}

void init_actor(CorridorEpochBatch& batch, bool geo_v3) {
    auto& x = batch.actor.emplace();
    const std::size_t f = batch.num_flows, n = f * batch.max_slots;
    if (f > INT32_MAX || batch.max_slots > INT32_MAX) throw std::overflow_error("actor shape");
    if (geo_v3) {
        auto& spatial = x.spatial.emplace();
        spatial.geo_flow_x.resize(f * 6);
        spatial.geo_path_x.resize(n * 6);
    }
    x.flow_extra_x.resize(f * 2);
    x.path_extra_x.resize(n * 5);
    x.candidate_path_hashes.resize(n);
    x.present.resize(n);
    x.reason.resize(f);
    x.episode_generation.resize(f);
}

namespace {
Vec3 unit(Vec3 p) {
    const double n = std::hypot(p.x, p.y, p.z);
    if (!std::isfinite(n) || n < 1e-9) return {};
    return {p.x/n, p.y/n, p.z/n};
}

bool degenerate(Vec3 p) {
    return p.x == 0 && p.y == 0 && p.z == 0;
}
} // namespace

void append_corridor_geometry(CorridorEpochBatch& batch, const std::vector<Vec3>& eci) {
    auto& out = batch.actor.value().spatial.value();
    std::vector<Vec3> units;
    units.reserve(eci.size());
    for (auto p : eci) units.push_back(unit(p));
    const auto midpoint = [&](const CorridorPath& path) {
        Vec3 sum{};
        for (auto sat : path) {
            const auto u = units.at(sat);
            if (degenerate(u)) return Vec3{};
            sum = {sum.x + u.x, sum.y + u.y, sum.z + u.z};
        }
        return unit(sum);
    };

    for (unsigned row = 0; row < batch.num_flows; ++row) {
        const auto& paths = batch.candidate_paths[row];
        const auto start = std::size_t(row) * batch.max_slots;
        // Slot zero is HSP. Select the reference corridor purely from public
        // geometry (non-empty candidate sequences), independent of batch.valid
        // (which depends on failure ads, lifetime windows, and dwell locks).
        std::size_t ref = paths.size();
        double shortest = infinity;
        for (std::size_t k = 0; k < paths.size(); ++k) {
            const auto& path = paths[k];
            if (path.empty()) continue;
            if (k == 0) {
                ref = 0;
                break;
            }
            double length = 0.;
            for (std::size_t j = 1; j < path.size(); ++j) {
                const auto u = eci.at(path[j-1]), v = eci.at(path[j]);
                length += std::hypot(u.x-v.x, u.y-v.y, u.z-v.z);
            }
            if (length < shortest) {
                ref = k;
                shortest = length;
            }
        }
        if (ref == paths.size()) continue;
        const auto a = units.at(paths[ref].front()), b = units.at(paths[ref].back());
        if (degenerate(a) || degenerate(b)) continue;
        const double lon = std::atan2(a.y, a.x);
        const double delta = std::atan2(b.y, b.x) - lon;
        const double chord = std::hypot(a.x+b.x, a.y+b.y) < 1e-9
                           ? lon : std::atan2(a.y+b.y, a.x+b.x);
        const Vec3 normal = unit({a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x});
        const auto reference = midpoint(paths[ref]);
        const std::array flow{a.z, b.z, std::sin(lon), std::cos(lon), std::sin(delta), std::cos(delta)};
        std::ranges::transform(flow, out.geo_flow_x.begin() + row*6, corridor_clip_feature);
        for (std::size_t k = 0; k < paths.size(); ++k) {
            if (!batch.valid[start+k]) continue;
            const auto mid = k == ref ? reference : midpoint(paths[k]);
            if (degenerate(mid)) continue;
            const double dlon = std::atan2(mid.y, mid.x) - chord;
            const double side = mid.x*normal.x + mid.y*normal.y + mid.z*normal.z;
            const double sep = degenerate(reference) ? 0.0 :
                0.5 * std::hypot(mid.x-reference.x, mid.y-reference.y, mid.z-reference.z);
            const std::array path{mid.z, mid.z - 0.5*(a.z+b.z), std::sin(dlon), std::cos(dlon),
                                  std::clamp(side, -1.0, 1.0), std::min(sep, 1.0)};
            std::ranges::transform(path, out.geo_path_x.begin() + (start+k)*6, corridor_clip_feature);
        }
    }
}

namespace {
std::uint32_t arc(const CorridorPath& p, std::size_t end) {
    return (static_cast<std::uint32_t>(p[end-1]) << 16) | p[end];
}

// Deterministic reference reduction over the frozen, ingress-local reporter table.
void evidence(float* out, const IngressMemory& memory, Time now, const CorridorPath& p,
              const std::set<std::uint32_t>& edges, double wait_norm_s) {
    double weight = 0, wait = 0, bottleneck = 0, age = 0, risk = 0;
    for (const auto& [key, pt] : memory.reports) {
        const auto& r = memory.paths.at(std::get<3>(key));
        const auto hops = r.size() - 1;
        unsigned common = 0;
        for (std::size_t j = 1; j <= hops; ++j) common += edges.contains(arc(r, j));
        const double overlap = hops ? double(common) / hops : double(p == r);
        if (overlap == 0) continue;
        const double timeout_age = now - pt.last_timeout;
        if (timeout_age >= 0 && timeout_age <= 1)
            risk = std::max(risk, overlap * pt.timeout_ewma * std::exp(-timeout_age / .5));
        const double d = now - pt.sampled;
        if (!(std::isfinite(pt.sampled) && pt.sampled <= pt.received &&
              pt.received <= now && d <= .5)) continue;
        const double w = overlap * std::exp(-d / .25);
        if (pt.repaired) {
            risk = std::max(risk, w);
            continue;
        }
        weight += w;
        wait += w * (pt.ewma_wait / wait_norm_s);
        age += w * (d / .5);
        if (hops && pt.localized_wait) {
            const auto bn = std::clamp<long long>(std::llround(pt.bottleneck_frac * hops), 0, hops-1);
            if (edges.contains(arc(r, bn+1))) bottleneck += w;
        }
    }
    if (weight > 0) {
        out[0] = corridor_clip_feature(wait / weight);
        out[1] = corridor_clip_feature(bottleneck / weight);
        out[2] = corridor_clip_feature(age / weight);
        out[3] = corridor_clip_feature(weight / (1 + weight));
    }
    out[4] = corridor_clip_feature(risk);
}
} // namespace

void append_actor_row(CorridorEpochBatch& batch, unsigned row, const CorridorPath& installed,
                      const IngressMemory& memory, Time now, std::uint64_t salt,
                      const std::vector<std::uint8_t>& legal, bool locked, bool repaired,
                      bool expiring, std::uint32_t generation, double wait_norm_s) {
    auto& x = batch.actor.value();
    auto h = splitmix64(salt ^ 0x5350415449414c31ULL);
    for (auto field : batch.flow_keys.at(row)) h = splitmix64(h ^ field);
    const double angle = 2 * std::numbers::pi * ((h >> 11) * 0x1p-53);
    x.flow_extra_x[row*2] = static_cast<float>(std::sin(angle));
    x.flow_extra_x[row*2+1] = static_cast<float>(std::cos(angle));
    x.episode_generation[row] = generation;
    const auto count = std::ranges::count(legal, 1U);
    const auto keep = batch.keep_slot[row];
    x.reason[row] = locked | ((count == 0) << 1) | ((keep < 0 || !legal.at(keep)) << 2)
                    | (repaired << 3) | (expiring << 4) | ((count == 1) << 5);
    const auto& slots = batch.candidate_paths[row];
    if (slots.size() > batch.max_slots || slots.size() != legal.size())
        throw std::logic_error("actor candidate shape");
    std::set<std::uint64_t> hashes;
    for (unsigned k = 0; k < slots.size(); ++k) {
        const auto i = std::size_t(row) * batch.max_slots + k;
        if (!hashes.insert(x.candidate_path_hashes[i]).second)
            throw std::logic_error("duplicate candidate path");
        x.present[i] = 1;
        std::set<std::uint32_t> edges;
        for (unsigned j = 1; j < slots[k].size(); ++j) {
            const auto id = arc(slots[k], j);
            edges.insert(id);
            x.local_flow.push_back(row);
            x.local_slot.push_back(k);
            x.local_edge.push_back(std::bit_cast<std::int32_t>(id));
        }
        evidence(x.path_extra_x.data() + i*5, memory, now, slots[k], edges, wait_norm_s);
    }
    for (unsigned j = 1; j < installed.size(); ++j) {
        x.installed_flow.push_back(row);
        x.installed_edge.push_back(arc(installed, j));
    }
}

CorridorEpochBatch CorridorForwarding::begin_learned_epoch(Time now, const Local& observe) {
    if (!is_learned()) {
        throw std::logic_error("begin_learned_epoch requires corridor policy=learned");
    }
    if (pending_learned_.active) {
        throw std::logic_error("previous corridor epoch actions were not installed");
    }
    const std::uint64_t current_epoch = tick;
    ++tick;

    const double ewma_alpha = 1.0 - std::exp(-0.05 / 0.25);
    const unsigned max_slots = cfg_.k + 1;
    const double wait_norm_s = cfg_.buffer_norm_wait && isl_buffer_bits_ > 0.0
        ? std::max(1e-4, isl_buffer_bits_ / capacity_) : 0.1;

    CorridorEpochBatch batch;
    batch.done = false;
    batch.epoch = current_epoch;
    batch.time_s = now;
    batch.max_slots = max_slots;

    // Step 1: Collect active flows per ingress, advance EWMA rates & expire old probes.
    struct ActiveItem {
        unsigned sat;
        Key key;
        Flow* flow;
    };
    std::vector<ActiveItem> active_all;
    std::map<unsigned, std::map<std::pair<unsigned, unsigned>, double>> ingress_edge_loads;
    std::map<unsigned, std::array<double, 4>> ingress_dir_loads;
    std::map<unsigned, double> ingress_total_rates;
    std::map<unsigned, unsigned> ingress_active_counts;
    std::map<std::tuple<unsigned, unsigned, unsigned>, std::vector<unsigned>> od_flow_ids;

    for (auto& [sat, flows] : ingress_) {
        if (cfg_.actor_v2) memory_[sat].reports.clear();
        auto& edge_loads = ingress_edge_loads[sat];
        auto& dir_loads = ingress_dir_loads[sat];
        double total_rate = 0.0;
        unsigned active_cnt = 0;

        for (auto& [key, f] : flows) {
            while (!f.pending.empty() && now - f.pending.begin()->second.first > 0.5) {
                const unsigned ver = f.pending.begin()->second.second;
                if (auto vh = f.version_hash.find(ver); vh != f.version_hash.end()) {
                    auto& pt = f.path_telemetry[vh->second];
                    ++pt.probes_timed_out;
                    pt.last_timeout = now;
                    pt.timeout_ewma = 0.5 * pt.timeout_ewma + 0.5;
                }
                f.timeout_ewma = 0.5 * f.timeout_ewma + 0.5;
                f.pending.erase(f.pending.begin());
                ++stats.feedback_timeouts;
            }
            if (cfg_.actor_v2)
                memory_[sat].snapshot(key.src, key.dst, key.flow, f.path_telemetry, now);
            if (now - f.last > 0.25) {
                f.recent_bits = 0.0;
                f.bits = 0.0;
                continue;
            }
            const double inst_rate = 20.0 * f.recent_bits;
            f.prev_rate_250 = f.rate_ring[f.rate_ring_pos];
            f.ewma_rate = (f.ewma_rate > 0.0)
                ? (1.0 - ewma_alpha) * f.ewma_rate + ewma_alpha * inst_rate
                : inst_rate;
            f.rate = f.ewma_rate;
            f.rate_ring[f.rate_ring_pos] = f.ewma_rate;
            f.rate_ring_pos = (f.rate_ring_pos + 1U) % static_cast<unsigned>(f.rate_ring.size());

            active_all.push_back({sat, key, &f});
            od_flow_ids[{sat, key.src, key.dst}].push_back(key.flow);
            total_rate += f.ewma_rate;
            ++active_cnt;
            for (unsigned i = 1; i < f.installed.size(); ++i) {
                edge_loads[{f.installed[i - 1], f.installed[i]}] += f.ewma_rate;
            }
            if (f.installed.size() >= 2) {
                const auto d_idx = index(corridor_port(topology_, sat, f.installed[1]));
                dir_loads[d_idx] += f.ewma_rate;
            }
        }
        ingress_total_rates[sat] = total_rate;
        ingress_active_counts[sat] = active_cnt;
    }

    // Step 2: Build candidate slots per active flow; exclude unreachable flows (empty candidate pool)
    // from the actionable batch while still updating their causal rate accounting cleanly.
    struct ActionableItem {
        unsigned sat;
        Key key;
        Flow* flow;
        std::vector<CorridorPath> slots;
        int keep_idx{-1};
    };
    std::vector<ActionableItem> actionable;
    actionable.reserve(active_all.size());
    for (const auto& item : active_all) {
        const unsigned sat = item.sat;
        const Key key = item.key;
        Flow& f = *item.flow;
        const auto& pool = candidates(sat, key.dst, now);
        std::vector<CorridorPath> slots;
        slots.reserve(max_slots);
        int keep_idx = -1;
        for (const auto& p : pool) {
            if (slots.size() >= cfg_.k) break;
            if (p == f.installed) keep_idx = static_cast<int>(slots.size());
            slots.push_back(p);
        }
        if (keep_idx < 0 && !f.installed.empty() && f.installed.front() == sat &&
            f.installed.size() - 1 <= generator_.hops && slots.size() < max_slots) {
            bool geom_ok = geometry_.ground_look(SatId{f.installed.back()}, cells_[key.dst], now).visible;
            for (unsigned j = 1; geom_ok && j < f.installed.size(); ++j) {
                if (!geometry_.available_isl_range(SatId{f.installed[j - 1]}, SatId{f.installed[j]}, now)) {
                    geom_ok = false;
                }
            }
            if (geom_ok) {
                keep_idx = static_cast<int>(slots.size());
                slots.push_back(f.installed);
            }
        }
        if (slots.empty()) {
            // Unreachable under current geometry/max_hops: retain accounting, never expose all-invalid row.
            f.recent_bits = 0.0;
            f.bits = 0.0;
            continue;
        }
        actionable.push_back({sat, key, &f, std::move(slots), keep_idx});
    }

    const unsigned num_flows = static_cast<unsigned>(actionable.size());
    batch.num_flows = num_flows;
    batch.flow_keys.resize(num_flows);
    batch.flow_x.assign(static_cast<std::size_t>(num_flows) * corridor_flow_features, 0.0f);
    batch.path_x.assign(static_cast<std::size_t>(num_flows) * max_slots * corridor_path_features, 0.0f);
    batch.valid.assign(static_cast<std::size_t>(num_flows) * max_slots, 0U);
    batch.keep_slot.assign(num_flows, -1);
    batch.candidate_paths.resize(num_flows);
    if (cfg_.actor_v2) init_actor(batch, geo_v3_);

    // Step 3: Populate frozen strictly-causal observations for every actionable flow simultaneously.
    for (unsigned fi = 0; fi < num_flows; ++fi) {
        const unsigned sat = actionable[fi].sat;
        const Key key = actionable[fi].key;
        Flow& f = *actionable[fi].flow;

        batch.flow_keys[fi] = {sat, key.src, key.dst, key.flow};
        const auto& g = graph(key.dst, now);
        const auto local = observe(sat, key.dst);
        const auto& edge_loads = ingress_edge_loads[sat];
        const auto& dir_loads = ingress_dir_loads[sat];
        const auto& ids = od_flow_ids.at({sat, key.src, key.dst});
        const double rank = (static_cast<double>(std::ranges::find(ids, key.flow) - ids.begin()) + 0.5)
                            / std::max<std::size_t>(1U, ids.size());

        batch.candidate_paths[fi] = std::move(actionable[fi].slots);
        auto& slots = batch.candidate_paths[fi];
        const int keep_idx = actionable[fi].keep_idx;
        batch.keep_slot[fi] = keep_idx;

        // Flow features flow_x[fi, 0..15] (exact Section 4.2 schema).
        float* fx = batch.flow_x.data() + static_cast<std::size_t>(fi) * corridor_flow_features;
        const double max_dir_rate = *std::max_element(dir_loads.begin(), dir_loads.end());
        const double fb_aoi = (std::isfinite(f.last_feedback_at) && now >= f.last_feedback_at)
            ? (now - f.last_feedback_at) : 0.0;
        const double src_lon_rad = cells_[key.src].lon_deg * (std::numbers::pi / 180.0);
        const double dst_lon_rad = cells_[key.dst].lon_deg * (std::numbers::pi / 180.0);

        fx[0] = corridor_clip_feature(f.ewma_rate / capacity_);
        fx[1] = corridor_clip_feature(f.recent_bits / (0.05 * capacity_));
        fx[2] = corridor_clip_feature((f.ewma_rate - f.prev_rate_250) / capacity_);
        fx[3] = corridor_clip_feature(static_cast<double>(ids.size()) / 16.0);
        fx[4] = corridor_clip_feature(rank);
        fx[5] = corridor_clip_feature(static_cast<double>(ingress_active_counts[sat]) / 32.0);
        fx[6] = corridor_clip_feature(std::isfinite(f.last_switch_at) ? (now - f.last_switch_at) : 0.0);
        fx[7] = corridor_clip_feature(std::isfinite(f.installed_at) ? (now - f.installed_at) : 0.0);
        fx[8] = corridor_clip_feature(ingress_total_rates[sat] / (4.0 * capacity_));
        fx[9] = corridor_clip_feature(max_dir_rate / capacity_);
        fx[10] = corridor_clip_feature(fb_aoi / 0.5);
        fx[11] = corridor_clip_feature(f.timeout_ewma * 4.0);
        fx[12] = corridor_clip_feature(std::sin(src_lon_rad));
        fx[13] = corridor_clip_feature(std::cos(src_lon_rad));
        fx[14] = corridor_clip_feature(std::sin(dst_lon_rad));
        fx[15] = corridor_clip_feature(std::cos(dst_lon_rad));

        // Reset per-50ms arrival counter after snapshotting flow_x[1].
        f.recent_bits = 0.0;
        f.bits = 0.0;

        if (slots.empty()) continue;

        // Precompute pool-level statistics for permutation-equivariant candidate features.
        unsigned min_hops = corridor_limit;
        std::map<std::pair<unsigned, unsigned>, unsigned> edge_freq;
        std::vector<std::pair<decltype(path_role_descriptor(g, slots[0])), unsigned>> role_order;
        role_order.reserve(slots.size());
        for (unsigned s = 0; s < slots.size(); ++s) {
            const auto& p = slots[s];
            min_hops = std::min<unsigned>(min_hops, static_cast<unsigned>(p.size() - 1));
            for (unsigned j = 1; j < p.size(); ++j) {
                ++edge_freq[{p[j - 1], p[j]}];
            }
            role_order.emplace_back(path_role_descriptor(g, p), s);
        }
        std::ranges::sort(role_order);
        std::vector<unsigned> slot_role_idx(slots.size(), 0U);
        for (unsigned r = 0; r < role_order.size(); ++r) {
            slot_role_idx[role_order[r].second] = r;
        }
        const double shift = corridor_role_shift(geo_v3_ ? 0 : seed_, key.src, key.dst);
        const double target_role = std::fmod(rank + shift, 1.0) * static_cast<double>(slots.size());

        // Precompute self-installed edge set for exact overlap & load subtraction.
        std::set<std::pair<unsigned, unsigned>> self_edges;
        for (unsigned j = 1; j < f.installed.size(); ++j) {
            self_edges.emplace(f.installed[j - 1], f.installed[j]);
        }

        // First pass: check geometric + causal failure legality of each slot.
        std::vector<std::uint8_t> geom_valid(slots.size(), 0U);
        bool keep_repaired = false;
        for (unsigned s = 0; s < slots.size(); ++s) {
            const auto& p = slots[s];
            const bool ok = legal_from_ingress(p, local.exit_down, local.failed);
            geom_valid[s] = ok ? 1U : 0U;

            const auto ph = corridor_path_hash(p);
            if (batch.actor) {
                memory_[sat].remember(ph, p);
                batch.actor->candidate_path_hashes[std::size_t(fi)*max_slots+s] = ph;
            }
            const auto pt_it = f.path_telemetry.find(ph);
            const bool pt_valid = (pt_it != f.path_telemetry.end()) &&
                                  std::isfinite(pt_it->second.received) &&
                                  now >= pt_it->second.received &&
                                  (now - pt_it->second.sampled) <= 0.5;
            if (static_cast<int>(s) == keep_idx && pt_valid && pt_it->second.repaired) {
                keep_repaired = true;
            }

            // Populate path_x[fi, s, 0..31].
            float* px = batch.path_x.data()
                      + (static_cast<std::size_t>(fi) * max_slots + s) * corridor_path_features;
            const unsigned hops = static_cast<unsigned>(p.size() - 1);
            double geom_prop = 0.0;
            double max_hop_prop = 0.0;
            double max_lat = -1.0, min_lat = 1.0;
            double cum_lon = 0.0, last_lon = 0.0;
            double overlap_sum = 0.0;
            double max_other_load = 0.0;

            for (unsigned j = 0; j < p.size(); ++j) {
                const auto [x, y, z] = g.positions[p[j]];
                const double norm = std::max(1e-9, std::hypot(x, y, z));
                const double lat_s = z / norm;
                max_lat = std::max(max_lat, lat_s);
                min_lat = std::min(min_lat, lat_s);
                const double lon = std::atan2(y, x);
                if (j > 0) {
                    cum_lon += std::remainder(lon - last_lon, 2.0 * std::numbers::pi);
                    const unsigned u = p[j - 1], v = p[j];
                    double hop_s = 0.0;
                    for (const auto& e : g.edges[u]) {
                        if (e.to == v) { hop_s = e.seconds; break; }
                    }
                    geom_prop += hop_s;
                    max_hop_prop = std::max(max_hop_prop, hop_s);
                    if (slots.size() > 1) {
                        const unsigned cnt = edge_freq[{u, v}];
                        if (cnt > 1) {
                            overlap_sum += static_cast<double>(cnt - 1) / static_cast<double>(slots.size() - 1);
                        }
                    }
                    double eload = 0.0;
                    if (auto lit = edge_loads.find({u, v}); lit != edge_loads.end()) {
                        eload = lit->second;
                        if (self_edges.contains({u, v})) {
                            eload = std::max(0.0, eload - f.ewma_rate);
                        }
                    }
                    max_other_load = std::max(max_other_load, eload);
                }
                last_lon = lon;
            }

            // First-hop azimuth (pure public geometry).
            double az_sin = 0.0, az_cos = 1.0;
            if (p.size() >= 2) {
                const auto [x0, y0, z0] = g.positions[p[0]];
                const auto [x1, y1, z1] = g.positions[p[1]];
                const double lon0 = std::atan2(y0, x0), lat0 = std::asin(std::clamp(z0 / std::max(1e-9, std::hypot(x0, y0, z0)), -1.0, 1.0));
                const double lon1 = std::atan2(y1, x1), lat1 = std::asin(std::clamp(z1 / std::max(1e-9, std::hypot(x1, y1, z1)), -1.0, 1.0));
                const double dlon = std::remainder(lon1 - lon0, 2.0 * std::numbers::pi);
                const double dlat = lat1 - lat0;
                const double az = std::atan2(dlon * std::cos(lat0), dlat);
                az_sin = std::sin(az);
                az_cos = std::cos(az);
            }

            const double life_s = lifetime(p, key.dst, now);
            const auto look = geometry_.ground_look(SatId{p.back()}, cells_[key.dst], now);
            const double elev_rad = look.elevation_deg * (std::numbers::pi / 180.0);
            const double elev_margin = look.visible ? std::max(0.0, elev_rad - min_elev_rad_) : 0.0;
            const double mean_overlap = hops > 0 ? (overlap_sum / static_cast<double>(hops)) : 0.0;

            const bool is_cur = (static_cast<int>(s) == keep_idx);
            const bool same_first = (!f.installed.empty() && p.size() >= 2 && f.installed.size() >= 2 && p[1] == f.installed[1])
                                 || (p.size() == 1 && f.installed.size() == 1 && p[0] == f.installed[0]);
            unsigned shared_pref = 0;
            const unsigned min_len = static_cast<unsigned>(std::min(p.size(), f.installed.size()));
            while (shared_pref < min_len && p[shared_pref] == f.installed[shared_pref]) ++shared_pref;
            const double pref_ratio = hops > 0 ? static_cast<double>(shared_pref > 0 ? shared_pref - 1 : 0) / static_cast<double>(hops)
                                               : (is_cur ? 1.0 : 0.0);

            double first_wait = 0.0, first_occ = 0.0, first_rate = 0.0;
            bool nbr_val = false;
            double nbr_ddv = 0.0, ddv_innov = 0.0, nbr_aoi = 0.0;
            if (p.size() >= 2) {
                const auto d_idx = index(corridor_port(topology_, sat, p[1]));
                first_wait = local.waits[d_idx];
                first_occ = local.occ[d_idx];
                first_rate = dir_loads[d_idx];
                if (f.installed.size() >= 2 && f.installed[1] == p[1]) {
                    first_rate = std::max(0.0, first_rate - f.ewma_rate);
                }
                nbr_val = local.nbr_valid[d_idx] && std::isfinite(local.nbr_ddv[d_idx]);
                if (nbr_val) {
                    nbr_ddv = local.nbr_ddv[d_idx];
                    ddv_innov = std::isfinite(local.self_ddv) ? (local.self_ddv - nbr_ddv) : 0.0;
                    nbr_aoi = local.nbr_aoi[d_idx];
                }
            }

            double second_occ = 0.0;
            bool second_val = false;
            if (p.size() >= 3) {
                if (auto sit = local.second_hop_occ.find({p[1], p[2]}); sit != local.second_hop_occ.end()) {
                    second_occ = sit->second;
                    second_val = true;
                }
            }

            double fb_wait = 0.0, fb_slope = 0.0, fb_bn = 0.0, fb_age = 0.0;
            double fb_timeout_or_rep = 0.0;
            if (pt_valid) {
                fb_wait = pt_it->second.ewma_wait;
                fb_slope = pt_it->second.slope;
                fb_bn = pt_it->second.bottleneck_frac;
                fb_age = now - pt_it->second.sampled;
            }
            if (pt_it != f.path_telemetry.end()) {
                const bool recent_to = std::isfinite(pt_it->second.last_timeout) && (now - pt_it->second.last_timeout) <= 1.0;
                const double to_val = recent_to ? pt_it->second.timeout_ewma : 0.0;
                fb_timeout_or_rep = std::max(pt_valid && pt_it->second.repaired ? 1.0 : 0.0, to_val);
            }

            const double r_dist = std::abs(static_cast<double>(slot_role_idx[s]) - target_role);
            const double circ_dist = std::min(r_dist, static_cast<double>(slots.size()) - r_dist);
            const double role_score = 1.0 - 2.0 * circ_dist / std::max(1.0, static_cast<double>(slots.size()));

            px[0] = corridor_clip_feature(static_cast<double>(hops) / 64.0);
            px[1] = corridor_clip_feature(static_cast<double>(hops - min_hops) / 64.0);
            px[2] = corridor_clip_feature(geom_prop / 0.25);
            px[3] = corridor_clip_feature(max_hop_prop / 0.05);
            px[4] = corridor_clip_feature(max_lat);
            px[5] = corridor_clip_feature(min_lat);
            px[6] = corridor_clip_feature(az_sin);
            px[7] = corridor_clip_feature(az_cos);
            px[8] = corridor_clip_feature(cum_lon / std::numbers::pi);
            px[9] = corridor_clip_feature(life_s);
            px[10] = corridor_clip_feature(elev_margin / (0.5 * std::numbers::pi));
            px[11] = corridor_clip_feature(mean_overlap);
            px[12] = is_cur ? 1.0f : 0.0f;
            px[13] = same_first ? 1.0f : 0.0f;
            px[14] = corridor_clip_feature(pref_ratio);
            px[15] = corridor_clip_feature(first_wait / wait_norm_s);
            px[16] = corridor_clip_feature(first_occ);
            px[17] = corridor_clip_feature(first_rate / capacity_);
            px[18] = nbr_val ? 1.0f : 0.0f;
            px[19] = corridor_clip_feature(nbr_ddv / 0.25);
            px[20] = corridor_clip_feature(ddv_innov / 0.1);
            px[21] = corridor_clip_feature(nbr_aoi / 0.5);
            px[22] = corridor_clip_feature(second_occ);
            px[23] = second_val ? 1.0f : 0.0f;
            px[24] = corridor_clip_feature(fb_wait / wait_norm_s);
            px[25] = corridor_clip_feature(fb_slope);
            px[26] = corridor_clip_feature(fb_bn);
            px[27] = corridor_clip_feature(fb_age / 0.5);
            px[28] = pt_valid ? 1.0f : 0.0f;
            px[29] = corridor_clip_feature(fb_timeout_or_rep);
            px[30] = corridor_clip_feature(max_other_load / capacity_);
            px[31] = corridor_clip_feature(role_score);
        }

        // Enforce pre-sampling minimum dwell mask (Section 4.3):
        // Keep current path locked while dwell < min_dwell_s UNLESS current path failed/repaired/expiring.
        const bool lock_dwell = (cfg_.min_dwell_s > 0.0) &&
                                (keep_idx >= 0) &&
                                (geom_valid[static_cast<std::size_t>(keep_idx)] != 0U) &&
                                std::isfinite(f.installed_at) &&
                                ((now - f.installed_at) + 1e-9 < cfg_.min_dwell_s) &&
                                !keep_repaired &&
                                (lifetime(slots[static_cast<std::size_t>(keep_idx)], key.dst, now) >= 0.25);

        std::uint8_t* vrow = batch.valid.data() + static_cast<std::size_t>(fi) * max_slots;
        unsigned any_valid = 0;
        for (unsigned s = 0; s < slots.size(); ++s) {
            const std::uint8_t ok = lock_dwell ? (static_cast<int>(s) == keep_idx ? 1U : 0U) : geom_valid[s];
            vrow[s] = ok;
            any_valid += ok;
        }
        // Fallback if all local edges are marked failed: allow slot 0 so packet can enter local repair.
        if (!any_valid && !slots.empty()) {
            vrow[0] = 1U;
        }
        if (batch.actor)
            append_actor_row(batch, fi, f.installed, memory_.at(sat), now, cfg_.identity_salt,
                             geom_valid, lock_dwell, keep_repaired,
                             keep_idx >= 0 && lifetime(slots[keep_idx], key.dst, now) < .25,
                             f.episode_generation, wait_norm_s);
    }

    if (geo_v3_ && num_flows) append_corridor_geometry(batch, geometry_.eci_positions(now));

    pending_learned_.active = true;
    pending_learned_.epoch = current_epoch;
    pending_learned_.time_s = now;
    pending_learned_.max_slots = max_slots;
    pending_learned_.flow_keys = batch.flow_keys;
    pending_learned_.valid = batch.valid;
    pending_learned_.candidate_paths = batch.candidate_paths;
    return batch;
}

void CorridorForwarding::apply_learned_actions(std::uint64_t epoch,
                                               std::span<const CorridorSelection> actions,
                                               Time now) {
    if (!pending_learned_.active) {
        throw std::logic_error("no pending corridor epoch awaiting actions");
    }
    if (epoch != pending_learned_.epoch) {
        throw std::invalid_argument("corridor action epoch mismatch");
    }
    if (std::abs(now - pending_learned_.time_s) > 1e-12) {
        throw std::logic_error("corridor action timestamp does not match pending observation time");
    }
    const unsigned num_flows = static_cast<unsigned>(pending_learned_.flow_keys.size());
    if (actions.size() != num_flows) {
        throw std::invalid_argument("corridor action count does not match active flow count");
    }
    const unsigned max_slots = pending_learned_.max_slots;
    // Phase 1: Pure read-only validation of the ENTIRE batch before any state mutation (atomic install).
    std::vector<Flow*> targets(num_flows, nullptr);
    for (unsigned fi = 0; fi < num_flows; ++fi) {
        const auto& sel = actions[fi];
        const auto& exp = pending_learned_.flow_keys[fi];
        if (sel.sat != exp[0] || sel.src_cell != exp[1] || sel.dst_cell != exp[2] || sel.flow_id != exp[3]) {
            throw std::invalid_argument("corridor action flow key mismatch");
        }
        const auto& slots = pending_learned_.candidate_paths[fi];
        if (sel.action >= slots.size() ||
            pending_learned_.valid[static_cast<std::size_t>(fi) * max_slots + sel.action] == 0U) {
            throw std::invalid_argument("corridor action violates causal validity mask");
        }
        auto sat_it = ingress_.find(sel.sat);
        if (sat_it == ingress_.end()) {
            throw std::invalid_argument("corridor action references unknown ingress satellite");
        }
        auto flow_it = sat_it->second.find({sel.src_cell, sel.dst_cell, sel.flow_id});
        if (flow_it == sat_it->second.end()) {
            throw std::invalid_argument("corridor action references unknown flow");
        }
        targets[fi] = &flow_it->second;
    }
    // Phase 2: All actions validated — commit atomically.
    for (unsigned fi = 0; fi < num_flows; ++fi) {
        install(*targets[fi], pending_learned_.candidate_paths[fi][actions[fi].action], now);
    }
    pending_learned_.active = false;
    pending_learned_.flow_keys.clear();
    pending_learned_.valid.clear();
    pending_learned_.candidate_paths.clear();
}

} // namespace leo_core
