#include "leo_core/corridor_fluid.hpp"
#include "leo_core/corridor_ads.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace leo_core {

namespace {

constexpr std::uint32_t kCalSize = 2048U; // Covers >2.0s propagation at 1ms, >1.0s at 0.5ms.
constexpr double kHeaderBits = 256.0;

std::uint64_t fluid_mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

auto fluid_role_desc(const CorridorGraph& g, const CorridorPath& p) {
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

struct PublicGeomSnap {
    std::vector<std::uint8_t> edge_geom_up;
    std::vector<double> edge_prop_s;
};

struct PoolParamsKey {
    unsigned k{};
    std::uint64_t edge_pen_bits{};
    std::uint64_t node_pen_bits{};
    unsigned max_hops{};

    auto operator<=>(const PoolParamsKey&) const = default;
};

struct PublicGeomIdentity {
    std::uint32_t n_sats{};
    std::uint32_t planes{};
    std::uint64_t altitude_bits{};
    std::uint64_t inclination_bits{};
    std::uint64_t epoch_bits{};
    std::uint64_t min_elev_bits{};
    std::uint64_t polar_lat_bits{};
    std::uint64_t max_intra_bits{};
    std::uint64_t max_inter_bits{};
    std::uint64_t min_isl_clearance_bits{};
    std::uint8_t walker{};
    bool geometry_loss{};
    bool cross_seam_isl{};
    std::uint8_t topology_kind{};
    std::uint64_t isl_pat_acq_bits{};
    bool has_ephemeris{};
    std::uint64_t eph_dt_bits{};
    std::uint32_t eph_steps{};
    std::uint32_t eph_sats{};
    std::vector<std::uint32_t> edge_dst;
    std::vector<double> eph_xyz; // Exact complete ECEF coordinate table (zero sampling ambiguity).

    // Per-identity lifetime-safe caches (BLOCKER 111-A2): NEVER keyed by raw pointer in a global map!
    mutable std::mutex cache_mu;
    mutable std::map<unsigned, std::shared_ptr<const PublicGeomSnap>> geoms;
    mutable std::map<std::tuple<unsigned, std::uint64_t, std::uint64_t>,
                     std::shared_ptr<const CorridorGraph>> graphs;
    mutable std::map<std::tuple<PoolParamsKey, unsigned, unsigned, std::uint64_t, std::uint64_t>,
                     std::shared_ptr<const CorridorPool>> pools;

    bool operator==(const PublicGeomIdentity& o) const noexcept {
        return n_sats == o.n_sats && planes == o.planes &&
               altitude_bits == o.altitude_bits && inclination_bits == o.inclination_bits &&
               epoch_bits == o.epoch_bits && min_elev_bits == o.min_elev_bits &&
               polar_lat_bits == o.polar_lat_bits && max_intra_bits == o.max_intra_bits &&
               max_inter_bits == o.max_inter_bits &&
               min_isl_clearance_bits == o.min_isl_clearance_bits && walker == o.walker &&
               geometry_loss == o.geometry_loss && cross_seam_isl == o.cross_seam_isl &&
               topology_kind == o.topology_kind && isl_pat_acq_bits == o.isl_pat_acq_bits &&
               has_ephemeris == o.has_ephemeris && eph_dt_bits == o.eph_dt_bits &&
               eph_steps == o.eph_steps && eph_sats == o.eph_sats &&
               edge_dst == o.edge_dst && eph_xyz == o.eph_xyz;
    }
};

struct PublicFluidCache {
    static constexpr std::size_t kMaxIdentities = 4U;
    std::mutex mu;
    // True LRU list (front = most recently used, back = least recently used).
    std::list<std::pair<std::uint64_t, std::shared_ptr<const PublicGeomIdentity>>> lru;

    std::shared_ptr<const PublicGeomIdentity> intern_identity(
        std::uint64_t hash, std::shared_ptr<PublicGeomIdentity> cand) {
        std::lock_guard<std::mutex> lock(mu);
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (it->first == hash && *(it->second) == *cand) {
                lru.splice(lru.begin(), lru, it); // True LRU recency refresh!
                return lru.front().second;
            }
        }
        while (lru.size() >= kMaxIdentities) {
            lru.pop_back(); // Any live simulator holding a shared_ptr keeps its own private cache safely!
        }
        std::shared_ptr<const PublicGeomIdentity> created = std::move(cand);
        lru.emplace_front(hash, created);
        return created;
    }
};

PublicFluidCache& public_fluid_cache() {
    static PublicFluidCache cache;
    return cache;
}

std::uint64_t double_bits(double v) noexcept {
    if (v == 0.0) v = 0.0; // Canonicalize -0.0 == +0.0
    std::uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

} // namespace

class CorridorFluidSim::Impl {
public:
    struct ArrivalBin {
        std::uint32_t flow_idx{};
        std::uint32_t pkt_count{};
        double emit_time_s{};
        double payload_bits{};
        double wire_bits{};
        std::uint64_t seq_begin{};
        std::uint64_t seq_end{};
        bool steady{};
    };

    struct Cohort {
        std::uint32_t flow_idx{};
        std::uint32_t path_id{};
        std::uint32_t hop{};
        std::uint32_t pkt_count{};
        double emit_time_s{};
        double arr_time_s{};
        double wire_bits{};
        double payload_bits{};
        double remaining_bits{};
        double front_rem_bits{};
        double max_wait_s{};
        std::uint32_t bottleneck_hop{};
        std::uint64_t seq_begin{};
        std::uint64_t seq_end{};
        std::uint8_t repairs{};
        bool steady{};
        bool is_probe{};
        bool repaired{};
        std::uint64_t path_hash{};
        std::uint32_t probe_seq{};
        Time probe_sent{};
        std::uint32_t source_sat{};
        std::uint64_t decision_epoch{};
        std::uint32_t flow_idx_at_epoch{std::numeric_limits<std::uint32_t>::max()};
        std::uint32_t install_version{};
    };

    struct IslQueue {
        std::deque<Cohort> fifo;
        double waiting_bits{};
        double busy_bits_epoch{};
        std::uint64_t admitted_pkts_epoch{};
        std::uint64_t dropped_pkts_epoch{};
        Time tick_cur_t{-1.0};
        std::uint64_t tick_cur_tk{std::numeric_limits<std::uint64_t>::max()};
        bool active{false};
    };

    struct DownQueue {
        std::deque<Cohort> fifo;
        double waiting_bits{};
        Time tick_cur_t{-1.0};
        std::uint64_t tick_cur_tk{std::numeric_limits<std::uint64_t>::max()};
        bool in_service{false};
        bool active{false};
    };

    struct UplinkItem {
        ArrivalBin bin;
        double pkt_payload_bits{};
        double front_rem_bits{};
        double remaining_bits{};
    };

    struct UplinkQueue {
        std::deque<UplinkItem> fifo;
        double waiting_bits{};
        bool in_service{false};
        bool active{false};
    };

    struct UpFlight {
        Time arr_time_s{};
        std::uint32_t sat{};
        ArrivalBin bin;
    };

    struct DownFlight {
        Time deliv_time_s{};
        Cohort cohort;
    };

    struct PendingReturn {
        Time next_hop_at{};
        std::uint32_t flow_idx{};
        std::uint32_t source_sat{};
        std::uint64_t path_hash{};
        std::uint32_t probe_seq{};
        Time sent{};
        double max_wait_s{};
        double bottleneck_frac{};
        bool repaired{};
        std::vector<std::uint32_t> rev_nodes; // [exit, ..., source_sat]
        std::uint32_t hop{};
    };

    struct IngressFlowState {
        std::uint32_t installed_path_id{std::numeric_limits<std::uint32_t>::max()};
        CorridorPath installed;
        std::uint64_t installed_hash{};
        std::uint32_t version{}, episode_generation{};
        std::uint64_t decision_epoch{};
        std::uint32_t flow_idx_at_epoch{std::numeric_limits<std::uint32_t>::max()};
        Time last_seen{-infinity};
        Time installed_at{-infinity};
        Time last_switch_at{-infinity};
        Time last_feedback_at{-infinity};
        Time last_probe_at{-infinity};
        double rate{};
        double ewma_rate{};
        double prev_rate_250{};
        std::array<double, 5> rate_ring{};
        unsigned rate_ring_pos{};
        double recent_bits{};
        double timeout_ewma{};
        double credit{};
        Time refill_at{};
        const CorridorSchedule* scheduled{};
        std::map<std::uint32_t, std::pair<Time, std::uint64_t>> pending_probes;
        std::map<std::uint64_t, CorridorPathTelemetry> path_telemetry;
    };

    struct FlowState {
        std::uint32_t src_cell{};
        std::uint32_t dst_cell{};
        std::uint32_t flow_id{};
        std::map<std::uint32_t, IngressFlowState> by_sat; // Strictly ingress-isolated telemetry!
        std::uint64_t max_seq_delivered{};
        bool has_delivered{false};
    };

    struct PendingLearned {
        bool active{false};
        std::uint64_t epoch{};
        Time time_s{};
        unsigned max_slots{};
        std::vector<std::pair<std::uint32_t, std::uint32_t>> flow_targets; // (flow_idx, sat)
        std::vector<std::array<unsigned, 4>> flow_keys;
        std::vector<std::uint8_t> valid;
        std::vector<std::vector<CorridorPath>> candidate_paths;
    };

    // Immutable per-episode world tables shared with zero-copy across branch clones.
    struct SharedWorld {
        std::vector<GroundPoint> cells;
        std::vector<OutageEvent> outages;
        Topology topology;
        std::vector<std::uint32_t> edge_dst;
        std::vector<std::uint64_t> outage_ticks;
        std::vector<std::vector<ArrivalBin>> arrivals_by_tick;
        std::vector<ArrivalBin> late_arrivals;
        // Source counts at decision boundaries, independent of admission and tick rounding.
        std::vector<std::uint64_t> steady_prefix;
        std::map<std::tuple<unsigned, unsigned, unsigned, unsigned>, std::vector<CorridorSchedule>> schedules;
        std::shared_ptr<const PublicGeomIdentity> public_geom_owner;

        SharedWorld(std::span<const GroundPoint> c,
                    std::span<const OutageEvent> o,
                    Topology t)
            : cells(c.begin(), c.end()),
              outages(o.begin(), o.end()),
              topology(std::move(t)) {}
    };

    struct DecisionKey {
        std::uint64_t epoch{};
        std::array<std::uint32_t, 4> flow_key{};
        std::uint32_t flow_idx_at_epoch{std::numeric_limits<std::uint32_t>::max()};
        std::uint32_t install_version{};
        std::uint64_t path_hash{};
        FateKind kind{FateKind::policy};
        bool steady{};
        auto operator<=>(const DecisionKey&) const = default;
    };

    struct DelayPrefix {
        // Keep physical insertion order for legacy quantiles. Share the tail index too,
        // so replay never copies the parent's full histogram into every branch.
        std::vector<std::pair<double, std::uint32_t>> samples;
        std::vector<std::pair<double, std::uint64_t>> histogram;
    };

    struct EdgeWindowScratch {
        double open_queue_bits{};
        double offered_bits{};
        double admitted_bits{};
        double served_bits{};
        double dropped_bits{};
        double detached_bits{};
        double max_queue_bits{};
        double cap_bit_s{};
        double overflow_s{};
        std::uint64_t last_overflow_tick{std::numeric_limits<std::uint64_t>::max()};
    };

    static std::shared_ptr<SharedWorld> make_world(const SimConfig& config,
                                                   std::span<const GroundPoint> cells,
                                                   std::span<const OutageEvent> outages,
                                                   std::optional<Topology> topology) {
        return std::make_shared<SharedWorld>(
            cells, outages, topology ? std::move(*topology) : Topology(config.orbit));
    }

    Impl(SimConfig config,
         std::span<const GroundPoint> cells,
         std::span<const PacketArrival> trace,
         std::span<const OutageEvent> outages,
         std::optional<EphemerisTable> ephemeris,
         std::optional<Topology> topology,
         std::shared_ptr<const CorridorConfig> corridor,
         double step_ms)
        : world_mut_(make_world(config, cells, outages, std::move(topology))),
          world_(world_mut_),
          config_(std::move(config)),
          cells_(world_->cells),
          outages_(world_->outages),
          geometry_(ephemeris ? Geometry(config_.orbit, *ephemeris) : Geometry(config_.orbit)),
          topology_(world_->topology),
          cfg_(corridor ? *corridor : CorridorConfig{}),
          generator_{cfg_.k, cfg_.edge_penalty, cfg_.node_penalty, config_.max_hops},
          dt_s_(step_ms * 1e-3),
          n_sats_(topology_.size()),
          n_cells_(static_cast<std::uint32_t>(cells_.size())),
          isl_cap_bps_(config_.links[0].constant_bps),
          isl_buf_bits_(static_cast<double>(config_.links[0].buffer_bits)),
          up_cap_bps_(config_.links[1].constant_bps),
          up_buf_bits_(static_cast<double>(config_.links[1].buffer_bits)),
          down_cap_bps_(config_.links[2].constant_bps),
          down_buf_bits_(static_cast<double>(config_.links[2].buffer_bits)),
          min_elev_rad_(config_.orbit.min_elevation_deg * (std::numbers::pi / 180.0)),
          edge_dst_(world_->edge_dst),
          outage_ticks_(world_->outage_ticks),
          arrivals_by_tick_(world_->arrivals_by_tick),
          late_arrivals_(world_->late_arrivals),
          schedules_(world_->schedules) {
        if (!std::isfinite(step_ms) || step_ms <= 0.0 || step_ms > 10.0) {
            throw std::invalid_argument("CorridorFluidSim step_ms must be in (0, 10]");
        }
        const double ticks_50 = 0.05 / dt_s_;
        if (!std::isfinite(ticks_50) || std::abs(ticks_50 - std::round(ticks_50)) > 1e-6) {
            throw std::invalid_argument("CorridorFluidSim step_ms must evenly divide 50 ms decision epochs");
        }
        if (!std::isfinite(config_.duration_s) || config_.duration_s <= 0.0) {
            throw std::invalid_argument("CorridorFluidSim duration_s must be finite and positive");
        }
        if (!std::isfinite(isl_cap_bps_) || !(isl_cap_bps_ > 0.0)) {
            throw std::invalid_argument("CorridorFluidSim requires positive finite ISL constant_bps");
        }
        if (config_.control.corridor_geo_v3) cfg_.actor_v2 = true;
        if (cfg_.actor_v2 && n_sats_ > 65536)
            throw std::invalid_argument("v2 arc identifiers require uint16 nodes");
        if ((cfg_.actor_v2 || cfg_.fluid_failure_ads) && cfg_.policy != "learned")
            throw std::invalid_argument("v2 corridor flags require learned policy");
        generator_.validate();
        const bool oracle = cfg_.policy == "O1-path" || cfg_.policy == "O1-shaped";
        if ((!oracle && cfg_.policy != "H" && cfg_.policy != "C0" && cfg_.policy != "learned") ||
            oracle != !cfg_.schedule.empty()) {
            throw std::invalid_argument("CorridorFluidSim invalid corridor policy/schedule");
        }

        // Control overhead per directed ISL matching kernel.cpp (D-DV periodic advertisements).
        if (config_.control.enabled) {
            const double adv_bits = 800.0 + (config_.control.enable_ddv ? 16.0 * n_cells_ : 0.0);
            ctrl_bps_ = (4.0 * adv_bits) / std::max(1e-3, config_.control.interval_s);
        }

        // Ceil horizon ticks so fractional horizons (e.g. 0.0501s) never skip valid epochs at t < duration_s (BLOCKER 111-B2).
        total_ticks_ = std::max<std::uint64_t>(
            1U, static_cast<std::uint64_t>(std::ceil((config_.duration_s - 1e-12) / dt_s_)));
        epoch_ticks_ = std::max<std::uint64_t>(1U, static_cast<std::uint64_t>(std::llround(0.05 / dt_s_)));

        if (n_sats_ > (1U << 20)) throw std::invalid_argument("fluid edge keys require 20-bit peers");
        // Dense edge tables + GSL attenuation scales.
        const std::size_t n_edges = static_cast<std::size_t>(n_sats_) * 4U;
        world_mut_->edge_dst.assign(n_edges, std::numeric_limits<std::uint32_t>::max());
        edge_geom_up_.assign(n_edges, 0U);
        edge_prop_s_.assign(n_edges, 0.0);
        edge_isl_scale_.assign(n_edges, 1.0);
        node_scale_.assign(n_sats_, 1.0);
        gsl_scale_.assign(n_cells_, 1.0);
        isl_queues_.resize(n_edges);
        for (std::uint32_t u = 0; u < n_sats_; ++u) {
            const auto& nbrs = topology_.neighbors(SatId{u});
            for (unsigned d = 0; d < 4U; ++d) {
                if (!nbrs[d]) continue;
                for (unsigned prev = 0; prev < d; ++prev) {
                    if (nbrs[prev] && nbrs[prev]->value == nbrs[d]->value)
                        throw std::invalid_argument("duplicate directed peer in corridor fluid topology");
                }
                world_mut_->edge_dst[static_cast<std::size_t>(u) * 4U + d] = nbrs[d]->value;
            }
        }

        if (cfg_.fluid_failure_ads) {
            ads_.emplace(config_, cfg_, edge_dst_, n_cells_, dt_s_,
                make_ads_rate_cb(), make_ads_waiting_cb(),
                make_ads_public_up_cb(), make_ads_prop_cb());
        }

        // Build COMPLETE exact immutable public geometry identity (verified by full operator== on hit!).
        auto gid_ptr = std::make_shared<PublicGeomIdentity>();
        auto& gid = *gid_ptr;
        gid.n_sats = n_sats_;
        gid.planes = config_.orbit.planes;
        gid.altitude_bits = double_bits(config_.orbit.altitude_km);
        gid.inclination_bits = double_bits(config_.orbit.inclination_deg);
        gid.epoch_bits = double_bits(config_.orbit.epoch_s);
        gid.min_elev_bits = double_bits(config_.orbit.min_elevation_deg);
        gid.polar_lat_bits = double_bits(config_.orbit.polar_lat_threshold_deg);
        gid.max_intra_bits = double_bits(config_.orbit.max_isl_intra_km);
        gid.max_inter_bits = double_bits(config_.orbit.max_isl_inter_km);
        gid.min_isl_clearance_bits = double_bits(config_.orbit.min_isl_clearance_km);
        gid.walker = static_cast<std::uint8_t>(config_.orbit.walker);
        gid.geometry_loss = config_.orbit.geometry_loss;
        gid.cross_seam_isl = config_.orbit.cross_seam_isl;
        gid.topology_kind = static_cast<std::uint8_t>(config_.orbit.topology_kind);
        gid.isl_pat_acq_bits = double_bits(config_.orbit.isl_pat_acquisition_s);
        gid.edge_dst = edge_dst_;
        std::uint64_t sig = 0xcbf29ce484222325ULL;
        auto mix_in = [&](std::uint64_t v) { sig = fluid_mix(sig ^ v); };
        mix_in(gid.n_sats);
        mix_in(gid.planes);
        mix_in(gid.altitude_bits);
        mix_in(gid.inclination_bits);
        mix_in(gid.epoch_bits);
        mix_in(gid.min_elev_bits);
        mix_in(gid.polar_lat_bits);
        mix_in(gid.max_intra_bits);
        mix_in(gid.max_inter_bits);
        mix_in(gid.min_isl_clearance_bits);
        mix_in(gid.walker);
        mix_in(gid.geometry_loss ? 1ULL : 0ULL);
        mix_in(gid.cross_seam_isl ? 1ULL : 0ULL);
        mix_in(gid.topology_kind);
        mix_in(gid.isl_pat_acq_bits);
        for (const std::uint32_t dst_v : gid.edge_dst) mix_in(dst_v);
        if (ephemeris) {
            gid.has_ephemeris = true;
            gid.eph_dt_bits = double_bits(ephemeris->dt_s);
            gid.eph_steps = ephemeris->steps;
            gid.eph_sats = ephemeris->satellites;
            gid.eph_xyz.reserve(ephemeris->ecef_km.size() * 3U);
            mix_in(1ULL);
            mix_in(gid.eph_dt_bits);
            mix_in(gid.eph_steps);
            mix_in(gid.eph_sats);
            for (const auto& v : ephemeris->ecef_km) {
                gid.eph_xyz.push_back(v.x);
                gid.eph_xyz.push_back(v.y);
                gid.eph_xyz.push_back(v.z);
                mix_in(double_bits(v.x));
                mix_in(double_bits(v.y));
                mix_in(double_bits(v.z));
            }
        }
        world_mut_->public_geom_owner = public_fluid_cache().intern_identity(sig, std::move(gid_ptr));
        public_geom_owner_ = world_mut_->public_geom_owner;
        pool_params_key_ = PoolParamsKey{
            cfg_.k, double_bits(cfg_.edge_penalty), double_bits(cfg_.node_penalty), generator_.hops
        };

        // Build schedule lookup keyed by (sat, src, dst, flow).
        for (const auto& row : cfg_.schedule) {
            if (row.path.empty()) continue;
            world_mut_->schedules[{row.path.front(), row.source_cell, row.destination_cell, row.flow_id}].push_back(row);
        }

        // Validate and stably sort trace by emission time BEFORE assigning sequence numbers (zero future leakage!).
        std::vector<PacketArrival> sorted_trace;
        sorted_trace.reserve(trace.size());
        for (const auto& a : trace) {
            if (!std::isfinite(a.emit_time_s)) {
                throw std::invalid_argument("CorridorFluidSim packet emit_time_s must be finite");
            }
            if (a.src_cell.value >= n_cells_ || a.dst_cell.value >= n_cells_) {
                throw std::out_of_range("CorridorFluidSim packet cell index out of range");
            }
            if (a.bits <= 0) {
                throw std::invalid_argument("CorridorFluidSim packet bits must be positive");
            }
            if (a.emit_time_s < 0.0 || a.emit_time_s >= config_.duration_s) continue;
            sorted_trace.push_back(a);
        }
        std::ranges::stable_sort(sorted_trace, [](const PacketArrival& lhs, const PacketArrival& rhs) {
            return lhs.emit_time_s < rhs.emit_time_s;
        });

        auto src = sorted_trace.begin();
        std::uint64_t emitted = 0;
        for (std::uint64_t tick = 0; tick < total_ticks_; tick += epoch_ticks_) {
            const Time boundary = static_cast<double>(tick) * dt_s_;
            while (src != sorted_trace.end() && src->emit_time_s <= boundary) {
                if (src->emit_time_s >= config_.warmup_s) ++emitted;
                ++src;
            }
            world_mut_->steady_prefix.push_back(emitted);
        }

        // Bucket arrivals into conservative causal ceiling ticks (never service before emit_time_s!).
        world_mut_->arrivals_by_tick.resize(total_ticks_ + 1U);
        std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, std::uint32_t> flow_map;
        std::vector<std::uint64_t> flow_seq;
        std::vector<std::unordered_map<std::uint32_t, std::size_t>> bin_index(total_ticks_ + 1U);

        for (const auto& a : sorted_trace) {
            const auto key = std::tuple{a.src_cell.value, a.dst_cell.value, a.flow_id.value};
            auto it = flow_map.find(key);
            std::uint32_t fi = 0;
            if (it == flow_map.end()) {
                fi = static_cast<std::uint32_t>(flows_.size());
                flow_map.emplace(key, fi);
                FlowState fs;
                fs.src_cell = a.src_cell.value;
                fs.dst_cell = a.dst_cell.value;
                fs.flow_id = a.flow_id.value;
                flows_.push_back(std::move(fs));
                flow_seq.push_back(0U);
            } else {
                fi = it->second;
            }
            const std::uint64_t seq = flow_seq[fi]++;
            const bool steady = a.emit_time_s >= config_.warmup_s;
            if (steady) ++steady_emitted_;
            // Conservative causal ceiling tick so a packet emitted at 11.9ms never enters service at 11.0ms!
            const std::uint64_t raw_tk = static_cast<std::uint64_t>(std::ceil((a.emit_time_s - 1e-12) / dt_s_));
            const double p_bits = static_cast<double>(a.bits);
            const double w_bits = p_bits + kHeaderBits;
            if (raw_tk >= total_ticks_) {
                // Emitted inside the final sub-tick (<= dt before horizon): accounted as in-system at stop.
                if (steady) ++steady_late_in_system_;
                world_mut_->late_arrivals.push_back(ArrivalBin{
                    fi, 1U, a.emit_time_s, p_bits, w_bits, seq, seq + 1U, steady
                });
                continue;
            }
            const std::uint64_t tk = raw_tk;
            auto& bmap = bin_index[tk];
            auto bit = bmap.find(fi);
            if (bit != bmap.end() && world_mut_->arrivals_by_tick[tk][bit->second].steady == steady
                && std::abs(world_mut_->arrivals_by_tick[tk][bit->second].payload_bits
                            - p_bits * static_cast<double>(world_mut_->arrivals_by_tick[tk][bit->second].pkt_count)) <= 1e-6) {
                auto& b = world_mut_->arrivals_by_tick[tk][bit->second];
                const double n_old = static_cast<double>(b.pkt_count);
                b.emit_time_s = (b.emit_time_s * n_old + a.emit_time_s) / (n_old + 1.0);
                b.pkt_count += 1U;
                b.payload_bits += p_bits;
                b.wire_bits += w_bits;
                b.seq_end = seq + 1U;
            } else {
                const std::size_t pos = world_mut_->arrivals_by_tick[tk].size();
                bmap[fi] = pos;
                world_mut_->arrivals_by_tick[tk].push_back(ArrivalBin{
                    fi, 1U, a.emit_time_s, p_bits, w_bits, seq, seq + 1U, steady
                });
            }
        }

        for (; src != sorted_trace.end(); ++src)
            if (src->emit_time_s >= config_.warmup_s) ++emitted;
        world_mut_->steady_prefix.push_back(emitted);

        // Pre-sort exact outage boundary microticks using ceil so sub-tick starts are never swallowed!
        world_mut_->outage_ticks.reserve(outages_.size() * 2U);
        for (const auto& o : outages_) {
            if (o.t_start >= 0.0 && o.t_start <= config_.duration_s) {
                world_mut_->outage_ticks.push_back(static_cast<std::uint64_t>(std::ceil((o.t_start - 1e-12) / dt_s_)));
            }
            if (o.t_end >= 0.0 && o.t_end <= config_.duration_s) {
                world_mut_->outage_ticks.push_back(static_cast<std::uint64_t>(std::ceil((o.t_end - 1e-12) / dt_s_)));
            }
        }
        std::ranges::sort(world_mut_->outage_ticks);
        world_mut_->outage_ticks.erase(
            std::unique(world_mut_->outage_ticks.begin(), world_mut_->outage_ticks.end()),
            world_mut_->outage_ticks.end());
        world_mut_.reset(); // Freeze shared world as strictly read-only.

        calendar_.resize(kCalSize);
        cell_anchors_.assign(n_cells_, std::numeric_limits<std::uint32_t>::max());
        refresh_outages(0.0);
        refresh_geometry(0.0);
    }

    // Isolated deep-copy constructor for bit-exact counterfactual branch replay.
    // Shares immutable SharedWorld and frozen delay prefix with zero payload copy!
    Impl(const Impl& other, bool keep_attribution)
        : world_mut_(nullptr),
          world_(other.world_),
          config_(other.config_),
          cells_(world_->cells),
          outages_(world_->outages),
          geometry_(other.geometry_),
          topology_(world_->topology),
          cfg_(other.cfg_),
          generator_(other.generator_),
          dt_s_(other.dt_s_),
          n_sats_(other.n_sats_),
          n_cells_(other.n_cells_),
          isl_cap_bps_(other.isl_cap_bps_),
          isl_buf_bits_(other.isl_buf_bits_),
          up_cap_bps_(other.up_cap_bps_),
          up_buf_bits_(other.up_buf_bits_),
          down_cap_bps_(other.down_cap_bps_),
          down_buf_bits_(other.down_buf_bits_),
          min_elev_rad_(other.min_elev_rad_),
          ctrl_bps_(other.ctrl_bps_),
          total_ticks_(other.total_ticks_),
          epoch_ticks_(other.epoch_ticks_),
          current_tick_(other.current_tick_),
          epoch_counter_(other.epoch_counter_),
          finalized_(other.finalized_),
          edge_dst_(world_->edge_dst),
          edge_geom_up_(other.edge_geom_up_),
          edge_prop_s_(other.edge_prop_s_),
          edge_isl_scale_(other.edge_isl_scale_),
          node_scale_(other.node_scale_),
          gsl_scale_(other.gsl_scale_),
          cell_anchors_(other.cell_anchors_),
          down_vis_cache_(other.down_vis_cache_),
          gsl_prop_cache_(other.gsl_prop_cache_),
          geom_epoch_(other.geom_epoch_),
          outage_ticks_(world_->outage_ticks),
          outage_cursor_(other.outage_cursor_),
          ads_(other.ads_),
          memory_(other.memory_),
          flows_(other.flows_),
          arrivals_by_tick_(world_->arrivals_by_tick),
          late_arrivals_(world_->late_arrivals),
          schedules_(world_->schedules),
          path_arena_(other.path_arena_),
          path_edges_(other.path_edges_),
          path_intern_(other.path_intern_),
          public_geom_owner_(other.public_geom_owner_),
          pool_params_key_(other.pool_params_key_),
          graphs_(other.graphs_),
          pools_(other.pools_),
          repair_(other.repair_),
          uplink_queues_(other.uplink_queues_),
          active_up_keys_(other.active_up_keys_),
          isl_queues_(other.isl_queues_),
          active_isl_ids_(other.active_isl_ids_),
          down_queues_(other.down_queues_),
          active_down_keys_(other.active_down_keys_),
          up_in_flight_(other.up_in_flight_),
          down_in_flight_(other.down_in_flight_),
          calendar_(other.calendar_),
          far_calendar_(other.far_calendar_),
          past_horizon_(other.past_horizon_),
          pending_returns_(other.pending_returns_),
          pending_learned_(other.pending_learned_),
          steady_emitted_(other.steady_emitted_),
          steady_late_in_system_(other.steady_late_in_system_),
          steady_delivered_(other.steady_delivered_),
          steady_isl_drops_(other.steady_isl_drops_),
          steady_repair_drops_(other.steady_repair_drops_),
          steady_access_drops_(other.steady_access_drops_),
          steady_reordered_(other.steady_reordered_),
          steady_hop_sum_(other.steady_hop_sum_),
          steady_delay_sum_(other.steady_delay_sum_),
          delay_prefix_(other.freeze_delay_prefix()),
          delay_samples_(),
          repairs_(other.repairs_),
          switches_(other.switches_),
          shaped_drops_(other.shaped_drops_),
          feedback_rx_(other.feedback_rx_),
          feedback_to_(other.feedback_to_),
          epoch_emitted_(other.epoch_emitted_),
          epoch_delivered_(other.epoch_delivered_),
          epoch_isl_drops_(other.epoch_isl_drops_),
          epoch_reordered_(other.epoch_reordered_),
          prev_repair_drops_(other.prev_repair_drops_),
          prev_switches_(other.prev_switches_),
          epoch_delay_sum_(other.epoch_delay_sum_),
          epoch_max_delay_(other.epoch_max_delay_),
          epoch_steady_emitted_(other.epoch_steady_emitted_),
          epoch_steady_delivered_(other.epoch_steady_delivered_),
          epoch_steady_isl_drops_(other.epoch_steady_isl_drops_),
          epoch_steady_repair_drops_(other.epoch_steady_repair_drops_),
          epoch_steady_access_drops_(other.epoch_steady_access_drops_),
          epoch_steady_reordered_(other.epoch_steady_reordered_),
          epoch_steady_delay_sum_(other.epoch_steady_delay_sum_),
          epoch_steady_tail_excess_(other.epoch_steady_tail_excess_),
          attribution_enabled_(keep_attribution && other.attribution_enabled_) {
        if (attribution_enabled_) {
            attr_window_epoch_ = other.attr_window_epoch_;
            attr_window_start_s_ = other.attr_window_start_s_;
            attr_edge_scratch_ = other.attr_edge_scratch_;
            attr_totals_ = other.attr_totals_;
            attr_deltas_ = other.attr_deltas_;
            attr_pending_chunk_ = other.attr_pending_chunk_;
            attr_has_pending_chunk_ = other.attr_has_pending_chunk_;
        }
        if (ads_) {
            ads_->rebind_callbacks(make_ads_rate_cb(), make_ads_waiting_cb(),
                                   make_ads_public_up_cb(), make_ads_prop_cb());
        }
    }

    std::unique_ptr<Impl> clone_impl(bool keep_attribution) const {
        if (cfg_.receipt_observer)
            throw std::logic_error("cannot clone with an external receipt_observer");
        if (finalized_) {
            throw std::logic_error("CorridorFluidSim::clone cannot fork a finalized simulator");
        }
        if (cfg_.policy != "learned" || !pending_learned_.active) {
            throw std::logic_error(
                "CorridorFluidSim::clone requires learned policy paused with a pending decision batch");
        }
        return std::make_unique<Impl>(*this, keep_attribution);
    }

    void enable_attribution() {
        if (cfg_.policy != "learned") {
            throw std::logic_error("enable_attribution requires learned policy");
        }
        if (finalized_ || current_tick_ != 0U || pending_learned_.active) {
            throw std::logic_error("enable_attribution must be called before the first tick");
        }
        attribution_enabled_ = true;
        attr_window_epoch_ = 0U;
        attr_window_start_s_ = 0.0;
        attr_edge_scratch_.assign(static_cast<std::size_t>(n_sats_) * 4U, EdgeWindowScratch{});
        attr_totals_.clear();
        attr_deltas_.clear();
        attr_pending_chunk_ = FluidAttributionChunk{};
        attr_has_pending_chunk_ = false;
        attr_reconciliation_.reset();
    }

    FluidAttributionChunk take_attribution() {
        if (!attribution_enabled_) {
            throw std::logic_error("take_attribution requires enable_attribution()");
        }
        if (!attr_has_pending_chunk_) {
            FluidAttributionChunk empty;
            empty.window_epoch = attr_window_epoch_;
            empty.window_start_s = attr_window_start_s_;
            empty.window_end_s = now();
            return empty;
        }
        FluidAttributionChunk out = std::move(attr_pending_chunk_);
        attr_pending_chunk_ = FluidAttributionChunk{};
        attr_has_pending_chunk_ = false;
        return out;
    }

    FluidReconciliation reconciliation() const {
        if (!attribution_enabled_) {
            throw std::logic_error("reconciliation requires enable_attribution()");
        }
        if (!finalized_ || !attr_reconciliation_) {
            throw std::logic_error("reconciliation requires finalize() to have been called");
        }
        return *attr_reconciliation_;
    }

    bool done() const noexcept {
        return finalized_ || (current_tick_ >= total_ticks_ && !pending_learned_.active);
    }
    Time now() const noexcept { return std::min(config_.duration_s, static_cast<double>(current_tick_) * dt_s_); }

    void run_until(Time target) {
        if (finalized_) {
            throw std::logic_error("CorridorFluidSim cannot advance after finalize");
        }
        if (cfg_.policy == "learned") {
            throw std::logic_error("CorridorFluidSim policy=learned requires run_until_corridor_epoch()");
        }
        const double clamped = std::max(0.0, target);
        const std::uint64_t target_tick = (clamped >= config_.duration_s - 1e-12)
            ? total_ticks_
            : std::min<std::uint64_t>(
                  total_ticks_, static_cast<std::uint64_t>(std::floor((clamped + 1e-12) / dt_s_)));
        while (current_tick_ < target_tick) {
            step_microtick(current_tick_);
            ++current_tick_;
            if (current_tick_ % epoch_ticks_ == 0 && current_tick_ < total_ticks_) {
                const Time t_ep = now();
                refresh_outages(t_ep);
                refresh_anchors(t_ep);
                refresh_geometry(t_ep);
                deliver_feedback(t_ep);
                run_c0_or_h_epoch(t_ep);
            }
        }
    }

    CorridorEpochBatch run_until_corridor_epoch(bool include_critic) {
        if (finalized_) {
            throw std::logic_error("CorridorFluidSim cannot advance after finalize");
        }
        if (cfg_.policy != "learned") {
            throw std::logic_error("run_until_corridor_epoch requires policy=learned");
        }
        if (attribution_enabled_ && attr_has_pending_chunk_)
            throw std::logic_error("drain take_attribution() before advancing");
        if (pending_learned_.active) {
            throw std::logic_error("previous corridor actions must be installed before advancing");
        }
        if (current_tick_ >= total_ticks_) {
            CorridorEpochBatch done_b;
            done_b.done = true;
            if (cfg_.actor_v2) {
                done_b.max_slots = cfg_.k + 1;
                init_actor(done_b, config_.control.corridor_geo_v3);
            }
            done_b.epoch = epoch_counter_;
            done_b.time_s = now();
            if (include_critic) done_b.critic = make_critic_snapshot(done_b.epoch, done_b.time_s);
            return done_b;
        }
        while (current_tick_ < total_ticks_) {
            step_microtick(current_tick_);
            ++current_tick_;
            // Strictly emit learned decisions at t < horizon (matching Kernel BLOCKER 110-B).
            if (current_tick_ % epoch_ticks_ == 0 && current_tick_ < total_ticks_) {
                const Time t_ep = now();
                refresh_outages(t_ep);
                refresh_anchors(t_ep);
                refresh_geometry(t_ep);
                deliver_feedback(t_ep);
                if (ads_) ads_->boundary(current_tick_, t_ep);
                auto batch = build_learned_epoch(t_ep);
                if (attribution_enabled_) flush_attribution_window(batch.epoch, t_ep);
                if (include_critic) batch.critic = make_critic_snapshot(batch.epoch, batch.time_s);
                return batch;
            }
        }
        const Time t_end = now();
        refresh_outages(t_end);
        if (ads_) {
            refresh_geometry(t_end);
            ads_->boundary(current_tick_, t_end, true);
        }
        deliver_feedback(t_end);
        CorridorEpochBatch done_b;
        done_b.done = true;
        if (cfg_.actor_v2) {
            done_b.max_slots = cfg_.k + 1;
            init_actor(done_b, config_.control.corridor_geo_v3);
        }
        done_b.epoch = epoch_counter_;
        done_b.time_s = t_end;
        if (attribution_enabled_) {
            account_terminal_ownership();
            flush_attribution_window(done_b.epoch, t_end);
        }
        if (include_critic) done_b.critic = make_critic_snapshot(done_b.epoch, done_b.time_s);
        return done_b;
    }

    void install_corridor_actions(std::uint64_t epoch, std::span<const CorridorSelection> actions) {
        if (finalized_) {
            throw std::logic_error("CorridorFluidSim cannot install actions after finalize");
        }
        if (!pending_learned_.active) {
            throw std::logic_error("no pending fluid corridor epoch awaiting actions");
        }
        if (epoch != pending_learned_.epoch) {
            throw std::invalid_argument("fluid corridor epoch mismatch");
        }
        if (std::abs(now() - pending_learned_.time_s) > 1e-12) {
            throw std::logic_error("fluid corridor action timestamp mismatch");
        }
        const unsigned n = static_cast<unsigned>(pending_learned_.flow_keys.size());
        if (actions.size() != n) {
            throw std::invalid_argument("fluid corridor action count mismatch");
        }
        // Phase 1: Pure read-only validation of the ENTIRE batch before any mutation (atomic install).
        for (unsigned i = 0; i < n; ++i) {
            const auto& sel = actions[i];
            const auto& exp = pending_learned_.flow_keys[i];
            if (sel.sat != exp[0] || sel.src_cell != exp[1] || sel.dst_cell != exp[2] || sel.flow_id != exp[3]) {
                throw std::invalid_argument("fluid corridor flow key mismatch");
            }
            const auto& slots = pending_learned_.candidate_paths[i];
            if (sel.action >= slots.size() ||
                pending_learned_.valid[static_cast<std::size_t>(i) * pending_learned_.max_slots + sel.action] == 0U) {
                throw std::invalid_argument("fluid corridor action violates valid mask");
            }
        }
        // Phase 2: Commit atomically.
        const Time at = pending_learned_.time_s;
        for (unsigned i = 0; i < n; ++i) {
            const auto [fidx, sat] = pending_learned_.flow_targets[i];
            auto& ifs = flows_[fidx].by_sat[sat];
            install_flow_path(ifs, pending_learned_.candidate_paths[i][actions[i].action], at);
            ifs.decision_epoch = epoch;
            ifs.flow_idx_at_epoch = i;
            if (attribution_enabled_) {
                const auto& fk = pending_learned_.flow_keys[i];
                DecisionKey dk;
                dk.epoch = epoch;
                dk.flow_key = {fk[0], fk[1], fk[2], fk[3]};
                dk.flow_idx_at_epoch = i;
                dk.install_version = ifs.version;
                dk.path_hash = ifs.installed_hash;
                dk.kind = FateKind::policy;
                dk.steady = (at >= config_.warmup_s);
                ensure_decision_row(dk);
            }
        }
        pending_learned_.active = false;
        pending_learned_.flow_targets.clear();
        pending_learned_.flow_keys.clear();
        pending_learned_.valid.clear();
        pending_learned_.candidate_paths.clear();
    }

    CorridorFluidSummary finalize() {
        if (attribution_enabled_ && !done())
            throw std::logic_error("cannot finalize attributed simulation before terminal boundary");
        finalized_ = true;
        CorridorFluidSummary s;
        s.steady_emitted_packets = steady_emitted_;
        s.steady_delivered_packets = steady_delivered_;
        s.steady_isl_queue_drops = steady_isl_drops_;
        s.steady_repair_drops = steady_repair_drops_;
        s.steady_access_drops = steady_access_drops_;
        s.corridor_repairs = repairs_;
        s.corridor_switches = switches_;
        s.corridor_shaped_drops = shaped_drops_;
        s.corridor_feedback_received = feedback_rx_;
        s.corridor_feedback_timeouts = feedback_to_;

        // Count exact steady in-system packets across uplinks, GSL flights, ISLs, downlinks, calendar, far_calendar, and post-horizon.
        std::uint64_t in_sys = steady_late_in_system_;
        for (const auto& [k, uq] : uplink_queues_) {
            (void)k;
            for (const auto& item : uq.fifo) if (item.bin.steady) in_sys += item.bin.pkt_count;
        }
        for (const auto& uf : up_in_flight_) if (uf.bin.steady) in_sys += uf.bin.pkt_count;
        for (const auto& df : down_in_flight_) if (df.cohort.steady) in_sys += df.cohort.pkt_count;
        for (const auto& q : isl_queues_) {
            for (const auto& c : q.fifo) if (c.steady) in_sys += c.pkt_count;
        }
        for (const auto& [k, dq] : down_queues_) {
            (void)k;
            for (const auto& c : dq.fifo) if (c.steady) in_sys += c.pkt_count;
        }
        for (const auto& slot : calendar_) {
            for (const auto& c : slot) if (c.steady) in_sys += c.pkt_count;
        }
        for (const auto& [tk, vec] : far_calendar_) {
            (void)tk;
            for (const auto& c : vec) if (c.steady) in_sys += c.pkt_count;
        }
        for (const auto& c : past_horizon_) if (c.steady) in_sys += c.pkt_count;
        s.steady_in_system_packets = in_sys;
        const std::uint64_t accounted = steady_delivered_ + steady_isl_drops_ + steady_repair_drops_
                                      + steady_access_drops_ + in_sys;
        s.conservation_residual = (accounted >= steady_emitted_) ? (accounted - steady_emitted_)
                                                                 : (steady_emitted_ - accounted);
        if (attribution_enabled_ && !attr_reconciliation_) {
            build_terminal_reconciliation();
        }
        if (steady_emitted_ > 0) {
            s.steady_delivery_rate = static_cast<double>(steady_delivered_) / static_cast<double>(steady_emitted_);
        }
        std::vector<std::pair<double, std::uint32_t>> merged_delays;
        const std::size_t n_pref = delay_prefix_ ? delay_prefix_->samples.size() : 0U;
        if (n_pref > 0 || !delay_samples_.empty()) {
            merged_delays.reserve(n_pref + delay_samples_.size());
            if (delay_prefix_) {
                merged_delays.insert(merged_delays.end(), delay_prefix_->samples.begin(), delay_prefix_->samples.end());
            }
            merged_delays.insert(merged_delays.end(), delay_samples_.begin(), delay_samples_.end());
        }
        if (steady_delivered_ > 0) {
            s.mean_delay_s = steady_delay_sum_ / static_cast<double>(steady_delivered_);
            s.mean_hops = static_cast<double>(steady_hop_sum_) / static_cast<double>(steady_delivered_);
            s.reordering_rate = static_cast<double>(steady_reordered_) / static_cast<double>(steady_delivered_);
            // Compute linear-interpolated p99 and worst-1% mean delay matching kernel.cpp exactly!
            if (!merged_delays.empty()) {
                std::ranges::sort(merged_delays, [](const auto& a, const auto& b) { return a.first < b.first; });
                auto sample_at = [&](std::uint64_t idx0) -> double {
                    std::uint64_t cum = 0;
                    for (const auto& [d, cnt] : merged_delays) {
                        cum += cnt;
                        if (idx0 < cum) return d;
                    }
                    return merged_delays.back().first;
                };
                if (steady_delivered_ == 1) {
                    s.p99_delay_s = merged_delays.front().first;
                } else {
                    const double pos = 0.99 * static_cast<double>(steady_delivered_ - 1U);
                    const std::uint64_t lo = static_cast<std::uint64_t>(std::floor(pos));
                    const std::uint64_t hi = static_cast<std::uint64_t>(std::ceil(pos));
                    const double frac = pos - static_cast<double>(lo);
                    s.p99_delay_s = sample_at(lo) * (1.0 - frac) + sample_at(hi) * frac;
                }
                const std::uint64_t tail_need = std::max<std::uint64_t>(
                    1U, static_cast<std::uint64_t>(std::ceil(0.01 * static_cast<double>(steady_delivered_))));
                std::uint64_t rem = tail_need;
                double wsum = 0.0;
                for (auto it = merged_delays.rbegin(); it != merged_delays.rend() && rem > 0; ++it) {
                    const std::uint64_t take = std::min<std::uint64_t>(rem, it->second);
                    wsum += it->first * static_cast<double>(take);
                    rem -= take;
                }
                s.tail1pct_mean_delay_s = wsum / static_cast<double>(tail_need);
            }
        }
        // Censored worst-1% CVaR: ALL non-delivered steady packets (drops + unresolved terminal in-system!)
        // carry drop_delay_cap = 0.50s so neither dropping nor stranding packets can ever reduce CVaR!
        const std::uint64_t steady_undelivered = steady_isl_drops_ + steady_repair_drops_
                                               + steady_access_drops_ + in_sys;
        const std::uint64_t total_cohort = steady_delivered_ + steady_undelivered;
        if (total_cohort > 0) {
            const std::uint64_t c_tail = std::max<std::uint64_t>(
                1U, static_cast<std::uint64_t>(std::ceil(0.01 * static_cast<double>(total_cohort))));
            constexpr double kDropCapS = 0.50;
            std::vector<std::pair<double, std::uint64_t>> all_samples;
            all_samples.reserve(merged_delays.size() + 1U);
            for (const auto& [d, cnt] : merged_delays) all_samples.emplace_back(d, cnt);
            if (steady_undelivered > 0) all_samples.emplace_back(kDropCapS, steady_undelivered);
            std::ranges::sort(all_samples, [](const auto& a, const auto& b) { return a.first < b.first; });
            std::uint64_t rem = c_tail;
            double wsum = 0.0;
            for (auto it = all_samples.rbegin(); it != all_samples.rend() && rem > 0; ++it) {
                const std::uint64_t take = std::min<std::uint64_t>(rem, it->second);
                wsum += it->first * static_cast<double>(take);
                rem -= take;
            }
            s.censored_cvar1_s = wsum / static_cast<double>(c_tail);
        } else {
            s.censored_cvar1_s = 0.50;
        }
        return s;
    }

private:
    std::uint32_t intern_path(const CorridorPath& p) {
        const auto h = corridor_path_hash(p);
        if (auto it = path_intern_.find(h); it != path_intern_.end() && path_arena_[it->second] == p) {
            return it->second;
        }
        const std::uint32_t id = static_cast<std::uint32_t>(path_arena_.size());
        path_arena_.push_back(p);
        // Precompute directed edge IDs along path for O(1) forwarding!
        std::vector<std::uint32_t> eids;
        if (p.size() > 1) {
            eids.reserve(p.size() - 1);
            for (std::size_t i = 1; i < p.size(); ++i) {
                const auto d = index(corridor_port(topology_, p[i - 1], p[i]));
                eids.push_back(p[i - 1] * 4U + d);
            }
        }
        path_edges_.push_back(std::move(eids));
        path_intern_[h] = id;
        return id;
    }

    void install_flow_path(IngressFlowState& f, const CorridorPath& p, Time at) {
        if (p == f.installed) return;
        if (!f.installed.empty()) {
            ++switches_;
            f.last_switch_at = at;
        }
        f.installed_at = at;
        f.installed = p;
        f.installed_hash = corridor_path_hash(p);
        if (cfg_.actor_v2 && !p.empty()) memory_[p.front()].remember(f.installed_hash, p);
        ++f.version;
        f.installed_path_id = p.empty() ? std::numeric_limits<std::uint32_t>::max() : intern_path(p);
    }

    void refresh_outages(Time at) {
        std::fill(node_scale_.begin(), node_scale_.end(), 1.0);
        std::fill(edge_isl_scale_.begin(), edge_isl_scale_.end(), 1.0);
        std::fill(gsl_scale_.begin(), gsl_scale_.end(), 1.0);
        for (const auto& o : outages_) {
            if (o.t_start <= at && at < o.t_end) {
                const double sc = std::clamp(o.rate_scale, 0.0, 1.0);
                if (o.kind == OutageKind::node && o.target_id < n_sats_) {
                    node_scale_[o.target_id] *= sc;
                } else if (o.kind == OutageKind::isl && o.target_id < n_sats_ * 4U) {
                    edge_isl_scale_[o.target_id] *= sc;
                } else if (o.kind == OutageKind::gsl && o.target_id < n_cells_) {
                    gsl_scale_[o.target_id] *= sc;
                }
            }
        }
    }

    void refresh_geometry(Time at) {
        const unsigned ge = static_cast<unsigned>(std::floor(at * 4.0));
        if (ge == geom_epoch_) return;
        geom_epoch_ = ge;
        graphs_.clear();
        pools_.clear();
        down_vis_cache_.clear();
        gsl_prop_cache_.clear();

        // Reuse per-identity cached pure-public ISL geometric availability & propagation delay (lifetime-safe!).
        std::shared_ptr<const PublicGeomSnap> snap;
        {
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            if (auto it = public_geom_owner_->geoms.find(ge); it != public_geom_owner_->geoms.end()) {
                snap = it->second;
            }
        }
        if (!snap) {
            auto built = std::make_shared<PublicGeomSnap>();
            built->edge_geom_up.assign(edge_dst_.size(), 0U);
            built->edge_prop_s.assign(edge_dst_.size(), 0.0);
            const Time ge_t = static_cast<double>(ge) * 0.25;
            for (std::uint32_t u = 0; u < n_sats_; ++u) {
                for (unsigned d = 0; d < 4U; ++d) {
                    const std::size_t eid = static_cast<std::size_t>(u) * 4U + d;
                    const std::uint32_t v = edge_dst_[eid];
                    if (v >= n_sats_) continue;
                    const auto rng = geometry_.available_isl_range(SatId{u}, SatId{v}, ge_t);
                    if (rng) {
                        built->edge_geom_up[eid] = 1U;
                        built->edge_prop_s[eid] = *rng / light_km_per_s;
                    }
                }
            }
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            auto [it, _] = public_geom_owner_->geoms.emplace(ge, built);
            snap = it->second;
        }
        edge_geom_up_ = snap->edge_geom_up;
        edge_prop_s_ = snap->edge_prop_s;
        refresh_anchors(at);
    }

    void refresh_anchors(Time at) {
        for (std::uint32_t cid = 0; cid < n_cells_; ++cid) {
            std::uint32_t best_sat = std::numeric_limits<std::uint32_t>::max();
            double best_elev = -1e9;
            for (std::uint32_t u = 0; u < n_sats_; ++u) {
                if (node_scale_[u] <= 0.0) continue;
                const auto look = geometry_.ground_look(SatId{u}, cells_[cid], at);
                if (look.visible && (look.elevation_deg > best_elev ||
                                     (look.elevation_deg == best_elev && u < best_sat))) {
                    best_elev = look.elevation_deg;
                    best_sat = u;
                }
            }
            cell_anchors_[cid] = best_sat;
        }
    }

    bool downlink_available(std::uint32_t sat, std::uint32_t dst_cell, Time at) {
        if (node_scale_[sat] <= 0.0 || gsl_scale_[dst_cell] <= 0.0) return false;
        const std::uint64_t key = (static_cast<std::uint64_t>(sat) << 32) | dst_cell;
        auto it = down_vis_cache_.find(key);
        if (it == down_vis_cache_.end()) {
            const auto [vis, range_km] = geometry_.ground_visible_and_range(SatId{sat}, cells_[dst_cell], at);
            down_vis_cache_[key] = vis;
            gsl_prop_cache_[key] = std::max(0.0, range_km) / light_km_per_s;
            return vis;
        }
        return it->second;
    }

    double gsl_prop_s(std::uint32_t sat, std::uint32_t cell, Time at) {
        const std::uint64_t key = (static_cast<std::uint64_t>(sat) << 32) | cell;
        auto it = gsl_prop_cache_.find(key);
        if (it == gsl_prop_cache_.end()) {
            const auto [vis, range_km] = geometry_.ground_visible_and_range(SatId{sat}, cells_[cell], at);
            down_vis_cache_[key] = vis;
            const double p = std::max(0.0, range_km) / light_km_per_s;
            gsl_prop_cache_[key] = p;
            return p;
        }
        return it->second;
    }

    const CorridorGraph& graph(unsigned dst, Time at) {
        if (auto it = graphs_.find(dst); it != graphs_.end()) return *it->second;
        const unsigned ge = static_cast<unsigned>(std::floor(at * 4.0));
        const auto ckey = std::tuple{
            ge, double_bits(cells_[dst].lat_deg), double_bits(cells_[dst].lon_deg)
        };
        std::shared_ptr<const CorridorGraph> ptr;
        {
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            if (auto it = public_geom_owner_->graphs.find(ckey); it != public_geom_owner_->graphs.end()) {
                ptr = it->second;
            }
        }
        if (!ptr) {
            auto built = std::make_shared<CorridorGraph>(
                public_corridor_graph(geometry_, topology_, cells_[dst], static_cast<double>(ge) * 0.25));
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            auto [it, _] = public_geom_owner_->graphs.emplace(ckey, built);
            ptr = it->second;
        }
        graphs_.emplace(dst, ptr);
        return *ptr;
    }

    const CorridorPool& candidates(unsigned sat, unsigned dst, Time at) {
        const auto key = std::pair{sat, dst};
        if (auto it = pools_.find(key); it != pools_.end()) return *it->second;
        const unsigned ge = static_cast<unsigned>(std::floor(at * 4.0));
        const auto ckey = std::tuple{
            pool_params_key_, ge, sat,
            double_bits(cells_[dst].lat_deg), double_bits(cells_[dst].lon_deg)
        };
        std::shared_ptr<const CorridorPool> ptr;
        {
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            if (auto it = public_geom_owner_->pools.find(ckey); it != public_geom_owner_->pools.end()) {
                ptr = it->second;
            }
        }
        if (!ptr) {
            auto built = std::make_shared<CorridorPool>(
                corridor_candidates(graph(dst, at), sat, generator_));
            std::lock_guard<std::mutex> lock(public_geom_owner_->cache_mu);
            auto [it, _] = public_geom_owner_->pools.emplace(ckey, built);
            ptr = it->second;
        }
        pools_.emplace(key, ptr);
        return *ptr;
    }

    double path_lifetime(const CorridorPath& p, unsigned dst, Time at) const {
        for (Time t = (std::floor(4.0 * at) + 1.0) / 4.0; t < at + 1.0 && t <= config_.duration_s; t += 0.25) {
            if (!geometry_.ground_look(SatId{p.back()}, cells_[dst], t).visible) return t - at;
            for (unsigned i = 1; i < p.size(); ++i) {
                if (!geometry_.available_isl_range(SatId{p[i - 1]}, SatId{p[i]}, t)) return t - at;
            }
        }
        return 1.0; // Matches CorridorForwarding::lifetime exactly!
    }

    std::optional<std::size_t> directed_edge_id(std::uint32_t u, std::uint32_t v) const noexcept {
        if (u >= n_sats_ || v >= n_sats_) return std::nullopt;
        const std::size_t base = static_cast<std::size_t>(u) * 4U;
        for (unsigned d = 0; d < 4U; ++d) {
            if (edge_dst_[base + d] == v) return base + d;
        }
        return std::nullopt;
    }

    double edge_eff_rate(std::size_t eid) const noexcept {
        if (!edge_geom_up_[eid]) return 0.0;
        const std::uint32_t u = static_cast<std::uint32_t>(eid / 4U);
        const std::uint32_t v = edge_dst_[eid];
        if (v >= n_sats_ || node_scale_[u] <= 0.0 || node_scale_[v] <= 0.0) return 0.0;
        const double sc = node_scale_[u] * node_scale_[v] * edge_isl_scale_[eid];
        if (sc <= 0.0) return 0.0;
        return std::max(0.0, isl_cap_bps_ * sc - ctrl_bps_);
    }

    bool enqueue_isl(std::size_t eid, Cohort&& c) {
        const double rate = edge_eff_rate(eid);
        if (rate <= 0.0) {
            if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
            if (c.steady) {
                steady_repair_drops_ += c.pkt_count;
                if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
            }
            return false;
        }
        auto& q = isl_queues_[eid];
        if (in_tick_merge_ && !q.fifo.empty()) {
            const Time adv_t = std::min(merge_tick_end_, c.arr_time_s);
            service_isl_queue(static_cast<std::uint32_t>(eid), merge_tk_, merge_at_, adv_t, merge_tick_end_,
                              [&](Cohort&& done_c, Time t_arr) {
                                  same_tick_arrivals_.emplace_back(t_arr, std::move(done_c));
                              });
        }
        const double orig_wire_bits = c.wire_bits;
        if (attribution_enabled_) {
            attr_edge_scratch_[eid].offered_bits += orig_wire_bits;
        }
        const double avail = isl_buf_bits_ > 0.0 ? std::max(0.0, isl_buf_bits_ - q.waiting_bits) : 1e30;
        if (c.wire_bits <= avail + 1e-6) {
            const double w_s = q.waiting_bits / rate;
            if (c.is_probe && w_s > c.max_wait_s) {
                c.max_wait_s = w_s;
                c.bottleneck_hop = c.hop;
            }
            q.admitted_pkts_epoch += c.pkt_count;
            q.waiting_bits += c.wire_bits;
            if (attribution_enabled_) {
                auto& es = attr_edge_scratch_[eid];
                es.admitted_bits += orig_wire_bits;
                es.max_queue_bits = std::max(es.max_queue_bits, q.waiting_bits);
            }
            c.remaining_bits = c.wire_bits;
            c.front_rem_bits = c.wire_bits / std::max(1U, c.pkt_count);
            q.fifo.push_back(std::move(c));
            if (!q.active) {
                q.active = true;
                active_isl_ids_.push_back(static_cast<std::uint32_t>(eid));
            }
            if (in_tick_merge_) newly_due_isls_.push_back(static_cast<std::uint32_t>(eid));
            return true;
        } else {
            // Exact whole-packet tail-drop matching Kernel!
            const double per_pkt = c.wire_bits / std::max(1U, c.pkt_count);
            const double per_pkt_payload = c.payload_bits / std::max(1U, c.pkt_count);
            const std::uint32_t admit = static_cast<std::uint32_t>(std::floor(avail / per_pkt));
            const std::uint32_t drop = c.pkt_count - admit;
            q.dropped_pkts_epoch += drop;
            if (attribution_enabled_) {
                const double admit_bits = per_pkt * static_cast<double>(admit);
                const double drop_bits = orig_wire_bits - admit_bits;
                auto& es = attr_edge_scratch_[eid];
                es.admitted_bits += admit_bits;
                es.dropped_bits += drop_bits;
                if (drop > 0) {
                    record_cohort_isl_drop(c, drop);
                    if (es.last_overflow_tick != current_tick_) {
                        const Time at_t = static_cast<double>(current_tick_) * dt_s_;
                        const Time end_t = std::min(config_.duration_s, static_cast<double>(current_tick_ + 1U) * dt_s_);
                        es.overflow_s += std::max(0.0, end_t - at_t);
                        es.last_overflow_tick = current_tick_;
                    }
                }
            }
            if (c.steady) {
                steady_isl_drops_ += drop;
                if (cfg_.policy == "learned") epoch_steady_isl_drops_ += drop;
            }
            if (cfg_.policy == "learned") epoch_isl_drops_ += drop;
            if (admit > 0) {
                const double w_s = q.waiting_bits / rate;
                if (c.is_probe && w_s > c.max_wait_s) {
                    c.max_wait_s = w_s;
                    c.bottleneck_hop = c.hop;
                }
                q.admitted_pkts_epoch += admit;
                c.pkt_count = admit;
                c.seq_end = c.seq_begin + admit;
                c.wire_bits = per_pkt * static_cast<double>(admit);
                c.payload_bits = per_pkt_payload * static_cast<double>(admit);
                c.remaining_bits = c.wire_bits;
                c.front_rem_bits = per_pkt;
                q.waiting_bits += c.wire_bits;
                if (attribution_enabled_) {
                    auto& es = attr_edge_scratch_[eid];
                    es.max_queue_bits = std::max(es.max_queue_bits, q.waiting_bits);
                }
                q.fifo.push_back(std::move(c));
                if (!q.active) {
                    q.active = true;
                    active_isl_ids_.push_back(static_cast<std::uint32_t>(eid));
                }
                if (in_tick_merge_) newly_due_isls_.push_back(static_cast<std::uint32_t>(eid));
                return true;
            }
        }
        return false;
    }

    void schedule_probe_return(const Cohort& c, Time t_gen) {
        if (!c.is_probe || !cfg_.feedback_enabled) return;
        const auto& fwd_nodes = path_arena_[c.path_id];
        if (fwd_nodes.empty()) return;
        std::vector<std::uint32_t> rev_nodes(fwd_nodes.rbegin(), fwd_nodes.rend());
        const double bn_frac = static_cast<double>(c.bottleneck_hop)
                             / std::max(1.0, static_cast<double>(c.hop));
        pending_returns_.push_back(PendingReturn{
            t_gen, c.flow_idx, c.source_sat, c.path_hash, c.probe_seq,
            c.probe_sent, c.max_wait_s, bn_frac, c.repaired, std::move(rev_nodes), 0U
        });
    }

    void purge_unavailable_downlinks(Time at) {
        if (active_down_keys_.empty()) return;
        std::vector<std::uint64_t> active_next;
        active_next.reserve(active_down_keys_.size());
        for (const std::uint64_t dk : active_down_keys_) {
            auto& dq = down_queues_[dk];
            const std::uint32_t sat = static_cast<std::uint32_t>(dk);
            std::deque<Cohort> kept;
            while (!dq.fifo.empty()) {
                Cohort c = std::move(dq.fifo.front());
                dq.fifo.pop_front();
                const std::uint32_t dst_cell = flows_[c.flow_idx].dst_cell;
                if (downlink_available(sat, dst_cell, at)) {
                    kept.push_back(std::move(c));
                } else {
                    if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
                    if (c.steady) {
                        steady_repair_drops_ += c.pkt_count;
                        if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
                    }
                }
            }
            dq.fifo.swap(kept);
            if (dq.fifo.empty()) {
                dq.waiting_bits = 0.0;
                dq.in_service = false;
                dq.active = false;
            } else {
                dq.in_service = true;
                double wait_bits = 0.0;
                for (std::size_t i = 0; i < dq.fifo.size(); ++i) {
                    const auto& item = dq.fifo[i];
                    const double per_pkt = item.payload_bits / std::max(1U, item.pkt_count);
                    if (i == 0U) {
                        if (item.pkt_count > 1U) {
                            wait_bits += per_pkt * static_cast<double>(item.pkt_count - 1U);
                        }
                    } else {
                        wait_bits += item.payload_bits;
                    }
                }
                dq.waiting_bits = wait_bits;
                dq.active = true;
                active_next.push_back(dk);
            }
        }
        active_down_keys_.swap(active_next);
    }

    void service_downlink_queue(std::uint32_t sat, std::uint64_t tk, Time at, Time limit_t, Time tick_end) {
        auto& dq = down_queues_[sat];
        if (dq.fifo.empty()) {
            dq.waiting_bits = 0.0;
            dq.in_service = false;
            dq.tick_cur_tk = tk;
            dq.tick_cur_t = limit_t;
            return;
        }
        Time cur_t = (dq.tick_cur_tk == tk) ? std::max(at, dq.tick_cur_t) : at;
        while (!dq.fifo.empty()) {
            auto& head = dq.fifo.front();
            const std::uint32_t dst_cell = flows_[head.flow_idx].dst_cell;
            const double rate = downlink_available(sat, dst_cell, at)
                ? (down_cap_bps_ * node_scale_[sat] * gsl_scale_[dst_cell])
                : 0.0;
            if (rate <= 0.0) break;
            const Time start_t = std::max(cur_t, head.arr_time_s);
            const double per_pkt_payload = head.payload_bits / std::max(1U, head.pkt_count);
            const double per_pkt_wire = head.wire_bits / std::max(1U, head.pkt_count);
            if (head.front_rem_bits <= 0.0) head.front_rem_bits = per_pkt_payload;
            if (head.front_rem_bits <= 1e-9) head.front_rem_bits = 0.0;
            if (start_t > limit_t + 1e-12) break;
            const double avail_bits = std::max(0.0, rate * (limit_t - start_t));
            if (head.front_rem_bits > avail_bits + 1e-9) {
                if (avail_bits <= 1e-9) break;
                head.front_rem_bits -= avail_bits;
                head.remaining_bits = std::max(0.0, head.remaining_bits - avail_bits);
                cur_t = limit_t;
                break;
            }
            const double rem_after_first = std::max(0.0, avail_bits - head.front_rem_bits);
            const std::uint32_t extra = (head.pkt_count > 1U)
                ? std::min<std::uint32_t>(
                      head.pkt_count - 1U,
                      static_cast<std::uint32_t>(std::floor((rem_after_first + 1e-9) / per_pkt_payload)))
                : 0U;
            const std::uint32_t done_pkts = 1U + extra;
            const double first_rem = head.front_rem_bits;
            const double take = first_rem + static_cast<double>(extra) * per_pkt_payload;
            const Time t_done = std::min(limit_t, start_t + take / rate);
            cur_t = t_done;
            const double dn_prop = gsl_prop_s(sat, dst_cell, start_t);

            Cohort emitted;
            if (done_pkts >= head.pkt_count) {
                emitted = std::move(head);
                dq.fifo.pop_front();
                dq.waiting_bits = std::max(
                    0.0, dq.waiting_bits - per_pkt_payload * static_cast<double>(done_pkts - 1U));
                if (!dq.fifo.empty()) {
                    const double next_pkt = dq.fifo.front().payload_bits
                                          / std::max(1U, dq.fifo.front().pkt_count);
                    dq.waiting_bits = std::max(0.0, dq.waiting_bits - next_pkt);
                } else {
                    dq.in_service = false;
                    dq.waiting_bits = 0.0;
                }
            } else {
                emitted = head;
                emitted.pkt_count = done_pkts;
                emitted.seq_end = head.seq_begin + done_pkts;
                emitted.wire_bits = per_pkt_wire * static_cast<double>(done_pkts);
                emitted.payload_bits = per_pkt_payload * static_cast<double>(done_pkts);
                head.pkt_count -= done_pkts;
                head.seq_begin += done_pkts;
                head.wire_bits = per_pkt_wire * static_cast<double>(head.pkt_count);
                head.payload_bits = per_pkt_payload * static_cast<double>(head.pkt_count);
                head.remaining_bits = head.payload_bits;
                head.front_rem_bits = per_pkt_payload;
                head.is_probe = false;
                dq.waiting_bits = std::max(
                    0.0, dq.waiting_bits - per_pkt_payload * static_cast<double>(done_pkts));
            }
            for (std::uint32_t pk = 0; pk < done_pkts; ++pk) {
                const Time t_k = std::min(limit_t, start_t + (first_rem + static_cast<double>(pk) * per_pkt_payload) / rate);
                const Time t_deliv = t_k + dn_prop;
                Cohort one_c = emitted;
                one_c.pkt_count = 1U;
                one_c.seq_begin = emitted.seq_begin + pk;
                one_c.seq_end = one_c.seq_begin + 1U;
                one_c.wire_bits = per_pkt_wire;
                one_c.payload_bits = per_pkt_payload;
                one_c.is_probe = false;
                if (t_deliv <= tick_end + 1e-12) {
                    on_delivered(one_c, t_deliv);
                } else {
                    down_in_flight_.push_back(DownFlight{t_deliv, std::move(one_c)});
                }
            }
        }
        dq.tick_cur_tk = tk;
        dq.tick_cur_t = cur_t;
    }

    bool enqueue_downlink(std::uint32_t sat, Cohort&& c) {
        const std::uint64_t dk = sat;
        auto& dq = down_queues_[dk];
        if (in_tick_merge_ && !dq.fifo.empty()) {
            service_downlink_queue(sat, merge_tk_, merge_at_, std::min(merge_tick_end_, c.arr_time_s), merge_tick_end_);
        }
        const double per_pkt_payload = c.payload_bits / std::max(1U, c.pkt_count);
        const double per_pkt_wire = c.wire_bits / std::max(1U, c.pkt_count);
        // Oversized packet exceeding waiting buffer capacity is rejected even on an empty queue (kernel.cpp:3826).
        if (down_buf_bits_ > 0.0 && per_pkt_payload > down_buf_bits_ + 1e-6) {
            if (attribution_enabled_) record_cohort_access_drop(c, c.pkt_count);
            if (c.steady) {
                steady_access_drops_ += c.pkt_count;
                if (cfg_.policy == "learned") epoch_steady_access_drops_ += c.pkt_count;
            }
            return false;
        }
        std::uint32_t admit_service = 0;
        if (!dq.in_service && c.pkt_count > 0U) {
            admit_service = 1U;
        }
        const std::uint32_t rem_pkts = c.pkt_count - admit_service;
        std::uint32_t admit_wait = rem_pkts;
        if (rem_pkts > 0U && down_buf_bits_ > 0.0) {
            const double avail = std::max(0.0, down_buf_bits_ - dq.waiting_bits);
            admit_wait = std::min<std::uint32_t>(
                rem_pkts, static_cast<std::uint32_t>(std::floor((avail + 1e-6) / per_pkt_payload)));
        }
        const std::uint32_t admit = admit_service + admit_wait;
        const std::uint32_t drop = c.pkt_count - admit;
        if (drop > 0U) {
            if (attribution_enabled_) record_cohort_access_drop(c, drop);
            if (c.steady) {
                steady_access_drops_ += drop;
                if (cfg_.policy == "learned") epoch_steady_access_drops_ += drop;
            }
        }
        bool admitted = false;
        if (admit > 0U) {
            if (admit_service > 0U) dq.in_service = true;
            if (admit < c.pkt_count) {
                c.pkt_count = admit;
                c.seq_end = c.seq_begin + admit;
                c.wire_bits = per_pkt_wire * static_cast<double>(admit);
                c.payload_bits = per_pkt_payload * static_cast<double>(admit);
            }
            c.remaining_bits = c.payload_bits;
            c.front_rem_bits = per_pkt_payload;
            dq.waiting_bits += per_pkt_payload * static_cast<double>(admit_wait);
            // Generate reverse ECN feedback immediately on downlink admission matching kernel.cpp:3735-3739.
            if (c.is_probe && cfg_.feedback_enabled) {
                schedule_probe_return(c, c.arr_time_s);
                c.is_probe = false;
            }
            dq.fifo.push_back(std::move(c));
            admitted = true;
        }
        if (admitted && !dq.active) {
            dq.active = true;
            active_down_keys_.push_back(dk);
        }
        return admitted;
    }

    bool try_repair_cohort(Cohort& c, std::uint32_t cur_sat, Time at) {
        if (!cfg_.repair_enabled || c.repairs >= 2U) return false;
        const auto& old_p = path_arena_[c.path_id];
        const std::uint32_t dst_cell = flows_[c.flow_idx].dst_cell;
        if (c.hop >= old_p.size() || old_p[c.hop] != cur_sat) return false;

        // Build strictly local failed-edge view at cur_sat.
        CorridorLocal local;
        local.exit_down = !downlink_available(cur_sat, dst_cell, at);
        for (unsigned d = 0; d < 4U; ++d) {
            const std::size_t eid = static_cast<std::size_t>(cur_sat) * 4U + d;
            if (edge_dst_[eid] < n_sats_ && edge_eff_rate(eid) <= 0.0) {
                local.failed.emplace(cur_sat, edge_dst_[eid]);
            }
        }

        // Reuse exact Stage 1A CorridorRepair::repair over CorridorPacketState!
        CorridorPacketState hdr;
        hdr.install(topology_, old_p);
        hdr.wire[CorridorPacketState::cursor] = static_cast<std::uint8_t>(c.hop);
        hdr.wire[CorridorPacketState::repairs] = c.repairs;
        if (!repair_.repair(hdr, topology_, graph(dst_cell, at), cur_sat, dst_cell,
                            local, generator_.hops, at)) {
            return false;
        }
        const CorridorPath repaired_full = hdr.reconstruct(topology_, hdr.wire[CorridorPacketState::hops]);
        c.path_id = intern_path(repaired_full);
        c.repairs = hdr.wire[CorridorPacketState::repairs];
        c.repaired = true;
        ++repairs_;
        return true;
    }

    bool dispatch_at_node(Cohort&& c, Time at) {
        const auto& p = path_arena_[c.path_id];
        const std::uint32_t cur_sat = p[c.hop];
        const std::uint32_t dst_cell = flows_[c.flow_idx].dst_cell;
        if (node_scale_[cur_sat] <= 0.0) {
            if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
            if (c.steady) {
                steady_repair_drops_ += c.pkt_count;
                if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
            }
            return false;
        }
        if (c.hop + 1U >= p.size()) {
            // At exit satellite: check downlink.
            if (!downlink_available(cur_sat, dst_cell, at)) {
                if (!try_repair_cohort(c, cur_sat, at)) {
                    if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
                    if (c.steady) {
                        steady_repair_drops_ += c.pkt_count;
                        if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
                    }
                    return false;
                }
                // After repair, path may now have more hops!
                if (c.hop + 1U < path_arena_[c.path_id].size()) {
                    const std::uint32_t eid = path_edges_[c.path_id][c.hop];
                    return enqueue_isl(eid, std::move(c));
                }
            }
            return enqueue_downlink(cur_sat, std::move(c));
        }
        std::uint32_t eid = path_edges_[c.path_id][c.hop];
        if (edge_eff_rate(eid) <= 0.0) {
            if (!try_repair_cohort(c, cur_sat, at)) {
                if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
                if (c.steady) {
                    steady_repair_drops_ += c.pkt_count;
                    if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
                }
                return false;
            }
            if (c.hop + 1U >= path_arena_[c.path_id].size()) {
                return enqueue_downlink(cur_sat, std::move(c));
            }
            eid = path_edges_[c.path_id][c.hop];
            if (edge_eff_rate(eid) <= 0.0) {
                if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
                if (c.steady) {
                    steady_repair_drops_ += c.pkt_count;
                    if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
                }
                return false;
            }
        }
        return enqueue_isl(eid, std::move(c));
    }

    void schedule_cohort_arrival(std::uint64_t tk, Time t_arr, Cohort&& c) {
        // Never leak post-horizon arrivals into a fractional final tick.
        if (t_arr > config_.duration_s + 1e-12) {
            past_horizon_.push_back(std::move(c));
            return;
        }
        // Preserve exact sub-tick arrival time while keeping service strictly causal.
        // Add +1e-12s before floor so exact decimal boundaries (e.g. 0.145 / 0.005 = 28.999999999999996)
        // land in the post-boundary tick rather than the stale pre-boundary tick.
        const std::uint64_t arr_tk = std::max<std::uint64_t>(
            tk + 1U, static_cast<std::uint64_t>(std::floor((t_arr + 1e-12) / dt_s_)));
        if (arr_tk >= total_ticks_) {
            past_horizon_.push_back(std::move(c));
        } else if (arr_tk - tk < kCalSize) {
            calendar_[arr_tk % kCalSize].push_back(std::move(c));
        } else {
            far_calendar_[arr_tk].push_back(std::move(c));
        }
    }

    Time isl_next_same_tick_departure(std::uint32_t eid, std::uint64_t tk, Time at, Time tick_end) const {
        const auto& q = isl_queues_[eid];
        if (q.fifo.empty()) return infinity;
        const double rate = edge_eff_rate(eid);
        if (rate <= 0.0) return infinity;
        const Time cur_t = (q.tick_cur_tk == tk) ? std::max(at, q.tick_cur_t) : at;
        const auto& head = q.fifo.front();
        const Time start_t = std::max(cur_t, head.arr_time_s);
        if (start_t > tick_end + 1e-12) return infinity;
        const double per_pkt = head.wire_bits / std::max(1U, head.pkt_count);
        const double eps_bits = std::max(1e-9, rate * 1e-14);
        const double rem = head.front_rem_bits > 0.0
            ? (head.front_rem_bits <= eps_bits ? 0.0 : head.front_rem_bits) : per_pkt;
        const Time t_dep = start_t + rem / rate;
        // Tick owns half-open [at, tick_end): arrivals at exact tick_end belong to tk+1 (after next outage refresh).
        if (t_dep < tick_end - 1e-12 && t_dep + edge_prop_s_[eid] < tick_end - 1e-12) {
            return t_dep;
        }
        return infinity;
    }

    template <typename SameTickFn>
    void service_isl_queue(std::uint32_t eid, std::uint64_t tk, Time at, Time limit_t, Time tick_end,
                           SameTickFn&& on_same_tick) {
        auto& q = isl_queues_[eid];
        const double rate = edge_eff_rate(eid);
        if (rate <= 0.0) {
            if (attribution_enabled_) {
                attr_edge_scratch_[eid].detached_bits += q.waiting_bits;
            }
            std::deque<Cohort> detached;
            detached.swap(q.fifo);
            q.waiting_bits = 0.0;
            q.active = false;
            q.tick_cur_tk = tk;
            q.tick_cur_t = limit_t;
            while (!detached.empty()) {
                Cohort c = std::move(detached.front());
                detached.pop_front();
                if (try_repair_cohort(c, path_arena_[c.path_id][c.hop], at)) {
                    c.arr_time_s = at;
                    if (in_tick_merge_) {
                        same_tick_arrivals_.emplace_back(at, std::move(c));
                    } else {
                        dispatch_at_node(std::move(c), at);
                    }
                } else {
                    if (attribution_enabled_) record_cohort_repair_drop(c, c.pkt_count);
                    if (c.steady) {
                        steady_repair_drops_ += c.pkt_count;
                        if (cfg_.policy == "learned") epoch_steady_repair_drops_ += c.pkt_count;
                    }
                }
            }
            return;
        }
        const double prop_s = edge_prop_s_[eid];
        Time cur_t = (q.tick_cur_tk == tk) ? std::max(at, q.tick_cur_t) : at;
        while (!q.fifo.empty()) {
            auto& head = q.fifo.front();
            const Time start_t = std::max(cur_t, head.arr_time_s);
            const double per_pkt = head.wire_bits / std::max(1U, head.pkt_count);
            const double per_pkt_payload = head.payload_bits / std::max(1U, head.pkt_count);
            const double eps_bits = std::max(1e-9, rate * 1e-14);
            if (head.front_rem_bits <= 0.0) head.front_rem_bits = per_pkt;
            if (head.front_rem_bits <= eps_bits) head.front_rem_bits = 0.0;
            if (start_t > limit_t + 1e-12) break;
            const double avail_bits = std::max(0.0, rate * (limit_t - start_t));
            if (head.front_rem_bits > avail_bits + eps_bits) {
                if (avail_bits <= eps_bits) break;
                head.front_rem_bits -= avail_bits;
                head.remaining_bits = std::max(0.0, head.remaining_bits - avail_bits);
                q.waiting_bits = std::max(0.0, q.waiting_bits - avail_bits);
                q.busy_bits_epoch += avail_bits;
                if (attribution_enabled_) attr_edge_scratch_[eid].served_bits += avail_bits;
                cur_t = limit_t;
                break;
            }
            const double rem_after_first = std::max(0.0, avail_bits - head.front_rem_bits);
            const std::uint32_t extra = (head.pkt_count > 1U)
                ? std::min<std::uint32_t>(
                      head.pkt_count - 1U,
                      static_cast<std::uint32_t>(std::floor((rem_after_first + eps_bits) / per_pkt)))
                : 0U;
            const std::uint32_t done_pkts = 1U + extra;
            const double take = head.front_rem_bits + static_cast<double>(extra) * per_pkt;
            const Time t_dep = std::min(limit_t, start_t + take / rate);
            const Time t_arr = t_dep + prop_s;
            cur_t = t_dep;
            q.waiting_bits = std::max(0.0, q.waiting_bits - take);
            q.busy_bits_epoch += take;
            if (attribution_enabled_) attr_edge_scratch_[eid].served_bits += take;

            Cohort done_c;
            if (done_pkts >= head.pkt_count) {
                done_c = std::move(head);
                q.fifo.pop_front();
            } else {
                done_c = head;
                done_c.pkt_count = done_pkts;
                done_c.seq_end = head.seq_begin + done_pkts;
                done_c.wire_bits = per_pkt * static_cast<double>(done_pkts);
                done_c.payload_bits = per_pkt_payload * static_cast<double>(done_pkts);
                head.pkt_count -= done_pkts;
                head.seq_begin += done_pkts;
                head.wire_bits = per_pkt * static_cast<double>(head.pkt_count);
                head.payload_bits = per_pkt_payload * static_cast<double>(head.pkt_count);
                head.remaining_bits = head.wire_bits;
                head.front_rem_bits = per_pkt;
                head.is_probe = false;
            }
            done_c.hop += 1U;
            done_c.arr_time_s = t_arr;
            done_c.remaining_bits = 0.0;
            done_c.front_rem_bits = 0.0;
            if (t_arr > config_.duration_s + 1e-12) {
                past_horizon_.push_back(std::move(done_c));
            } else if (t_arr < tick_end - 1e-12) {
                on_same_tick(std::move(done_c), t_arr);
            } else {
                schedule_cohort_arrival(tk, t_arr, std::move(done_c));
            }
        }
        q.tick_cur_tk = tk;
        q.tick_cur_t = cur_t;
    }

    void enqueue_uplink(std::uint32_t src_cell, std::uint32_t sat, const ArrivalBin& ab) {
        // Consistent source uplink admission at EVERY scale matching Kernel's (in_service + waiting_buffer) semantics (BLOCKER 111-C3).
        const std::uint64_t uk = (static_cast<std::uint64_t>(src_cell) << 32) | sat;
        auto& uq = uplink_queues_[uk];
        const double per_pkt_payload = ab.payload_bits / std::max(1U, ab.pkt_count);
        const double per_pkt_wire = ab.wire_bits / std::max(1U, ab.pkt_count);
        std::uint32_t admit_service = 0;
        if (!uq.in_service && ab.pkt_count > 0) {
            uq.in_service = true;
            admit_service = 1U;
        }
        const std::uint32_t rem_pkts = ab.pkt_count - admit_service;
        std::uint32_t admit_wait = rem_pkts;
        if (rem_pkts > 0 && up_buf_bits_ > 0.0) {
            const double avail = std::max(0.0, up_buf_bits_ - uq.waiting_bits);
            admit_wait = std::min<std::uint32_t>(
                rem_pkts, static_cast<std::uint32_t>(std::floor((avail + 1e-6) / per_pkt_payload)));
        }
        const std::uint32_t admit = admit_service + admit_wait;
        const std::uint32_t drop = ab.pkt_count - admit;
        if (drop > 0) {
            if (attribution_enabled_) record_sentinel_drop(ab, sat, FateKind::pre_ingress, drop);
            if (ab.steady) {
                steady_access_drops_ += drop;
                if (cfg_.policy == "learned") epoch_steady_access_drops_ += drop;
            }
        }
        if (admit > 0) {
            ArrivalBin part = ab;
            part.pkt_count = admit;
            part.seq_end = ab.seq_begin + admit;
            part.payload_bits = per_pkt_payload * static_cast<double>(admit);
            part.wire_bits = per_pkt_wire * static_cast<double>(admit);
            uq.waiting_bits += per_pkt_payload * static_cast<double>(admit_wait);
            uq.fifo.push_back(UplinkItem{part, per_pkt_payload, per_pkt_payload, part.payload_bits});
            if (!uq.active) {
                uq.active = true;
                active_up_keys_.push_back(uk);
            }
        }
    }

    void enter_ingress_from_uplink(const ArrivalBin& ab, std::uint32_t sat, Time at) {
        auto& flow = flows_[ab.flow_idx];
        if (sat >= n_sats_ || node_scale_[sat] <= 0.0) {
            if (attribution_enabled_) record_sentinel_drop(ab, sat, FateKind::pre_ingress, ab.pkt_count);
            if (ab.steady) {
                steady_access_drops_ += ab.pkt_count;
                if (cfg_.policy == "learned") epoch_steady_access_drops_ += ab.pkt_count;
            }
            return;
        }
        auto& f = flow.by_sat[sat];
        if (!schedules_.empty()) {
            auto sit = schedules_.find({sat, flow.src_cell, flow.dst_cell, flow.flow_id});
            if (sit == schedules_.end() || at < sit->second.front().start_s) {
                if (ab.steady) {
                    steady_access_drops_ += ab.pkt_count;
                    if (cfg_.policy == "learned") epoch_steady_access_drops_ += ab.pkt_count;
                }
                return;
            }
            const auto& rows = sit->second;
            const auto& row = *std::prev(std::ranges::upper_bound(rows, at, {}, &CorridorSchedule::start_s));
            if (f.scheduled != &row) {
                install_flow_path(f, row.path, at);
                f.scheduled = &row;
                f.credit = row.rate_bps > 0.0 ? (ab.payload_bits / std::max(1U, ab.pkt_count)) : 0.0;
                f.refill_at = at;
            }
            if (cfg_.policy == "O1-shaped") {
                const double pkt_bits = ab.payload_bits / std::max(1U, ab.pkt_count);
                const double cap_tok = std::max(pkt_bits, row.rate_bps * 0.05);
                f.credit = std::min(cap_tok, f.credit + (at - f.refill_at) * row.rate_bps);
                f.refill_at = at;
                const std::uint32_t admit = std::min<std::uint32_t>(
                    ab.pkt_count, static_cast<std::uint32_t>(std::floor(f.credit / std::max(1.0, pkt_bits))));
                const std::uint32_t drop = ab.pkt_count - admit;
                if (drop > 0) {
                    shaped_drops_ += drop;
                    if (ab.steady) {
                        steady_access_drops_ += drop;
                        if (cfg_.policy == "learned") epoch_steady_access_drops_ += drop;
                    }
                }
                if (admit == 0) return;
                f.credit -= static_cast<double>(admit) * pkt_bits;
                Cohort c;
                c.flow_idx = ab.flow_idx;
                c.path_id = f.installed_path_id;
                c.hop = 0;
                c.pkt_count = admit;
                c.emit_time_s = ab.emit_time_s;
                c.arr_time_s = std::max(at, ab.emit_time_s);
                c.wire_bits = (ab.wire_bits / ab.pkt_count) * admit;
                c.payload_bits = (ab.payload_bits / ab.pkt_count) * admit;
                c.seq_begin = ab.seq_begin;
                c.seq_end = ab.seq_begin + admit;
                c.steady = ab.steady;
                c.path_hash = f.installed_hash;
                c.source_sat = sat;
                f.last_seen = at;
                f.recent_bits += c.wire_bits;
                dispatch_at_node(std::move(c), std::max(at, ab.emit_time_s));
                return;
            }
        } else if ((at - f.last_seen > 0.25) || f.installed.empty()) {
            if (at - f.last_seen > .25) ++f.episode_generation;
            f.decision_epoch = 0U;
            f.flow_idx_at_epoch = std::numeric_limits<std::uint32_t>::max();
            f.rate = 0.0;
            f.recent_bits = 0.0;
            const auto& pool = candidates(sat, flow.dst_cell, at);
            if (pool.empty()) {
                install_flow_path(f, {}, at);
            } else {
                const auto h = fluid_mix(fluid_mix(fluid_mix(config_.seed ^ flow.src_cell) ^ flow.dst_cell) ^ flow.flow_id);
                install_flow_path(f, pool[cfg_.policy == "H" ? (h % pool.size()) : 0U], at);
            }
        }
        f.last_seen = at;
        f.recent_bits += ab.wire_bits;
        if (f.installed.empty()) {
            if (attribution_enabled_) record_sentinel_drop(ab, sat, FateKind::no_path, ab.pkt_count);
            if (ab.steady) {
                steady_access_drops_ += ab.pkt_count;
                if (cfg_.policy == "learned") epoch_steady_access_drops_ += ab.pkt_count;
            }
            return;
        }

        const Time t_in = std::max(at, ab.emit_time_s);
        Cohort c;
        c.flow_idx = ab.flow_idx;
        c.path_id = f.installed_path_id;
        c.hop = 0;
        c.pkt_count = ab.pkt_count;
        c.emit_time_s = ab.emit_time_s;
        c.arr_time_s = t_in;
        c.wire_bits = ab.wire_bits;
        c.payload_bits = ab.payload_bits;
        c.seq_begin = ab.seq_begin;
        c.seq_end = ab.seq_end;
        c.steady = ab.steady;
        c.path_hash = f.installed_hash;
        c.source_sat = sat;
        c.decision_epoch = f.decision_epoch;
        c.flow_idx_at_epoch = f.flow_idx_at_epoch;
        c.install_version = f.version;
        if (attribution_enabled_) record_cohort_emitted(c);
        bool probe_candidate = false;
        std::uint32_t probe_seq = 0;
        if (cfg_.feedback_enabled && (cfg_.policy == "C0" || cfg_.policy == "learned")) {
            const auto seq = static_cast<std::uint32_t>(std::floor(t_in * 20.0));
            if (f.last_probe_at < static_cast<double>(seq) / 20.0) {
                probe_candidate = true;
                probe_seq = seq;
                c.is_probe = true;
                c.probe_seq = seq;
                c.probe_sent = t_in;
            }
        }
        const bool admitted = dispatch_at_node(std::move(c), t_in);
        if (probe_candidate && admitted) {
            f.last_probe_at = t_in;
            f.pending_probes[probe_seq] = {t_in, f.installed_hash};
            ++f.path_telemetry[f.installed_hash].probes_sent;
        }
    }

    void step_microtick(std::uint64_t tk) {
        const Time at = static_cast<double>(tk) * dt_s_;
        const Time tick_end = std::min(config_.duration_s, static_cast<double>(tk + 1U) * dt_s_);
        bool outage_changed = false;
        while (outage_cursor_ < outage_ticks_.size() && outage_ticks_[outage_cursor_] <= tk) {
            outage_changed = true;
            ++outage_cursor_;
        }
        if (outage_changed) {
            refresh_outages(at);
            refresh_anchors(at);
        }
        refresh_geometry(at);
        // Release failed downlink cohorts BEFORE any new arrivals attempt admission in this tick.
        purge_unavailable_downlinks(at);
        if (attribution_enabled_) {
            const double tick_dur = std::max(0.0, tick_end - at);
            const std::size_t n_e = static_cast<std::size_t>(n_sats_) * 4U;
            for (std::size_t eid = 0; eid < n_e; ++eid) {
                if (edge_dst_[eid] < n_sats_) {
                    attr_edge_scratch_[eid].cap_bit_s += edge_eff_rate(eid) * tick_dur;
                }
            }
        }
        if (ads_) {
            ads_->boundary(tk, at);
            ads_->serialize(at, tick_end);
        }
        advance_return_feedback(at);

        struct PendingIngress {
            Time time_s{};
            std::uint64_t seq{};
            std::uint32_t sat{};
            ArrivalBin bin{};
            Cohort cohort{};
            bool from_uplink{};
        };
        struct PendingIngressGreater {
            bool operator()(const PendingIngress& a, const PendingIngress& b) const noexcept {
                if (a.time_s != b.time_s) return a.time_s > b.time_s;
                return a.seq > b.seq;
            }
        };
        std::priority_queue<PendingIngress, std::vector<PendingIngress>, PendingIngressGreater> ingress_pq;
        std::uint64_t ingress_seq = 0;
        auto push_uplink_ingress = [&](Time t_ev, std::uint32_t sat, ArrivalBin&& bin) {
            if (t_ev > config_.duration_s + 1e-12) {
                up_in_flight_.push_back(UpFlight{t_ev, sat, std::move(bin)});
                return;
            }
            ingress_pq.push(PendingIngress{std::max(at, t_ev), ingress_seq++, sat, std::move(bin), Cohort{}, true});
        };
        auto push_isl_ingress = [&](Time t_ev, Cohort&& c) {
            if (t_ev > config_.duration_s + 1e-12) {
                past_horizon_.push_back(std::move(c));
                return;
            }
            ingress_pq.push(PendingIngress{std::max(at, t_ev), ingress_seq++, 0U, ArrivalBin{}, std::move(c), false});
        };

        // 0. Drain in-flight uplink and downlink GSL propagations arriving within [at, tick_end].
        if (!up_in_flight_.empty()) {
            std::vector<UpFlight> ready_up;
            std::size_t write = 0;
            const bool is_last_tick = (tk + 1U >= total_ticks_);
            for (std::size_t i = 0; i < up_in_flight_.size(); ++i) {
                const bool due_now = is_last_tick
                    ? (up_in_flight_[i].arr_time_s <= tick_end + 1e-12)
                    : (up_in_flight_[i].arr_time_s < tick_end - 1e-12);
                if (due_now) {
                    ready_up.push_back(std::move(up_in_flight_[i]));
                } else {
                    if (write != i) up_in_flight_[write] = std::move(up_in_flight_[i]);
                    ++write;
                }
            }
            up_in_flight_.resize(write);
            if (ready_up.size() > 1) {
                std::ranges::stable_sort(ready_up, [](const UpFlight& a, const UpFlight& b) {
                    return a.arr_time_s < b.arr_time_s;
                });
            }
            for (auto& uf : ready_up) {
                push_uplink_ingress(uf.arr_time_s, uf.sat, std::move(uf.bin));
            }
        }
        if (!down_in_flight_.empty()) {
            std::vector<DownFlight> ready_down;
            std::size_t write = 0;
            for (std::size_t i = 0; i < down_in_flight_.size(); ++i) {
                if (down_in_flight_[i].deliv_time_s <= tick_end + 1e-12) {
                    ready_down.push_back(std::move(down_in_flight_[i]));
                } else {
                    if (write != i) down_in_flight_[write] = std::move(down_in_flight_[i]);
                    ++write;
                }
            }
            down_in_flight_.resize(write);
            if (ready_down.size() > 1) {
                std::ranges::stable_sort(ready_down, [](const DownFlight& a, const DownFlight& b) {
                    return a.deliv_time_s < b.deliv_time_s;
                });
            }
            for (const auto& df : ready_down) {
                on_delivered(df.cohort, df.deliv_time_s);
            }
        }

        // 1. Emit ALL new arrivals in this microtick through consistent UplinkQueue admission (BLOCKER 111-C3).
        for (const auto& ab : arrivals_by_tick_[tk]) {
            if (cfg_.policy == "learned") {
                epoch_emitted_ += ab.pkt_count;
                if (ab.steady) epoch_steady_emitted_ += ab.pkt_count;
            }
            auto& flow = flows_[ab.flow_idx];
            const std::uint32_t sat = cell_anchors_[flow.src_cell];
            if (sat >= n_sats_ || gsl_scale_[flow.src_cell] <= 0.0) {
                if (attribution_enabled_) {
                    record_sentinel_drop(ab, std::numeric_limits<std::uint32_t>::max(),
                                         FateKind::pre_ingress, ab.pkt_count);
                }
                if (ab.steady) {
                    steady_access_drops_ += ab.pkt_count;
                    if (cfg_.policy == "learned") epoch_steady_access_drops_ += ab.pkt_count;
                }
                continue;
            }
            enqueue_uplink(flow.src_cell, sat, ab);
        }

        // 1b. Service active Uplink queues with exact whole-packet serialization & causal [at, tick_end] clock (111-B2/C2).
        if (!active_up_keys_.empty()) {
            std::vector<std::uint64_t> up_worklist;
            up_worklist.swap(active_up_keys_);
            for (const std::uint64_t uk : up_worklist) {
                auto& uq = uplink_queues_[uk];
                const std::uint32_t src_cell = static_cast<std::uint32_t>(uk >> 32);
                const std::uint32_t sat = static_cast<std::uint32_t>(uk & 0xffffffffU);
                const double rate = (sat < n_sats_ && node_scale_[sat] > 0.0 && gsl_scale_[src_cell] > 0.0)
                    ? (up_cap_bps_ * node_scale_[sat] * gsl_scale_[src_cell])
                    : 0.0;
                if (rate <= 0.0) {
                    while (!uq.fifo.empty()) {
                        auto item = std::move(uq.fifo.front());
                        uq.fifo.pop_front();
                        if (attribution_enabled_) {
                            record_sentinel_drop(item.bin, sat, FateKind::pre_ingress, item.bin.pkt_count);
                        }
                        if (item.bin.steady) {
                            steady_access_drops_ += item.bin.pkt_count;
                            if (cfg_.policy == "learned") epoch_steady_access_drops_ += item.bin.pkt_count;
                        }
                    }
                    uq.waiting_bits = 0.0;
                    uq.in_service = false;
                    uq.active = false;
                    continue;
                }
                Time cur_t = at;
                while (!uq.fifo.empty()) {
                    auto& head = uq.fifo.front();
                    const Time start_t = std::max(cur_t, head.bin.emit_time_s);
                    if (start_t >= tick_end - 1e-12) break;
                    const double avail_bits = rate * (tick_end - start_t);
                    if (avail_bits <= 1e-9) break;
                    const double pkt_bits = head.pkt_payload_bits;
                    const double pkt_wire = head.bin.wire_bits / std::max(1U, head.bin.pkt_count);
                    if (head.front_rem_bits > avail_bits + 1e-9) {
                        head.front_rem_bits -= avail_bits;
                        head.remaining_bits = std::max(0.0, head.remaining_bits - avail_bits);
                        cur_t = tick_end;
                        break;
                    }
                    const double rem_after_first = std::max(0.0, avail_bits - head.front_rem_bits);
                    const std::uint32_t extra = (head.bin.pkt_count > 1U)
                        ? std::min<std::uint32_t>(
                              head.bin.pkt_count - 1U,
                              static_cast<std::uint32_t>(std::floor((rem_after_first + 1e-9) / pkt_bits)))
                        : 0U;
                    const std::uint32_t done_pkts = 1U + extra;
                    const double first_rem = head.front_rem_bits;
                    const double take = first_rem + static_cast<double>(extra) * pkt_bits;
                    const Time t_up_done = std::min(tick_end, start_t + take / rate);
                    cur_t = t_up_done;

                    ArrivalBin done_ab = head.bin;
                    done_ab.pkt_count = done_pkts;
                    done_ab.seq_end = head.bin.seq_begin + done_pkts;
                    done_ab.payload_bits = pkt_bits * static_cast<double>(done_pkts);
                    done_ab.wire_bits = pkt_wire * static_cast<double>(done_pkts);

                    if (done_pkts >= head.bin.pkt_count) {
                        uq.fifo.pop_front();
                        uq.waiting_bits = std::max(
                            0.0, uq.waiting_bits - pkt_bits * static_cast<double>(done_pkts - 1U));
                        if (!uq.fifo.empty()) {
                            uq.waiting_bits = std::max(0.0, uq.waiting_bits - uq.fifo.front().pkt_payload_bits);
                        } else {
                            uq.in_service = false;
                            uq.waiting_bits = 0.0;
                        }
                    } else {
                        head.bin.pkt_count -= done_pkts;
                        head.bin.seq_begin += done_pkts;
                        head.bin.payload_bits = pkt_bits * static_cast<double>(head.bin.pkt_count);
                        head.bin.wire_bits = pkt_wire * static_cast<double>(head.bin.pkt_count);
                        head.front_rem_bits = pkt_bits;
                        head.remaining_bits = head.bin.payload_bits;
                        uq.waiting_bits = std::max(
                            0.0, uq.waiting_bits - pkt_bits * static_cast<double>(done_pkts));
                    }
                    // Preserve exact per-packet uplink completion + causal GSL slant-range propagation (zero flow-ID dependence!).
                    const double up_prop = gsl_prop_s(sat, src_cell, start_t);
                    for (std::uint32_t pk = 0; pk < done_pkts; ++pk) {
                        const Time t_k = std::min(tick_end, start_t + (first_rem + static_cast<double>(pk) * pkt_bits) / rate);
                        const Time t_arr_sat = t_k + up_prop;
                        ArrivalBin one_ab = done_ab;
                        one_ab.pkt_count = 1U;
                        one_ab.seq_begin = done_ab.seq_begin + pk;
                        one_ab.seq_end = one_ab.seq_begin + 1U;
                        one_ab.payload_bits = pkt_bits;
                        one_ab.wire_bits = pkt_wire;
                        const bool due_this_tick = (tk + 1U >= total_ticks_)
                            ? (t_arr_sat <= tick_end + 1e-12)
                            : (t_arr_sat < tick_end - 1e-12);
                        if (due_this_tick) {
                            push_uplink_ingress(t_arr_sat, sat, std::move(one_ab));
                        } else {
                            up_in_flight_.push_back(UpFlight{t_arr_sat, sat, std::move(one_ab)});
                        }
                    }
                }
                if (!uq.fifo.empty()) {
                    active_up_keys_.push_back(uk);
                } else {
                    uq.waiting_bits = 0.0;
                    uq.in_service = false;
                    uq.active = false;
                }
            }
        }

        // 2. Chronologically merge uplink arrivals, scheduled ISL arrivals, and same-tick short-prop ISL departures.
        auto& slot = calendar_[tk % kCalSize];
        std::vector<Cohort> arriving;
        if (!slot.empty()) arriving.swap(slot);
        if (auto fit = far_calendar_.find(tk); fit != far_calendar_.end()) {
            for (auto& c : fit->second) arriving.push_back(std::move(c));
            far_calendar_.erase(fit);
        }
        if (!arriving.empty()) {
            for (auto& c : arriving) {
                const Time t_ev = c.arr_time_s;
                push_isl_ingress(t_ev, std::move(c));
            }
        }

        struct IslDue {
            Time t_dep{};
            std::uint32_t eid{};
        };
        struct IslDueGreater {
            bool operator()(const IslDue& a, const IslDue& b) const noexcept {
                if (a.t_dep != b.t_dep) return a.t_dep > b.t_dep;
                return a.eid > b.eid;
            }
        };
        std::priority_queue<IslDue, std::vector<IslDue>, IslDueGreater> isl_due_pq;
        newly_due_isls_.clear();
        same_tick_arrivals_.clear();
        in_tick_merge_ = true;
        merge_tk_ = tk;
        merge_at_ = at;
        merge_tick_end_ = tick_end;
        auto push_same_tick = [&](Cohort&& c, Time t_arr) {
            push_isl_ingress(t_arr, std::move(c));
        };
        auto drain_same_tick_buf = [&]() {
            if (!same_tick_arrivals_.empty()) {
                std::vector<std::pair<Time, Cohort>> buf;
                buf.swap(same_tick_arrivals_);
                for (auto& [t_arr, c] : buf) push_isl_ingress(t_arr, std::move(c));
            }
        };
        // Detach and repair failed ISLs at `at` BEFORE the merge loop so repaired packets compete at `at`.
        if (!active_isl_ids_.empty()) {
            std::vector<std::uint32_t> alive_isls;
            alive_isls.reserve(active_isl_ids_.size());
            for (const std::uint32_t eid : active_isl_ids_) {
                if (edge_eff_rate(eid) <= 0.0) {
                    service_isl_queue(eid, tk, at, at, tick_end, push_same_tick);
                } else {
                    alive_isls.push_back(eid);
                    const Time t_dep = isl_next_same_tick_departure(eid, tk, at, tick_end);
                    if (std::isfinite(t_dep)) isl_due_pq.push(IslDue{t_dep, eid});
                }
            }
            active_isl_ids_.swap(alive_isls);
            drain_same_tick_buf();
        }
        while (!ingress_pq.empty() || !isl_due_pq.empty()) {
            const Time next_ing = ingress_pq.empty() ? infinity : ingress_pq.top().time_s;
            const Time next_isl = isl_due_pq.empty() ? infinity : isl_due_pq.top().t_dep;
            if (next_isl <= next_ing) {
                const auto due = isl_due_pq.top();
                isl_due_pq.pop();
                const Time cur_dep = isl_next_same_tick_departure(due.eid, tk, at, tick_end);
                if (!std::isfinite(cur_dep) || cur_dep > due.t_dep + 1e-12) continue;
                const auto& qref = isl_queues_[due.eid];
                const std::size_t before_sz = qref.fifo.size();
                const std::uint32_t before_pkts = before_sz ? qref.fifo.front().pkt_count : 0U;
                const Time limit_t = std::min(tick_end, std::max(cur_dep, at));
                service_isl_queue(due.eid, tk, at, limit_t, tick_end, push_same_tick);
                drain_same_tick_buf();
                const bool progressed = qref.fifo.size() != before_sz ||
                                        (!qref.fifo.empty() && qref.fifo.front().pkt_count != before_pkts);
                if (progressed) {
                    const Time next_dep = isl_next_same_tick_departure(due.eid, tk, at, tick_end);
                    if (std::isfinite(next_dep)) isl_due_pq.push(IslDue{next_dep, due.eid});
                }
            } else {
                PendingIngress ev = std::move(const_cast<PendingIngress&>(ingress_pq.top()));
                ingress_pq.pop();
                if (ev.from_uplink) {
                    enter_ingress_from_uplink(ev.bin, ev.sat, ev.time_s);
                } else {
                    dispatch_at_node(std::move(ev.cohort), ev.time_s);
                }
                drain_same_tick_buf();
                if (!newly_due_isls_.empty()) {
                    for (const std::uint32_t eid : newly_due_isls_) {
                        const Time t_dep = isl_next_same_tick_departure(eid, tk, at, tick_end);
                        if (std::isfinite(t_dep)) isl_due_pq.push(IslDue{t_dep, eid});
                    }
                    newly_due_isls_.clear();
                }
            }
        }
        in_tick_merge_ = false;
        newly_due_isls_.clear();
        same_tick_arrivals_.clear();

        // 3. Finish servicing active ISL queues through tick_end.
        std::vector<std::uint32_t> isl_worklist;
        isl_worklist.swap(active_isl_ids_);
        for (const std::uint32_t eid : isl_worklist) {
            service_isl_queue(eid, tk, at, tick_end, tick_end,
                              [&](Cohort&& c, Time t_arr) { schedule_cohort_arrival(tk, t_arr, std::move(c)); });
            auto& q = isl_queues_[eid];
            if (!q.fifo.empty()) {
                active_isl_ids_.push_back(eid);
            } else {
                q.waiting_bits = 0.0;
                q.active = false;
            }
        }

        // 4. Finish servicing active Downlink queues through tick_end.
        std::vector<std::uint64_t> down_worklist;
        down_worklist.swap(active_down_keys_);
        for (const std::uint64_t dk : down_worklist) {
            const std::uint32_t sat = static_cast<std::uint32_t>(dk);
            service_downlink_queue(sat, tk, at, tick_end, tick_end);
            auto& dq = down_queues_[dk];
            if (!dq.fifo.empty()) {
                active_down_keys_.push_back(dk);
            } else {
                dq.waiting_bits = 0.0;
                dq.in_service = false;
                dq.active = false;
            }
        }
    }

    void on_delivered(const Cohort& c, Time t_done) {
        auto& f = flows_[c.flow_idx];
        const double delay = std::max(0.0, t_done - c.emit_time_s);
        std::uint32_t reo = 0;
        if (f.has_delivered && c.seq_begin < f.max_seq_delivered) {
            const std::uint64_t overlap_end = std::min(c.seq_end, f.max_seq_delivered);
            if (overlap_end > c.seq_begin) reo = static_cast<std::uint32_t>(overlap_end - c.seq_begin);
        }
        if (!f.has_delivered || c.seq_end > f.max_seq_delivered) {
            f.max_seq_delivered = c.seq_end;
            f.has_delivered = true;
        }
        if (attribution_enabled_) {
            record_cohort_delivered(c, c.pkt_count, reo, delay * static_cast<double>(c.pkt_count));
        }

        if (c.steady) {
            steady_delivered_ += c.pkt_count;
            steady_delay_sum_ += delay * static_cast<double>(c.pkt_count);
            steady_hop_sum_ += static_cast<std::uint64_t>(c.hop) * c.pkt_count;
            steady_reordered_ += reo;
            if (cfg_.policy == "learned") delay_histogram_[delay] += c.pkt_count;
            delay_samples_.emplace_back(delay, c.pkt_count);
            if (cfg_.policy == "learned") {
                epoch_steady_delivered_ += c.pkt_count;
                epoch_steady_reordered_ += reo;
                epoch_steady_delay_sum_ += delay * static_cast<double>(c.pkt_count);
                epoch_steady_tail_excess_ += std::max(0.0, delay - 0.22) * static_cast<double>(c.pkt_count);
            }
        }
        if (cfg_.policy == "learned") {
            epoch_delivered_ += c.pkt_count;
            epoch_delay_sum_ += delay * static_cast<double>(c.pkt_count);
            epoch_max_delay_ = std::max(epoch_max_delay_, delay);
            epoch_reordered_ += reo;
        }

        if (c.is_probe && cfg_.feedback_enabled) {
            schedule_probe_return(c, t_done);
        }
    }

    void advance_return_feedback(Time at) {
        if (pending_returns_.empty()) return;
        std::vector<PendingReturn> keep;
        keep.reserve(pending_returns_.size());
        for (auto& pr : pending_returns_) {
            bool alive = true;
            while (alive && pr.next_hop_at <= at && pr.hop + 1U < pr.rev_nodes.size()) {
                const std::uint32_t u = pr.rev_nodes[pr.hop];
                const std::uint32_t v = pr.rev_nodes[pr.hop + 1U];
                if (u >= n_sats_ || node_scale_[u] <= 0.0) { alive = false; break; }
                const auto rev_eid = directed_edge_id(u, v);
                if (!rev_eid || edge_eff_rate(*rev_eid) <= 0.0) { alive = false; break; }
                pr.next_hop_at += edge_prop_s_[*rev_eid];
                pr.hop += 1U;
            }
            if (!alive) continue;
            if (pr.hop + 1U >= pr.rev_nodes.size() && pr.next_hop_at <= at) {
                const std::uint32_t arrived_sat = pr.rev_nodes.back();
                if (arrived_sat == pr.source_sat && arrived_sat < n_sats_ && node_scale_[arrived_sat] > 0.0) {
                    auto& flow = flows_[pr.flow_idx];
                    auto sit = flow.by_sat.find(pr.source_sat);
                    if (sit != flow.by_sat.end()) {
                        auto& f = sit->second;
                        auto pit = f.pending_probes.find(pr.probe_seq);
                        if (pit != f.pending_probes.end() && pit->second.second == pr.path_hash &&
                            at - pr.sent <= 0.5) {
                            auto& pt = f.path_telemetry[pr.path_hash];
                            const double old = pt.ewma_wait;
                            pt.ewma_wait = std::isfinite(pt.received) ? 0.5 * (pr.max_wait_s + old) : pr.max_wait_s;
                            pt.slope = (std::isfinite(pt.received) && at > pt.received)
                                ? (pt.ewma_wait - old) / (at - pt.received) : 0.0;
                            pt.bottleneck_frac = pr.bottleneck_frac;
                            pt.sampled = pr.sent;
                            pt.received = at;
                            pt.repaired = pr.repaired;
                            pt.localized_wait = pr.max_wait_s > 0;
                            pt.timeout_ewma *= 0.7;
                            ++pt.probes_received;
                            f.last_feedback_at = at;
                            f.timeout_ewma *= 0.7;
                            ++feedback_rx_;
                            f.pending_probes.erase(pit);
                        }
                    }
                }
            } else {
                keep.push_back(std::move(pr));
            }
        }
        pending_returns_.swap(keep);
    }

    void deliver_feedback(Time at) {
        advance_return_feedback(at);
        // Expire >500ms timed-out probes per-ingress cleanly.
        for (auto& flow : flows_) {
            for (auto& [sat, f] : flow.by_sat) {
                (void)sat;
                while (!f.pending_probes.empty() && at - f.pending_probes.begin()->second.first > 0.5) {
                    const auto ph = f.pending_probes.begin()->second.second;
                    auto& pt = f.path_telemetry[ph];
                    ++pt.probes_timed_out;
                    pt.last_timeout = at;
                    pt.timeout_ewma = 0.5 * pt.timeout_ewma + 0.5;
                    f.timeout_ewma = 0.5 * f.timeout_ewma + 0.5;
                    f.pending_probes.erase(f.pending_probes.begin());
                    ++feedback_to_;
                }
            }
        }
    }

    void run_c0_or_h_epoch(Time at) {
        if (!schedules_.empty()) return;
        std::map<std::uint32_t, std::vector<std::uint32_t>> by_sat;
        std::map<std::uint32_t, std::map<std::pair<unsigned, unsigned>, double>> loads;
        std::map<std::tuple<std::uint32_t, unsigned, unsigned>, std::vector<unsigned>> ranks;
        for (std::uint32_t fi = 0; fi < flows_.size(); ++fi) {
            auto& flow = flows_[fi];
            for (auto& [sat, f] : flow.by_sat) {
                if (at - f.last_seen > 0.25 || sat >= n_sats_) continue;
                f.rate = f.rate > 0.0 ? 0.5 * f.rate + 10.0 * f.recent_bits : 20.0 * f.recent_bits;
                f.recent_bits = 0.0;
                by_sat[sat].push_back(fi);
                ranks[{sat, flow.src_cell, flow.dst_cell}].push_back(flow.flow_id);
                for (unsigned j = 1; j < f.installed.size(); ++j) {
                    loads[sat][{f.installed[j - 1], f.installed[j]}] += f.rate;
                }
            }
        }
        for (auto& [k, ids] : ranks) {
            (void)k;
            std::ranges::sort(ids);
        }
        for (auto& [sat, flist] : by_sat) {
            std::ranges::sort(flist, [&](std::uint32_t a, std::uint32_t b) {
                return std::tuple{-flows_[a].by_sat.at(sat).rate, flows_[a].src_cell, flows_[a].dst_cell, flows_[a].flow_id}
                     < std::tuple{-flows_[b].by_sat.at(sat).rate, flows_[b].src_cell, flows_[b].dst_cell, flows_[b].flow_id};
            });
            auto& eloads = loads[sat];
            for (const std::uint32_t fi : flist) {
                auto& flow = flows_[fi];
                auto& f = flow.by_sat.at(sat);
                const auto& pool = candidates(sat, flow.dst_cell, at);
                if (cfg_.policy == "H") {
                    const auto h = fluid_mix(fluid_mix(fluid_mix(config_.seed ^ flow.src_cell) ^ flow.dst_cell) ^ flow.flow_id);
                    install_flow_path(f, pool.empty() ? CorridorPath{} : pool[h % pool.size()], at);
                    continue;
                }
                const auto& g = graph(flow.dst_cell, at);
                for (unsigned j = 1; j < f.installed.size(); ++j) {
                    eloads[{f.installed[j - 1], f.installed[j]}] -= f.rate;
                }
                const auto& ids = ranks.at({sat, flow.src_cell, flow.dst_cell});
                const double rank = (static_cast<double>(std::ranges::find(ids, flow.flow_id) - ids.begin()) + 0.5)
                                  / std::max<std::size_t>(1U, ids.size());
                const double shift = static_cast<double>(fluid_mix(fluid_mix(config_.seed ^ flow.src_cell) ^ flow.dst_cell) >> 11) * 0x1p-53;
                const auto role = static_cast<std::size_t>(std::fmod(rank + shift, 1.0) * pool.size());
                std::vector<std::pair<decltype(fluid_role_desc(g, f.installed)), CorridorPath>> ordered;
                for (const auto& p : pool) ordered.emplace_back(fluid_role_desc(g, p), p);
                std::ranges::sort(ordered);

                double best = infinity, old = infinity;
                CorridorPath chosen;
                for (unsigned k = 0; k < ordered.size(); ++k) {
                    const auto& p = ordered[k].second;
                    if (p.size() == 1 && !downlink_available(sat, flow.dst_cell, at)) continue;
                    double rho = 0.0;
                    bool ok = true;
                    for (unsigned j = 1; j < p.size(); ++j) {
                        if (j == 1) {
                            const auto d = index(corridor_port(topology_, sat, p[1]));
                            if (edge_eff_rate(static_cast<std::size_t>(sat) * 4U + d) <= 0.0) { ok = false; break; }
                        }
                        rho = std::max(rho, (eloads[{p[j - 1], p[j]}] + f.rate) / isl_cap_bps_);
                    }
                    if (!ok) continue;
                    double wait = 0.0;
                    if (p.size() > 1) {
                        const auto d = index(corridor_port(topology_, sat, p[1]));
                        const std::size_t eid = static_cast<std::size_t>(sat) * 4U + d;
                        const double er = edge_eff_rate(eid);
                        if (er > 0.0) wait = isl_queues_[eid].waiting_bits / er;
                    }
                    const bool same = (p == f.installed);
                    double fb_s = 0.002;
                    if (same && cfg_.feedback_enabled) {
                        if (auto it = f.path_telemetry.find(f.installed_hash);
                            it != f.path_telemetry.end() && std::isfinite(it->second.received) &&
                            at - it->second.sampled <= 0.5) {
                            fb_s = it->second.ewma_wait;
                        }
                    }
                    const double excess = std::max(0.0, rho - 0.85);
                    const double cost = g.cost(p) + 4.0 * wait + 2.0 * fb_s + 0.1 * excess * excess
                                      + 0.01 * (k != role) + 0.005 * (!same);
                    if (same) old = cost;
                    if (cost < best || (cost == best && p < chosen)) { best = cost; chosen = p; }
                }
                if (!chosen.empty() && (!std::isfinite(old) || (old - best) * path_lifetime(chosen, flow.dst_cell, at) > 0.005)) {
                    install_flow_path(f, chosen, at);
                }
                for (unsigned j = 1; j < f.installed.size(); ++j) {
                    eloads[{f.installed[j - 1], f.installed[j]}] += f.rate;
                }
            }
        }
    }

    CorridorEpochBatch build_learned_epoch(Time at) {
        const std::uint64_t cur_epoch = epoch_counter_++;
        for (auto& [_, mem] : memory_) mem.reports.clear();
        const double ewma_alpha = 1.0 - std::exp(-0.05 / 0.25);
        const unsigned max_slots = cfg_.k + 1;
        const double wait_norm_s = cfg_.buffer_norm_wait && isl_buf_bits_ > 0.0
            ? std::max(1e-4, isl_buf_bits_ / isl_cap_bps_) : 0.1;

        CorridorEpochBatch batch;
        batch.done = false;
        batch.epoch = cur_epoch;
        batch.time_s = at;
        batch.max_slots = max_slots;

        std::vector<std::pair<std::uint32_t, std::uint32_t>> active_pairs; // (flow_idx, sat)
        std::map<std::uint32_t, std::map<std::pair<unsigned, unsigned>, double>> ingress_edge_loads;
        std::map<std::uint32_t, std::array<double, 4>> ingress_dir_loads;
        std::map<std::uint32_t, double> ingress_total_rates;
        std::map<std::uint32_t, unsigned> ingress_active_counts;
        std::map<std::tuple<std::uint32_t, unsigned, unsigned>, std::vector<unsigned>> od_flow_ids;

        for (std::uint32_t fi = 0; fi < flows_.size(); ++fi) {
            auto& flow = flows_[fi];
            for (auto& [sat, f] : flow.by_sat) {
                if (cfg_.actor_v2)
                    memory_[sat].snapshot(flow.src_cell, flow.dst_cell, flow.flow_id, f.path_telemetry, at);
                if (at - f.last_seen > 0.25 || sat >= n_sats_) {
                    f.recent_bits = 0.0;
                    continue;
                }
                const double inst_rate = 20.0 * f.recent_bits;
                f.prev_rate_250 = f.rate_ring[f.rate_ring_pos];
                f.ewma_rate = f.ewma_rate > 0.0
                    ? (1.0 - ewma_alpha) * f.ewma_rate + ewma_alpha * inst_rate
                    : inst_rate;
                f.rate = f.ewma_rate;
                f.rate_ring[f.rate_ring_pos] = f.ewma_rate;
                f.rate_ring_pos = (f.rate_ring_pos + 1U) % static_cast<unsigned>(f.rate_ring.size());

                active_pairs.emplace_back(fi, sat);
                od_flow_ids[{sat, flow.src_cell, flow.dst_cell}].push_back(flow.flow_id);
                ingress_total_rates[sat] += f.ewma_rate;
                ++ingress_active_counts[sat];
                for (unsigned j = 1; j < f.installed.size(); ++j) {
                    ingress_edge_loads[sat][{f.installed[j - 1], f.installed[j]}] += f.ewma_rate;
                }
                if (f.installed.size() >= 2 && f.installed.front() == sat) {
                    const auto d = index(corridor_port(topology_, sat, f.installed[1]));
                    ingress_dir_loads[sat][d] += f.ewma_rate;
                }
            }
        }
        // Sort every OD's active flow IDs canonically BEFORE rank lookup (zero trace-order dependence!).
        for (auto& [k, ids] : od_flow_ids) {
            (void)k;
            std::ranges::sort(ids);
        }
        // Canonical sort by (sat, src, dst, flow_id) matching Kernel!
        std::ranges::sort(active_pairs, [&](const auto& a, const auto& b) {
            return std::tuple{a.second, flows_[a.first].src_cell, flows_[a.first].dst_cell, flows_[a.first].flow_id}
                 < std::tuple{b.second, flows_[b.first].src_cell, flows_[b.first].dst_cell, flows_[b.first].flow_id};
        });

        // Exclude unreachable flows (empty candidate pool) from actionable batch (P0-1).
        struct ActionableFluid {
            std::uint32_t fi;
            std::uint32_t sat;
            std::vector<CorridorPath> slots;
            int keep_idx{-1};
        };
        std::vector<ActionableFluid> actionable;
        actionable.reserve(active_pairs.size());
        for (const auto& [fi, sat] : active_pairs) {
            auto& flow = flows_[fi];
            auto& f = flow.by_sat.at(sat);
            const auto& pool = candidates(sat, flow.dst_cell, at);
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
                bool gok = geometry_.ground_look(SatId{f.installed.back()}, cells_[flow.dst_cell], at).visible;
                for (unsigned j = 1; gok && j < f.installed.size(); ++j) {
                    if (!geometry_.available_isl_range(SatId{f.installed[j - 1]}, SatId{f.installed[j]}, at)) gok = false;
                }
                if (gok) {
                    keep_idx = static_cast<int>(slots.size());
                    slots.push_back(f.installed);
                }
            }
            if (slots.empty()) {
                f.recent_bits = 0.0;
                continue;
            }
            actionable.push_back({fi, sat, std::move(slots), keep_idx});
        }

        const unsigned num_flows = static_cast<unsigned>(actionable.size());
        batch.num_flows = num_flows;
        batch.flow_keys.resize(num_flows);
        batch.flow_x.assign(static_cast<std::size_t>(num_flows) * corridor_flow_features, 0.0f);
        batch.path_x.assign(static_cast<std::size_t>(num_flows) * max_slots * corridor_path_features, 0.0f);
        batch.valid.assign(static_cast<std::size_t>(num_flows) * max_slots, 0U);
        batch.keep_slot.assign(num_flows, -1);
        batch.candidate_paths.resize(num_flows);
        const bool geo_v3 = config_.control.corridor_geo_v3;
        if (cfg_.actor_v2) init_actor(batch, geo_v3);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> pending_targets;
        pending_targets.reserve(num_flows);

        for (unsigned idx = 0; idx < num_flows; ++idx) {
            const std::uint32_t fi = actionable[idx].fi;
            const std::uint32_t sat = actionable[idx].sat;
            auto& flow = flows_[fi];
            auto& f = flow.by_sat.at(sat);
            pending_targets.emplace_back(fi, sat);
            batch.flow_keys[idx] = {sat, flow.src_cell, flow.dst_cell, flow.flow_id};

            const auto& g = graph(flow.dst_cell, at);
            const auto& edge_loads = ingress_edge_loads[sat];
            const auto& dir_loads = ingress_dir_loads[sat];
            const auto& ids = od_flow_ids.at({sat, flow.src_cell, flow.dst_cell});
            const double rank = (static_cast<double>(std::ranges::find(ids, flow.flow_id) - ids.begin()) + 0.5)
                              / std::max<std::size_t>(1U, ids.size());

            batch.candidate_paths[idx] = std::move(actionable[idx].slots);
            auto& slots = batch.candidate_paths[idx];
            const int keep_idx = actionable[idx].keep_idx;
            batch.keep_slot[idx] = keep_idx;

            float* fx = batch.flow_x.data() + static_cast<std::size_t>(idx) * corridor_flow_features;
            const double max_dir = *std::max_element(dir_loads.begin(), dir_loads.end());
            const double fb_aoi = (std::isfinite(f.last_feedback_at) && at >= f.last_feedback_at)
                ? (at - f.last_feedback_at) : 0.0;
            const double src_lon = cells_[flow.src_cell].lon_deg * (std::numbers::pi / 180.0);
            const double dst_lon = cells_[flow.dst_cell].lon_deg * (std::numbers::pi / 180.0);

            fx[0] = corridor_clip_feature(f.ewma_rate / isl_cap_bps_);
            fx[1] = corridor_clip_feature(f.recent_bits / (0.05 * isl_cap_bps_));
            fx[2] = corridor_clip_feature((f.ewma_rate - f.prev_rate_250) / isl_cap_bps_);
            fx[3] = corridor_clip_feature(static_cast<double>(ids.size()) / 16.0);
            fx[4] = corridor_clip_feature(rank);
            fx[5] = corridor_clip_feature(static_cast<double>(ingress_active_counts[sat]) / 32.0);
            fx[6] = corridor_clip_feature(std::isfinite(f.last_switch_at) ? (at - f.last_switch_at) : 0.0);
            fx[7] = corridor_clip_feature(std::isfinite(f.installed_at) ? (at - f.installed_at) : 0.0);
            fx[8] = corridor_clip_feature(ingress_total_rates[sat] / (4.0 * isl_cap_bps_));
            fx[9] = corridor_clip_feature(max_dir / isl_cap_bps_);
            fx[10] = corridor_clip_feature(fb_aoi / 0.5);
            fx[11] = corridor_clip_feature(f.timeout_ewma * 4.0);
            fx[12] = corridor_clip_feature(std::sin(src_lon));
            fx[13] = corridor_clip_feature(std::cos(src_lon));
            fx[14] = corridor_clip_feature(std::sin(dst_lon));
            fx[15] = corridor_clip_feature(std::cos(dst_lon));
            f.recent_bits = 0.0;

            unsigned min_hops = corridor_limit;
            std::map<std::pair<unsigned, unsigned>, unsigned> edge_freq;
            std::vector<std::pair<decltype(fluid_role_desc(g, slots[0])), unsigned>> role_order;
            for (unsigned s = 0; s < slots.size(); ++s) {
                min_hops = std::min<unsigned>(min_hops, static_cast<unsigned>(slots[s].size() - 1));
                for (unsigned j = 1; j < slots[s].size(); ++j) ++edge_freq[{slots[s][j - 1], slots[s][j]}];
                role_order.emplace_back(fluid_role_desc(g, slots[s]), s);
            }
            std::ranges::sort(role_order);
            std::vector<unsigned> slot_role(slots.size(), 0U);
            for (unsigned r = 0; r < role_order.size(); ++r) slot_role[role_order[r].second] = r;
            const double shift = corridor_role_shift(geo_v3 ? 0 : config_.seed, flow.src_cell, flow.dst_cell);
            const double target_role = std::fmod(rank + shift, 1.0) * static_cast<double>(slots.size());

            std::set<std::pair<unsigned, unsigned>> self_edges;
            for (unsigned j = 1; j < f.installed.size(); ++j) self_edges.emplace(f.installed[j - 1], f.installed[j]);

            const auto failed = ads_ ? ads_->known_failures(sat, at) : FailedEdges{};
            std::vector<std::uint8_t> geom_valid(slots.size(), 0U);
            bool keep_repaired = false;
            for (unsigned s = 0; s < slots.size(); ++s) {
                const auto& p = slots[s];
                const bool exit_down = p.size() == 1 && !downlink_available(sat, flow.dst_cell, at);
                bool ok = !p.empty() && !exit_down;
                if (cfg_.fluid_failure_ads) {
                    ok = legal_from_ingress(p, exit_down, failed);
                } else if (p.size() >= 2) {
                    const auto d = index(corridor_port(topology_, sat, p[1]));
                    if (edge_eff_rate(static_cast<std::size_t>(sat) * 4U + d) <= 0.0) ok = false;
                }
                geom_valid[s] = ok ? 1U : 0U;

                const auto ph = corridor_path_hash(p);
                if (batch.actor) {
                    memory_[sat].remember(ph, p);
                    batch.actor->candidate_path_hashes[std::size_t(idx)*max_slots+s] = ph;
                }
                const auto pt_it = f.path_telemetry.find(ph);
                const bool pt_valid = (pt_it != f.path_telemetry.end()) &&
                                      std::isfinite(pt_it->second.received) &&
                                      (!cfg_.actor_v2 || at >= pt_it->second.received) &&
                                      (at - pt_it->second.sampled) <= 0.5;
                if (static_cast<int>(s) == keep_idx && pt_valid && pt_it->second.repaired) {
                    keep_repaired = true;
                }

                float* px = batch.path_x.data()
                          + (static_cast<std::size_t>(idx) * max_slots + s) * corridor_path_features;
                const unsigned hops = static_cast<unsigned>(p.size() - 1);
                double geom_prop = 0.0, max_hop_prop = 0.0, max_lat = -1.0, min_lat = 1.0;
                double cum_lon = 0.0, last_lon = 0.0, overlap_sum = 0.0, max_other_load = 0.0;
                for (unsigned j = 0; j < p.size(); ++j) {
                    const auto [x, y, z] = g.positions[p[j]];
                    const double lat_s = z / std::max(1e-9, std::hypot(x, y, z));
                    max_lat = std::max(max_lat, lat_s);
                    min_lat = std::min(min_lat, lat_s);
                    const double lon = std::atan2(y, x);
                    if (j > 0) {
                        cum_lon += std::remainder(lon - last_lon, 2.0 * std::numbers::pi);
                        const unsigned u = p[j - 1], v = p[j];
                        double hs = 0.0;
                        for (const auto& e : g.edges[u]) if (e.to == v) { hs = e.seconds; break; }
                        geom_prop += hs;
                        max_hop_prop = std::max(max_hop_prop, hs);
                        if (slots.size() > 1 && edge_freq[{u, v}] > 1) {
                            overlap_sum += static_cast<double>(edge_freq[{u, v}] - 1) / static_cast<double>(slots.size() - 1);
                        }
                        if (auto lit = edge_loads.find({u, v}); lit != edge_loads.end()) {
                            double el = lit->second;
                            if (self_edges.contains({u, v})) el = std::max(0.0, el - f.ewma_rate);
                            max_other_load = std::max(max_other_load, el);
                        }
                    }
                    last_lon = lon;
                }
                double az_sin = 0.0, az_cos = 1.0;
                if (p.size() >= 2) {
                    const auto [x0, y0, z0] = g.positions[p[0]];
                    const auto [x1, y1, z1] = g.positions[p[1]];
                    const double lon0 = std::atan2(y0, x0), lat0 = std::asin(std::clamp(z0 / std::max(1e-9, std::hypot(x0, y0, z0)), -1.0, 1.0));
                    const double lon1 = std::atan2(y1, x1), lat1 = std::asin(std::clamp(z1 / std::max(1e-9, std::hypot(x1, y1, z1)), -1.0, 1.0));
                    const double az = std::atan2(std::remainder(lon1 - lon0, 2.0 * std::numbers::pi) * std::cos(lat0), lat1 - lat0);
                    az_sin = std::sin(az);
                    az_cos = std::cos(az);
                }
                const double life_s = path_lifetime(p, flow.dst_cell, at);
                const auto look = geometry_.ground_look(SatId{p.back()}, cells_[flow.dst_cell], at);
                const double elev_m = look.visible ? std::max(0.0, look.elevation_deg * (std::numbers::pi / 180.0) - min_elev_rad_) : 0.0;
                const bool is_cur = (static_cast<int>(s) == keep_idx);
                const bool same_first = (!f.installed.empty() && p.size() >= 2 && f.installed.size() >= 2 && p[1] == f.installed[1])
                                     || (p.size() == 1 && f.installed.size() == 1 && p[0] == f.installed[0]);
                unsigned sp = 0;
                const unsigned ml = static_cast<unsigned>(std::min(p.size(), f.installed.size()));
                while (sp < ml && p[sp] == f.installed[sp]) ++sp;
                const double pref_r = hops > 0 ? static_cast<double>(sp > 0 ? sp - 1 : 0) / hops : (is_cur ? 1.0 : 0.0);

                double first_wait = 0.0, first_occ = 0.0, first_rate = 0.0;
                if (p.size() >= 2) {
                    const auto d = index(corridor_port(topology_, sat, p[1]));
                    const std::size_t eid = static_cast<std::size_t>(sat) * 4U + d;
                    const double er = edge_eff_rate(eid);
                    if (er > 0.0) first_wait = isl_queues_[eid].waiting_bits / er;
                    first_occ = std::clamp(isl_queues_[eid].waiting_bits / std::max(1.0, isl_buf_bits_), 0.0, 1.0);
                    first_rate = dir_loads[d];
                    if (f.installed.size() >= 2 && f.installed[1] == p[1]) first_rate = std::max(0.0, first_rate - f.ewma_rate);
                }

                double fb_wait = 0.0, fb_slope = 0.0, fb_bn = 0.0, fb_age = 0.0, fb_to_rep = 0.0;
                if (pt_valid) {
                    fb_wait = pt_it->second.ewma_wait;
                    fb_slope = pt_it->second.slope;
                    fb_bn = pt_it->second.bottleneck_frac;
                    fb_age = at - pt_it->second.sampled;
                }
                if (pt_it != f.path_telemetry.end()) {
                    const bool rto = std::isfinite(pt_it->second.last_timeout) && (at - pt_it->second.last_timeout) <= 1.0;
                    fb_to_rep = std::max(pt_valid && pt_it->second.repaired ? 1.0 : 0.0, rto ? pt_it->second.timeout_ewma : 0.0);
                }
                const double r_dist = std::abs(static_cast<double>(slot_role[s]) - target_role);
                const double circ = std::min(r_dist, static_cast<double>(slots.size()) - r_dist);
                const double role_sc = 1.0 - 2.0 * circ / std::max(1.0, static_cast<double>(slots.size()));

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
                px[10] = corridor_clip_feature(elev_m / (0.5 * std::numbers::pi));
                px[11] = corridor_clip_feature(hops > 0 ? overlap_sum / hops : 0.0);
                px[12] = is_cur ? 1.0f : 0.0f;
                px[13] = same_first ? 1.0f : 0.0f;
                px[14] = corridor_clip_feature(pref_r);
                px[15] = corridor_clip_feature(first_wait / wait_norm_s);
                px[16] = corridor_clip_feature(first_occ);
                px[17] = corridor_clip_feature(first_rate / isl_cap_bps_);
                // Features 18..23 (neighbor D-DV / 2-hop) stay 0 with valid=0 in fluid mode.
                px[24] = corridor_clip_feature(fb_wait / wait_norm_s);
                px[25] = corridor_clip_feature(fb_slope);
                px[26] = corridor_clip_feature(fb_bn);
                px[27] = corridor_clip_feature(fb_age / 0.5);
                px[28] = pt_valid ? 1.0f : 0.0f;
                px[29] = corridor_clip_feature(fb_to_rep);
                px[30] = corridor_clip_feature(max_other_load / isl_cap_bps_);
                px[31] = corridor_clip_feature(role_sc);
            }

            const bool lock_dwell = (cfg_.min_dwell_s > 0.0) &&
                                    (keep_idx >= 0) &&
                                    (geom_valid[static_cast<std::size_t>(keep_idx)] != 0U) &&
                                    std::isfinite(f.installed_at) &&
                                    ((at - f.installed_at) + 1e-9 < cfg_.min_dwell_s) &&
                                    !keep_repaired &&
                                    (path_lifetime(slots[static_cast<std::size_t>(keep_idx)], flow.dst_cell, at) >= 0.25);

            std::uint8_t* vrow = batch.valid.data() + static_cast<std::size_t>(idx) * max_slots;
            unsigned any_v = 0;
            for (unsigned s = 0; s < slots.size(); ++s) {
                vrow[s] = lock_dwell ? (static_cast<int>(s) == keep_idx ? 1U : 0U) : geom_valid[s];
                any_v += vrow[s];
            }
            if (!any_v && !slots.empty()) vrow[0] = 1U;
            if (batch.actor)
                append_actor_row(batch, idx, f.installed, memory_.at(sat), at, cfg_.identity_salt,
                                 geom_valid, lock_dwell, keep_repaired,
                                 keep_idx >= 0 && path_lifetime(slots[keep_idx], flow.dst_cell, at) < .25,
                                 f.episode_generation, wait_norm_s);
        }

        if (geo_v3 && num_flows) append_corridor_geometry(batch, geometry_.eci_positions(at));

        pending_learned_.active = true;
        pending_learned_.epoch = cur_epoch;
        pending_learned_.time_s = at;
        pending_learned_.max_slots = max_slots;
        pending_learned_.flow_targets = std::move(pending_targets);
        pending_learned_.flow_keys = batch.flow_keys;
        pending_learned_.valid = batch.valid;
        pending_learned_.candidate_paths = batch.candidate_paths;
        return batch;
    }

    CorridorCriticSnapshot make_critic_snapshot(std::uint64_t epoch, Time at) {
        CorridorCriticSnapshot snap;
        snap.epoch = epoch;
        snap.time_s = at;
        snap.delta_emitted = epoch_emitted_;
        snap.delta_delivered = epoch_delivered_;
        snap.delta_isl_drops = epoch_isl_drops_;
        snap.delta_repair_drops = steady_repair_drops_ - prev_repair_drops_;
        snap.delta_reordered = epoch_reordered_;
        snap.delta_switches = switches_ - prev_switches_;
        snap.delta_delay_sum_s = epoch_delay_sum_;
        snap.delta_max_delay_s = epoch_max_delay_;
        const auto boundary = current_tick_ == total_ticks_ ? world_->steady_prefix.size() - 1U
                                                           : current_tick_ / epoch_ticks_;
        snap.prefix_steady_emitted = world_->steady_prefix.at(boundary);
        snap.prefix_steady_delivered = steady_delivered_;
        snap.prefix_steady_reordered = steady_reordered_;
        if (steady_delivered_) {
            const auto need = (steady_delivered_ + 99U) / 100U;
            auto remaining = need;
            double sum = 0.0;
            auto recent = delay_histogram_.rbegin();
            auto frozen = delay_prefix_ ? delay_prefix_->histogram.size() : 0U;
            while (remaining) {
                const double d = std::max(frozen ? delay_prefix_->histogram[frozen - 1].first : -1.,
                                          recent != delay_histogram_.rend() ? recent->first : -1.);
                std::uint64_t count = 0;
                while (frozen && delay_prefix_->histogram[frozen - 1].first == d)
                    count += delay_prefix_->histogram[--frozen].second;
                if (recent != delay_histogram_.rend() && recent->first == d) {
                    count += recent->second;
                    ++recent;
                }
                if (!count) throw std::logic_error("incomplete causal delay histogram");
                const auto take = std::min(remaining, count);
                sum += d * static_cast<double>(take);
                remaining -= take;
            }
            snap.prefix_steady_w1_s = sum / static_cast<double>(need);
        }
        snap.delta_steady_emitted = epoch_steady_emitted_;
        snap.delta_steady_delivered = epoch_steady_delivered_;
        snap.delta_steady_isl_drops = epoch_steady_isl_drops_;
        snap.delta_steady_repair_drops = epoch_steady_repair_drops_;
        snap.delta_steady_access_drops = epoch_steady_access_drops_;
        snap.delta_steady_reordered = epoch_steady_reordered_;
        snap.delta_steady_delay_sum_s = epoch_steady_delay_sum_;
        snap.delta_steady_tail_excess_s = epoch_steady_tail_excess_;

        epoch_emitted_ = 0;
        epoch_delivered_ = 0;
        epoch_isl_drops_ = 0;
        epoch_reordered_ = 0;
        epoch_delay_sum_ = 0.0;
        epoch_max_delay_ = 0.0;
        epoch_steady_emitted_ = 0;
        epoch_steady_delivered_ = 0;
        epoch_steady_isl_drops_ = 0;
        epoch_steady_repair_drops_ = 0;
        epoch_steady_access_drops_ = 0;
        epoch_steady_reordered_ = 0;
        epoch_steady_delay_sum_ = 0.0;
        epoch_steady_tail_excess_ = 0.0;
        prev_repair_drops_ = steady_repair_drops_;
        prev_switches_ = switches_;

        const double cap_50ms = std::max(1.0, (isl_cap_bps_ - ctrl_bps_) * 0.05);
        for (std::size_t eid = 0; eid < isl_queues_.size(); ++eid) {
            auto& q = isl_queues_[eid];
            if (q.busy_bits_epoch <= 1.0 && q.waiting_bits <= 1.0 && q.dropped_pkts_epoch == 0) continue;
            const std::uint32_t u = static_cast<std::uint32_t>(eid / 4U);
            const std::uint32_t v = edge_dst_[eid];
            if (v >= n_sats_) continue;
            const float util = static_cast<float>(std::clamp(q.busy_bits_epoch / cap_50ms, 0.0, 1.0));
            const float occ = static_cast<float>(std::clamp(q.waiting_bits / std::max(1.0, isl_buf_bits_), 0.0, 1.0));
            const std::uint64_t tot_p = q.admitted_pkts_epoch + q.dropped_pkts_epoch;
            const float drp = tot_p > 0 ? static_cast<float>(static_cast<double>(q.dropped_pkts_epoch) / static_cast<double>(tot_p)) : 0.0f;
            snap.active_edges.push_back(CorridorEdgeSnapshot{u, v, util, occ, drp});
            q.busy_bits_epoch = 0.0;
            q.admitted_pkts_epoch = 0;
            q.dropped_pkts_epoch = 0;
        }
        return snap;
    }

    std::function<double(unsigned)> make_ads_rate_cb() {
        return [this](unsigned e) {
            const auto v = edge_dst_[e];
            if (!edge_geom_up_[e] || v >= n_sats_) return 0.;
            return isl_cap_bps_ * node_scale_[e / 4] * node_scale_[v] * edge_isl_scale_[e];
        };
    }
    std::function<double(unsigned)> make_ads_waiting_cb() {
        return [this](unsigned e) { return isl_queues_[e].waiting_bits; };
    }
    std::function<bool(unsigned)> make_ads_public_up_cb() {
        return [this](unsigned e) { return edge_geom_up_[e] != 0; };
    }
    std::function<Time(unsigned, Time)> make_ads_prop_cb() {
        return [this](unsigned e, Time c) {
            return geometry_.isl_range_km(SatId{e / 4}, SatId{edge_dst_[e]}, c) / light_km_per_s;
        };
    }

    std::shared_ptr<const DelayPrefix> freeze_delay_prefix() const {
        std::lock_guard lock(delay_mutex_);
        if (delay_samples_.empty()) return delay_prefix_;
        auto merged = std::make_shared<DelayPrefix>();
        const auto n = delay_prefix_ ? delay_prefix_->samples.size() : 0U;
        auto& samples = merged->samples;
        samples.reserve(n + delay_samples_.size());
        if (delay_prefix_) {
            const auto& prev = delay_prefix_->samples;
            samples.insert(samples.end(), prev.begin(), prev.end());
            const auto& hist = delay_prefix_->histogram;
            merged->histogram.reserve(hist.size() + delay_histogram_.size());
            std::merge(hist.begin(), hist.end(), delay_histogram_.begin(), delay_histogram_.end(),
                       std::back_inserter(merged->histogram),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
        } else {
            merged->histogram.assign(delay_histogram_.begin(), delay_histogram_.end());
        }
        samples.insert(samples.end(), delay_samples_.begin(), delay_samples_.end());
        delay_prefix_ = merged;
        delay_samples_.clear();
        delay_histogram_.clear();
        return delay_prefix_;
    }

    static DecisionFate make_empty_fate(const DecisionKey& dk) {
        DecisionFate f;
        f.epoch = dk.epoch;
        f.path_hash = dk.path_hash;
        f.flow_key = dk.flow_key;
        f.flow_idx_at_epoch = dk.flow_idx_at_epoch;
        f.install_version = dk.install_version;
        f.kind = dk.kind;
        f.steady = dk.steady;
        return f;
    }

    DecisionKey decision_key_for_cohort(const Cohort& c) const {
        const auto& flow = flows_[c.flow_idx];
        DecisionKey dk;
        dk.epoch = c.decision_epoch;
        dk.flow_key = {c.source_sat, flow.src_cell, flow.dst_cell, flow.flow_id};
        dk.flow_idx_at_epoch = c.flow_idx_at_epoch;
        dk.install_version = c.install_version;
        dk.path_hash = c.path_hash;
        dk.kind = (c.decision_epoch > 0U) ? FateKind::policy : FateKind::provisional;
        dk.steady = c.steady;
        return dk;
    }

    DecisionKey sentinel_key(const ArrivalBin& ab, std::uint32_t sat, FateKind kind) const {
        const auto& flow = flows_[ab.flow_idx];
        DecisionKey dk;
        dk.epoch = 0U;
        dk.flow_key = {sat, flow.src_cell, flow.dst_cell, flow.flow_id};
        dk.flow_idx_at_epoch = std::numeric_limits<std::uint32_t>::max();
        dk.install_version = 0U;
        dk.path_hash = 0U;
        dk.kind = kind;
        dk.steady = ab.steady;
        return dk;
    }

    void ensure_decision_row(const DecisionKey& dk) {
        if (!attr_totals_.contains(dk)) attr_totals_.emplace(dk, make_empty_fate(dk));
        if (!attr_deltas_.contains(dk)) attr_deltas_.emplace(dk, make_empty_fate(dk));
    }

    DecisionFate& delta_row(const DecisionKey& dk) {
        auto it = attr_deltas_.find(dk);
        if (it == attr_deltas_.end()) it = attr_deltas_.emplace(dk, make_empty_fate(dk)).first;
        return it->second;
    }

    DecisionFate& total_row(const DecisionKey& dk) {
        auto it = attr_totals_.find(dk);
        if (it == attr_totals_.end()) it = attr_totals_.emplace(dk, make_empty_fate(dk)).first;
        return it->second;
    }

    void record_cohort_emitted(const Cohort& c) {
        const auto dk = decision_key_for_cohort(c);
        total_row(dk).emitted_pkts += c.pkt_count;
        delta_row(dk).emitted_pkts += c.pkt_count;
    }

    void record_cohort_delivered(const Cohort& c, std::uint32_t n, std::uint32_t reo, double delay_sum) {
        const auto dk = decision_key_for_cohort(c);
        auto& tot = total_row(dk);
        tot.delivered_pkts += n;
        tot.reordered_pkts += reo;
        tot.delay_sum_s += delay_sum;
        auto& del = delta_row(dk);
        del.delivered_pkts += n;
        del.reordered_pkts += reo;
        del.delay_sum_s += delay_sum;
    }

    void record_cohort_isl_drop(const Cohort& c, std::uint32_t n) {
        const auto dk = decision_key_for_cohort(c);
        total_row(dk).isl_dropped_pkts += n;
        delta_row(dk).isl_dropped_pkts += n;
    }

    void record_cohort_repair_drop(const Cohort& c, std::uint32_t n) {
        const auto dk = decision_key_for_cohort(c);
        total_row(dk).repair_dropped_pkts += n;
        delta_row(dk).repair_dropped_pkts += n;
    }

    void record_cohort_access_drop(const Cohort& c, std::uint32_t n) {
        const auto dk = decision_key_for_cohort(c);
        total_row(dk).access_dropped_pkts += n;
        delta_row(dk).access_dropped_pkts += n;
    }

    void record_sentinel_drop(const ArrivalBin& ab, std::uint32_t sat, FateKind kind, std::uint32_t n) {
        const auto dk = sentinel_key(ab, sat, kind);
        auto& tot = total_row(dk);
        tot.emitted_pkts += n;
        tot.access_dropped_pkts += n;
        auto& del = delta_row(dk);
        del.emitted_pkts += n;
        del.access_dropped_pkts += n;
    }

    void flush_attribution_window(std::uint64_t next_epoch, Time t_end) {
        FluidAttributionChunk chunk;
        chunk.window_epoch = attr_window_epoch_;
        chunk.window_start_s = attr_window_start_s_;
        chunk.window_end_s = t_end;
        chunk.decision_deltas.reserve(attr_deltas_.size());
        for (auto& [dk, row] : attr_deltas_) {
            (void)dk;
            chunk.decision_deltas.push_back(row);
        }
        attr_deltas_.clear();

        const double win_dur = std::max(1e-12, t_end - attr_window_start_s_);
        const std::size_t n_e = static_cast<std::size_t>(n_sats_) * 4U;
        chunk.edge_windows.reserve(n_e);
        for (std::size_t eid = 0; eid < n_e; ++eid) {
            const std::uint32_t v = edge_dst_[eid];
            if (v >= n_sats_) continue;
            auto& es = attr_edge_scratch_[eid];
            const double close_q = isl_queues_[eid].waiting_bits;
            EdgeFate ef;
            ef.epoch = attr_window_epoch_;
            ef.u = static_cast<std::uint32_t>(eid / 4U);
            ef.v = v;
            ef.offered_bits = es.offered_bits;
            ef.admitted_bits = es.admitted_bits;
            ef.served_bits = es.served_bits;
            ef.dropped_bits = es.dropped_bits;
            ef.max_queue_bits = std::max(es.max_queue_bits, std::max(es.open_queue_bits, close_q));
            ef.eff_cap_bps = es.cap_bit_s / win_dur;
            ef.overflow_ms = es.overflow_s * 1000.0;
            ef.detached_bits = es.detached_bits;
            ef.open_queue_bits = es.open_queue_bits;
            ef.close_queue_bits = close_q;
            chunk.edge_windows.push_back(ef);
            es = EdgeWindowScratch{};
            es.open_queue_bits = close_q;
            es.max_queue_bits = close_q;
        }
        attr_window_epoch_ = next_epoch;
        attr_window_start_s_ = t_end;
        attr_pending_chunk_ = std::move(chunk);
        attr_has_pending_chunk_ = true;
    }

    void account_terminal_ownership() {
        if (terminal_accounted_) return;
        auto add_unresolved_cohort = [&](const Cohort& c) {
            const auto dk = decision_key_for_cohort(c);
            total_row(dk).unresolved_pkts += c.pkt_count;
            delta_row(dk).unresolved_pkts += c.pkt_count;
        };
        auto add_unresolved_sentinel = [&](const ArrivalBin& ab, std::uint32_t sat, FateKind kind) {
            const auto dk = sentinel_key(ab, sat, kind);
            auto& tot = total_row(dk);
            tot.emitted_pkts += ab.pkt_count;
            tot.unresolved_pkts += ab.pkt_count;
            auto& del = delta_row(dk);
            del.emitted_pkts += ab.pkt_count;
            del.unresolved_pkts += ab.pkt_count;
        };
        for (const auto& ab : late_arrivals_) {
            add_unresolved_sentinel(ab, std::numeric_limits<std::uint32_t>::max(), FateKind::late);
        }
        for (const auto& [uk, uq] : uplink_queues_) {
            const std::uint32_t sat = static_cast<std::uint32_t>(uk & 0xffffffffU);
            for (const auto& item : uq.fifo) {
                add_unresolved_sentinel(item.bin, sat, FateKind::pre_ingress);
            }
        }
        for (const auto& uf : up_in_flight_) {
            add_unresolved_sentinel(uf.bin, uf.sat, FateKind::pre_ingress);
        }
        for (const auto& df : down_in_flight_) add_unresolved_cohort(df.cohort);
        for (const auto& q : isl_queues_) {
            for (const auto& c : q.fifo) add_unresolved_cohort(c);
        }
        for (const auto& [k, dq] : down_queues_) {
            (void)k;
            for (const auto& c : dq.fifo) add_unresolved_cohort(c);
        }
        for (const auto& slot : calendar_) {
            for (const auto& c : slot) add_unresolved_cohort(c);
        }
        for (const auto& [tk, vec] : far_calendar_) {
            (void)tk;
            for (const auto& c : vec) add_unresolved_cohort(c);
        }
        for (const auto& c : past_horizon_) add_unresolved_cohort(c);

        terminal_accounted_ = true;
    }

    void build_terminal_reconciliation() {
        FluidReconciliation rec;
        rec.decision_totals.reserve(attr_totals_.size());
        std::uint64_t sent_steady = 0U;
        for (const auto& [dk, row] : attr_totals_) {
            (void)dk;
            rec.decision_totals.push_back(row);
            if (!row.steady) continue;
            if (row.kind != FateKind::policy) sent_steady += row.emitted_pkts;
            rec.steady_emitted_packets += row.emitted_pkts;
            rec.steady_delivered_packets += row.delivered_pkts;
            rec.steady_isl_queue_drops += row.isl_dropped_pkts;
            rec.steady_repair_drops += row.repair_dropped_pkts;
            rec.steady_access_drops += row.access_dropped_pkts;
            rec.steady_in_system_packets += row.unresolved_pkts;
            rec.steady_reordered_packets += row.reordered_pkts;
            rec.steady_delay_sum_s += row.delay_sum_s;
        }
        const auto accounted = rec.steady_delivered_packets + rec.steady_isl_queue_drops
            + rec.steady_repair_drops + rec.steady_access_drops + rec.steady_in_system_packets;
        rec.conservation_residual = static_cast<std::int64_t>(rec.steady_emitted_packets)
                                  - static_cast<std::int64_t>(accounted);
        rec.sentinel_steady_emitted = sent_steady;
        attr_reconciliation_ = std::move(rec);
    }

    // Shared immutable world MUST be declared before all const references bound to it!
    std::shared_ptr<SharedWorld> world_mut_;
    std::shared_ptr<const SharedWorld> world_;

    SimConfig config_;
    const std::vector<GroundPoint>& cells_;
    const std::vector<OutageEvent>& outages_;
    Geometry geometry_;
    const Topology& topology_;
    CorridorConfig cfg_;
    CorridorGenerator generator_;
    double dt_s_;
    std::uint32_t n_sats_;
    std::uint32_t n_cells_;
    double isl_cap_bps_;
    double isl_buf_bits_;
    double up_cap_bps_;
    double up_buf_bits_;
    double down_cap_bps_;
    double down_buf_bits_;
    double min_elev_rad_;
    double ctrl_bps_{};
    std::uint64_t total_ticks_{};
    std::uint64_t epoch_ticks_{};
    std::uint64_t current_tick_{};
    std::uint64_t epoch_counter_{1U};
    bool finalized_{false};

    const std::vector<std::uint32_t>& edge_dst_;
    std::vector<std::uint8_t> edge_geom_up_;
    std::vector<double> edge_prop_s_;
    std::vector<double> edge_isl_scale_;
    std::vector<double> node_scale_;
    std::vector<double> gsl_scale_;
    std::vector<std::uint32_t> cell_anchors_;
    std::unordered_map<std::uint64_t, bool> down_vis_cache_;
    std::unordered_map<std::uint64_t, double> gsl_prop_cache_;
    unsigned geom_epoch_{~0U};

    const std::vector<std::uint64_t>& outage_ticks_;
    std::size_t outage_cursor_{};

    std::optional<CorridorAds> ads_;
    std::map<unsigned, IngressMemory> memory_;
    std::vector<FlowState> flows_;
    const std::vector<std::vector<ArrivalBin>>& arrivals_by_tick_;
    const std::vector<ArrivalBin>& late_arrivals_;
    const std::map<std::tuple<unsigned, unsigned, unsigned, unsigned>, std::vector<CorridorSchedule>>& schedules_;

    std::vector<CorridorPath> path_arena_;
    std::vector<std::vector<std::uint32_t>> path_edges_;
    std::unordered_map<std::uint64_t, std::uint32_t> path_intern_;

    std::shared_ptr<const PublicGeomIdentity> public_geom_owner_;
    PoolParamsKey pool_params_key_{};
    std::map<unsigned, std::shared_ptr<const CorridorGraph>> graphs_;
    std::map<std::pair<unsigned, unsigned>, std::shared_ptr<const CorridorPool>> pools_;
    CorridorRepair repair_;

    std::unordered_map<std::uint64_t, UplinkQueue> uplink_queues_;
    std::vector<std::uint64_t> active_up_keys_;
    std::vector<IslQueue> isl_queues_;
    std::vector<std::uint32_t> active_isl_ids_;
    std::unordered_map<std::uint64_t, DownQueue> down_queues_;
    std::vector<std::uint64_t> active_down_keys_;
    std::vector<UpFlight> up_in_flight_;
    std::vector<DownFlight> down_in_flight_;
    std::vector<std::vector<Cohort>> calendar_;
    std::map<std::uint64_t, std::vector<Cohort>> far_calendar_;
    std::vector<Cohort> past_horizon_;
    std::vector<PendingReturn> pending_returns_;
    bool in_tick_merge_{false};
    std::uint64_t merge_tk_{0};
    Time merge_at_{0.0}, merge_tick_end_{0.0};
    std::vector<std::uint32_t> newly_due_isls_;
    std::vector<std::pair<Time, Cohort>> same_tick_arrivals_;
    PendingLearned pending_learned_;

    std::uint64_t steady_emitted_{};
    std::uint64_t steady_late_in_system_{};
    std::uint64_t steady_delivered_{};
    std::uint64_t steady_isl_drops_{};
    std::uint64_t steady_repair_drops_{};
    std::uint64_t steady_access_drops_{};
    std::uint64_t steady_reordered_{};
    std::uint64_t steady_hop_sum_{};
    double steady_delay_sum_{};
    mutable std::map<double, std::uint64_t> delay_histogram_;
    mutable std::mutex delay_mutex_;
    mutable std::shared_ptr<const DelayPrefix> delay_prefix_;
    mutable std::vector<std::pair<double, std::uint32_t>> delay_samples_;

    std::uint64_t repairs_{};
    std::uint64_t switches_{};
    std::uint64_t shaped_drops_{};
    std::uint64_t feedback_rx_{};
    std::uint64_t feedback_to_{};

    std::uint64_t epoch_emitted_{};
    std::uint64_t epoch_delivered_{};
    std::uint64_t epoch_isl_drops_{};
    std::uint64_t epoch_reordered_{};
    std::uint64_t prev_repair_drops_{};
    std::uint64_t prev_switches_{};
    double epoch_delay_sum_{};
    double epoch_max_delay_{};
    std::uint64_t epoch_steady_emitted_{};
    std::uint64_t epoch_steady_delivered_{};
    std::uint64_t epoch_steady_isl_drops_{};
    std::uint64_t epoch_steady_repair_drops_{};
    std::uint64_t epoch_steady_access_drops_{};
    std::uint64_t epoch_steady_reordered_{};
    double epoch_steady_delay_sum_{};
    double epoch_steady_tail_excess_{};

    bool attribution_enabled_{false};
    std::uint64_t attr_window_epoch_{};
    Time attr_window_start_s_{};
    std::vector<EdgeWindowScratch> attr_edge_scratch_;
    std::map<DecisionKey, DecisionFate> attr_totals_;
    std::map<DecisionKey, DecisionFate> attr_deltas_;
    FluidAttributionChunk attr_pending_chunk_;
    bool terminal_accounted_{};
    bool attr_has_pending_chunk_{false};
    std::optional<FluidReconciliation> attr_reconciliation_;
};

CorridorFluidSim::CorridorFluidSim(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CorridorFluidSim::CorridorFluidSim(SimConfig config,
                                   std::span<const GroundPoint> cells,
                                   std::span<const PacketArrival> trace,
                                   std::span<const OutageEvent> outages,
                                   std::optional<EphemerisTable> ephemeris,
                                   std::optional<Topology> topology,
                                   std::shared_ptr<const CorridorConfig> corridor,
                                   double step_ms)
    : impl_(std::make_unique<Impl>(std::move(config), cells, trace, outages,
                                   std::move(ephemeris), std::move(topology),
                                   std::move(corridor), step_ms)) {}

CorridorFluidSim::~CorridorFluidSim() = default;
CorridorFluidSim::CorridorFluidSim(CorridorFluidSim&&) noexcept = default;
CorridorFluidSim& CorridorFluidSim::operator=(CorridorFluidSim&&) noexcept = default;

void CorridorFluidSim::run_until(Time t) { impl_->run_until(t); }
CorridorEpochBatch CorridorFluidSim::run_until_corridor_epoch(bool include_critic) {
    return impl_->run_until_corridor_epoch(include_critic);
}
void CorridorFluidSim::install_corridor_actions(std::uint64_t epoch,
                                                std::span<const CorridorSelection> actions) {
    impl_->install_corridor_actions(epoch, actions);
}
bool CorridorFluidSim::done() const noexcept { return impl_->done(); }
Time CorridorFluidSim::now() const noexcept { return impl_->now(); }
CorridorFluidSummary CorridorFluidSim::finalize() { return impl_->finalize(); }
CorridorFluidSim CorridorFluidSim::clone(bool keep_attribution) const {
    return CorridorFluidSim(impl_->clone_impl(keep_attribution));
}
void CorridorFluidSim::enable_attribution() { impl_->enable_attribution(); }
FluidAttributionChunk CorridorFluidSim::take_attribution() { return impl_->take_attribution(); }
FluidReconciliation CorridorFluidSim::reconciliation() const { return impl_->reconciliation(); }

} // namespace leo_core
