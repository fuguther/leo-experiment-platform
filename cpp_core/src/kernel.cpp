#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/dead_end.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/brace.hpp"
#include "leo_core/ddd.hpp"
#include "leo_core/edge_diagnostics.hpp"

#include "leo_core/control_cache.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace leo_core {
void Price::advance(double at, std::vector<std::array<double, 6>>* trace, std::size_t port) {
    if (!std::isfinite(at) || at < last_s || !std::isfinite(C) || C < 0 ||
        !std::isfinite(L) || !std::isfinite(offered) || !std::isfinite(lambda))
        throw std::invalid_argument("invalid price clock");
    auto integrate = [&](double end) {
        const double dt = end - last_s;
        L = std::max(0., L - C * dt);
        service += C * dt;
        if (!std::isfinite(service)) throw std::overflow_error("nonfinite service");
        interrupted |= dt > 0 && C == 0;
        last_s = end;
    };
    while (double(tick) / 5 <= at) {
        integrate(double(tick) / 5);
        if (!interrupted && service > 0) {
            const double e = offered / service - 1;
            if (!std::isfinite(e)) throw std::overflow_error("invalid load");
            lambda = std::clamp(lambda + .25 * std::clamp(e, -1., 1.), 0., 4.);
        }
        if (trace) trace->push_back({double(port), last_s, L, offered, service, lambda});
        service = offered = 0;
        interrupted = false;
        ++tick;
    }
    integrate(at);
}

void Price::observe(double rate, double backlog) {
    if (!std::isfinite(rate) || rate < 0 || !std::isfinite(backlog) || backlog < 0)
        throw std::invalid_argument("invalid port snapshot");
    C = rate;
    L = std::max(L, backlog);
}

void Price::dispatch(double bits) {
    if (bits <= 0 || !std::isfinite(L + bits) || !std::isfinite(offered + bits))
        throw std::invalid_argument("invalid dispatch size");
    L += bits;
    offered += bits;
}


namespace {

constexpr double time_epsilon = 1e-12;
// Root-finder bracket width of geometry first_change(); two roots whose cached
// estimates are within 2x this window may swap order when re-solved from a
// different anchor, so they must be re-solved together.
constexpr double change_tolerance_s = 1e-7;
constexpr double orbital_snapshot_interval_s = 0.25;
constexpr double mab_full_queue_penalty_s = 1.0;
constexpr double earth_radius_km = 6371.0;

[[nodiscard]] double great_circle_km(GroundPoint a, GroundPoint b) {
    const double lat_a = a.lat_deg * std::numbers::pi / 180.0;
    const double lat_b = b.lat_deg * std::numbers::pi / 180.0;
    const double delta_lat = lat_b - lat_a;
    const double delta_lon =
        (b.lon_deg - a.lon_deg) * std::numbers::pi / 180.0;
    const double h =
        std::sin(delta_lat * 0.5) * std::sin(delta_lat * 0.5) +
        std::cos(lat_a) * std::cos(lat_b) *
            std::sin(delta_lon * 0.5) * std::sin(delta_lon * 0.5);
    return 2.0 * earth_radius_km *
           std::asin(std::sqrt(std::clamp(h, 0.0, 1.0)));
}

[[nodiscard]] bool finite_nonnegative(double value) {
    return std::isfinite(value) && value >= 0.0;
}

[[nodiscard]] Bits saturated_bits_add(Bits lhs, Bits rhs) {
    if (lhs < 0 || rhs < 0) {
        throw std::logic_error("bit counters must be non-negative");
    }
    if (rhs > std::numeric_limits<Bits>::max() - lhs) {
        return std::numeric_limits<Bits>::max();
    }
    return lhs + rhs;
}

[[nodiscard]] Bits causal_service_bits(double rate_bps, Time elapsed_s) {
    if (!(rate_bps > 0.0) || !std::isfinite(rate_bps) ||
        !(elapsed_s > 0.0) || !std::isfinite(elapsed_s)) {
        return 0;
    }
    const double service = std::floor(rate_bps * elapsed_s);
    if (!std::isfinite(service) || service <= 0.0) {
        return 0;
    }
    if (service >= static_cast<double>(std::numeric_limits<Bits>::max())) {
        return std::numeric_limits<Bits>::max();
    }
    return static_cast<Bits>(service);
}

[[nodiscard]] bool mask_has_action(const ActionMask& mask) {
    return std::any_of(mask.begin(), mask.end(), [](bool legal) {
        return legal;
    });
}

[[nodiscard]] std::uint32_t checked_u32(std::size_t value, const char* what) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error(std::string(what) + " exceeds uint32_t");
    }
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] Geometry make_geometry(const OrbitConfig& orbit,
                                   std::optional<EphemerisTable> ephemeris) {
    if (ephemeris.has_value()) {
        return Geometry(orbit, std::move(*ephemeris));
    }
    return Geometry(orbit);
}

[[nodiscard]] Topology make_topology(const OrbitConfig& orbit,
                                     std::optional<Topology> topology) {
    if (topology.has_value()) {
        return std::move(*topology);
    }
    return Topology(orbit);
}

[[nodiscard]] bool uses_inference_policy(RoutingKind routing) {
    return routing == RoutingKind::learned ||
           routing == RoutingKind::residual_bp ||
           routing == RoutingKind::primal_cvar ||
           routing == RoutingKind::hybrid_table_dql;
}

[[nodiscard]] double outage_scale_at(std::span<const OutageEvent* const> outages, Time at) {
    double scale = 1.0;
    for (const OutageEvent* outage : outages) {
        if (at >= outage->t_start && at < outage->t_end) {
            scale *= outage->rate_scale;
        }
    }
    return scale;
}

[[nodiscard]] std::size_t last_index(const RunSummary&) = delete;

[[nodiscard]] std::uint64_t fnv1a_mix(std::uint64_t hash,
                                      std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        hash ^= (value >> shift) & 0xffULL;
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

struct LocalTelemetrySnapshot {
    Time time{0.0};
    Time prev_time{-infinity};
    std::array<Bits, 4> waiting_data_bits{};
    std::array<Bits, 4> waiting_control_bits{};
    std::array<Bits, 4> prev_total_bits{};
    std::array<double, 4> link_rate_scale{1.0, 1.0, 1.0, 1.0};
    std::array<double, 4> link_rate_bps{};
    std::array<double, 4> link_propagation_s{
        infinity, infinity, infinity, infinity};
    std::vector<double> cell_rate_scale;
    std::vector<double> cell_rate_bps;
    std::vector<std::uint8_t> cell_available;
    Bits downlink_waiting_data_bits{};
    Bits downlink_waiting_control_bits{};
    float access_load{0.0F};
    double node_rate_scale{1.0};
    std::array<bool, 4> link_available{true, true, true, true};
};

} // namespace

class Kernel::Impl {
public:
    enum class ResourceKind : std::uint8_t { uplink, isl, downlink, gateway };
    enum class CurrentKind : std::uint8_t { none, data, control };
    enum class PacketPhase : std::uint8_t {
        held, flowlet_wait, decision_wait, queued, propagating, terminal
    };
    enum class PatPhase : std::uint8_t { down, acquiring, locked };
    struct PatState {
        PatPhase phase{PatPhase::down};
        Time ready_at{0.0};
    };
    struct PatChange {
        std::vector<std::pair<std::uint32_t, double>> sides;
    };

    struct Resource {
        ResourceKind kind{};
        std::uint32_t sat{};
        std::uint32_t cell{};
        std::uint32_t direction{};
        Bits buffer_bits{};
        Bits waiting_data_bits{};
        Bits waiting_control_bits{};
        std::uint64_t next_enqueue_ordinal{};
        std::uint64_t last_served_ordinal{};
        std::uint32_t data_head{};
        std::uint32_t data_tail{};
        std::uint32_t control_head{};
        std::uint32_t control_tail{};
        CurrentKind current_kind{CurrentKind::none};
        std::uint32_t current_id{};
        double active_rate{};
        Time active_since{};
        Time completion_time{infinity};
        std::uint64_t service_token{};
        double capacity_bit_seconds{};
        double transmitted_bit_seconds{};
        double steady_capacity_bits{};
        double steady_transmitted_bits{};
        Time capacity_accounted_since{};
        std::size_t stats_endpoint_cursor{};
        // Available rate in effect for the open idle interval, sampled when that
        // interval opened (just after the previous boundary).  A long idle span
        // must not be back-filled with the rate sampled at its right endpoint:
        // outage/geometry are pure time-window functions, so the right-end
        // sample already reflects the *new* state and would over-count capacity
        // across an outage.
        double idle_rate{};
        bool idle_rate_valid{};
        // Event-driven local queue occupancy slope used by the edge features
        // and the asymmetric flowlet breaker. Only ISL resources update it.
        double last_occ{};
        double last_occ_time{-infinity};
        double occ_slope{};
    };

    struct LegacyCandidate {
        Time time{infinity};
        std::uint32_t group{};
    };

    struct DecisionRecord {
        bool active{};
        SatId agent{};
        Action action{Action::deliver};
        ActionMask legal{};
        double distance_before_km{};
        double queue_s_at_decision{};
        double excess_delay_s{};
        Time propagation_s_at_decision{};
        Time decided_at{infinity};
        double congestion_externality_s{0.0};
    };

    struct EdgeDecisionRecord {
        double source_delay_s{};
        double potential{};
        double excess_delay_s{};
        float switch_penalty{};
        QValues log_prior{};
        std::array<float, 8> queue_targets{};
        std::array<std::uint8_t, 4> queue_valid{};
    };

    struct DecisionContext {
        ActionMask legal{};
        std::optional<RoutePrior> prior;
    };

    // One walk of a held queue fixes the satellite, virtual time and arrived
    // advertisements. Each retry still evaluates its live local links and mask.
    struct HeldRouteRetries {
        struct Inputs {
            CellId destination;
            std::optional<CellId> rectangular_source;
            Bits packet_bits;
            std::optional<SatId> previous;
            std::optional<SatId> orbital_target;
            Time orbital_snapshot;
            ActionMask legal;
            std::array<LinkState, 4> links;
            bool operator==(const Inputs&) const = default;
        };
        struct Miss {
            Inputs inputs;
            std::uint64_t logical_reads;
        };

        std::array<std::optional<Miss>, 8> misses;
        std::size_t next{};
    };

    struct FlowletEntry {
        Time last_arrival_s{-infinity};
        Time started_at_s{-infinity};
        Action action{Action::deliver};
        std::uint64_t flowlet_seq{0};
        bool decision_pending{};
        bool is_detour{};
        bool broke_for_congestion{};
        double cached_path_delay_s{0.0};
    };

    struct FlowDispatchCache {
        Time t_prev{infinity};
        std::uint8_t prev_action{0};
        std::array<float, sdsrl_atoms> pmf{};
        bool valid{};
    };

    struct PacketMeta {
        bool allocated{};
        PacketPhase phase{PacketPhase::terminal};
        std::uint64_t trace_index{};
        Sample* sample{};
        std::uint32_t ordinal{};
        std::uint64_t enqueue_ordinal{};
        std::uint32_t resource{std::numeric_limits<std::uint32_t>::max()};
        std::uint32_t queue_next{};
        std::uint32_t held_next{};
        double remaining_bits{};
        double original_bits{};
        Time queued_at{infinity};
        Time held_at{infinity};
        Time sat_arrival_at{infinity};
        std::uint8_t held_admission_ports{};
        Time service_pause_since{infinity};
        Time propagation_started_at{infinity};
        std::uint64_t propagation_token{};
        std::optional<SatId> previous;
        std::optional<SatId> current_sat;
        std::optional<SatId> service_peer;
        std::uint32_t propagation_ref_index{
            std::numeric_limits<std::uint32_t>::max()};
        bool decision_pending{};
        std::uint32_t decision_token{};
        std::uint32_t flowlet_next{};
        Time decision_requested_at{infinity};
        DecisionRecord decision;
        // Eight previous satellites plus self on arrival, shared by Tabu and P0-4.
        std::array<SatId, 9> recent_sats{};
        std::uint8_t recent_count{};
        float best_orbital_delay_s = std::numeric_limits<float>::infinity();
        std::uint8_t stagnation_hops{0};
        std::uint32_t last_stag_hop{std::numeric_limits<std::uint32_t>::max()};
        std::uint8_t hold_reasons_seen{};
        HoldReason hold_reason{HoldReason::other};
        std::array<double, 6> held_wait_by_reason{};
        double queue_uplink_s{};
        double queue_isl_s{};
        double queue_downlink_s{};
        double serialization_s{};
        double held_s{};
        double proc_wait_s{};
        double pending_unattributed_s{};
        std::uint64_t path_hash{0xcbf29ce484222325ULL};
    };

    struct ControlTreeEdge {
        std::uint32_t from{};
        std::uint32_t to{};
        std::uint32_t depth{};
        std::uint8_t direction{};
    };

    struct ControlTriggerState {
        Time last_sent_s{-infinity};
        Time scheduled_at{infinity};
        bool change_pending{};
        bool event_scheduled{};
        bool emitting{};
        std::uint32_t token{};
    };

    struct ControlGeneration {
        bool active{};
        Advertisement advertisement{};
        std::uint32_t root{};
        std::uint32_t token{};
        std::uint32_t task_head{};
        std::size_t tree_offset{};
        std::uint32_t edge_count{};
        std::size_t cell_offset{};
        std::size_t ddv_offset{};
    };

    struct ControlTask {
        enum class Phase : std::uint8_t { idle, queued, servicing, propagating };
        Phase phase{Phase::idle};
        std::uint32_t generation{};
        std::uint32_t resource{};
        std::uint32_t destination{};
        std::uint32_t depth{};
        std::uint32_t queue_next{};
        std::uint32_t generation_previous{};
        std::uint32_t generation_next{};
        Bits wire_bits{};
        double remaining_bits{};
        Time queued_at{};
        std::uint64_t propagation_token{};
        std::uint32_t propagation_ref_index{
            std::numeric_limits<std::uint32_t>::max()};
    };

    Impl(SimConfig config, std::span<const GroundPoint> cells,
         std::span<const PacketArrival> trace, std::span<const OutageEvent> outages,
         RoutingKind routing, LearningConfig learning, RoutingPlugin plugin,
         void* plugin_state, std::optional<EphemerisTable> ephemeris,
         std::optional<Topology> topology,
         std::shared_ptr<const CorridorConfig> corridor = {});
    ~Impl() = default;

    void run_until(Time target);
    CorridorEpochBatch run_until_corridor_epoch(bool include_critic);
    void install_corridor_actions(std::uint64_t epoch, std::span<const CorridorSelection> actions);
    std::span<const SatId> run_until_train_ready();
    ReplayBatch sample_replay(SatId agent, std::size_t count);
    bool round_enabled() const { return learning_.edge_round_replay; }
    std::unique_ptr<RoundStore> take_round_store();
    const EdgeDiagnostics& edge_diagnostics() const { return diagnostics_; }
    void adopt_replay_from(Kernel::Impl& other);
    void set_episode_metadata(std::uint32_t episode_id, std::uint16_t regime_id, Time offset);
    std::span<const ReplayCounters> replay_counters(SatId agent) const;
    void require_replay_owner() const {
        if (replay_adopted_out_) throw std::logic_error("replay source already consumed");
    }
    void sync_weights(std::span<const float> weights, std::span<const SatId> sat_ids);
    void set_flow_classes(std::span<const FlowId> elephant,
                          std::span<const FlowId> mice);
    void set_probe_flows(std::span<const FlowId> flow_ids);
    [[nodiscard]] std::span<const PacketProbeSample> probe_trace() const;
    bool done() const;
    Time now() const { return now_; }
    [[nodiscard]] std::uint32_t visible_cells(SatId sat, Time at) const;
    RunSummary finalize();

private:
    Time advance_loop(Time target, bool stop_training, bool stop_corridor_epoch = false);
    CorridorCriticSnapshot take_corridor_critic_snapshot(std::uint64_t epoch, Time at);
    void process_event(const Event& event);
    void process_arrival(std::uint32_t trace_index);
    void generate_control(std::uint32_t origin, std::uint32_t wave);
    void schedule_next_control_wave(std::uint32_t origin, std::uint32_t wave);
    void evaluate_control_trigger(std::uint32_t origin, Time at);
    void schedule_control_trigger(std::uint32_t origin, Time desired_at);
    void record_control_snapshot(std::uint32_t origin, Time at);
    [[nodiscard]] bool control_state_changed(std::uint32_t origin, Time at) const;
    [[nodiscard]] double control_queue_ratio(const Resource& resource) const;
    void process_service_end(const Event& event);
    void process_propagation_end(const Event& event);
    void process_control_propagation_end(const Event& event);
    void process_control_expiry(const Event& event);
    void process_decision_done(const Event& event);
    void process_control_trigger(const Event& event);
    void process_legacy_boundary(const Event& event);
    void add_affected_cell(std::uint32_t cell);
    void add_affected_downlinks();
    void collect_outage_resources(const OutageEvent& outage, Time at);
    void process_physical_change(Time at);
    void process_access_change(Time at);
    void cancel_lost_in_flight(Time at);
    void add_affected_resource(std::uint32_t resource_id);
    void clear_affected();
    void collect_group_resources(std::uint32_t group,
                                 std::vector<std::uint8_t>& mask,
                                 std::vector<std::uint32_t>& ids);
    void clear_due();
    void advance_affected_services(Time at);
    void cancel_lost_in_flight_affected(Time at);
    void pump_affected_resources(Time at);
    void register_held_sat(std::uint32_t sat);
    void unregister_held_sat_if_empty(std::uint32_t sat);
    void process_held_at_sat(std::uint32_t sat, Time at, std::uint8_t changed);
    void append_propagation_ref(bool control, std::uint32_t id,
                                std::uint32_t& index_field);
    void remove_propagation_ref(std::uint32_t& index_field,
                                std::uint32_t expected_ref);
    [[nodiscard]] std::optional<Fate> loss_fate_for_resource(
        const Resource& resource, PacketId packet, Time at) const;

    void advance_all_services(Time at, Time rate_sample_time);
    void advance_service(Resource& resource, Time at, Time rate_sample_time);
    void advance_stats_all(Time at, bool at_boundary);
    void advance_stats_single(Resource& resource, Time at);
    void append_stats_endpoint(Time at);
    [[nodiscard]] double deferred_stats_rate(const Resource& resource) const;
    void settle_deferred_stats(Resource& resource, Time at,
                               double base_rate, double terminal_rate);
    void settle_all_stats(Time at, bool at_boundary);
    void refresh_idle_rate(std::uint32_t resource_id, Time at);
    void refresh_rates_and_pump(Time at);
    void initialize_pat_states();
    void update_pat_states(Time at,
                           std::vector<PatChange>* changes = nullptr);
    [[nodiscard]] bool pat_physically_up(SatId sat, Direction direction,
                                         Time at) const;
    [[nodiscard]] std::size_t pat_pair_group_ids(
        SatId sat, Direction direction,
        std::array<std::uint32_t, 8>* output) const;
    [[nodiscard]] const PatState* pat_state_for(SatId sat,
                                                Direction direction) const;
    [[nodiscard]] bool isl_pat_locked(SatId sat, Direction direction) const;
    [[nodiscard]] bool isl_pat_acquiring(SatId sat, Direction direction,
                                         Time at) const;
    [[nodiscard]] bool has_pat_acquiring_outgoing(SatId sat, Time at) const;
    void schedule_pat_completion(std::uint32_t key, Time ready_at);
    void process_pat_completion(Time at);
    void reschedule_service(std::uint32_t resource_id, Time at);
    [[nodiscard]] bool has_usable_isl(SatId sat, Time at) const {
        for (Direction direction : directions) {
            if (isl_available(sat, direction, at) &&
                isl_rate(sat, direction, at) > 0.0) {
                return true;
            }
        }
        return false;
    }

    void purge_dead_downlink_heads(Resource& resource, Time at) {
        if (resource.kind != ResourceKind::downlink) {
            return;
        }
        const SatId sat{resource.sat};
        while (resource.data_head != 0) {
            const std::uint32_t packet_id = resource.data_head - 1U;
            Packet& packet = packets_.get(PacketId{packet_id});
            const CellId destination = packet.arrival.dst_cell;
            if (downlink_rate(sat, destination, at) > 0.0) {
                break;
            }
            const bool geometry_invisible =
                !geometry_.ground_look(sat, cells_[destination.value], at)
                     .visible;
            if (!geometry_invisible) {
                // Only purge queued downlink heads whose destination cell has
                // geometrically dropped out of sight; preserve queued packets
                // waiting through temporary node/GSL outages.
                break;
            }
            PacketMeta& meta = packet_meta_[packet_id];
            resource.data_head = meta.queue_next;
            if (resource.data_head == 0) {
                resource.data_tail = 0;
            }
            meta.queue_next = 0;
            integrate_queue(resource, at);
            resource.waiting_data_bits -= packet.arrival.bits;
            if (std::isfinite(meta.queued_at) && at >= meta.queued_at) {
                add_queue_wait(packet, meta, at - meta.queued_at,
                               ResourceKind::downlink);
            }
            meta.queued_at = infinity;
            const Fate fate =
                (outage_scale_node(sat, at) <= 0.0 ||
                 hard_outage_gsl(destination.value, at))
                    ? Fate::outage_loss_in_flight
                    : Fate::geometry_loss_in_flight;
            terminate_packet(PacketId{packet_id}, fate, at);
            request_held_queue_retry(resource, std::max(at, now_));
        }
    }

    void pump_resource(std::uint32_t resource_id, Time at);
    void start_current(Resource& resource, Time at);
    void finish_service(std::uint32_t resource_id, Time at);
    void enqueue_data(std::uint32_t resource_id, PacketId packet, Time at,
                      Fate overflow_fate);
    void enqueue_control(std::uint32_t resource_id, ControlTask& task, Time at);
    void enqueue_children(std::uint32_t generation, SatId receiver, Time at);
    [[nodiscard]] Bits control_task_bits() const;
    void push_recent_sat(PacketMeta& meta, SatId sat);
    void update_isl_queue_slope(Resource& resource, Time at);
    [[nodiscard]] double isl_queue_slope(const Resource& resource, Time at) const;
    void initialize_ddv_potentials(Time at);
    void update_ddv_potential(std::uint32_t origin);
    [[nodiscard]] std::span<const double> outage_aware_delays(
        const RouteView& view);

    void route_arriving_packet(PacketId packet, SatId sat, Time at);
    void route_packet(PacketId packet, SatId sat, Time at,
                      HeldRouteRetries* held_retries = nullptr);
    [[nodiscard]] std::optional<std::span<const float>> settle_previous_decision(
        PacketId packet, SatId sat, const RouteView& route, Time at,
        const ActionMask& next_legal);
    std::optional<Action> choose_and_forward(PacketId packet, SatId sat,
                                             RouteView& route,
                                             const ActionMask& legal,
                                             const RoutePrior* prior, Time at,
                                             HeldRouteRetries* held_retries = nullptr,
                                             std::span<const float> prebuilt_obs = {});
    void schedule_decision_done(PacketId packet, SatId sat, Time at);
    [[nodiscard]] std::uint32_t flow_slot_for_packet(PacketId packet) const;
    [[nodiscard]] std::uint32_t flowlet_index(SatId sat, PacketId packet) const;
    [[nodiscard]] bool lookup_flowlet(PacketId packet, SatId sat, Time at,
                                      const ActionMask& legal, Action& action,
                                      const RouteView* route = nullptr);
    void remember_flowlet(PacketId packet, SatId sat, Time arrival_at, Action action,
                          const RouteView* route = nullptr);
    void enqueue_flowlet_waiter(PacketId packet, SatId sat, std::uint32_t index,
                                Time at);
    void flush_flowlet_waiters(SatId sat, std::uint32_t index, Time at);
    std::unique_ptr<CorridorForwarding> corridor_;
    Bits wire_bits(PacketId, ResourceKind) const;
    CorridorLocal corridor_local(unsigned, unsigned, Time) const;
    void corridor_forward(PacketId, SatId, Time);
    void detach_failed_waiters(Resource&, Time);
    void send_feedback(const CorridorFeedback&, SatId, Time);
    void relay_feedback(unsigned, SatId, Time);
    void queue_control_hop(unsigned, unsigned, unsigned, unsigned, Bits, Time);
    void forward_action(PacketId packet, SatId sat, Action action, Time at);
    void hold_packet(PacketId packet, const RouteView& route, HoldReason reason);
    [[nodiscard]] HoldReason classify_hold_reason(const RouteView& route,
                                                   bool legal_nonempty) const;
    void attribute_held_wait(PacketMeta& meta, Time delta);
    [[nodiscard]] std::uint8_t blocked_admissions(const RouteView& route) const;
    [[nodiscard]] bool held_admission_ready(SatId sat, Bits bits, std::uint8_t ports) const;
    void process_all_held(Time at);
    void request_held_flush(Time at);
    void request_held_retry(std::uint32_t sat, Time at, std::uint8_t changed);
    void request_held_queue_retry(const Resource& resource, Time at);
    void defer_held_flush(Time at);
    void flush_held();
    [[nodiscard]] ActionMask action_mask(SatId sat, PacketId packet, Time at);
    [[nodiscard]] DecisionContext decision_context(
        RouteView& route, const ActionMask& physical_legal, PacketId packet);
    [[nodiscard]] std::optional<Action> choose_action(
        PacketId packet_id, RouteView& route, const Packet& packet,
        const ActionMask& legal, Time at,
        std::span<const float> observation, const RoutePrior* prior,
        HeldRouteRetries* held_retries);
    [[nodiscard]] std::optional<Action> hybrid_table_action(
        RouteView& route, const ActionMask& legal, Time at);
    void record_first_hop_decision(PacketId packet, Action action, Time at);
    [[nodiscard]] RouteView make_route_view(SatId sat, PacketId packet, Time at);
    [[nodiscard]] ObservationView make_observation_view(
        const RouteView& route, SatId sat, Time at, PacketId packet);
    [[nodiscard]] std::uint32_t visible_cells_for(
        SatId sat, Time at, const Vec3& position) const;
    [[nodiscard]] SatId observation_agent(SatId sat) const;
    [[nodiscard]] std::size_t observation_agent_index(SatId sat) const;

    void record_edge_decision(PacketId packet, const RouteView& route,
                              const ActionMask& legal, Action action,
                              std::span<const float> observation);
    void start_decision(PacketId packet, SatId sat, Action action,
                        const ActionMask& legal,
                        std::span<const float> state, Time at);
    void finish_decision(PacketId packet, SatId sat, std::span<const float> next_state,
                         Time at, std::optional<Fate> terminal,
                         const ActionMask* next_legal = nullptr,
                         double next_potential = 0.0);
    [[nodiscard]] double local_congestion_externality(
        const Packet& packet, SatId sat, Action action, Time at) const;
    [[nodiscard]] std::array<double, 5> sdsrl_edge_externality_costs(
        const Packet& packet, SatId sat, const ActionMask& legal, Time at) const;
    void update_flow_dispatch_cache(SatId sat, PacketId packet, Action action,
                                    Time at, const SdsrlPmf& pmf);
    void maybe_make_training_ready(std::size_t agent);
    [[nodiscard]] bool has_pending_ready() const;
    std::span<const SatId> prepare_ready_agents();
    [[nodiscard]] bool is_legal(Action action, const ActionMask& mask) const;

    [[nodiscard]] bool has_neighbor(SatId sat, Direction direction) const;
    [[nodiscard]] bool isl_available(SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double isl_rate(SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double isl_propagation(SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double downlink_rate(SatId sat, CellId cell, Time at) const;
    [[nodiscard]] double downlink_propagation(SatId sat, CellId cell, Time at) const;
    [[nodiscard]] double uplink_rate(std::uint32_t cell, Time at) const;
    [[nodiscard]] double uplink_rate_to(std::uint32_t cell, SatId peer, Time at) const;
    [[nodiscard]] double uplink_propagation_to(std::uint32_t cell, SatId peer,
                                                Time at) const;
    [[nodiscard]] double outage_scale_isl(SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double outage_scale_node(SatId sat, Time at) const;
    [[nodiscard]] double outage_scale_gsl(std::uint32_t cell, Time at) const;
    [[nodiscard]] bool hard_outage_isl(SatId sat, Direction direction, Time at) const;
    [[nodiscard]] bool hard_outage_gsl(std::uint32_t cell, Time at) const;
    [[nodiscard]] double task_rate(const Resource& resource, Time at) const;
    [[nodiscard]] double available_rate(const Resource& resource, Time at) const;
    [[nodiscard]] double task_propagation(const Resource& resource, Time at) const;
    [[nodiscard]] bool control_path_available(const Resource& resource, Time at) const;
    [[nodiscard]] bool uses_periodic_control() const;
    [[nodiscard]] bool uses_periodic_visited() const;
    [[nodiscard]] static double queue_occupancy(const Resource& resource);
    void integrate_queue(const Resource& resource, Time at);
    void add_queue_wait(Packet& packet, PacketMeta& meta, Time delta,
                        ResourceKind kind);
    void add_unattributed_wait(Packet& packet, PacketMeta& meta, Time delta,
                               bool held);
    void attribute_pending_queue(PacketMeta& meta, ResourceKind kind);
    void close_period_at(Time at);
    void advance_periods(Time at);

    void refresh_access(Time at, bool scheduled_boundary);
    void refresh_cell_access(std::uint32_t cell, Time at, bool scheduled_boundary);
    void refresh_orbital_links(Time at);
    void refresh_orbital_components();
    [[nodiscard]] std::optional<SatId> orbital_anchor_for(CellId cell, SatId source);
    [[nodiscard]] std::optional<SatId> select_flow_ingress_sat(
        std::uint32_t flow_slot, std::uint32_t src_cell, CellId dst_cell,
        FlowId flow_id, Time at);
    [[nodiscard]] const std::vector<double>& ingress_orbital_delays(
        CellId dst_cell);
    [[nodiscard]] std::optional<SatId> candidate_for_cell(std::uint32_t cell, Time at) const;
    void schedule_all_physical_changes();
    [[nodiscard]] std::uint32_t canonical_isl_key(std::uint32_t resource_id) const;
    void schedule_isl_change(std::uint32_t resource_id);
    void schedule_cell_change(std::uint32_t cell);
    [[nodiscard]] std::uint32_t isl_group_count() const;
    [[nodiscard]] std::uint32_t cell_group_base() const;
    [[nodiscard]] std::uint32_t outage_group_base() const;
    [[nodiscard]] std::optional<Time> next_isl_group_boundary(
        std::uint32_t canonical, Time from) const;
    [[nodiscard]] std::optional<Time> next_cell_group_boundary(
        std::uint32_t cell, Time from) const;
    [[nodiscard]] std::optional<Time> next_legacy_group_boundary(
        std::uint32_t group, Time from) const;
    [[nodiscard]] bool legacy_less(std::uint32_t lhs,
                                   std::uint32_t rhs) const;
    void legacy_sift_up(std::size_t index);
    void legacy_sift_down(std::size_t index);
    void legacy_heap_update(std::uint32_t group);
    [[nodiscard]] std::uint32_t legacy_heap_pop();
    [[nodiscard]] std::optional<std::uint32_t> legacy_second_min_group() const;
    void legacy_reseed(std::uint32_t group, Time from);
    void legacy_seed_all();
    void legacy_rebuild();
    [[nodiscard]] std::optional<LegacyCandidate> legacy_next_boundary();
    void legacy_schedule_next();
    void schedule_access_tick();

    void terminate_packet(PacketId packet, Fate fate, Time at,
                          bool shared_gateway_overflow = false);
    [[nodiscard]] Bits queue_bits_for_route(std::uint32_t resource_id) const;
    [[nodiscard]] bool local_telemetry_snapshot_active() const;
    [[nodiscard]] bool predict_rl_queues() const {
        return config_.control.rl_use_causal_queue_pred &&
               local_telemetry_snapshot_active() && uses_inference_policy(routing_);
    }
    [[nodiscard]] bool snapshot_isl_would_reject_or_evict(
        SatId sat, Direction direction, Bits bits) const;
    [[nodiscard]] const LocalTelemetrySnapshot& local_telemetry_snapshot(
        SatId sat) const;
    void reset_causal_queue_prediction(
        std::uint32_t origin, const std::array<Bits, 4>& bits, Time at);
    void record_causal_dispatch(SatId sat, Direction direction, Bits bits,
                                Time at);
    [[nodiscard]] Bits snapshot_queue_bits(SatId sat,
                                           Direction direction) const;
    [[nodiscard]] double causal_predicted_occupancy(
        SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double snapshot_queue_slope(SatId sat,
                                              Direction direction) const;
    [[nodiscard]] bool snapshot_isl_admits(SatId sat, Direction direction,
                                           Bits bits) const;
    [[nodiscard]] double snapshot_isl_rate_bps(SatId sat, Direction direction,
                                               Time at) const;
    [[nodiscard]] double snapshot_isl_propagation(SatId sat,
                                                  Direction direction,
                                                  Time at) const;
    struct IslRoutePhysics {
        Time at{-infinity};
        double rate_bps{};
        double propagation_s{infinity};
        bool available{};
    };
    [[nodiscard]] const IslRoutePhysics& isl_route_physics(
        SatId sat, Direction direction, Time at) const;
    [[nodiscard]] double route_delay(std::uint32_t resource_id, Time at,
                                     double* propagation_out = nullptr) const;
    [[nodiscard]] std::uint32_t isl_resource_index(SatId sat, Direction direction) const;
    [[nodiscard]] std::uint32_t uplink_resource_index(std::uint32_t cell) const;
    [[nodiscard]] std::uint32_t downlink_resource_index(SatId sat) const;

    void build_oracle_view(Time at, CellId destination);
    [[nodiscard]] ActionMask mask_for_route_view(const RouteView& view, PacketId id) const;
    [[nodiscard]] Bits full_queue_bits(std::uint32_t resource_id) const;
    [[nodiscard]] const LinkConfig& resource_link_config(
        const Resource& resource) const;
    void validate_waiting_state(const Resource& resource) const;
    [[nodiscard]] Bits waiting_data_room(const Resource& resource) const;
    [[nodiscard]] bool combined_waiting_at_least(
        const Resource& resource, Bits threshold) const;
    [[nodiscard]] bool admits(std::uint32_t resource_id, Bits bits) const;
    [[nodiscard]] float uplink_load(SatId sat) const;
    [[nodiscard]] std::array<Bits, 4> queue_snapshot(SatId sat) const;
    [[nodiscard]] std::array<double, 4> delay_snapshot(
        SatId sat, Time at,
        std::array<double, 4>* propagation_out = nullptr,
        std::array<Bits, 4>* buffer_out = nullptr) const;
    std::uint32_t acquire_control_generation();
    void release_control_generation(std::uint32_t generation_id);
    void release_control_task(std::uint32_t task_id);
    [[nodiscard]] std::uint32_t served_mask_word_count() const;
    [[nodiscard]] bool packet_destination_visible(SatId sat, CellId cell, Time at) const;
    [[nodiscard]] GroundPoint ground_point(CellId cell) const;
    [[nodiscard]] Vec3 satellite_position(SatId sat, Time at) const;
    [[nodiscard]] double ground_distance(const RouteView& view, Time at) const;
    void initialize_destination_anchors();
    void validate_inputs(std::span<const GroundPoint> cells) const;
    void schedule_initial_events(const std::vector<std::uint32_t>& arrivals);
    [[nodiscard]] std::uint64_t finalize_live_ledger(FateLedger& ledger) const;
    [[nodiscard]] double quantile(std::vector<double> values, double q) const;
    [[nodiscard]] double sorted_quantile(const std::vector<double>& values, double q) const;
    [[nodiscard]] double cvar_delay(const std::vector<double>& values, double alpha) const;
    [[nodiscard]] double jain_index() const;
    [[nodiscard]] double reordering_rate() const;
    void assert_conservation(const FateLedger& ledger) const;

    struct P04FlowSlot {
        Time last_seen_s{-infinity};
        std::uint32_t flow_id{0};
        Direction preferred_dir{Direction::north};
        bool valid{false};
    };
    static_assert(sizeof(P04FlowSlot) == 16);
    static constexpr std::size_t kP04FlowSlotsPerSat = 256;
    static constexpr std::size_t p04_slot_index(FlowId flow) {
        return static_cast<std::size_t>(
            ((flow.value * 2654435761U) >> 24U) & 255U);
    }
    std::vector<std::array<P04FlowSlot, kP04FlowSlotsPerSat>> p04_flow_cache_;

    SimConfig config_;
    std::vector<GroundPoint> cells_;
    std::vector<PacketArrival> trace_;
    std::vector<OutageEvent> outages_;
    std::vector<std::vector<const OutageEvent*>> node_outages_, isl_outages_, gsl_outages_;
    RoutingKind routing_;
    std::optional<DddQueues> ddd_;
    bool period_tracking_{false};
    std::vector<std::array<QueueIntegral, 4>> period_queues_;
    std::vector<std::array<float, 4>> period_last_mean_;
    std::uint64_t period_tick_{0};
    std::unordered_map<std::uint64_t, std::array<double, 4>>
        brace_frozen_slow_weights_cache_;
    BraceDiagnostics brace_diag_{};
    DdvDiagnostics ddv_diag_{};
    std::array<std::uint64_t, fate_count> steady_fate_packets_{};
    std::unordered_map<std::uint32_t, std::vector<SatId>> periodic_visited_;
    std::unordered_map<std::uint32_t, std::vector<SatId>> revisit_visited_;
    LearningConfig learning_;
    RoutingPlugin plugin_;
    void* plugin_state_{};

    EventQueue events_;
    PacketPool packets_;
    Geometry geometry_;
    Topology topology_;
    std::array<LinkBudget, 3> budgets_;
    std::vector<LocalCache> caches_;
    RouteScratch route_scratch_;
    InferenceEngine inference_;
    ObservationBuilder observation_builder_;
    std::mt19937_64 prng_;
    // Domain-separated so enabling processor jitter cannot shift the routing,
    // exploration, or replay random streams.
    std::mt19937_64 jitter_prng_;

    std::vector<Resource> resources_;
    std::vector<Time> stats_endpoints_;
    std::size_t stats_endpoint_capacity_{};
    std::vector<PacketMeta> packet_meta_;
    std::vector<std::uint32_t> flow_slot_by_trace_;
    std::unordered_map<std::uint32_t, std::uint32_t> flow_slot_by_id_;
    std::vector<FlowletEntry> flowlet_entries_;
    // Packet-mode edge training still tracks the previous local forwarding
    // action per flow. Flowlet evaluation reuses its existing table.
    std::vector<FlowletEntry> edge_packet_flows_;
    // Causal per-(sat, flow) last-dispatch cache for SDS-RL overtaking.
    std::vector<std::unordered_map<std::uint32_t, FlowDispatchCache>> flow_dispatch_cache_;
    SdsrlPmf last_sdsrl_pmf_{};
    bool last_sdsrl_pmf_valid_{};
    std::vector<EdgeDecisionRecord> edge_decisions_;
    std::vector<std::array<std::uint64_t, 4>> isl_tx_bits_total_, isl_tx_bits_at_adv_;
    std::vector<std::uint32_t> flowlet_wait_head_;
    std::vector<std::uint32_t> flowlet_wait_tail_;
    std::uint32_t flow_slot_count_{};
    std::vector<std::optional<SatId>> flow_ingress_sat_;
    std::vector<Time> decision_free_at_;
    std::vector<ControlTask> control_tasks_;
    std::vector<std::uint32_t> free_control_tasks_;
    std::vector<ControlTriggerState> control_trigger_state_;
    std::vector<std::array<double, 4>> last_control_queue_ratio_;
    std::vector<std::array<std::uint8_t, 4>> last_control_link_up_;
    std::vector<std::uint64_t> last_control_served_;
    std::vector<ControlGeneration> control_generations_;
    std::vector<std::uint32_t> free_control_generations_;
    std::vector<ControlTreeEdge> control_tree_edges_;
    std::vector<std::uint64_t> control_cell_arena_;
    // Immutable per-generation D-DV snapshots preventing cross-wave aliasing.
    std::vector<float> control_ddv_arena_;
    // D-DV potentials, satellites x cells, and the causal geometry-only field
    // used when a neighbour advertisement has not arrived yet.
    std::vector<float> ddv_potential_;
    std::vector<float> ddv_geometry_potential_;
    // Outage-aware pure-propagation delays cached per destination cell and
    // invalidated exactly at node/ISL outage boundaries or 50ms geometry ticks.
    struct OutageAwareRowMeta {
        std::uint32_t epoch{0};
        Time computed_at{-infinity};
        Time orbital_snapshot_at{-infinity};
        std::uint32_t fallback_sat{std::numeric_limits<std::uint32_t>::max()};
        bool valid{false};
    };
    std::vector<double> outage_aware_delay_;
    std::vector<OutageAwareRowMeta> outage_aware_meta_;
    std::vector<Time> outage_boundaries_;
    std::size_t outage_boundary_cursor_{0};
    Time outage_aware_last_now_{-infinity};
    std::uint32_t outage_aware_epoch_{1};
    std::vector<std::uint32_t> outage_aware_sources_;
    std::vector<std::uint8_t> outage_aware_settled_;
    std::vector<std::pair<double, std::uint32_t>> outage_aware_heap_;
    std::vector<std::uint32_t> expiry_service_resources_;
    std::vector<std::uint32_t> expiry_task_ids_;
    std::uint32_t control_generation_token_{};
    std::size_t control_task_capacity_{};
    std::size_t control_edges_per_generation_{};
    std::size_t served_mask_words_{};
    std::size_t decision_width_{};

    std::vector<std::optional<SatId>> cell_access_;
    std::vector<std::uint8_t> gateway_destination_mask_;
    std::vector<Time> cell_last_switch_;
    std::vector<Time> cell_blackout_until_;
    std::vector<std::uint8_t> cell_initialized_;
    // One static, publicly derivable destination anchor per Cell.  LLB reads
    // only this initial geometry-derived grid coordinate, never live cache or
    // a future ephemeris sample.
    std::vector<SatId> cell_destination_anchor_;
    struct OrbitalCellAnchors {
        Time snapshot_at{-infinity};
        std::vector<std::optional<SatId>> by_component;
        std::vector<std::vector<SatId>> visible_by_component;
    };
    // Geometry-only state, independent of queues, advertisements and outages.
    std::vector<OrbitalCellAnchors> orbital_cell_anchors_;
    struct IngressOrbitalRow {
        Time snapshot_at{-infinity};
        std::vector<double> delay;
    };
    std::vector<IngressOrbitalRow> ingress_orbital_delay_;
    std::optional<DeadEndCache> dead_end_;
    QValues dead_end_penalties(SatId sat, CellId dst, Time at) {
        return dead_end_ ? dead_end_->penalties(sat, dst, at) : QValues{};
    }
    std::vector<std::array<double, 4>> orbital_link_delay_s_;
    std::vector<Vec3> orbital_positions_;
    std::vector<std::uint32_t> orbital_components_;
    std::vector<SatId> orbital_component_search_;
    std::vector<double> orbital_anchor_elevation_;
    std::uint32_t orbital_component_count_{};
    Time orbital_snapshot_at_{-infinity};
    mutable std::vector<std::array<IslRoutePhysics, 4>> isl_route_physics_;

    std::vector<std::uint32_t> held_head_;
    std::vector<std::uint32_t> held_tail_;
    std::vector<std::uint32_t> active_held_sats_;
    std::vector<std::uint32_t> held_sat_scratch_;
    std::vector<std::uint32_t> held_retry_sats_;
    std::vector<std::uint8_t> held_retry_changes_;
    std::vector<std::uint8_t> held_admission_interest_;
    std::vector<std::pair<std::uint32_t, std::uint8_t>> held_retry_work_;
    std::vector<std::uint32_t> affected_resources_;
    std::vector<std::uint8_t> affected_mask_;
    std::vector<std::uint32_t> affected_cells_;
    std::vector<std::uint32_t> affected_control_origins_;
    std::vector<std::uint32_t> tree_queue_;
    std::vector<std::uint32_t> tree_depth_;
    std::vector<std::uint32_t> tree_seen_;
    std::uint32_t tree_epoch_{0};

    std::vector<std::vector<float>> decision_state_scratch_;
    mutable std::vector<Time> visible_cells_at_;
    mutable std::vector<Time> visible_cells_snapshot_time_;
    mutable std::vector<std::uint32_t> visible_cells_count_;
    std::vector<float> packet_decision_states_;
    std::vector<float> terminal_state_scratch_;
    std::vector<std::array<LinkState, 4>> oracle_links_;
    std::vector<std::uint8_t> oracle_serving_;
    std::vector<Vec3> oracle_positions_;
    std::vector<double> oracle_node_scales_;
    std::vector<std::unique_ptr<ReplayBuffer>> replay_;
    bool replay_adopted_out_{};
    std::uint32_t episode_id_{};
    std::uint16_t regime_id_{};
    Time clock_offset_s_{};
    std::uint64_t next_global_index_{};
    std::vector<SatId> ready_agents_;
    std::vector<std::uint64_t> settled_transitions_;
    std::vector<std::uint64_t> next_ready_at_;
    std::vector<std::uint64_t> pending_ready_batches_;
    std::uint64_t total_pending_ready_batches_{};

    std::vector<std::uint64_t> source_emitted_, source_rejected_, source_connected_;
    std::array<std::uint64_t, 2> range_emitted_{};
    std::array<std::vector<double>, 2> range_delays_;
    std::vector<double> delivered_delays_;
    std::vector<double> delivered_queue_;
    std::vector<double> delivered_propagation_;
    std::vector<double> delivered_queue_uplink_;
    std::vector<double> delivered_queue_isl_;
    std::vector<double> delivered_queue_downlink_;
    std::vector<double> delivered_serialization_;
    std::vector<double> delivered_held_;
    std::vector<double> delivered_proc_wait_;
    std::vector<double> delivered_stretch_;
    std::vector<double> proc_waits_;
    std::uint64_t delivered_hop_sum_{};
    std::vector<std::pair<FlowId, std::uint64_t>> delivery_order_;
    std::vector<std::uint64_t> delivery_path_hashes_;
    std::vector<std::uint64_t> flow_sequence_;
    std::vector<std::uint8_t> flow_class_; // 1 elephant, 2 mice
    std::vector<std::uint64_t> flow_steady_emitted_;
    std::vector<std::uint64_t> flow_delivered_;
    std::vector<double> flow_first_emit_s_;
    std::vector<double> flow_last_delivery_s_;
    std::vector<std::int8_t> first_hop_action_;
    std::vector<std::uint8_t> first_hop_seen_;
    std::uint64_t route_churn_switches_{};
    std::uint64_t route_churn_flows_{};
    std::vector<double> elephant_delays_;
    std::vector<double> mice_delays_;
    std::vector<double> elephant_fct_;
    std::vector<double> mice_fct_;
    std::vector<std::uint32_t> arrival_indices_;
    std::vector<PacketProbeSample> probe_samples_;
    std::vector<std::uint32_t> probe_sample_by_trace_;
    std::vector<std::uint64_t> probe_max_delivered_sequence_;
    std::vector<std::uint8_t> probe_delivery_seen_;
    bool probes_configured_{false};

    FateLedger ledger_{};
    std::size_t peak_live_packets_{};
    ControlStats control_{};
    std::uint64_t events_processed_{};
    std::uint64_t decisions_{};
    std::uint64_t transitions_{};
    std::array<std::uint64_t, fate_count> replay_terminals_{};
    std::uint64_t training_batches_{};
    std::uint64_t physical_fifo_service_violations_{};
    std::uint64_t skylink_feedback_penalties_{};
    std::uint64_t head_drop_evictions_{};
    std::uint64_t isl_head_drop_evictions_{};
    std::uint64_t shared_gateway_queue_full_{};
    Time first_isl_queue_drop_s_{std::numeric_limits<double>::quiet_NaN()};
    Time first_shared_gateway_drop_s_{std::numeric_limits<double>::quiet_NaN()};
    Bits head_drop_bits_{};
    std::uint64_t ecn_marked_packets_{};
    std::uint64_t steady_ecn_marked_packets_{};
    std::uint64_t steady_emitted_packets_{};
    std::uint64_t steady_isl_queue_drops_{}, steady_access_queue_drops_{};
    std::uint64_t steady_shared_gateway_queue_full_{};
    Time first_steady_isl_queue_drop_s_{std::numeric_limits<double>::quiet_NaN()};
    Time first_steady_shared_gateway_drop_s_{std::numeric_limits<double>::quiet_NaN()};
    std::uint64_t held_policy_calls_{}, held_policy_miss_reuses_{};
    std::uint64_t flowlet_reuses_{};
    std::uint64_t rl_fallback_decisions_{};
    std::uint64_t rl_actual_inferences_{};
    std::array<std::uint64_t, edge_kl_bin_edges.size() + 1> edge_kl_histogram_{};
    double edge_kl_sum_{};
    mutable std::array<std::uint64_t, 5> module_activity_{};
    EdgeAudit edge_audit_{};
    std::vector<EdgeHistory> history_;
    std::vector<Price> prices_;
    std::unique_ptr<RoundStore> store_;
    bool round_synced_{};
    TerminalChoice last_choice_{};
    ReceiverOrder receiver_;
    EdgeDiagnostics diagnostics_;
    std::uint64_t corridor_epoch_emitted_{};
    std::uint64_t corridor_epoch_delivered_{};
    std::uint64_t corridor_epoch_isl_drops_{};
    std::uint64_t corridor_epoch_reordered_{};
    std::uint64_t corridor_prev_repair_drops_{};
    std::uint64_t corridor_prev_switches_{};
    double corridor_epoch_delay_sum_{};
    double corridor_epoch_max_delay_{};
    std::uint64_t corridor_epoch_steady_emitted_{};
    std::uint64_t corridor_epoch_steady_delivered_{};
    std::uint64_t corridor_epoch_steady_isl_drops_{};
    std::uint64_t corridor_epoch_steady_repair_drops_{};
    std::uint64_t corridor_epoch_steady_access_drops_{};
    std::uint64_t corridor_epoch_steady_reordered_{};
    double corridor_epoch_steady_delay_sum_{};
    double corridor_epoch_steady_tail_excess_{};
    std::vector<double> corridor_prev_tx_bits_;
    std::vector<double> corridor_prev_cap_bits_;
    struct PreviousChoice { Time change{}; Action previous{}, current{}; };
    std::unordered_map<std::uint64_t, PreviousChoice> choices_;
    void advance_prices(SatId sat, Time at, bool telemetry = false);
    void refresh_pat_prices(Time at);
    void audit_edge(PacketId id, const RouteView& route, Action action,
                    const ActionMask& legal, std::span<const float> x);
    std::vector<RecentHops> recent_;
    struct LocalQueues {
        Time time{-infinity};
        std::array<Bits, 4> bits{};
    };
    struct CausalQueuePrediction {
        std::array<Bits, 4> bits{};
        std::array<Time, 4> updated_at{};
    };
    std::vector<LocalQueues> local_queues_;
    std::vector<LocalQueues> ddv_local_queue_snapshots_;
    std::vector<LocalTelemetrySnapshot> local_telemetry_snapshots_;
    std::vector<std::array<Bits, 4>> snapshot_dispatched_bits_;
    std::vector<CausalQueuePrediction> causal_queue_prediction_;
    std::uint64_t tabu_fallback_count_{};
    std::array<std::uint64_t, 6> held_hold_calls_{};
    std::array<std::uint64_t, 6> held_unique_packets_{};
    std::array<double, 6> held_wait_s_{};
    std::array<double, 6> tail1pct_held_wait_s_{};
    std::vector<std::array<double, 6>> delivered_held_wait_by_reason_;
    std::vector<PatState> pat_states_;
    std::uint64_t pat_started_{};
    std::uint64_t pat_completed_{};
    std::uint64_t pat_aborted_{};
    std::uint64_t steady_hop_limit_with_revisit_{};
    std::uint64_t steady_hop_limit_drop_count_{};
    double steady_hop_limit_unique_sum_{};
    std::uint64_t hybrid_table_decisions_{};
    std::uint64_t access_handover_count_{};
    double proc_wait_sum_s_{};
    std::uint64_t proc_wait_samples_{};
    double steady_control_bits_transmitted_{};
    std::uint32_t decision_token_counter_{};
    double reported_goodput_bits_{};
    Time now_{};
    Time horizon_;
    // Legacy frontier: the last accepted v1 global boundary time and one cached
    // next-root prediction per ISL edge / cell / outage phase.
    Time prev_legacy_time_{0.0};
    std::vector<Time> legacy_candidate_time_;
    std::vector<Time> legacy_refined_anchor_;
    std::vector<std::uint32_t> legacy_heap_;
    std::vector<std::size_t> legacy_heap_position_;
    std::vector<std::uint32_t> legacy_cluster_scratch_;
    std::vector<Time> legacy_cluster_origin_;
    std::vector<std::uint32_t> legacy_due_groups_;
    std::vector<std::uint8_t> due_mask_;
    std::vector<std::uint32_t> due_resource_ids_;
    std::vector<Time> legacy_refined_scratch_;
    bool legacy_event_pending_{false};
    std::uint32_t legacy_generation_counter_{};
    std::uint32_t legacy_pending_generation_{};
    std::uint32_t legacy_pending_group_{std::numeric_limits<std::uint32_t>::max()};
    bool held_flush_pending_{false};
    Time held_flush_time_{-infinity};
    bool held_flush_all_{};
    bool final_summary_ready_{};
    RunSummary final_summary_{};
    std::uint64_t propagation_token_counter_{};
    std::uint64_t service_token_counter_{};
    std::uint64_t next_access_tick_{1};
    std::vector<std::uint32_t> propagation_refs_;
    static constexpr std::uint8_t held_routing_changed = 1U << 5U;
    static constexpr std::uint8_t admission_port(Action port) {
        return static_cast<std::uint8_t>(1U << index(port));
    }

    static constexpr std::uint32_t control_ref_bit = 0x80000000U;
};

Kernel::Impl::Impl(SimConfig config, std::span<const GroundPoint> cells,
                   std::span<const PacketArrival> trace,
                   std::span<const OutageEvent> outages,
                   RoutingKind routing, LearningConfig learning,
                   RoutingPlugin plugin, void* plugin_state,
                   std::optional<EphemerisTable> ephemeris,
                   std::optional<Topology> topology,
                   std::shared_ptr<const CorridorConfig> corridor)
    : config_(std::move(config)),
      cells_(cells.begin(), cells.end()),
      trace_(trace.begin(), trace.end()),
      outages_(outages.begin(), outages.end()),
      routing_(routing),
      learning_(std::move(learning)),
      plugin_(plugin),
      plugin_state_(plugin_state),
      events_(config_.max_pending_events),
      // Only trace arrivals acquire slots. A conservative input bound prevents
      // reserving packet and per-packet model state that cannot ever be used.
      packets_(static_cast<std::uint32_t>(
          std::min<std::size_t>(config_.packet_pool_capacity, trace_.size()))),
      geometry_(make_geometry(config_.orbit, std::move(ephemeris))),
      topology_(make_topology(config_.orbit, std::move(topology))),
      budgets_{LinkBudget{config_.links[0]}, LinkBudget{config_.links[1]},
                LinkBudget{config_.links[2]}},
      route_scratch_(config_.orbit.satellites,
                     static_cast<std::uint32_t>(cells_.size())),
      inference_(learning_.model, config_.orbit.satellites),
      observation_builder_(config_.orbit.satellites),
      prng_(config_.seed),
      jitter_prng_(config_.seed ^ 0x9E3779B97F4A7C15ULL),
      cell_access_(cells_.size()),
      cell_last_switch_(cells_.size()),
      cell_blackout_until_(cells_.size()),
      cell_initialized_(cells_.size()),
      held_head_(config_.orbit.satellites),
      held_tail_(config_.orbit.satellites),
      tree_queue_(config_.orbit.satellites),
      tree_depth_(config_.orbit.satellites),
      tree_seen_(config_.orbit.satellites),
      flow_sequence_(trace_.size()),
      horizon_(config_.duration_s) {
    validate_inputs(cells);
    if (config_.access.flow_ingress_mode ==
            FlowIngressMode::flow_sticky_geometry &&
        (config_.access.max_ingress_beams < 1U ||
         config_.access.max_ingress_beams > 16U)) {
        throw std::invalid_argument(
            "flow_sticky_geometry requires max_ingress_beams in [1, 16]");
    }
    if (routing_ == RoutingKind::wide_corridor) {
        if (learning_.mode != LearningMode::off || plugin_)
            throw std::invalid_argument("wide_corridor requires analytic execution");
        corridor_ = std::make_unique<CorridorForwarding>(
            config_, geometry_, topology_, cells_, std::move(corridor));
    }
    packet_meta_.reserve(packets_.capacity());
    if (!outages_.empty()) {
        node_outages_.resize(config_.orbit.satellites);
        isl_outages_.resize(static_cast<std::size_t>(config_.orbit.satellites) * 4U);
        gsl_outages_.resize(cells_.size());
        for (const OutageEvent& outage : outages_) {
            switch (outage.kind) {
            case OutageKind::node:
                node_outages_[outage.target_id].push_back(&outage);
                outage_boundaries_.push_back(outage.t_start);
                outage_boundaries_.push_back(outage.t_end);
                break;
            case OutageKind::isl:
                isl_outages_[outage.target_id].push_back(&outage);
                outage_boundaries_.push_back(outage.t_start);
                outage_boundaries_.push_back(outage.t_end);
                break;
            case OutageKind::gsl: gsl_outages_[outage.target_id].push_back(&outage); break;
            default: throw std::invalid_argument("unknown outage kind");
            }
        }
        std::sort(outage_boundaries_.begin(), outage_boundaries_.end());
        outage_boundaries_.erase(
            std::unique(outage_boundaries_.begin(), outage_boundaries_.end()),
            outage_boundaries_.end());
    }
    if (topology_.size() != config_.orbit.satellites) {
        throw std::invalid_argument("injected topology size must match satellites");
    }
    if (!std::isfinite(config_.brace_period_s) ||
        config_.brace_period_s < 1e-6) {
        throw std::invalid_argument("brace_period_s must be finite and at least 1e-6");
    }
    if (!std::isfinite(config_.brace_a1) || config_.brace_a1 < 0.0 ||
        !std::isfinite(config_.brace_a2) || config_.brace_a2 > 1.0 ||
        !(config_.brace_a1 < config_.brace_a2) ||
        !std::isfinite(config_.brace_chi1) || config_.brace_chi1 < 0.0 ||
        config_.brace_chi1 > 1.0 ||
        !std::isfinite(config_.brace_chi2) || config_.brace_chi2 < 0.0 ||
        config_.brace_chi2 > 1.0 ||
        !std::isfinite(config_.brace_epsilon) || !(config_.brace_epsilon > 0.0) ||
        config_.brace_epsilon > 1.0) {
        throw std::invalid_argument("invalid BRACE periodic split parameters");
    }
    if (!std::isfinite(config_.elb_warning) || config_.elb_warning < 0.0 ||
        config_.elb_warning > 1.0 ||
        !std::isfinite(config_.elb_busy) || config_.elb_busy < 0.0 ||
        config_.elb_busy > 1.0 ||
        !(config_.elb_warning < config_.elb_busy) ||
        !std::isfinite(config_.elb_reduction) || config_.elb_reduction < 0.0 ||
        config_.elb_reduction > 1.0 ||
        !std::isfinite(config_.elb_recovery_reduction) ||
        config_.elb_recovery_reduction < 0.0 ||
        config_.elb_recovery_reduction > 1.0) {
        throw std::invalid_argument("invalid ELB transition thresholds or reduction");
    }
    if ((uses_periodic_control() || routing_ == RoutingKind::brace_oracle) &&
        (!std::isfinite(config_.brace_kappa) || config_.brace_kappa < 0.0)) {
        throw std::invalid_argument("brace kappa must be finite and non-negative");
    }
    if (routing_ == RoutingKind::dbpr_ddd_control) {
        if (!config_.control.enabled || config_.control.vis_k < 1U) {
            throw std::invalid_argument(
                "dbpr_ddd_control requires one-hop control advertisements");
        }
        if (!topology_.orbit().has_value() ||
            topology_.orbit()->topology_kind != TopologyKind::grid_4isl ||
            config_.orbit.topology_kind != TopologyKind::grid_4isl ||
            topology_.orbit()->satellites != config_.orbit.satellites ||
            topology_.orbit()->planes != config_.orbit.planes) {
            throw std::invalid_argument(
                "dbpr_ddd_control requires a built-in rectangular 4-ISL grid");
        }
        ddd_.emplace();
    }
    if (routing_ == RoutingKind::dtdr_local && !config_.control.enabled) {
        throw std::invalid_argument("dtdr_local needs control advertisements");
    }
    if ((routing_ == RoutingKind::ddv_causal_pred ||
         routing_ == RoutingKind::ddv_loop_escape ||
         routing_ == RoutingKind::ddv_selective_escape) &&
        (!config_.control.enabled || !config_.control.enable_ddv)) {
        throw std::invalid_argument(
            "ddv_causal_pred, ddv_loop_escape and ddv_selective_escape "
            "require control.enabled=true and control.enable_ddv=true");
    }
    {
        const RoutingParams& p04 = config_.routing_params;
        if (!finite_nonnegative(p04.p04_revisit_penalty_s) ||
            !finite_nonnegative(p04.p04_stagnation_step_s) ||
            !finite_nonnegative(p04.p04_stagnation_cap_s) ||
            !finite_nonnegative(p04.p04_congestion_gate_occ) ||
            !finite_nonnegative(p04.p04_flow_hysteresis_s) ||
            !finite_nonnegative(p04.p04_flow_break_occ) ||
            !finite_nonnegative(p04.p04_flow_idle_s)) {
            throw std::invalid_argument(
                "p04 double parameters must be finite and nonnegative");
        }
        if (p04.p04_revisit_window > 8U ||
            p04.p04_congestion_gate_occ > 1.0 ||
            p04.p04_flow_break_occ > 1.0) {
            throw std::invalid_argument("invalid p04 routing parameters");
        }
    }
    if (uses_periodic_control() || routing_ == RoutingKind::brace_oracle) {
        period_tracking_ = true;
        period_queues_.resize(config_.orbit.satellites);
        period_last_mean_.assign(config_.orbit.satellites,
                                 std::array<float, 4>{});
        period_tick_ = 0;
    }
    if (routing_ == RoutingKind::llb) {
        initialize_destination_anchors();
    }
    if (config_.control.enabled && !(config_.control.interval_s > 0.0 &&
                                     std::isfinite(config_.control.interval_s))) {
        throw std::invalid_argument("enabled control requires a positive finite interval");
    }
    if (config_.control.enabled && (!(config_.control.ttl_s > 0.0) ||
                                    !(config_.control.packet_bits > 0))) {
        throw std::invalid_argument("enabled control requires positive TTL and bits");
    }
    if (!(config_.flowlet_gap_s >= 0.0) || !std::isfinite(config_.flowlet_gap_s)) {
        throw std::invalid_argument("flowlet gap must be finite and nonnegative");
    }
    if (!(config_.flowlet_max_age_s >= 0.0) ||
        !std::isfinite(config_.flowlet_max_age_s)) {
        throw std::invalid_argument(
            "flowlet max age must be finite and nonnegative");
    }
    if (!(config_.flowlet_congestion_break_ratio >= 0.0) ||
        config_.flowlet_congestion_break_ratio > 1.0 ||
        !std::isfinite(config_.flowlet_congestion_break_ratio)) {
        throw std::invalid_argument(
            "flowlet congestion break ratio must be finite and in [0, 1]");
    }
    if (!(config_.flowlet_break_cooldown_s >= 0.0) ||
        !std::isfinite(config_.flowlet_break_cooldown_s)) {
        throw std::invalid_argument(
            "flowlet break cooldown must be finite and nonnegative");
    }
    if (!(config_.proc_delay_s >= 0.0) || !std::isfinite(config_.proc_delay_s)) {
        throw std::invalid_argument("processing delay must be finite and nonnegative");
    }
    if (!(config_.proc_jitter_max_scale >= 1.0) ||
        !std::isfinite(config_.proc_jitter_max_scale)) {
        throw std::invalid_argument("processing jitter scale must be finite and at least one");
    }
    if (!(config_.filtered_fraction > 0.0) ||
        config_.filtered_fraction > 1.0 ||
        !std::isfinite(config_.filtered_fraction) ||
        !(config_.cvar_alpha > 0.0) || config_.cvar_alpha > 1.0 ||
        !std::isfinite(config_.cvar_alpha)) {
        throw std::invalid_argument("filtered fraction and CVaR alpha must be in (0, 1]");
    }
    if (!finite_nonnegative(config_.orbit.isl_pat_acquisition_s)) {
        throw std::invalid_argument(
            "isl_pat_acquisition_s must be finite and nonnegative");
    }
    switch (config_.granularity) {
    case DecisionGranularity::packet:
    case DecisionGranularity::flowlet:
        break;
    default:
        throw std::invalid_argument("unknown decision granularity");
    }
    if (!std::isfinite(config_.control.dtdr_avoid_ttl_s) || config_.control.dtdr_avoid_ttl_s < 0) {
        throw std::invalid_argument("invalid DTDR avoidance TTL");
    }
    if (!std::isfinite(config_.control.extra_aoi_lag_s) || config_.control.extra_aoi_lag_s < 0.0) {
        throw std::invalid_argument("invalid extra control AoI lag");
    }
    switch (config_.control.trigger) {
    case ControlTrigger::periodic:
    case ControlTrigger::threshold_voi:
        break;
    default:
        throw std::invalid_argument("unknown control trigger");
    }
    if (!(config_.control.queue_delta_ratio >= 0.0) ||
        !std::isfinite(config_.control.queue_delta_ratio) ||
        !(config_.control.min_trigger_interval_s >= 0.0) ||
        !std::isfinite(config_.control.min_trigger_interval_s) ||
        !(config_.control.max_heartbeat_s > 0.0) ||
        !std::isfinite(config_.control.max_heartbeat_s)) {
        throw std::invalid_argument("invalid threshold/VoI control timing");
    }
    if (!(config_.control.ddv_beta_q >= 0.0) ||
        !std::isfinite(config_.control.ddv_beta_q) ||
        !(config_.control.ddv_tau_max_s > 0.0) ||
        !std::isfinite(config_.control.ddv_tau_max_s) ||
        !(config_.control.ddv_eta >= 0.0) || config_.control.ddv_eta > 1.0 ||
        !std::isfinite(config_.control.ddv_eta) ||
        !(config_.control.ddv_outage_jump_s >= 0.0) ||
        !std::isfinite(config_.control.ddv_outage_jump_s)) {
        throw std::invalid_argument("invalid D-DV potential configuration");
    }
    if (config_.tabu_history_len > 8U) {
        throw std::invalid_argument("tabu history length exceeds the packet ring");
    }
    if (config_.brace_history_len < -1 || config_.brace_history_len > 8) {
        throw std::invalid_argument("brace history length must be in [-1, 8]");
    }
    switch (config_.tabu_history_mode) {
    case TabuHistoryMode::ring:
    case TabuHistoryMode::full:
        break;
    default:
        throw std::invalid_argument("unknown tabu history mode");
    }
    if (config_.control.ddv_local_queue_from_adv && !config_.control.enabled) {
        throw std::invalid_argument(
            "ddv_local_queue_from_adv requires enabled control advertisements");
    }
    if (config_.control.rl_use_causal_queue_pred && !local_telemetry_snapshot_active()) {
        throw std::invalid_argument("rl_use_causal_queue_pred requires snapshot telemetry");
    }
    if (config_.routing_params.skylink_snapshot_feedback &&
        (routing_ != RoutingKind::skylink_mab || !local_telemetry_snapshot_active())) {
        throw std::invalid_argument(
            "skylink_snapshot_feedback requires skylink_mab and snapshot telemetry");
    }
    switch (config_.control.local_telemetry_mode) {
    case LocalTelemetryMode::live:
    case LocalTelemetryMode::snapshot:
        break;
    default:
        throw std::invalid_argument("unknown local telemetry mode");
    }
    if (config_.control.local_telemetry_mode == LocalTelemetryMode::snapshot &&
        !config_.control.enabled) {
        throw std::invalid_argument(
            "local_telemetry_mode=snapshot requires enabled control advertisements");
    }
    if (config_.control.local_telemetry_mode == LocalTelemetryMode::snapshot &&
        config_.control.trigger != ControlTrigger::periodic) {
        throw std::invalid_argument(
            "local_telemetry_mode=snapshot requires periodic control trigger");
    }
    if (!(config_.flowlet_detour_break_occ >= 0.0) ||
        config_.flowlet_detour_break_occ > 1.0 ||
        !(config_.flowlet_slope_break_occ >= 0.0) ||
        config_.flowlet_slope_break_occ > 1.0 ||
        !(config_.flowlet_slope_break_thresh >= 0.0) ||
        !std::isfinite(config_.flowlet_slope_break_thresh) ||
        !(config_.flowlet_detour_cooldown_s >= 0.0) ||
        !std::isfinite(config_.flowlet_detour_cooldown_s)) {
        throw std::invalid_argument("invalid asymmetric flowlet hysteresis configuration");
    }
    for (const LinkConfig& link : config_.links) {
        if (link.buffer_bits < 0 || link.ecn_threshold_bits < 0) {
            throw std::invalid_argument("link buffer and ECN threshold must be nonnegative");
        }
        switch (link.drop_policy) {
        case DropPolicy::drop_tail:
        case DropPolicy::head_drop:
            break;
        default:
            throw std::invalid_argument("unknown link drop policy");
        }
    }
    if (config_.max_processed_events == 0 || config_.max_pending_events == 0) {
        throw std::invalid_argument("event capacities must be positive");
    }
    if (config_.packet_pool_capacity == 0) {
        throw std::invalid_argument("packet pool capacity must be positive");
    }
    if (learning_.mode == LearningMode::train && learning_.batch_size == 0) {
        throw std::invalid_argument("training requires positive batch_size");
    }
    if (learning_.mode == LearningMode::train && learning_.train_every == 0) {
        throw std::invalid_argument("training requires positive train_every");
    }
    if (!(learning_.cost_norm_s > 0.0) || !std::isfinite(learning_.cost_norm_s)) {
        throw std::invalid_argument("cost normalization must be positive and finite");
    }
    if (!(learning_.residual_beta >= 0.0F) || !std::isfinite(learning_.residual_beta)) {
        throw std::invalid_argument("residual beta must be finite and nonnegative");
    }
    switch (learning_.model.policy_mode) {
    case PolicyMode::q_greedy:
    case PolicyMode::stochastic_logits:
        break;
    default:
        throw std::invalid_argument("unknown policy mode");
    }
    if (uses_inference_policy(routing_) && learning_.mode == LearningMode::off) {
        throw std::invalid_argument(
            "learned, residual_bp and primal_cvar routing require train or frozen learning mode");
    }
    if (plugin_ != nullptr && uses_inference_policy(routing_)) {
        throw std::invalid_argument(
            "inference routing cannot be silently overridden by a routing plugin");
    }
    if (!std::isfinite(learning_.edge_aux_weight) || learning_.edge_aux_weight < 0.0F ||
        !std::isfinite(learning_.edge_switch_detour_weight) ||
        learning_.edge_switch_detour_weight < 0.0F ||
        !std::isfinite(learning_.edge_switch_detour_norm_s) ||
        learning_.edge_switch_detour_norm_s <= 0.0 ||
        !std::isfinite(learning_.edge_switch_penalty) || learning_.edge_switch_penalty < 0.0F) {
        throw std::invalid_argument("invalid edge training weights");
    }
    if (!(learning_.gamma >= 0.0 && learning_.gamma <= 1.0)) {
        throw std::invalid_argument("learning gamma must be in [0,1]");
    }
    if (!(learning_.survival_kappa_per_s >= 0.0) ||
        !std::isfinite(learning_.survival_kappa_per_s)) {
        throw std::invalid_argument(
            "learning survival_kappa_per_s must be finite and nonnegative");
    }
    const auto& model = learning_.model;
    if ((learning_.edge_flow_marks || learning_.edge_capacity_price) && !model.edge_terminal)
        throw std::invalid_argument("price and marks require edge_terminal");
    if (model.v2() || learning_.edge_round_replay) {
        const auto& c = config_.control;
        if (model.observation != ObservationKind::edge_tree || routing_ != RoutingKind::learned ||
            model.scope != AgentScope::shared || model.policy_mode != PolicyMode::q_greedy ||
            config_.granularity != DecisionGranularity::packet || !c.enabled || !c.enable_ddv ||
            !c.rl_use_causal_queue_pred || !local_telemetry_snapshot_active() || c.vis_k != 2 ||
            c.ddv_beta_q != (model.v2() ? 4 : 2) || (!model.edge_terminal && !model.distributional()) ||
            (model.v2() && (!learning_.certified_hop_feasibility_mask || learning_.edge_recent_hops != 8)) ||
            !std::isfinite(config_.links[0].constant_bps) || config_.links[0].constant_bps <= 0 ||
            learning_.edge_round_replay != (learning_.mode == LearningMode::train))
            throw std::invalid_argument("invalid round or v2 telemetry contract");
    }
    if (model.edge_terminal && (learning_.edge_aux_weight || learning_.edge_pbrs_weight ||
        learning_.edge_switch_penalty || learning_.edge_switch_detour_weight ||
        learning_.externality_price_per_s || learning_.survival_kappa_per_s ||
        learning_.sdsrl_overtaking_weight || learning_.sdsrl_overtaking_gate != "none"))
        throw std::invalid_argument("incompatible terminal objective");
    if (learning_.edge_round_replay &&
        (learning_.replay_capacity_per_agent != 65536 || learning_.replay_insert_stride != 1 ||
         learning_.replay_options() != ReplayOptions{"unbiased_equal_prob", 1., 4, "reservoir", "balanced"} ||
         learning_.batch_size != 256 || learning_.epsilon_start != .02F || learning_.epsilon_end != .02F ||
         !((horizon_ == 2 && config_.warmup_s == 0) || (horizon_ == 20 && config_.warmup_s == 2))))
        throw std::invalid_argument("invalid round replay profile");
    if (learning_.replay_insert_stride == 0) {
        throw std::invalid_argument(
            "learning replay_insert_stride must be positive");
    }
    if ((learning_.externality_mode != "legacy_reward" &&
         learning_.externality_mode != "dispatch_utility") ||
        !std::isfinite(learning_.externality_time_scale_s) ||
        learning_.externality_time_scale_s <= 0.0) {
        throw std::invalid_argument("invalid externality mode or time scale");
    }
    if (!(learning_.externality_price_per_s >= 0.0) ||
        !std::isfinite(learning_.externality_price_per_s)) {
        throw std::invalid_argument(
            "learning externality_price_per_s must be finite and nonnegative");
    }
    if (!(learning_.externality_horizon_s > 0.0) ||
        !std::isfinite(learning_.externality_horizon_s)) {
        throw std::invalid_argument(
            "learning externality_horizon_s must be finite and positive");
    }
    if ((learning_.model.edge_distributional_bins != 0U &&
         learning_.model.edge_distributional_bins != 16U)) {
        throw std::invalid_argument(
            "learning.model.edge_distributional_bins must be 0 or 16");
    }
    if (learning_.model.edge_distributional_bins == 16U) {
        if (learning_.model.observation != ObservationKind::edge_tree) {
            throw std::invalid_argument(
                "edge_distributional_bins requires edge_tree observations");
        }
        if (learning_.reward.kind != RewardKind::delivery_prob) {
            throw std::invalid_argument(
                "edge_distributional_bins requires learning.reward.kind=delivery_prob");
        }
        if (learning_.model.edge_kl_alpha != 0.0F) {
            throw std::invalid_argument(
                "edge_distributional_bins requires edge_kl_alpha=0");
        }
    }
    if (learning_.sdsrl_overtaking_gate != "none" &&
        learning_.sdsrl_overtaking_gate != "prev_utility") {
        throw std::invalid_argument("invalid sdsrl_overtaking_gate");
    }
    if (learning_.sdsrl_utility_kind != "survival" &&
        learning_.sdsrl_utility_kind != "deadline_hinge" &&
        learning_.sdsrl_utility_kind != "deadline_tail" &&
        learning_.sdsrl_utility_kind != "cvar") {
        throw std::invalid_argument("invalid learning sdsrl_utility_kind");
    }
    if (!std::isfinite(learning_.sdsrl_deadline_s) ||
        learning_.sdsrl_deadline_s < 0.0 ||
        !std::isfinite(learning_.sdsrl_tail_tau_s) ||
        learning_.sdsrl_tail_tau_s <= 0.0 ||
        !std::isfinite(learning_.sdsrl_tail_lambda) ||
        learning_.sdsrl_tail_lambda < 0.0 ||
        !std::isfinite(learning_.sdsrl_cvar_alpha) ||
        learning_.sdsrl_cvar_alpha <= 0.0 ||
        learning_.sdsrl_cvar_alpha > 1.0 ||
        !std::isfinite(learning_.sdsrl_overtaking_weight) ||
        learning_.sdsrl_overtaking_weight < 0.0) {
        throw std::invalid_argument("invalid SDS-RL utility or overtaking configuration");
    }
    if (learning_.edge_recent_hops > 8 || !std::isfinite(learning_.edge_pbrs_weight) ||
        learning_.edge_pbrs_weight < 0 || learning_.edge_pbrs_weight > 10 ||
        ((learning_.edge_recent_hops || learning_.edge_delta_q || learning_.edge_pbrs_weight) &&
         learning_.model.observation != ObservationKind::edge_tree)) {
        throw std::invalid_argument("invalid edge-tree diagnostic settings");
    }
    if (learning_.model.observation == ObservationKind::edge_tree) {
        // The sparse-wakeup fast table may borrow the edge-tree scorer only in
        // frozen evaluation, where no one-step transition is expected.
        const bool routed_by_edge_tree =
            routing_ == RoutingKind::learned ||
            (routing_ == RoutingKind::hybrid_table_dql &&
             learning_.mode == LearningMode::frozen);
        if (!routed_by_edge_tree ||
            (learning_.model.edge_two_hop && config_.control.vis_k != 2) ||
            (learning_.mode == LearningMode::train &&
             config_.granularity != DecisionGranularity::packet)) {
            throw std::invalid_argument("edge_tree requires learned routing, vis_k=2 for B1, and packet training");
        }
    } else if (learning_.edge_aux_weight > 0.0F || learning_.edge_switch_penalty > 0.0F ||
               learning_.edge_switch_detour_weight > 0.0F ||
               learning_.model.edge_horizon_features || learning_.certified_hop_feasibility_mask ||
               learning_.model.edge_use_slack_and_slope ||
               learning_.model.siblings() || learning_.model.edge_prior_gating) {
        throw std::invalid_argument("edge training weights require edge_tree");
    }
    if (routing_ == RoutingKind::residual_bp &&
        learning_.model.policy_mode != PolicyMode::q_greedy) {
        throw std::invalid_argument("residual_bp requires q_greedy policy mode");
    }
    if (routing_ == RoutingKind::primal_cvar &&
        learning_.mode == LearningMode::train &&
        learning_.model.policy_mode != PolicyMode::stochastic_logits) {
        throw std::invalid_argument(
            "primal_cvar training requires stochastic_logits policy mode");
    }

    const auto& gateway = config_.access.shared_gateway;
    const std::size_t resource_count = cells_.size() +
        static_cast<std::size_t>(config_.orbit.satellites) * 5U +
        static_cast<std::size_t>(gateway.has_value());
    resources_.reserve(resource_count);
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        Resource resource;
        resource.kind = ResourceKind::uplink;
        resource.cell = cell;
        resource.buffer_bits = config_.links[1].buffer_bits;
        resources_.push_back(resource);
    }
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        for (std::uint32_t direction = 0; direction < 4; ++direction) {
            Resource resource;
            resource.kind = ResourceKind::isl;
            resource.sat = sat;
            resource.direction = direction;
            resource.buffer_bits = config_.links[0].buffer_bits;
            resources_.push_back(resource);
        }
        Resource resource;
        resource.kind = ResourceKind::downlink;
        resource.sat = sat;
        resource.buffer_bits = config_.links[2].buffer_bits;
        resources_.push_back(resource);
    }
    if (gateway) {
        const LinkConfig& link = gateway->link;
        if (link.rate_model != RateModel::constant || !std::isfinite(link.constant_bps) ||
            link.constant_bps <= 0.0 || link.buffer_bits <= 0 ||
            link.ecn_threshold_bits < 0 || link.ecn_threshold_bits > link.buffer_bits ||
            gateway->destination_cells.empty()) {
            throw std::invalid_argument("invalid constant-rate shared gateway configuration");
        }
        gateway_destination_mask_.resize(cells_.size());
        for (std::uint32_t cell : gateway->destination_cells) {
            if (cell >= cells_.size() || gateway_destination_mask_[cell] != 0) {
                throw std::invalid_argument("shared gateway cells must be unique and in range");
            }
            gateway_destination_mask_[cell] = 1;
        }
        Resource resource;
        resource.kind = ResourceKind::gateway;
        resource.buffer_bits = link.buffer_bits;
        resources_.push_back(resource);
    }
    stats_endpoint_capacity_ = std::max<std::size_t>(
        1U, std::min<std::size_t>(config_.max_pending_events, 262'144U));
    stats_endpoints_.reserve(stats_endpoint_capacity_);

    caches_.reserve(config_.orbit.satellites);
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        caches_.emplace_back(config_.orbit.satellites,
                             checked_u32(cells_.size(), "cell count"),
                             config_.control.enable_ddv);
    }
    flow_slot_by_trace_.resize(trace_.size());
    for (std::size_t trace_index = 0; trace_index < trace_.size(); ++trace_index) {
        const std::uint32_t flow_id = trace_[trace_index].flow_id.value;
        if (flow_slot_by_id_.size() >
            std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("dense flow-slot count exceeds uint32_t");
        }
        const auto [slot, inserted] = flow_slot_by_id_.try_emplace(
            flow_id, static_cast<std::uint32_t>(flow_slot_by_id_.size()));
        (void)inserted;
        flow_slot_by_trace_[trace_index] = slot->second;
    }
    if (flow_slot_by_id_.size() >
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("dense flow-slot count exceeds uint32_t");
    }
    flow_slot_count_ = static_cast<std::uint32_t>(flow_slot_by_id_.size());
    flow_class_.assign(flow_slot_count_, 0);
    flow_steady_emitted_.assign(flow_slot_count_, 0);
    flow_delivered_.assign(flow_slot_count_, 0);
    flow_first_emit_s_.assign(
        flow_slot_count_, std::numeric_limits<double>::infinity());
    flow_last_delivery_s_.assign(
        flow_slot_count_, -std::numeric_limits<double>::infinity());
    first_hop_action_.assign(flow_slot_count_, -1);
    first_hop_seen_.assign(flow_slot_count_, 0);
    flow_ingress_sat_.assign(flow_slot_count_, std::nullopt);

    if (config_.dead_end_crankback_ttl_s != 0.0) {
        dead_end_.emplace(config_.orbit.satellites, config_);
    }
    orbital_cell_anchors_.resize(cells_.size());
    ingress_orbital_delay_.resize(cells_.size());
    for (IngressOrbitalRow& row : ingress_orbital_delay_) {
        row.delay.assign(config_.orbit.satellites, infinity);
    }
    orbital_link_delay_s_.assign(
        config_.orbit.satellites,
        std::array<double, 4>{infinity, infinity, infinity, infinity});
    orbital_positions_.resize(config_.orbit.satellites);
    isl_route_physics_.resize(config_.orbit.satellites);
    orbital_components_.resize(config_.orbit.satellites);
    orbital_component_search_.reserve(config_.orbit.satellites);
    orbital_anchor_elevation_.resize(config_.orbit.satellites);

    if (config_.granularity == DecisionGranularity::flowlet &&
        flow_slot_count_ != 0) {
        const std::size_t satellites = config_.orbit.satellites;
        if (satellites >
            std::numeric_limits<std::size_t>::max() / flow_slot_count_) {
            throw std::length_error("flowlet table size overflow");
        }
        flowlet_entries_.assign(satellites * flow_slot_count_, FlowletEntry{});
        flowlet_wait_head_.assign(flowlet_entries_.size(), 0);
        flowlet_wait_tail_.assign(flowlet_entries_.size(), 0);
    }
    if (config_.control.ddv_local_queue_from_adv) {
        ddv_local_queue_snapshots_.resize(config_.orbit.satellites);
        for (LocalQueues& snapshot : ddv_local_queue_snapshots_) {
            snapshot.time = 0.0;
            snapshot.bits.fill(0);
        }
    }
    if (config_.control.local_telemetry_mode == LocalTelemetryMode::snapshot) {
        local_telemetry_snapshots_.resize(config_.orbit.satellites);
        for (LocalTelemetrySnapshot& snapshot : local_telemetry_snapshots_) {
            snapshot.time = 0.0;
            snapshot.prev_time = -infinity;
            snapshot.waiting_data_bits.fill(0);
            snapshot.waiting_control_bits.fill(0);
            snapshot.prev_total_bits.fill(0);
            snapshot.link_rate_scale.fill(1.0);
            snapshot.link_rate_bps.fill(0.0);
            snapshot.link_propagation_s.fill(infinity);
            snapshot.cell_rate_scale.assign(cells_.size(), 1.0);
            snapshot.cell_rate_bps.assign(cells_.size(), 0.0);
            snapshot.cell_available.assign(cells_.size(), 0);
            snapshot.downlink_waiting_data_bits = 0;
            snapshot.downlink_waiting_control_bits = 0;
            snapshot.access_load = 0.0F;
            snapshot.node_rate_scale = 1.0;
            snapshot.link_available.fill(true);
        }
    }
    snapshot_dispatched_bits_.assign(
        config_.orbit.satellites, std::array<Bits, 4>{});
    causal_queue_prediction_.assign(
        config_.orbit.satellites, CausalQueuePrediction{});
    for (CausalQueuePrediction& prediction : causal_queue_prediction_) {
        prediction.updated_at.fill(0.0);
    }
    if (routing_ == RoutingKind::ddv_selective_escape &&
        config_.routing_params.p04_flow_hysteresis_s > 0.0) {
        p04_flow_cache_.resize(config_.orbit.satellites);
    }
    if (learning_.model.observation == ObservationKind::edge_tree ||
        learning_.model.observation == ObservationKind::flat_edge_slots) {
        const std::size_t satellites = config_.orbit.satellites;
        isl_tx_bits_total_.resize(satellites);
        isl_tx_bits_at_adv_.resize(satellites);
        if (learning_.model.observation == ObservationKind::edge_tree) {
            if (learning_.edge_capacity_price) prices_.resize(4 * satellites);
            if (model.v2()) history_.reserve(packets_.capacity());
            else if (learning_.edge_recent_hops) recent_.reserve(packets_.capacity());
            if (learning_.edge_delta_q) local_queues_.resize(satellites);
            if (config_.granularity == DecisionGranularity::packet && flow_slot_count_ != 0) {
                if (satellites > std::numeric_limits<std::size_t>::max() / flow_slot_count_) {
                    throw std::length_error("edge flow table size overflow");
                }
                edge_packet_flows_.resize(satellites * flow_slot_count_);
            }
            if (learning_.model.distributional() &&
                learning_.sdsrl_overtaking_weight > 0.0 &&
                flow_slot_count_ != 0) {
                flow_dispatch_cache_.resize(satellites);
            }
            if (learning_.mode == LearningMode::train && !learning_.model.edge_terminal) {
                edge_decisions_.reserve(packets_.capacity());
            }
        }
    }
    decision_free_at_.assign(config_.orbit.satellites, 0.0);

    served_mask_words_ = served_mask_word_count();
    source_emitted_.resize(cells_.size());
    source_rejected_.resize(cells_.size());
    source_connected_.resize(cells_.size());
    control_trigger_state_.resize(config_.orbit.satellites);
    last_control_queue_ratio_.resize(config_.orbit.satellites);
    last_control_link_up_.resize(config_.orbit.satellites);
    if (config_.orbit.satellites != 0 &&
        served_mask_words_ >
            std::numeric_limits<std::size_t>::max() / config_.orbit.satellites) {
        throw std::length_error("control snapshot mask storage overflow");
    }
    last_control_served_.assign(
        static_cast<std::size_t>(config_.orbit.satellites) * served_mask_words_, 0);
    if (config_.control.enabled) {
        double generation_period_s = config_.control.interval_s;
        if (config_.control.trigger == ControlTrigger::threshold_voi) {
            generation_period_s = config_.control.min_trigger_interval_s > 0.0
                                      ? config_.control.min_trigger_interval_s
                                      : config_.control.max_heartbeat_s;
        }
        const double waves_d = std::ceil(config_.control.ttl_s /
                                         generation_period_s) + 2.0;
        if (!std::isfinite(waves_d) ||
            waves_d > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::length_error("control generation capacity exceeds uint32_t");
        }
        const std::size_t active_waves = static_cast<std::size_t>(waves_d);
        if (config_.orbit.satellites >
            std::numeric_limits<std::size_t>::max() / active_waves) {
            throw std::length_error("control generation capacity overflow");
        }
        const std::size_t generation_capacity =
            active_waves * config_.orbit.satellites;
        if (generation_capacity >
            std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("control generation slot capacity exceeds uint32_t");
        }
        control_generations_.resize(generation_capacity);
        free_control_generations_.reserve(generation_capacity);
        for (std::size_t i = generation_capacity; i > 0; --i) {
            free_control_generations_.push_back(static_cast<std::uint32_t>(i - 1U));
        }
        if (served_mask_words_ != 0 &&
            generation_capacity >
                std::numeric_limits<std::size_t>::max() / served_mask_words_) {
            throw std::length_error("control cell-mask storage overflow");
        }
        control_cell_arena_.resize(generation_capacity * served_mask_words_, 0);
        if (config_.control.enable_ddv && !cells_.empty()) {
            if (generation_capacity >
                std::numeric_limits<std::size_t>::max() / cells_.size()) {
                throw std::length_error("control D-DV snapshot storage overflow");
            }
            control_ddv_arena_.resize(generation_capacity * cells_.size(), 0.5F);
        }
        const std::uint64_t peers = config_.orbit.satellites - 1U;
        const std::uint64_t radius = std::min<std::uint64_t>(config_.control.vis_k, peers);
        if (topology_.orbit()) {
            // Generated grid and brick links are a subset of Manhattan steps.
            control_edges_per_generation_ = static_cast<std::size_t>(
                std::min(peers, 2U * radius * (radius + 1U)));
        } else {
            // An injected reciprocal graph has at most four first neighbors
            // and at most three new neighbors per subsequent branch.
            std::uint64_t edges = 0;
            std::uint64_t layer = 4;
            for (std::uint64_t depth = 0; depth < radius && edges < peers; ++depth) {
                edges += std::min(peers - edges, layer);
                layer *= 3U;
            }
            control_edges_per_generation_ = static_cast<std::size_t>(edges);
        }
        if (control_edges_per_generation_ != 0 &&
            generation_capacity > control_ref_bit / control_edges_per_generation_) {
            throw std::length_error("control task capacity exceeds packed reference space");
        }
        control_task_capacity_ = generation_capacity * control_edges_per_generation_;
        control_tree_edges_.resize(control_task_capacity_);
        control_tasks_.reserve(control_task_capacity_);
        free_control_tasks_.reserve(control_task_capacity_);
        expiry_service_resources_.reserve(control_edges_per_generation_);
        expiry_task_ids_.reserve(control_edges_per_generation_);
    }

    const std::size_t agents = learning_.model.scope == AgentScope::shared
                                   ? 1U : config_.orbit.satellites;
    decision_width_ = model_observation_width(learning_.model);
    ready_agents_.reserve(agents);
    decision_state_scratch_.reserve(agents);
    for (std::size_t agent = 0; agent < agents; ++agent) {
        decision_state_scratch_.emplace_back(decision_width_, 0.0F);
    }
    visible_cells_at_.assign(config_.orbit.satellites, -infinity);
    visible_cells_snapshot_time_.assign(config_.orbit.satellites, -infinity);
    visible_cells_count_.assign(config_.orbit.satellites, 0);
    if (learning_.mode == LearningMode::train && !learning_.model.edge_terminal) {
        if (packets_.capacity() >
            std::numeric_limits<std::size_t>::max() / decision_width_) {
            throw std::length_error("decision-state storage overflow");
        }
        packet_decision_states_.reserve(packets_.capacity() * decision_width_);
        terminal_state_scratch_.assign(decision_width_, 0.0F);
        settled_transitions_.assign(agents, 0);
        next_ready_at_.assign(agents, learning_.batch_size);
        pending_ready_batches_.assign(agents, 0);
        replay_.reserve(agents);
        for (std::size_t agent = 0; agent < agents; ++agent) {
            replay_.push_back(std::make_unique<ReplayBuffer>(
                learning_.replay_capacity_per_agent, decision_width_,
                std::max<std::size_t>(1, learning_.batch_size),
                learning_.model.edge_kl_alpha > 0.0F,
                learning_.edge_aux_weight > 0.0F,
                learning_.replay_insert_stride, learning_.replay_options(),
                config_.seed + agent, learning_.sdsrl_selector_context()));
            if (learning_.edge_round_replay) replay_.back()->track_packets();
        }
    }
    if (routing_ == RoutingKind::oracle) {
        oracle_links_.resize(config_.orbit.satellites);
        oracle_serving_.resize(config_.orbit.satellites);
        oracle_positions_.resize(config_.orbit.satellites);
        oracle_node_scales_.resize(config_.orbit.satellites);
    }

    refresh_access(0.0, false);
    initialize_pat_states();
    refresh_rates_and_pump(0.0);
    if (config_.control.enable_ddv) {
        initialize_ddv_potentials(0.0);
    }
    for (std::uint32_t id = 0; id < resources_.size(); ++id) {
        refresh_idle_rate(id, 0.0);
    }
    schedule_all_physical_changes();
    schedule_access_tick();

    std::vector<std::uint32_t> arrivals;
    arrivals.reserve(trace_.size());
    for (std::uint32_t i = 0; i < trace_.size(); ++i) {
        const PacketArrival& arrival = trace_[i];
        if (!finite_nonnegative(arrival.emit_time_s) || arrival.bits <= 0 ||
            (corridor_ && arrival.bits > std::numeric_limits<Bits>::max()-256) ||
            arrival.src_cell.value >= cells_.size() ||
            arrival.dst_cell.value >= cells_.size()) {
            throw std::invalid_argument("PacketArrival violates constructor contract");
        }
        if (arrival.emit_time_s <= horizon_) {
            arrivals.push_back(i);
        }
    }
    // The pool limits concurrent packets, while these statistics retain every delivery.
    delivered_delays_.reserve(arrivals.size());
    delivered_queue_.reserve(arrivals.size());
    delivered_propagation_.reserve(arrivals.size());
    delivered_queue_uplink_.reserve(arrivals.size());
    delivered_queue_isl_.reserve(arrivals.size());
    delivered_queue_downlink_.reserve(arrivals.size());
    delivered_serialization_.reserve(arrivals.size());
    delivered_held_.reserve(arrivals.size());
    delivered_proc_wait_.reserve(arrivals.size());
    delivered_stretch_.reserve(arrivals.size());
    proc_waits_.reserve(std::min<std::size_t>(
        arrivals.size(), config_.packet_pool_capacity));
    delivery_order_.reserve(arrivals.size());
    delivery_path_hashes_.reserve(arrivals.size());
    const auto data_in_flight_limit =
        std::min<std::size_t>(arrivals.size(), config_.packet_pool_capacity);
    if (control_task_capacity_ > propagation_refs_.max_size() - data_in_flight_limit) {
        throw std::length_error("in-flight reference capacity overflow");
    }
    propagation_refs_.reserve(data_in_flight_limit + control_task_capacity_);
    held_retry_sats_.reserve(config_.orbit.satellites);
    held_retry_changes_.assign(config_.orbit.satellites, 0);
    held_admission_interest_.assign(config_.orbit.satellites, 0);
    held_retry_work_.reserve(config_.orbit.satellites);
    active_held_sats_.reserve(config_.orbit.satellites);
    held_sat_scratch_.reserve(config_.orbit.satellites);
    affected_resources_.reserve(resource_count);
    affected_mask_.assign(resource_count, 0);
    due_mask_.assign(resource_count, 0);
    due_resource_ids_.reserve(resource_count);
    affected_cells_.reserve(cells_.size());
    affected_control_origins_.reserve(config_.orbit.satellites);

    const auto earlier = [&](std::uint32_t lhs, std::uint32_t rhs) {
        return trace_[lhs].emit_time_s < trace_[rhs].emit_time_s;
    };
    if (!std::is_sorted(arrivals.begin(), arrivals.end(), earlier)) {
        std::stable_sort(arrivals.begin(), arrivals.end(), earlier);
    }
    // Slot IDs follow first appearance in the original trace. Assign sequence
    // numbers in stable emission order using that same one-to-one mapping.
    std::vector<std::uint64_t> flow_next(flow_slot_count_, 0);
    for (std::uint32_t index : arrivals) {
        flow_sequence_[index] = flow_next[flow_slot_by_trace_[index]]++;
    }
    arrival_indices_ = std::move(arrivals);
    schedule_initial_events(arrival_indices_);
}

bool Kernel::Impl::uses_periodic_control() const {
    return routing_ == RoutingKind::brace_control ||
           routing_ == RoutingKind::elb_periodic_control;
}

bool Kernel::Impl::uses_periodic_visited() const {
    return uses_periodic_control() || routing_ == RoutingKind::brace_oracle;
}

double Kernel::Impl::queue_occupancy(const Resource& resource) {
    if (resource.buffer_bits <= 0) {
        return 0.0;
    }
    return static_cast<double>(resource.waiting_data_bits +
                               resource.waiting_control_bits) /
           static_cast<double>(resource.buffer_bits);
}

void Kernel::Impl::integrate_queue(const Resource& resource, Time at) {
    if (!period_tracking_ || resource.kind != ResourceKind::isl) {
        return;
    }
    QueueIntegral& integral =
        period_queues_[resource.sat][resource.direction];
    integral.advance(at, queue_occupancy(resource));
}

void Kernel::Impl::add_queue_wait(Packet& packet, PacketMeta& meta,
                                  Time delta, ResourceKind kind) {
    packet.queue_s += delta;
    switch (kind) {
    case ResourceKind::uplink:
        meta.queue_uplink_s += delta;
        break;
    case ResourceKind::isl:
        meta.queue_isl_s += delta;
        break;
    case ResourceKind::downlink:
    case ResourceKind::gateway:
        meta.queue_downlink_s += delta;
        break;
    }
}

void Kernel::Impl::add_unattributed_wait(Packet& packet, PacketMeta& meta,
                                         Time delta, bool held) {
    packet.queue_s += delta;
    meta.pending_unattributed_s += delta;
    if (held) {
        meta.held_s += delta;
    }
}

void Kernel::Impl::attribute_pending_queue(PacketMeta& meta,
                                           ResourceKind kind) {
    const double delta = meta.pending_unattributed_s;
    meta.pending_unattributed_s = 0.0;
    if (!(delta > 0.0)) {
        return;
    }
    switch (kind) {
    case ResourceKind::uplink:
        meta.queue_uplink_s += delta;
        break;
    case ResourceKind::isl:
        meta.queue_isl_s += delta;
        break;
    case ResourceKind::downlink:
    case ResourceKind::gateway:
        meta.queue_downlink_s += delta;
        break;
    }
}

void Kernel::Impl::close_period_at(Time at) {
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        for (Direction direction : directions) {
            const Resource& resource =
                resources_.at(isl_resource_index(SatId{sat}, direction));
            QueueIntegral& integral =
                period_queues_[sat][index(direction)];
            integral.close(at, queue_occupancy(resource), config_.brace_period_s);
            period_last_mean_[sat][index(direction)] =
                static_cast<float>(integral.mean);
        }
    }
    brace_frozen_slow_weights_cache_.clear();
}

void Kernel::Impl::advance_periods(Time at) {
    if (!period_tracking_) {
        return;
    }
    while (static_cast<double>(period_tick_) * config_.brace_period_s <= at) {
        const Time boundary =
            static_cast<double>(period_tick_) * config_.brace_period_s;
        close_period_at(boundary);
        ++period_tick_;
    }
}

void Kernel::Impl::initialize_destination_anchors() {
    if (config_.orbit.satellites == 0) {
        throw std::logic_error("destination anchor initialization has no satellites");
    }
    cell_destination_anchor_.resize(cells_.size());
    for (std::size_t cell = 0; cell < cells_.size(); ++cell) {
        SatId best{0};
        double best_cos_z = -infinity;
        for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
            const GroundLook look =
                geometry_.ground_look(SatId{sat}, cells_[cell], 0.0);
            if (!std::isfinite(look.cos_z)) {
                throw std::logic_error("static destination anchor candidate is non-finite");
            }
            if (look.cos_z > best_cos_z) {
                best_cos_z = look.cos_z;
                best = SatId{sat};
            }
        }
        cell_destination_anchor_[cell] = best;
    }
}

void Kernel::Impl::validate_inputs(std::span<const GroundPoint> cells) const {
    if (cells.empty()) {
        throw std::invalid_argument("Kernel requires at least one ground cell");
    }
    for (const GroundPoint cell : cells) {
        if (!std::isfinite(cell.lat_deg) || !std::isfinite(cell.lon_deg) ||
            cell.lat_deg < -90.0 || cell.lat_deg > 90.0 ||
            cell.lon_deg < -360.0 || cell.lon_deg > 360.0) {
            throw std::invalid_argument("GroundPoint violates coordinate bounds");
        }
    }
    if (!(config_.duration_s > 0.0) || !std::isfinite(config_.duration_s)) {
        throw std::invalid_argument("Simulation duration must be positive and finite");
    }
    if (!(config_.warmup_s >= 0.0) || !std::isfinite(config_.warmup_s) ||
        !(config_.warmup_s < config_.duration_s)) {
        throw std::invalid_argument("warmup must satisfy 0 <= warmup < duration");
    }
    if (config_.orbit.satellites == 0) {
        throw std::invalid_argument("Orbit must contain at least one satellite");
    }
    if (config_.max_hops == 0) {
        throw std::invalid_argument("max_hops must be positive");
    }
    for (const OutageEvent& outage : outages_) {
        if (outage.kind == OutageKind::isl) {
            if (outage.target_id >= config_.orbit.satellites * 4U) {
                throw std::invalid_argument("ISL outage target out of range");
            }
        } else if (outage.kind == OutageKind::node) {
            if (outage.target_id >= config_.orbit.satellites) {
                throw std::invalid_argument("node outage target out of range");
            }
        } else if (outage.kind == OutageKind::gsl) {
            if (outage.target_id >= cells.size()) {
                throw std::invalid_argument("GSL outage target out of range");
            }
        }
        if (!std::isfinite(outage.t_start) || !std::isfinite(outage.t_end) ||
            outage.t_start < 0.0 || outage.t_end <= outage.t_start ||
            !std::isfinite(outage.rate_scale) || outage.rate_scale < 0.0 ||
            outage.rate_scale > 1.0) {
            throw std::invalid_argument("OutageEvent violates time/scale contract");
        }
    }
}

void Kernel::Impl::schedule_initial_events(const std::vector<std::uint32_t>& arrivals) {
    events_.push_arrivals(trace_, arrivals);
    // Outage start/end boundaries are owned by the legacy frontier so they
    // advance prev_legacy_time_ exactly like v1's global physical calendar.
    if (config_.control.enabled) {
        for (std::uint32_t origin = 0; origin < config_.orbit.satellites; ++origin) {
            if (config_.control.trigger == ControlTrigger::periodic) {
                Event event{};
                event.time_s = 0.0;
                event.resource = origin;
                event.generation = 0;
                event.kind = EventKind::advertise;
                events_.push(event);
            } else {
                schedule_control_trigger(origin, 0.0);
            }
        }
    }
}

void Kernel::Impl::run_until(Time target) {
    if (learning_.edge_round_replay && (!store_ || !round_synced_))
        throw std::logic_error("round requires metadata and a single policy sync");
    require_replay_owner();
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot advance after finalize");
    }
    if (corridor_ && corridor_->is_learned()) {
        throw std::logic_error("corridor policy=learned requires run_until_corridor_epoch()");
    }
    if (std::isnan(target) || target < now_) {
        throw std::invalid_argument("run_until requires non-NaN nondecreasing time");
    }
    advance_loop(std::min(target, horizon_), false);
}

std::span<const SatId> Kernel::Impl::run_until_train_ready() {
    if (learning_.edge_round_replay)
        throw std::logic_error("round collection barrier");
    require_replay_owner();
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot advance after finalize");
    }
    if (corridor_ && corridor_->is_learned()) {
        throw std::logic_error("corridor policy=learned requires run_until_corridor_epoch()");
    }
    if (has_pending_ready()) {
        return prepare_ready_agents();
    }
    advance_loop(horizon_, true);
    return prepare_ready_agents();
}

CorridorEpochBatch Kernel::Impl::run_until_corridor_epoch(bool include_critic) {
    if (!corridor_ || !corridor_->is_learned()) {
        throw std::logic_error("run_until_corridor_epoch requires routing=wide_corridor and policy=learned");
    }
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot advance after finalize");
    }
    if (corridor_->awaiting_actions()) {
        throw std::logic_error("previous corridor epoch actions must be installed before advancing");
    }
    if (now_ >= horizon_) {
        advance_all_services(horizon_, horizon_);
        CorridorEpochBatch done_batch;
        done_batch.done = true;
        if (corridor_->config().actor_v2) {
            done_batch.max_slots = corridor_->config().k + 1;
            init_actor(done_batch, config_.control.corridor_geo_v3);
        }
        done_batch.epoch = corridor_->tick;
        done_batch.time_s = now_;
        if (include_critic) {
            done_batch.critic = take_corridor_critic_snapshot(done_batch.epoch, now_);
        }
        return done_batch;
    }
    advance_loop(horizon_, false, /*stop_corridor_epoch=*/true);
    if (now_ >= horizon_) {
        advance_all_services(horizon_, horizon_);
        CorridorEpochBatch done_batch;
        done_batch.done = true;
        if (corridor_->config().actor_v2) {
            done_batch.max_slots = corridor_->config().k + 1;
            init_actor(done_batch, config_.control.corridor_geo_v3);
        }
        done_batch.epoch = corridor_->tick;
        done_batch.time_s = now_;
        if (include_critic) {
            done_batch.critic = take_corridor_critic_snapshot(done_batch.epoch, now_);
        }
        return done_batch;
    }
    CorridorEpochBatch batch = corridor_->begin_learned_epoch(
        now_, [this](unsigned sat, unsigned dst) {
            return corridor_local(sat, dst, now_);
        });
    if (include_critic) {
        batch.critic = take_corridor_critic_snapshot(batch.epoch, now_);
    }
    return batch;
}

void Kernel::Impl::install_corridor_actions(std::uint64_t epoch,
                                            std::span<const CorridorSelection> actions) {
    if (!corridor_ || !corridor_->is_learned()) {
        throw std::logic_error("install_corridor_actions requires routing=wide_corridor and policy=learned");
    }
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot install corridor actions after finalize");
    }
    corridor_->apply_learned_actions(epoch, actions, now_);
}

CorridorCriticSnapshot Kernel::Impl::take_corridor_critic_snapshot(std::uint64_t epoch, Time at) {
    CorridorCriticSnapshot snap;
    snap.epoch = epoch;
    snap.time_s = at;
    snap.delta_emitted = corridor_epoch_emitted_;
    snap.delta_delivered = corridor_epoch_delivered_;
    snap.delta_isl_drops = corridor_epoch_isl_drops_;
    snap.delta_repair_drops = corridor_->stats.repair_drops - corridor_prev_repair_drops_;
    snap.delta_reordered = corridor_epoch_reordered_;
    snap.delta_switches = corridor_->stats.switches - corridor_prev_switches_;
    snap.delta_delay_sum_s = corridor_epoch_delay_sum_;
    snap.delta_max_delay_s = corridor_epoch_max_delay_;
    snap.delta_steady_emitted = corridor_epoch_steady_emitted_;
    snap.delta_steady_delivered = corridor_epoch_steady_delivered_;
    snap.delta_steady_isl_drops = corridor_epoch_steady_isl_drops_;
    snap.delta_steady_repair_drops = corridor_epoch_steady_repair_drops_;
    snap.delta_steady_access_drops = corridor_epoch_steady_access_drops_;
    snap.delta_steady_reordered = corridor_epoch_steady_reordered_;
    snap.delta_steady_delay_sum_s = corridor_epoch_steady_delay_sum_;
    snap.delta_steady_tail_excess_s = corridor_epoch_steady_tail_excess_;

    corridor_epoch_emitted_ = 0;
    corridor_epoch_delivered_ = 0;
    corridor_epoch_isl_drops_ = 0;
    corridor_epoch_reordered_ = 0;
    corridor_epoch_delay_sum_ = 0.0;
    corridor_epoch_max_delay_ = 0.0;
    corridor_epoch_steady_emitted_ = 0;
    corridor_epoch_steady_delivered_ = 0;
    corridor_epoch_steady_isl_drops_ = 0;
    corridor_epoch_steady_repair_drops_ = 0;
    corridor_epoch_steady_access_drops_ = 0;
    corridor_epoch_steady_reordered_ = 0;
    corridor_epoch_steady_delay_sum_ = 0.0;
    corridor_epoch_steady_tail_excess_ = 0.0;
    corridor_prev_repair_drops_ = corridor_->stats.repair_drops;
    corridor_prev_switches_ = corridor_->stats.switches;

    if (corridor_prev_tx_bits_.size() != resources_.size()) {
        corridor_prev_tx_bits_.assign(resources_.size(), 0.0);
        corridor_prev_cap_bits_.assign(resources_.size(), 0.0);
    }
    const double buf_bits = static_cast<double>(std::max<Bits>(1, config_.links[0].buffer_bits));
    for (std::size_t rid = 0; rid < resources_.size(); ++rid) {
        const auto& r = resources_[rid];
        if (r.kind != ResourceKind::isl) continue;
        const double delta_tx = std::max(0.0, r.transmitted_bit_seconds - corridor_prev_tx_bits_[rid]);
        const double delta_cap = std::max(0.0, r.capacity_bit_seconds - corridor_prev_cap_bits_[rid]);
        corridor_prev_tx_bits_[rid] = r.transmitted_bit_seconds;
        corridor_prev_cap_bits_[rid] = r.capacity_bit_seconds;
        const double util = delta_cap > 1.0 ? std::clamp(delta_tx / delta_cap, 0.0, 1.0)
                                            : (r.current_kind != CurrentKind::none ? 1.0 : 0.0);
        const double q_occ = std::clamp(
            static_cast<double>(r.waiting_data_bits + r.waiting_control_bits) / buf_bits, 0.0, 1.0);
        if (util <= 1e-4 && q_occ <= 1e-4 && r.current_kind == CurrentKind::none) {
            continue;
        }
        const auto peer = topology_.neighbors(SatId{r.sat})[r.direction];
        if (!peer) continue;
        snap.active_edges.push_back(CorridorEdgeSnapshot{
            r.sat,
            peer->value,
            static_cast<float>(util),
            static_cast<float>(q_occ),
            0.0f,
        });
    }
    return snap;
}

Time Kernel::Impl::advance_loop(Time target, bool stop_training, bool stop_corridor_epoch) {
    if (target < now_) {
        throw std::logic_error("advance_loop target moved backward");
    }
    if (corridor_ && corridor_->is_learned()) {
        if (!stop_corridor_epoch) {
            throw std::logic_error("corridor policy=learned requires run_until_corridor_epoch()");
        }
        if (corridor_->awaiting_actions()) {
            throw std::logic_error("previous corridor epoch actions must be installed before advancing");
        }
    }

    while (true) {
        if (held_flush_pending_ &&
            (events_.empty() ||
             events_.peek().time_s > held_flush_time_)) {
            flush_held();
            continue;
        }
        // Complete all equal-time physical/control events before the policy tick.
        // For learned policies, strictly skip decision epochs at or beyond horizon (zero remaining service).
        if (corridor_ &&
            (corridor_->is_learned() ? (corridor_->next_epoch() < horizon_ && corridor_->next_epoch() <= target)
                                     : (corridor_->next_epoch() <= target)) &&
            (events_.empty() || events_.peek().time_s > corridor_->next_epoch())) {
            now_ = corridor_->next_epoch();
            if (corridor_->is_learned()) {
                if (!stop_corridor_epoch) {
                    throw std::logic_error("corridor policy=learned requires run_until_corridor_epoch()");
                }
                advance_periods(now_);
                return now_;
            }
            corridor_->refresh(now_, [this](unsigned sat, unsigned dst) {
                return corridor_local(sat, dst, now_);
            });
            continue;
        }
        if (events_.empty() || events_.peek().time_s > target) {
            advance_all_services(target, target);
            now_ = target;
            break;
        }
        Event event = events_.pop();
        if (!std::isfinite(event.time_s) || event.time_s < now_) {
            throw std::logic_error("EventQueue returned a nonmonotone event");
        }
        if (++events_processed_ > config_.max_processed_events) {
            throw std::runtime_error("maximum processed-event budget exhausted");
        }
        if ((store_ || learning_.model.v2()) && now_ < 4 && event.time_s >= 4) {
            diagnostics_.counts["live_at_4s"] = packets_.live();
            for (const auto& resource : resources_) if (resource.kind == ResourceKind::isl) {
                diagnostics_.counts["isl_waiting_bits_at_4s"] += resource.waiting_data_bits;
                diagnostics_.counts["isl_busy_at_4s"] += resource.current_kind == CurrentKind::data;
            }
            for (const auto& meta : packet_meta_) if (meta.allocated)
                ++diagnostics_.counts["phase_at_4s_" + std::to_string(int(meta.phase))];
        }
        now_ = event.time_s;
        advance_periods(now_);
        process_event(event);
        if (stop_training && has_pending_ready()) {
            break;
        }
    }
    if (now_ >= horizon_) {
        now_ = horizon_;
        advance_all_services(now_, now_);
    }
    return now_;
}

void Kernel::Impl::process_event(const Event& event) {
    switch (event.kind) {
    case EventKind::arrival:
        process_arrival(event.resource);
        break;
    case EventKind::advertise:
        generate_control(event.resource, event.generation);
        break;
    case EventKind::service_end:
        process_service_end(event);
        break;
    case EventKind::propagation_end:
        process_propagation_end(event);
        break;
    case EventKind::control_propagation_end:
        process_control_propagation_end(event);
        break;
    case EventKind::control_expire:
        process_control_expiry(event);
        break;
    case EventKind::decision_done:
        process_decision_done(event);
        break;
    case EventKind::control_trigger:
        process_control_trigger(event);
        break;
    case EventKind::outage_change:
    case EventKind::isl_geometry_change:
    case EventKind::cell_geometry_change:
        process_legacy_boundary(event);
        break;
    case EventKind::geometry_change:
        if (!pat_states_.empty()) {
            process_pat_completion(event.time_s);
        }
        break;
    case EventKind::access_change:
        process_access_change(event.time_s);
        break;
    case EventKind::retry:
        process_all_held(event.time_s);
        break;
    }
}

void Kernel::Impl::process_arrival(std::uint32_t trace_index) {
    if (trace_index >= trace_.size()) {
        throw std::logic_error("arrival event references absent trace row");
    }
    const PacketArrival& arrival = trace_[trace_index];
    Packet packet;
    packet.arrival = arrival;
    packet.flow_sequence = flow_sequence_[trace_index];
    const PacketId packet_id = packets_.acquire(packet);
    if (packet_id.value == packet_meta_.size()) {
        packet_meta_.emplace_back();
        if (learning_.model.observation == ObservationKind::edge_tree) {
            if (learning_.model.v2()) history_.emplace_back();
            else if (learning_.edge_recent_hops) recent_.emplace_back();
            if (learning_.mode == LearningMode::train && !learning_.model.edge_terminal) edge_decisions_.emplace_back();
        }
        if (learning_.mode == LearningMode::train && !learning_.model.edge_terminal) {
            packet_decision_states_.resize(packet_meta_.size() * decision_width_);
        }
    }
    peak_live_packets_ = std::max(peak_live_packets_, packets_.live());
    PacketMeta& meta = packet_meta_[packet_id.value];
    meta = PacketMeta{};
    if (!history_.empty()) history_.at(packet_id.value) = {};
    if (!recent_.empty()) recent_.at(packet_id.value) = {};
    if (!edge_decisions_.empty()) {
        edge_decisions_.at(packet_id.value) = EdgeDecisionRecord{};
    }
    meta.allocated = true;
    // A newly acquired packet is live even before it enters a resource queue;
    // admission failure must therefore be a valid terminal transition.
    meta.phase = PacketPhase::queued;
    meta.trace_index = trace_index;
    if (store_ && learning_.model.edge_terminal) meta.sample = store_->find(trace_index);
    meta.remaining_bits = static_cast<double>(arrival.bits);
    meta.original_bits = static_cast<double>(arrival.bits);
    meta.queued_at = now_;
    meta.path_hash = 0xcbf29ce484222325ULL;
    ++ledger_.emitted_packets;
    ledger_.emitted_bits += arrival.bits;
    if (arrival.emit_time_s >= config_.warmup_s) {
        ++steady_emitted_packets_;
        ++source_emitted_.at(arrival.src_cell.value);
        ++range_emitted_[great_circle_km(ground_point(arrival.src_cell),
                                         ground_point(arrival.dst_cell)) >= 6000.0];
        const std::uint32_t flow_slot = flow_slot_by_trace_.at(trace_index);
        ++flow_steady_emitted_.at(flow_slot);
        flow_first_emit_s_.at(flow_slot) = std::min(
            flow_first_emit_s_.at(flow_slot), arrival.emit_time_s);
    }

    const std::uint32_t resource = uplink_resource_index(arrival.src_cell.value);
    if (!admits(resource, arrival.bits)) {
        if (arrival.emit_time_s >= config_.warmup_s) ++source_rejected_.at(arrival.src_cell.value);
        terminate_packet(packet_id, Fate::access_queue_full, now_);
        return;
    }
    enqueue_data(resource, packet_id, now_, Fate::access_queue_full);
}

std::uint32_t Kernel::Impl::acquire_control_generation() {
    if (free_control_generations_.empty()) {
        throw std::length_error("active control-generation pool exhausted");
    }
    const std::uint32_t id = free_control_generations_.back();
    free_control_generations_.pop_back();
    ControlGeneration& generation = control_generations_.at(id);
    if (control_generation_token_ == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("control generation token space exhausted");
    }
    generation = ControlGeneration{};
    generation.active = true;
    generation.token = ++control_generation_token_;
    generation.tree_offset =
        static_cast<std::size_t>(id) * control_edges_per_generation_;
    generation.cell_offset =
        static_cast<std::size_t>(id) * served_mask_words_;
    generation.ddv_offset =
        config_.control.enable_ddv && !cells_.empty()
            ? static_cast<std::size_t>(id) * cells_.size()
            : 0U;
    generation.edge_count = 0;
    std::fill_n(control_cell_arena_.begin() + generation.cell_offset,
                served_mask_words_, std::uint64_t{0});
    return id;
}

void Kernel::Impl::release_control_generation(std::uint32_t generation_id) {
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active) {
        throw std::logic_error("releasing an inactive control generation");
    }
    if (generation.task_head != 0) {
        throw std::logic_error("releasing a control generation with live tasks");
    }
    generation.active = false;
    generation.advertisement = Advertisement{};
    if (corridor_ && corridor_->returning.erase(generation_id))
        corridor_->free_returns.push_back(generation_id);
    else
        free_control_generations_.push_back(generation_id);
}

void Kernel::Impl::release_control_task(std::uint32_t task_id) {
    ControlTask& task = control_tasks_.at(task_id);
    if (task.phase == ControlTask::Phase::idle) {
        throw std::logic_error("releasing an idle control task");
    }
    if (task.propagation_ref_index !=
        std::numeric_limits<std::uint32_t>::max()) {
        remove_propagation_ref(
            task.propagation_ref_index,
            static_cast<std::uint32_t>(task_id) | control_ref_bit);
    }
    if (task.phase == ControlTask::Phase::queued) {
        Resource& resource = resources_.at(task.resource);
        std::uint32_t previous = 0;
        std::uint32_t current = resource.control_head;
        bool removed = false;
        while (current != 0) {
            const std::uint32_t id = current - 1U;
            ControlTask& candidate = control_tasks_.at(id);
            const std::uint32_t next = candidate.queue_next;
            if (id == task_id) {
                if (previous == 0) {
                    resource.control_head = next;
                } else {
                    control_tasks_.at(previous - 1U).queue_next = next;
                }
                if (resource.control_tail == current) {
                    resource.control_tail = previous;
                }
                integrate_queue(resource, now_);
                resource.waiting_control_bits -= candidate.wire_bits;
                request_held_queue_retry(resource, now_);
                removed = true;
                break;
            }
            previous = current;
            current = next;
        }
        if (!removed) {
            throw std::logic_error("control task absent from its resource queue");
        }
    }
    const std::uint32_t generation_id = task.generation;
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active || generation.task_head == 0) {
        throw std::logic_error("control task has no active generation");
    }
    if (task.generation_previous == 0) {
        if (generation.task_head != task_id + 1U) {
            throw std::logic_error("control task is missing from its generation");
        }
        generation.task_head = task.generation_next;
    } else {
        control_tasks_[task.generation_previous - 1U].generation_next =
            task.generation_next;
    }
    if (task.generation_next != 0) {
        control_tasks_[task.generation_next - 1U].generation_previous =
            task.generation_previous;
    }
    task = ControlTask{};
    free_control_tasks_.push_back(task_id);
    if (generation.task_head == 0) {
        release_control_generation(generation_id);
    }
}

void Kernel::Impl::schedule_next_control_wave(std::uint32_t origin,
                                               std::uint32_t wave) {
    if (wave == std::numeric_limits<std::uint32_t>::max()) {
        return;
    }
    const std::uint32_t next_wave = wave + 1U;
    const double next_time =
        static_cast<double>(next_wave) * config_.control.interval_s;
    if (next_time <= horizon_ + time_epsilon) {
        Event event{};
        event.time_s = std::min(next_time, horizon_);
        event.resource = origin;
        event.generation = next_wave;
        event.kind = EventKind::advertise;
        events_.push(event);
    }
}

double Kernel::Impl::control_queue_ratio(const Resource& resource) const {
    if (resource.buffer_bits == 0) {
        return 0.0;
    }
    validate_waiting_state(resource);
    return static_cast<double>(
               resource.waiting_data_bits + resource.waiting_control_bits) /
           static_cast<double>(resource.buffer_bits);
}

bool Kernel::Impl::control_state_changed(std::uint32_t origin, Time at) const {
    const ControlTriggerState& state = control_trigger_state_.at(origin);
    if (!std::isfinite(state.last_sent_s)) {
        return true;
    }
    for (Direction direction : directions) {
        const Resource& resource = resources_.at(isl_resource_index(SatId{origin}, direction));
        const double ratio = control_queue_ratio(resource);
        if (std::abs(ratio - last_control_queue_ratio_.at(origin).at(index(direction))) >=
            config_.control.queue_delta_ratio) {
            return true;
        }
        const bool up = isl_available(SatId{origin}, direction, at);
        if (up != (last_control_link_up_.at(origin).at(index(direction)) != 0)) {
            return true;
        }
    }
    const std::size_t mask_offset =
        static_cast<std::size_t>(origin) * served_mask_words_;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        const bool served =
            cell_access_.at(cell).has_value() &&
            cell_access_.at(cell)->value == origin;
        const std::size_t word = cell / 64U;
        const std::uint64_t bit = std::uint64_t{1} << (cell % 64U);
        const bool previous =
            (last_control_served_.at(mask_offset + word) & bit) != 0;
        if (served != previous) {
            return true;
        }
    }
    return false;
}

void Kernel::Impl::schedule_control_trigger(std::uint32_t origin,
                                            Time desired_at) {
    if (config_.control.trigger != ControlTrigger::threshold_voi) {
        return;
    }
    ControlTriggerState& state = control_trigger_state_.at(origin);
    const Time event_time = std::max({desired_at, now_, 0.0});
    if (event_time > horizon_ + time_epsilon) {
        return;
    }
    if (state.event_scheduled &&
        state.scheduled_at <= event_time + time_epsilon) {
        return;
    }
    if (state.token == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("control-trigger token space exhausted");
    }
    state.event_scheduled = true;
    state.scheduled_at = event_time;
    ++state.token;
    Event event{};
    event.time_s = event_time;
    event.resource = origin;
    event.generation = state.token;
    event.kind = EventKind::control_trigger;
    events_.push(event);
}

void Kernel::Impl::evaluate_control_trigger(std::uint32_t origin, Time at) {
    if (!config_.control.enabled ||
        config_.control.trigger != ControlTrigger::threshold_voi) {
        return;
    }
    ControlTriggerState& state = control_trigger_state_.at(origin);
    if (state.emitting) {
        return;
    }
    if (!std::isfinite(state.last_sent_s)) {
        schedule_control_trigger(origin, 0.0);
        return;
    }
    if (control_state_changed(origin, at)) {
        state.change_pending = true;
        schedule_control_trigger(
            origin, std::max(at, state.last_sent_s +
                                      config_.control.min_trigger_interval_s));
        return;
    }
    schedule_control_trigger(
        origin, state.last_sent_s + config_.control.max_heartbeat_s);
}

void Kernel::Impl::record_control_snapshot(std::uint32_t origin, Time at) {
    ControlTriggerState& state = control_trigger_state_.at(origin);
    state.last_sent_s = at;
    state.change_pending = false;
    state.emitting = false;
    for (Direction direction : directions) {
        const Resource& resource =
            resources_.at(isl_resource_index(SatId{origin}, direction));
        last_control_queue_ratio_.at(origin).at(index(direction)) =
            control_queue_ratio(resource);
        last_control_link_up_.at(origin).at(index(direction)) =
            isl_available(SatId{origin}, direction, at) ? 1U : 0U;
    }
    const std::size_t mask_offset =
        static_cast<std::size_t>(origin) * served_mask_words_;
    std::fill_n(last_control_served_.begin() + mask_offset,
                served_mask_words_, std::uint64_t{0});
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        if (cell_access_.at(cell).has_value() &&
            cell_access_.at(cell)->value == origin) {
            last_control_served_.at(mask_offset + cell / 64U) |=
                std::uint64_t{1} << (cell % 64U);
        }
    }
    schedule_control_trigger(origin,
                             at + config_.control.max_heartbeat_s);
}

void Kernel::Impl::process_control_trigger(const Event& event) {
    if (event.resource >= control_trigger_state_.size()) {
        throw std::out_of_range("control-trigger satellite out of range");
    }
    ControlTriggerState& state = control_trigger_state_.at(event.resource);
    if (!state.event_scheduled || state.token != event.generation ||
        state.scheduled_at != event.time_s) {
        return;
    }
    state.event_scheduled = false;
    state.scheduled_at = infinity;
    const bool heartbeat_due =
        !std::isfinite(state.last_sent_s) ||
        event.time_s + time_epsilon >=
            state.last_sent_s + config_.control.max_heartbeat_s;
    const bool should_emit = state.change_pending || heartbeat_due;
    state.change_pending = false;
    if (should_emit) {
        generate_control(event.resource, 0);
    } else {
        evaluate_control_trigger(event.resource, event.time_s);
    }
}

void Kernel::Impl::generate_control(std::uint32_t origin, std::uint32_t wave) {
    if (!config_.control.enabled || origin >= config_.orbit.satellites) {
        throw std::logic_error("invalid advertisement event");
    }
    if (config_.control.trigger == ControlTrigger::periodic) {
        schedule_next_control_wave(origin, wave);
    }
    const std::uint32_t generation_id = acquire_control_generation();
    ControlGeneration& generation = control_generations_[generation_id];
    generation.root = origin;
    if (tree_epoch_ == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(tree_seen_.begin(), tree_seen_.end(), 0);
        tree_epoch_ = 0;
    }
    const std::uint32_t tree_epoch = ++tree_epoch_;

    std::size_t queue_begin = 0;
    std::size_t queue_end = 0;
    tree_queue_[queue_end++] = origin;
    tree_seen_[origin] = tree_epoch;
    tree_depth_[origin] = 0;

    while (queue_begin < queue_end) {
        const std::uint32_t sat = tree_queue_[queue_begin++];
        const std::uint32_t depth_now = tree_depth_[sat];
        if (depth_now >= config_.control.vis_k) {
            continue;
        }
        if (corridor_ || config_.control.canonical_peer_order) {
            std::array<std::pair<std::uint32_t, Direction>, 4> ordered{};
            std::size_t ordered_count = 0;
            const Neighbors& peers = topology_.neighbors(SatId{sat});
            for (Direction direction : directions) {
                const auto& neighbor = peers.at(index(direction));
                if (!neighbor || tree_seen_[neighbor->value] == tree_epoch ||
                    !(corridor_ ? geometry_.available_isl_range(
                          SatId{sat}, *neighbor, std::floor(now_*4)/4).has_value()
                                : isl_available(SatId{sat}, direction, now_))) {
                    continue;
                }
                ordered[ordered_count++] = {neighbor->value, direction};
            }
            std::sort(ordered.begin(), ordered.begin() +
                                             static_cast<std::ptrdiff_t>(ordered_count),
                      [](const auto& lhs, const auto& rhs) {
                          return lhs.first != rhs.first
                                     ? lhs.first < rhs.first
                                     : index(lhs.second) < index(rhs.second);
                      });
            for (std::size_t i = 0; i < ordered_count; ++i) {
                const Direction direction = ordered[i].second;
                const auto neighbor =
                    topology_.neighbors(SatId{sat}).at(index(direction));
                if (!neighbor || tree_seen_[neighbor->value] == tree_epoch) {
                    continue;
                }
                if (generation.edge_count >= control_edges_per_generation_) {
                    throw std::logic_error(
                        "control BFS exceeded its generation's tree-edge capacity");
                }
                const std::size_t edge_index =
                    generation.tree_offset + generation.edge_count;
                control_tree_edges_[edge_index] = ControlTreeEdge{
                    sat, neighbor->value, depth_now + 1U,
                    static_cast<std::uint8_t>(index(direction))};
                ++generation.edge_count;
                tree_seen_[neighbor->value] = tree_epoch;
                tree_depth_[neighbor->value] = depth_now + 1U;
                tree_queue_[queue_end++] = neighbor->value;
            }
        } else {
            for (Direction direction : directions) {
                const auto neighbor =
                    topology_.neighbors(SatId{sat}).at(index(direction));
                if (!neighbor || tree_seen_[neighbor->value] == tree_epoch) {
                    continue;
                }
                if (!isl_available(SatId{sat}, direction, now_)) {
                    continue;
                }
                if (generation.edge_count >= control_edges_per_generation_) {
                    throw std::logic_error(
                        "control BFS exceeded its generation's tree-edge capacity");
                }
                const std::size_t edge_index =
                    generation.tree_offset + generation.edge_count;
                control_tree_edges_[edge_index] = ControlTreeEdge{
                    sat, neighbor->value, depth_now + 1U,
                    static_cast<std::uint8_t>(index(direction))};
                ++generation.edge_count;
                tree_seen_[neighbor->value] = tree_epoch;
                tree_depth_[neighbor->value] = depth_now + 1U;
                tree_queue_[queue_end++] = neighbor->value;
            }
        }
    }
    std::sort(
        control_tree_edges_.begin() + generation.tree_offset,
        control_tree_edges_.begin() + generation.tree_offset +
            generation.edge_count,
        [canonical = config_.control.canonical_peer_order](
            const ControlTreeEdge& lhs, const ControlTreeEdge& rhs) {
            if (lhs.from != rhs.from) {
                return lhs.from < rhs.from;
            }
            if (canonical && lhs.to != rhs.to) {
                return lhs.to < rhs.to;
            }
            return lhs.direction < rhs.direction;
        });

    std::uint64_t* served_cells =
        control_cell_arena_.data() + generation.cell_offset;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        const bool served = config_.control.advertise_visible_egress
            ? (outage_scale_node(SatId{origin}, now_) > 0.0 &&
               outage_scale_gsl(cell, now_) > 0.0 &&
               downlink_rate(SatId{origin}, CellId{cell}, now_) > 0.0)
            : (cell_access_[cell] && cell_access_[cell]->value == origin);
        if (served) {
            const std::size_t word = cell / 64U;
            const std::uint8_t bit = static_cast<std::uint8_t>(cell % 64U);
            served_cells[word] |= (std::uint64_t{1} << bit);
        }
    }
    generation.advertisement.origin = SatId{origin};
    generation.advertisement.generated_at = now_;
    generation.advertisement.expires_at = now_ + config_.control.ttl_s;
    const std::array<Bits, 4> origin_queue = queue_snapshot(SatId{origin});
    generation.advertisement.queue_bits = origin_queue;
    if (!local_queues_.empty()) {
        auto& snapshot = local_queues_.at(origin);
        snapshot.time = now_;
        for (auto dir : directions) {
            const auto& link = resources_.at(isl_resource_index(SatId{origin}, dir));
            snapshot.bits[index(dir)] = link.waiting_data_bits + link.waiting_control_bits;
        }
    }
    if (config_.control.ddv_local_queue_from_adv) {
        auto& snapshot = ddv_local_queue_snapshots_.at(origin);
        snapshot.time = now_;
        snapshot.bits = origin_queue;
        if (!local_telemetry_snapshot_active()) {
            reset_causal_queue_prediction(origin, snapshot.bits, snapshot.time);
        }
    }
    if (local_telemetry_snapshot_active()) {
        auto& snapshot = local_telemetry_snapshots_.at(origin);
        snapshot.prev_time = snapshot.time;
        for (Direction direction : directions) {
            const std::size_t dir = index(direction);
            snapshot.prev_total_bits[dir] =
                snapshot.waiting_data_bits[dir] +
                snapshot.waiting_control_bits[dir];
        }
        snapshot.time = now_;
        snapshot.node_rate_scale = outage_scale_node(SatId{origin}, now_);
        snapshot.cell_rate_scale.resize(cells_.size());
        snapshot.cell_rate_bps.assign(cells_.size(), 0.0);
        snapshot.cell_available.assign(cells_.size(), 0);
        for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
            snapshot.cell_rate_scale[cell] = outage_scale_gsl(cell, now_);
            if (snapshot.node_rate_scale > 0.0 &&
                snapshot.cell_rate_scale[cell] > 0.0) {
                const auto [visible, range_km] = geometry_.ground_visible_and_range(
                    SatId{origin}, ground_point(CellId{cell}), now_);
                const double cell_rate =
                    budgets_[2].rate_bps(range_km) * snapshot.node_rate_scale *
                    snapshot.cell_rate_scale[cell];
                if (visible && cell_rate > 0.0) {
                    snapshot.cell_available[cell] = 1U;
                    snapshot.cell_rate_bps[cell] = cell_rate;
                }
            }
        }
        for (Direction direction : directions) {
            const std::size_t dir = index(direction);
            const Resource& link =
                resources_.at(isl_resource_index(SatId{origin}, direction));
            snapshot.waiting_data_bits[dir] = link.waiting_data_bits;
            snapshot.waiting_control_bits[dir] = link.waiting_control_bits;
            snapshot.link_available[dir] =
                isl_available(SatId{origin}, direction, now_);
            const auto neighbor =
                topology_.neighbors(SatId{origin}).at(dir);
            double rate_scale = snapshot.node_rate_scale;
            if (!neighbor) {
                rate_scale = 0.0;
            } else {
                rate_scale *= outage_scale_node(*neighbor, now_);
                rate_scale *= outage_scale_isl(SatId{origin}, direction, now_);
            }
            snapshot.link_rate_scale[dir] =
                rate_scale > 0.0 ? rate_scale : 0.0;
            snapshot.link_rate_bps[dir] = 0.0;
            snapshot.link_propagation_s[dir] = infinity;
            if (neighbor && snapshot.link_available[dir] &&
                snapshot.link_rate_scale[dir] > 0.0) {
                const auto range_km = geometry_.available_isl_range(
                    SatId{origin}, *neighbor, now_);
                if (range_km) {
                    const double rate = budgets_[0].rate_bps(*range_km) *
                                        snapshot.link_rate_scale[dir];
                    if (rate > 0.0 && std::isfinite(rate)) {
                        snapshot.link_rate_bps[dir] = rate;
                        snapshot.link_propagation_s[dir] =
                            *range_km / light_km_per_s;
                    } else {
                        snapshot.link_available[dir] = false;
                    }
                } else {
                    snapshot.link_available[dir] = false;
                }
            }
        }
        {
            const Resource& downlink =
                resources_.at(downlink_resource_index(SatId{origin}));
            snapshot.downlink_waiting_data_bits =
                downlink.waiting_data_bits;
            snapshot.downlink_waiting_control_bits =
                downlink.waiting_control_bits;
        }
        std::array<Bits, 4> telemetry_waiting{};
        for (Direction direction : directions) {
            const std::size_t dir = index(direction);
            telemetry_waiting[dir] = saturated_bits_add(
                snapshot.waiting_data_bits[dir],
                snapshot.waiting_control_bits[dir]);
        }
        reset_causal_queue_prediction(origin, telemetry_waiting,
                                     snapshot.time);
        snapshot.access_load = uplink_load(SatId{origin});
        if (!prices_.empty()) advance_prices(SatId{origin}, now_, true);
        if (held_head_[origin] != 0) {
            request_held_retry(origin, now_, held_routing_changed);
        }
    }
    std::array<double, 4> propagation{};
    std::array<Bits, 4> buffer{};
    generation.advertisement.delay_s = delay_snapshot(
        SatId{origin}, now_, &propagation, &buffer);
    generation.advertisement.propagation_s = propagation;
    generation.advertisement.buffer_bits = buffer;
    generation.advertisement.position_km = satellite_position(SatId{origin}, now_);
    generation.advertisement.access_load = uplink_load(SatId{origin});
    generation.advertisement.serve_cells =
        std::span<const std::uint64_t>(served_cells, served_mask_words_);
    if (uses_periodic_control()) {
        generation.advertisement.has_period_mean_occupancy = true;
        generation.advertisement.period_mean_occupancy = period_last_mean_.at(origin);
    }
    if (ddd_) {
        generation.advertisement.ddd_report = ddd_->snapshot(SatId{origin});
    }
    if (config_.control.enable_ddv && !cells_.empty()) {
        update_ddv_potential(origin);
        float* ddv_dst = control_ddv_arena_.data() + generation.ddv_offset;
        const float* ddv_src =
            ddv_potential_.data() + static_cast<std::size_t>(origin) * cells_.size();
        constexpr float ddv_wire_max = 0.5F;
        constexpr std::uint16_t ddv_wire_max_code = 0xFFFFU;
        constexpr float ddv_wire_step = ddv_wire_max / 65535.0F;
        for (std::size_t cell = 0; cell < cells_.size(); ++cell) {
            const float potential = ddv_src[cell];
            std::uint16_t quantized;
            if (!std::isfinite(potential) || potential > ddv_wire_max) {
                quantized = ddv_wire_max_code;
            } else if (potential <= 0.0F) {
                quantized = 0U;
            } else {
                const long rounded = std::lround(
                    static_cast<double>(potential) /
                    static_cast<double>(ddv_wire_step));
                quantized = static_cast<std::uint16_t>(
                    std::min<long>(rounded, 65535L));
            }
            ddv_dst[cell] = quantized == ddv_wire_max_code
                ? ddv_wire_max
                : static_cast<float>(static_cast<double>(quantized) *
                                     static_cast<double>(ddv_wire_step));
        }
        generation.advertisement.cell_potential =
            std::span<const float>(ddv_dst, cells_.size());
    }
    ++control_.generated;
    if (config_.control.trigger == ControlTrigger::threshold_voi) {
        ControlTriggerState& trigger = control_trigger_state_.at(origin);
        trigger.emitting = true;
        trigger.last_sent_s = now_;
        trigger.change_pending = false;
    }

    enqueue_children(generation_id, SatId{origin}, now_);
    if (config_.control.trigger == ControlTrigger::threshold_voi) {
        record_control_snapshot(origin, now_);
    }
    if (generation.task_head == 0) {
        release_control_generation(generation_id);
        return;
    }
    Event expiry{};
    expiry.time_s = std::nextafter(generation.advertisement.expires_at, infinity);
    expiry.resource = generation_id;
    expiry.generation = generation.token;
    expiry.kind = EventKind::control_expire;
    if (expiry.time_s <= horizon_) {
        events_.push(expiry);
    }
}

void Kernel::Impl::enqueue_children(std::uint32_t generation_id, SatId receiver,
                                    Time at) {
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active) {
        return;
    }
    const auto begin = control_tree_edges_.begin() + generation.tree_offset;
    const auto end = begin + generation.edge_count;
    const auto first = std::lower_bound(
        begin, end, receiver.value,
        [](const ControlTreeEdge& edge, std::uint32_t value) {
            return edge.from < value;
        });
    const auto last = std::upper_bound(
        first, end, receiver.value,
        [](std::uint32_t value, const ControlTreeEdge& edge) {
            return value < edge.from;
        });
    for (auto cursor = first; cursor != last; ++cursor) {
        const ControlTreeEdge& tree_edge = *cursor;
        const Direction selected =
            static_cast<Direction>(tree_edge.direction);
        if (!isl_available(receiver, selected, at)) {
            continue;
        }
        const std::uint32_t resource_id = isl_resource_index(receiver, selected);
        Bits wire_bits = control_task_bits();
        if (ddd_ && tree_edge.depth == 1 &&
            generation.advertisement.ddd_report) {
            const Bits extra = generation.advertisement.ddd_report->wire_bits();
            if (wire_bits > std::numeric_limits<Bits>::max() - extra) {
                throw std::overflow_error("DDD control payload overflow");
            }
            wire_bits += extra;
        }
        queue_control_hop(generation_id, resource_id, tree_edge.to, tree_edge.depth, wire_bits, at);
    }
}

void Kernel::Impl::queue_control_hop(unsigned generation_id, unsigned resource_id,
                                      unsigned to, unsigned depth, Bits wire_bits, Time at) {
    auto& generation = control_generations_.at(generation_id);
    // Reject before acquiring a task. Controls never evict waiting data.
    if (wire_bits > waiting_data_room(resources_[resource_id])) {
        ++control_.dropped;
        return;
    }
    std::uint32_t task_id{};
    if (free_control_tasks_.empty()) {
        if (control_tasks_.size() >= (corridor_ ? control_ref_bit : control_task_capacity_)) {
            throw std::length_error("control task pool exhausted");
        }
        task_id = checked_u32(control_tasks_.size(), "control task count");
        control_tasks_.push_back(ControlTask{});
    } else {
        task_id = free_control_tasks_.back();
        free_control_tasks_.pop_back();
    }
    ControlTask& task = control_tasks_[task_id];
    task = ControlTask{};
    task.generation = generation_id;
    task.destination = to;
    task.depth = depth;
    task.wire_bits = wire_bits;
    task.remaining_bits = static_cast<double>(wire_bits);
    task.queued_at = at;
    task.generation_next = generation.task_head;
    if (generation.task_head != 0) {
        control_tasks_[generation.task_head - 1U].generation_previous = task_id + 1U;
    }
    generation.task_head = task_id + 1U;
    enqueue_control(resource_id, task, at);
}

void Kernel::Impl::send_feedback(const CorridorFeedback& fb, SatId sat, Time at) {
    using H = CorridorPacketState;
    ++control_.generated;
    if (!fb.header.wire[H::hops]) {
        corridor_->receive(fb, sat.value, at);
        return;
    }
    // Feedback generations have no broadcast tree, cell or potential arena.
    auto& free = corridor_->free_returns;
    if (free.empty()) {
        free.push_back(checked_u32(control_generations_.size(), "feedback generation"));
        control_generations_.emplace_back();
    }
    const unsigned id = free.back();
    free.pop_back();
    auto& generation = control_generations_[id];
    generation = {};
    generation.active = true;
    generation.token = ++control_generation_token_;
    generation.advertisement.expires_at = fb.sent + .5;
    corridor_->returning.emplace(id,fb);
    relay_feedback(id,sat,at);
    if (!generation.task_head) {
        release_control_generation(id);
        return;
    }
    const auto expiry = std::nextafter(generation.advertisement.expires_at, infinity);
    if (expiry <= horizon_)
        events_.push(Event{expiry,0,id,0,generation.token,EventKind::control_expire});
}

void Kernel::Impl::relay_feedback(unsigned id, SatId sat, Time at) {
    using H = CorridorPacketState;
    auto& fb = corridor_->returning.at(id);
    auto& cursor = fb.header.wire[H::cursor];
    if (at > fb.sent+.5) { ++control_.expired; return; }
    if (cursor == fb.header.wire[H::hops]) {
        corridor_->receive(fb,sat.value,at);
        return;
    }
    const auto d = fb.header.direction(cursor++);
    if (!isl_available(sat,d,at)) { ++control_.dropped; return; }
    queue_control_hop(id, isl_resource_index(sat,d), topology_.neighbors(sat)[index(d)]->value,
                      cursor, CorridorFeedback::bits, at);
}

Bits Kernel::Impl::control_task_bits() const {
    Bits bits = config_.control.packet_bits;
    if (config_.control.enable_ddv) {
        if (cells_.size() >
            static_cast<std::size_t>(std::numeric_limits<Bits>::max() / 16)) {
            throw std::overflow_error("D-DV control payload overflow");
        }
        const Bits ddv_bits = static_cast<Bits>(cells_.size()) * 16;
        if (bits > std::numeric_limits<Bits>::max() - ddv_bits) {
            throw std::overflow_error("control task bits overflow");
        }
        bits += ddv_bits;
    }
    if (uses_periodic_control()) {
        // Four 32-bit period-mean occupancy values on every control hop.
        constexpr Bits kPeriodicPayloadBits = 4 * 32;
        if (bits > std::numeric_limits<Bits>::max() - kPeriodicPayloadBits) {
            throw std::overflow_error("periodic control payload overflow");
        }
        bits += kPeriodicPayloadBits;
    }
    return bits;
}

void Kernel::Impl::push_recent_sat(PacketMeta& meta, SatId sat) {
    const bool p04_recent =
        routing_ == RoutingKind::ddv_selective_escape &&
        config_.routing_params.p04_revisit_window > 0 &&
        (config_.routing_params.p04_revisit_penalty_s > 0.0 ||
         (config_.routing_params.p04_flow_adaptive_hysteresis &&
          config_.routing_params.p04_flow_hysteresis_s > 0.0));
    if (config_.tabu_history_len == 0 && !p04_recent) {
        return;
    }
    const std::size_t count = meta.recent_sats.size();
    if (meta.recent_count != 0 &&
        meta.recent_sats[meta.recent_count - 1U].value == sat.value) {
        return;
    }
    ++module_activity_[0];
    if (meta.recent_count == count) {
        for (std::size_t i = 1; i < count; ++i) {
            meta.recent_sats[i - 1U] = meta.recent_sats[i];
        }
        meta.recent_sats[count - 1U] = sat;
    } else {
        meta.recent_sats[meta.recent_count++] = sat;
    }
}

void Kernel::Impl::update_isl_queue_slope(Resource& resource, Time at) {
    if (resource.kind != ResourceKind::isl) {
        return;
    }
    const double capacity = resource.buffer_bits > 0
        ? static_cast<double>(resource.buffer_bits)
        : static_cast<double>(learning_.unbounded_queue_norm_bits);
    const double occupancy = capacity > 0.0
        ? static_cast<double>(resource.waiting_data_bits +
                              resource.waiting_control_bits) / capacity
        : 0.0;
    if (!std::isfinite(resource.last_occ_time)) {
        resource.last_occ = occupancy;
        resource.last_occ_time = at;
        resource.occ_slope = 0.0;
        return;
    }
    const double dt = at - resource.last_occ_time;
    if (!(dt > 0.0)) {
        resource.last_occ = occupancy;
        return;
    }
    const double instantaneous =
        (occupancy - resource.last_occ) / std::max(dt, 1.0e-4);
    constexpr double tau_s = 0.005;
    const double decay = std::exp(-dt / tau_s);
    resource.occ_slope = decay * resource.occ_slope +
                         (1.0 - decay) * instantaneous;
    resource.last_occ = occupancy;
    resource.last_occ_time = at;
}

double Kernel::Impl::isl_queue_slope(const Resource& resource, Time at) const {
    if (resource.kind != ResourceKind::isl ||
        !std::isfinite(resource.last_occ_time) ||
        at < resource.last_occ_time) {
        return 0.0;
    }
    constexpr double tau_s = 0.005;
    const double decayed =
        resource.occ_slope * std::exp(-(at - resource.last_occ_time) / tau_s);
    return std::clamp(decayed * 0.01, -1.0, 1.0);
}

void Kernel::Impl::initialize_ddv_potentials(Time at) {
    const std::size_t satellites = config_.orbit.satellites;
    const std::size_t cells = cells_.size();
    ddv_potential_.assign(satellites * cells, 0.5F);
    ddv_geometry_potential_.assign(satellites * cells, 0.5F);
    if (satellites == 0 || cells == 0) {
        return;
    }
    refresh_orbital_links(at);
    constexpr double unreachable_s = 0.5;
    std::vector<double> distance(satellites, infinity);
    std::vector<std::uint8_t> settled(satellites, 0);
    using Item = std::pair<double, std::uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    for (std::uint32_t cell = 0; cell < cells; ++cell) {
        std::fill(distance.begin(), distance.end(), infinity);
        std::fill(settled.begin(), settled.end(), 0);
        while (!queue.empty()) {
            queue.pop();
        }
        std::size_t source_count = 0;
        for (std::uint32_t sat = 0; sat < satellites; ++sat) {
            if (corridor_ ? geometry_.ground_look(SatId{sat}, cells_[cell], at).visible
                          : downlink_rate(SatId{sat}, CellId{cell}, at) > 0.0) {
                distance[sat] = 0.0;
                queue.emplace(0.0, sat);
                ++source_count;
            }
        }
        if (source_count == 0) {
            continue;
        }
        while (!queue.empty()) {
            const auto [cost, sat] = queue.top();
            queue.pop();
            if (settled[sat] != 0) {
                continue;
            }
            settled[sat] = 1;
            const Neighbors& peers = topology_.neighbors(SatId{sat});
            for (Direction direction : directions) {
                const auto& peer = peers[index(direction)];
                if (!peer.has_value()) {
                    continue;
                }
                const double propagation =
                    orbital_link_delay_s_[sat][index(direction)];
                if (!std::isfinite(propagation)) {
                    continue;
                }
                const double candidate = cost + propagation;
                if (candidate < distance[peer->value]) {
                    distance[peer->value] = candidate;
                    queue.emplace(candidate, peer->value);
                }
            }
        }
        for (std::uint32_t sat = 0; sat < satellites; ++sat) {
            const float value = static_cast<float>(
                std::min(distance[sat], unreachable_s));
            ddv_potential_[static_cast<std::size_t>(sat) * cells + cell] = value;
            ddv_geometry_potential_[static_cast<std::size_t>(sat) * cells + cell] =
                value;
        }
    }
}

void Kernel::Impl::update_ddv_potential(std::uint32_t origin) {
    const std::size_t satellites = config_.orbit.satellites;
    const std::size_t cells = cells_.size();
    if (cells == 0 ||
        ddv_potential_.size() != satellites * cells ||
        ddv_geometry_potential_.size() != satellites * cells) {
        return;
    }
    const SatId sat{origin};
    constexpr double unreachable_s = 0.5;
    struct NeighborField {
        std::uint32_t peer{};
        bool usable{};
        double propagation_s{};
        double queue_s{};
        const float* potential{};
    };
    std::array<NeighborField, 4> neighbors{};
    const Neighbors& peers = topology_.neighbors(sat);
    for (Direction direction : directions) {
        NeighborField& field = neighbors[index(direction)];
        const auto& peer = peers[index(direction)];
        if (!peer.has_value() || hard_outage_isl(sat, direction, now_)) {
            continue;
        }
        const double rate = isl_rate(sat, direction, now_);
        const double propagation = isl_propagation(sat, direction, now_);
        if (!(rate > 0.0) || !std::isfinite(propagation)) {
            continue;
        }
        const Resource& resource =
            resources_[isl_resource_index(sat, direction)];
        const double waiting = static_cast<double>(
            resource.waiting_data_bits + resource.waiting_control_bits);
        field.peer = peer->value;
        field.usable = true;
        field.propagation_s = propagation;
        field.queue_s = std::min(config_.control.ddv_tau_max_s, waiting / rate);
        const auto entry = caches_.at(origin).lookup(*peer, now_);
        field.potential =
            entry.has_value() && entry->advertisement.cell_potential.size() == cells
                ? entry->advertisement.cell_potential.data()
                : nullptr;
    }
    for (std::uint32_t cell = 0; cell < cells; ++cell) {
        float raw = static_cast<float>(unreachable_s);
        const bool serves =
            outage_scale_node(sat, now_) > 0.0 &&
            outage_scale_gsl(cell, now_) > 0.0 &&
            downlink_rate(sat, CellId{cell}, now_) > 0.0;
        if (serves) {
            raw = 0.0F;
        } else {
            double best = infinity;
            for (const NeighborField& field : neighbors) {
                if (!field.usable) {
                    continue;
                }
                const double suffix = field.potential != nullptr
                    ? field.potential[cell]
                    : ddv_geometry_potential_[
                          static_cast<std::size_t>(field.peer) * cells + cell];
                best = std::min(best, field.propagation_s +
                                         config_.control.ddv_beta_q *
                                             field.queue_s +
                                         suffix);
            }
            if (std::isfinite(best)) {
                raw = static_cast<float>(std::min(best, unreachable_s));
            }
        }
        float& field = ddv_potential_[static_cast<std::size_t>(origin) * cells + cell];
        if (std::abs(static_cast<double>(raw - field)) > config_.control.ddv_outage_jump_s) {
            field = raw;
        } else {
            field = static_cast<float>(
                (1.0 - config_.control.ddv_eta) * field +
                config_.control.ddv_eta * raw);
        }
    }
}

std::span<const double> Kernel::Impl::outage_aware_delays(
    const RouteView& view) {
    const std::size_t satellites = topology_.size();
    const std::size_t dst = static_cast<std::size_t>(view.dst.value);
    const std::size_t cell_count = std::max<std::size_t>(cells_.size(), dst + 1U);
    if (outage_aware_meta_.size() < cell_count ||
        outage_aware_delay_.size() != cell_count * satellites) {
        outage_aware_meta_.assign(cell_count, OutageAwareRowMeta{});
        outage_aware_delay_.assign(cell_count * satellites, 0.2);
        outage_aware_settled_.resize(satellites);
        outage_aware_sources_.reserve(satellites);
        outage_aware_heap_.reserve(satellites * 4U);
    }

    if (view.now < outage_aware_last_now_) {
        outage_boundary_cursor_ = static_cast<std::size_t>(
            std::upper_bound(outage_boundaries_.begin(), outage_boundaries_.end(),
                             view.now) -
            outage_boundaries_.begin());
        ++outage_aware_epoch_;
    } else {
        while (outage_boundary_cursor_ < outage_boundaries_.size() &&
               outage_boundaries_[outage_boundary_cursor_] <= view.now) {
            ++outage_boundary_cursor_;
            ++outage_aware_epoch_;
        }
    }
    outage_aware_last_now_ = view.now;
    const bool snapshot_active = local_telemetry_snapshot_active();
    const auto node_scale = [&](SatId sat) {
        return snapshot_active
            ? local_telemetry_snapshot(sat).node_rate_scale
            : outage_scale_node(sat, view.now);
    };
    const auto link_usable = [&](SatId from, Direction direction) {
        if (snapshot_active) {
            return local_telemetry_snapshot(from).link_available[index(direction)] &&
                   snapshot_isl_rate_bps(from, direction, view.now) > 0.0;
        }
        return isl_available(from, direction, view.now) &&
               !hard_outage_isl(from, direction, view.now) &&
               isl_rate(from, direction, view.now) > 0.0;
    };
    const auto link_propagation = [&](SatId from, Direction direction) {
        return snapshot_active
            ? snapshot_isl_propagation(from, direction, view.now)
            : isl_propagation(from, direction, view.now);
    };

    const std::uint32_t fallback_sat = view.orbital_destination_sat.has_value()
        ? view.orbital_destination_sat->value
        : std::numeric_limits<std::uint32_t>::max();
    double* const row_ptr = outage_aware_delay_.data() + dst * satellites;
    OutageAwareRowMeta& meta = outage_aware_meta_[dst];
    constexpr double kGeometryRefreshIntervalS = 0.05;
    if (meta.valid &&
        meta.epoch == outage_aware_epoch_ &&
        meta.orbital_snapshot_at == view.orbital_snapshot_at &&
        meta.fallback_sat == fallback_sat &&
        (view.now - meta.computed_at) < kGeometryRefreshIntervalS) {
        return std::span<const double>(row_ptr, satellites);
    }

    std::fill_n(row_ptr, satellites, 0.2);
    outage_aware_sources_.clear();
    for (std::uint32_t sat = 0; sat < satellites; ++sat) {
        if (packet_destination_visible(SatId{sat}, view.dst, view.now)) {
            outage_aware_sources_.push_back(sat);
        }
    }
    if (outage_aware_sources_.empty() && view.orbital_destination_sat.has_value()) {
        outage_aware_sources_.push_back(view.orbital_destination_sat->value);
    }

    using Item = std::pair<double, std::uint32_t>;
    auto min_cmp = [](const Item& lhs, const Item& rhs) {
        return lhs.first > rhs.first ||
               (lhs.first == rhs.first && lhs.second > rhs.second);
    };
    outage_aware_heap_.clear();
    std::fill(outage_aware_settled_.begin(), outage_aware_settled_.end(), 0);
    for (std::uint32_t source : outage_aware_sources_) {
        row_ptr[source] = 0.0;
        outage_aware_heap_.emplace_back(0.0, source);
        std::push_heap(outage_aware_heap_.begin(), outage_aware_heap_.end(), min_cmp);
    }
    while (!outage_aware_heap_.empty()) {
        std::pop_heap(outage_aware_heap_.begin(), outage_aware_heap_.end(), min_cmp);
        const auto [cost, sat] = outage_aware_heap_.back();
        outage_aware_heap_.pop_back();
        if (outage_aware_settled_[sat] != 0) {
            continue;
        }
        outage_aware_settled_[sat] = 1;
        if (node_scale(SatId{sat}) <= 0.0) {
            continue;
        }
        const Neighbors& peers = topology_.neighbors(SatId{sat});
        for (Direction direction : directions) {
            const auto& peer = peers[index(direction)];
            if (!peer.has_value() || node_scale(*peer) <= 0.0) {
                continue;
            }
            // Reverse relaxation checks the incoming directed edge (*peer -> sat).
            std::optional<Direction> incoming_dir;
            const Neighbors& peer_neighbors = topology_.neighbors(*peer);
            for (Direction candidate_dir : directions) {
                if (peer_neighbors[index(candidate_dir)] == SatId{sat}) {
                    incoming_dir = candidate_dir;
                    break;
                }
            }
            if (!incoming_dir.has_value() ||
                !link_usable(*peer, *incoming_dir)) {
                continue;
            }
            const double propagation = link_propagation(*peer, *incoming_dir);
            if (!std::isfinite(propagation)) {
                continue;
            }
            const double candidate = cost + propagation;
            if (candidate < row_ptr[peer->value]) {
                row_ptr[peer->value] = candidate;
                outage_aware_heap_.emplace_back(candidate, peer->value);
                std::push_heap(outage_aware_heap_.begin(), outage_aware_heap_.end(), min_cmp);
            }
        }
    }
    meta = OutageAwareRowMeta{
        outage_aware_epoch_,
        view.now,
        view.orbital_snapshot_at,
        fallback_sat,
        true,
    };
    return std::span<const double>(row_ptr, satellites);
}

void Kernel::Impl::enqueue_control(std::uint32_t resource_id, ControlTask& task,
                                   Time at) {
    Resource& resource = resources_.at(resource_id);
    task.resource = resource_id;
    task.phase = ControlTask::Phase::queued;
    task.queue_next = 0;
    if (resource.control_tail != 0) {
        control_tasks_[resource.control_tail - 1].queue_next =
            checked_u32(&task - control_tasks_.data() + 1U, "control task id");
    } else {
        resource.control_head = checked_u32(&task - control_tasks_.data() + 1U,
                                           "control task id");
    }
    const std::uint32_t task_id = checked_u32(&task - control_tasks_.data() + 1U,
                                              "control task id");
    resource.control_tail = task_id;
    integrate_queue(resource, at);
    resource.waiting_control_bits += task.wire_bits;
    update_isl_queue_slope(resource, at);
    pump_resource(resource_id, at);
}

void Kernel::Impl::enqueue_data(std::uint32_t resource_id, PacketId packet_id,
                                Time at, Fate overflow_fate) {
    Resource& resource = resources_.at(resource_id);
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    const Bits bits = wire_bits(packet_id, resource.kind);
    if (!admits(resource_id, bits)) {
        terminate_packet(packet_id, overflow_fate, at, resource.kind == ResourceKind::gateway);
        return;
    }

    const LinkConfig& link = resource_link_config(resource);
    if (link.drop_policy == DropPolicy::head_drop &&
        resource.buffer_bits > 0) {
        while (bits > waiting_data_room(resource)) {
            if (resource.data_head == 0) {
                throw std::logic_error(
                    "head-drop admission has no queued data to evict");
            }
            const std::uint32_t old_id = resource.data_head - 1U;
            PacketMeta& old_meta = packet_meta_.at(old_id);
            Packet& old_packet = packets_.get(PacketId{old_id});
            resource.data_head = old_meta.queue_next;
            if (resource.data_head == 0) {
                resource.data_tail = 0;
            }
            if (!std::isfinite(old_meta.queued_at) || at < old_meta.queued_at) {
                throw std::logic_error(
                    "head-drop eviction has invalid queue timestamp");
            }
            add_queue_wait(old_packet, old_meta, at - old_meta.queued_at,
                           resource.kind);
            old_meta.queued_at = infinity;
            old_meta.queue_next = 0;
            integrate_queue(resource, at);
            resource.waiting_data_bits -= wire_bits(PacketId{old_id}, resource.kind);
            if (resource.waiting_data_bits < 0) {
                throw std::logic_error("head-drop waiting-bit underflow");
            }
            update_isl_queue_slope(resource, at);
            ++head_drop_evictions_;
            if (resource.kind == ResourceKind::isl) {
                ++isl_head_drop_evictions_;
            }
            head_drop_bits_ += wire_bits(PacketId{old_id}, resource.kind);
            terminate_packet(PacketId{old_id}, overflow_fate, at,
                             resource.kind == ResourceKind::gateway);
        }
    }

    meta.phase = PacketPhase::queued;
    if (corridor_ && (resource.kind == ResourceKind::isl || resource.kind == ResourceKind::downlink)) {
        using H = CorridorPacketState;
        corridor_->admitted(packet_id, packet.arrival, at);
        auto& h = corridor_->packets[packet_id.value];
        if (resource.kind == ResourceKind::downlink && (h.wire[H::flags] & H::probe) &&
            !(h.wire[H::flags] & H::replied)) {
            h.wire[H::flags] |= H::replied;
            send_feedback(CorridorFeedback::reply(topology_,h,at),SatId{resource.sat},at);
        }
    }
    meta.enqueue_ordinal = ++resource.next_enqueue_ordinal;
    meta.resource = resource_id;
    meta.remaining_bits = static_cast<double>(bits);
    attribute_pending_queue(meta, resource.kind);
    meta.queued_at = at;
    meta.service_pause_since = infinity;
    meta.queue_next = 0;
    const std::uint32_t encoded = packet_id.value + 1U;
    if (resource.data_tail != 0) {
        packet_meta_[resource.data_tail - 1U].queue_next = encoded;
    } else {
        resource.data_head = encoded;
    }
    resource.data_tail = encoded;
    integrate_queue(resource, at);
    resource.waiting_data_bits += bits;
    update_isl_queue_slope(resource, at);
    if (resource.kind == ResourceKind::isl) {
        evaluate_control_trigger(resource.sat, at);
    }
    if (link.ecn_threshold_bits > 0 &&
        combined_waiting_at_least(resource, link.ecn_threshold_bits) &&
        !packet.ecn_marked) {
        packet.ecn_marked = true;
        ++ecn_marked_packets_;
        if (packet.arrival.emit_time_s >= config_.warmup_s) {
            ++steady_ecn_marked_packets_;
        }
    }
    pump_resource(resource_id, at);
}

const LinkConfig& Kernel::Impl::resource_link_config(
    const Resource& resource) const {
    switch (resource.kind) {
    case ResourceKind::isl: return config_.links[0];
    case ResourceKind::uplink: return config_.links[1];
    case ResourceKind::downlink: return config_.links[2];
    case ResourceKind::gateway: return config_.access.shared_gateway.value().link;
    }
    throw std::logic_error("unknown resource kind");
}

void Kernel::Impl::validate_waiting_state(const Resource& resource) const {
    if (resource.waiting_data_bits < 0 || resource.waiting_control_bits < 0 ||
        resource.buffer_bits < 0) {
        throw std::logic_error("resource waiting-bit invariant became negative");
    }
    if (resource.buffer_bits == 0) {
        return;
    }
    if (resource.waiting_control_bits > resource.buffer_bits ||
        resource.waiting_data_bits >
            resource.buffer_bits - resource.waiting_control_bits) {
        throw std::logic_error(
            "resource waiting bits exceed its finite buffer invariant");
    }
}

Bits Kernel::Impl::waiting_data_room(const Resource& resource) const {
    validate_waiting_state(resource);
    if (resource.buffer_bits == 0) {
        return std::numeric_limits<Bits>::max();
    }
    return resource.buffer_bits - resource.waiting_control_bits -
           resource.waiting_data_bits;
}

bool Kernel::Impl::combined_waiting_at_least(
    const Resource& resource, Bits threshold) const {
    validate_waiting_state(resource);
    if (threshold <= 0) {
        return false;
    }
    // Avoid forming data + control when either value is near INT64_MAX.
    return resource.waiting_control_bits >= threshold ||
           resource.waiting_data_bits >= threshold - resource.waiting_control_bits;
}

bool Kernel::Impl::admits(std::uint32_t resource_id, Bits bits) const {
    if (bits <= 0) {
        throw std::logic_error("data packet bits must be positive");
    }
    const Resource& resource = resources_.at(resource_id);
    validate_waiting_state(resource);
    if (resource.buffer_bits == 0) {
        return true;
    }
    switch (resource_link_config(resource).drop_policy) {
    case DropPolicy::drop_tail:
        return bits <= waiting_data_room(resource);
    case DropPolicy::head_drop:
        // Even evicting every queued data packet cannot displace control or
        // the packet currently in service.
        return bits <= resource.buffer_bits - resource.waiting_control_bits;
    }
    throw std::logic_error("unknown link drop policy");
}

void Kernel::Impl::pump_resource(std::uint32_t resource_id, Time at) {
    Resource& resource = resources_.at(resource_id);
    const auto release_current = [&]() {
        resource.current_kind = CurrentKind::none;
        resource.current_id = 0;
        resource.active_rate = 0.0;
        resource.active_since = at;
        resource.completion_time = infinity;
        refresh_idle_rate(resource_id, at);
    };
    if (resource.current_kind != CurrentKind::none) {
        const double old_rate = resource.active_rate;
        advance_service(resource, at, at);
        advance_stats_single(resource, at);
        // Check uplink peer handover BEFORE rate checks: even if the old peer
        // is still geometrically visible (positive rate) or the cell is in
        // handover blackout, a switched access peer must immediately terminate
        // the old-peer servicing packet so subsequent queued packets bind to
        // the new access satellite.
        if (resource.kind == ResourceKind::uplink &&
            resource.current_kind == CurrentKind::data) {
            PacketMeta& meta = packet_meta_[resource.current_id];
            if (!meta.service_peer) {
                throw std::logic_error("active uplink has no bound peer");
            }
            const SatId peer = *meta.service_peer;
            const bool switched =
                config_.access.flow_ingress_mode ==
                    FlowIngressMode::single_highest &&
                cell_access_[resource.cell].has_value() &&
                *cell_access_[resource.cell] != peer;
            const bool node_failed = outage_scale_node(peer, at) <= 0.0;
            const bool geometry_invisible =
                !geometry_.ground_look(
                    peer, ground_point(CellId{resource.cell}), at)
                     .visible;
            const bool peer_lost =
                uplink_rate_to(resource.cell, peer, at) <= 0.0 &&
                (node_failed || geometry_invisible);
            if (switched || peer_lost) {
                if (config_.access.flow_ingress_mode ==
                        FlowIngressMode::flow_sticky_geometry &&
                    peer_lost) {
                    const std::uint32_t flow_slot =
                        flow_slot_by_trace_.at(meta.trace_index);
                    if (flow_ingress_sat_.at(flow_slot) == peer) {
                        flow_ingress_sat_.at(flow_slot).reset();
                    }
                }
                const Fate fate =
                    (node_failed || hard_outage_gsl(resource.cell, at))
                        ? Fate::outage_loss_in_flight
                        : Fate::geometry_loss_in_flight;
                const std::uint32_t packet_id = resource.current_id;
                terminate_packet(PacketId{packet_id}, fate, at);
                release_current();
                if (cell_access_[resource.cell].has_value() &&
                    uplink_rate_to(resource.cell,
                                   *cell_access_[resource.cell], at) > 0.0) {
                    pump_resource(resource_id, at);
                }
                return;
            }
        }
        const double new_rate = task_rate(resource, at);
        if (new_rate <= 0.0) {
            switch (resource.kind) {
            case ResourceKind::uplink:
                break;
            case ResourceKind::downlink:
                if (resource.current_kind == CurrentKind::data) {
                    const std::uint32_t packet_id = resource.current_id;
                    const CellId destination =
                        packets_.get(PacketId{packet_id}).arrival.dst_cell;
                    const SatId sat{resource.sat};
                    if (downlink_rate(sat, destination, at) <= 0.0) {
                        const bool node_failed =
                            outage_scale_node(sat, at) <= 0.0;
                        const bool geometry_invisible =
                            !geometry_.ground_look(
                                sat, cells_[destination.value], at).visible;
                        if (node_failed || geometry_invisible) {
                            const Fate fate =
                                (node_failed ||
                                 hard_outage_gsl(destination.value, at))
                                    ? Fate::outage_loss_in_flight
                                    : Fate::geometry_loss_in_flight;
                            terminate_packet(PacketId{packet_id}, fate, at);
                            release_current();
                            purge_dead_downlink_heads(resource, at);
                            if (resource.data_head != 0) {
                                const Packet& next_packet = packets_.get(
                                    PacketId{resource.data_head - 1U});
                                if (downlink_rate(
                                        sat, next_packet.arrival.dst_cell,
                                        at) > 0.0) {
                                    pump_resource(resource_id, at);
                                }
                            }
                            return;
                        }
                    }
                }
                break;
            case ResourceKind::isl: {
                const SatId sat{resource.sat};
                const Direction direction =
                    static_cast<Direction>(resource.direction);
                if (!isl_available(sat, direction, at)) {
                    const auto& neighbor =
                        topology_.neighbors(sat).at(index(direction));
                    const bool node_failed =
                        outage_scale_node(sat, at) <= 0.0 ||
                        (neighbor &&
                         outage_scale_node(*neighbor, at) <= 0.0);
                    const bool geometry_down =
                        !neighbor ||
                        !geometry_.isl_available(sat, *neighbor, at);
                    if (node_failed || geometry_down) {
                        if (resource.current_kind == CurrentKind::data) {
                            const bool hard =
                                node_failed ||
                                (neighbor &&
                                 outage_scale_isl(sat, direction, at) <= 0.0);
                            const Fate fate =
                                hard ? Fate::outage_loss_in_flight
                                     : Fate::geometry_loss_in_flight;
                            const std::uint32_t packet_id = resource.current_id;
                            terminate_packet(PacketId{packet_id}, fate, at);
                        } else if (resource.current_kind ==
                                   CurrentKind::control) {
                            ++control_.dropped;
                            release_control_task(resource.current_id);
                        }
                        release_current();
                        return;
                    }
                }
                break;
            }
            case ResourceKind::gateway:
                break;
            }
        }
        if (old_rate != new_rate) {
            if (resource.current_kind == CurrentKind::data) {
                PacketMeta& meta = packet_meta_[resource.current_id];
                if (new_rate > 0.0) {
                    meta.service_pause_since = infinity;
                } else {
                    meta.service_pause_since = at;
                }
            }
            resource.active_rate = new_rate;
            reschedule_service(resource_id, at);
        }
        return;
    }
    if (resource.kind == ResourceKind::downlink) {
        purge_dead_downlink_heads(resource, at);
    }
    while (resource.current_kind == CurrentKind::none) {
        if (resource.kind == ResourceKind::downlink &&
            outage_scale_node(SatId{resource.sat}, at) <= 0.0) {
            return;
        }
        if (resource.kind == ResourceKind::isl) {
            const SatId sat{resource.sat};
            const Direction dir = static_cast<Direction>(resource.direction);
            if (!isl_pat_locked(sat, dir)) {
                return;
            }
            const auto& neighbor = topology_.neighbors(sat).at(index(dir));
            const bool node_down =
                outage_scale_node(sat, at) <= 0.0 ||
                (neighbor && outage_scale_node(*neighbor, at) <= 0.0);
            const bool geometry_down =
                !neighbor || !geometry_.isl_available(sat, *neighbor, at);
            if (node_down || geometry_down) {
                return;
            }
        }
        if (resource.control_head != 0) {
            const std::uint32_t task_id = resource.control_head - 1U;
            ControlTask& task = control_tasks_.at(task_id);
            const auto& generation = control_generations_.at(task.generation);
            if (task.phase != ControlTask::Phase::queued) {
                throw std::logic_error("control queue contains a non-queued task");
            }
            if (at > generation.advertisement.expires_at) {
                ++control_.expired;
                release_control_task(task_id);
                continue;
            }
            break;
        }
        if (resource.data_head != 0) {
            if (resource.kind == ResourceKind::uplink) {
                if (config_.access.flow_ingress_mode ==
                    FlowIngressMode::single_highest) {
                    if (!cell_access_[resource.cell]) {
                        return;
                    }
                } else {
                    const std::uint32_t packet_id = resource.data_head - 1U;
                    const Packet& head_packet =
                        packets_.get(PacketId{packet_id});
                    const PacketMeta& head_meta = packet_meta_[packet_id];
                    const auto peer = select_flow_ingress_sat(
                        flow_slot_by_trace_.at(head_meta.trace_index),
                        resource.cell, head_packet.arrival.dst_cell,
                        head_packet.arrival.flow_id, at);
                    if (!peer.has_value()) {
                        return;
                    }
                }
            }
            break;
        }
        return;
    }
    start_current(resource, at);
}

void Kernel::Impl::start_current(Resource& resource, Time at) {
    const std::uint32_t resource_id = checked_u32(&resource - resources_.data(),
                                                  "resource id");
    advance_service(resource, at, at);
    advance_stats_single(resource, at);
    if (resource.control_head != 0) {
        const std::uint32_t task_id = resource.control_head - 1U;
        ControlTask& task = control_tasks_[task_id];
        resource.control_head = task.queue_next;
        if (resource.control_head == 0) {
            resource.control_tail = 0;
        }
        integrate_queue(resource, at);
        resource.waiting_control_bits -= task.wire_bits;
        update_isl_queue_slope(resource, at);
        task.phase = ControlTask::Phase::servicing;
        resource.current_kind = CurrentKind::control;
        resource.current_id = task_id;
        resource.active_since = at;
        resource.active_rate = task_rate(resource, at);
        ++service_token_counter_;
        resource.service_token = service_token_counter_;
        ++control_.transmissions;
    } else {
        const std::uint32_t encoded = resource.data_head;
        const std::uint32_t packet_id = encoded - 1U;
        PacketMeta& meta = packet_meta_[packet_id];
        // Only fresh dequeues count. Paused service retains current_id.
        if (meta.enqueue_ordinal <= resource.last_served_ordinal) {
            ++physical_fifo_service_violations_;
        }
        resource.last_served_ordinal = meta.enqueue_ordinal;
        resource.data_head = meta.queue_next;
        if (resource.data_head == 0) {
            resource.data_tail = 0;
        }
        Packet& packet = packets_.get(PacketId{packet_id});
        integrate_queue(resource, at);
        resource.waiting_data_bits -= wire_bits(PacketId{packet_id}, resource.kind);
        update_isl_queue_slope(resource, at);
        if (!std::isfinite(meta.queued_at) || at < meta.queued_at) {
            throw std::logic_error("data service start has invalid queue timestamp");
        }
        if (corridor_ && resource.kind == ResourceKind::isl)
            corridor_->packets[packet_id].mark_wait(at-meta.queued_at);
        add_queue_wait(packet, meta, at - meta.queued_at, resource.kind);
        meta.queued_at = infinity;
        meta.phase = PacketPhase::queued;
        resource.current_kind = CurrentKind::data;
        resource.current_id = packet_id;
        if (resource.kind == ResourceKind::uplink) {
            if (config_.access.flow_ingress_mode ==
                FlowIngressMode::flow_sticky_geometry) {
                const auto peer = select_flow_ingress_sat(
                    flow_slot_by_trace_.at(meta.trace_index),
                    resource.cell, packet.arrival.dst_cell,
                    packet.arrival.flow_id, at);
                if (!peer.has_value()) {
                    throw std::logic_error(
                        "uplink service started without an ingress peer");
                }
                meta.service_peer = peer;
                resource.sat = peer->value;
            } else {
                if (!cell_access_[resource.cell]) {
                    throw std::logic_error(
                        "uplink service started without an access peer");
                }
                meta.service_peer = cell_access_[resource.cell];
                resource.sat = meta.service_peer->value;
            }
        }
        resource.active_since = at;
        resource.active_rate = task_rate(resource, at);
        meta.service_pause_since =
            resource.active_rate > 0.0 ? infinity : at;
        ++service_token_counter_;
        resource.service_token = service_token_counter_;
    }
    if (resource.kind == ResourceKind::isl) {
        evaluate_control_trigger(resource.sat, at);
    }
    reschedule_service(resource_id, at);
    // The waiting buffer is released when service starts. Wake only routes
    // that could use this satellite's newly available queue space.
    request_held_queue_retry(resource, std::max(at, now_));
}

void Kernel::Impl::reschedule_service(std::uint32_t resource_id, Time at) {
    Resource& resource = resources_[resource_id];
    if (resource.current_kind == CurrentKind::none) {
        return;
    }
    double remaining{};
    if (resource.current_kind == CurrentKind::data) {
        remaining = packet_meta_[resource.current_id].remaining_bits;
    } else {
        remaining = control_tasks_[resource.current_id].remaining_bits;
    }
    if (!(resource.active_rate > 0.0)) {
        resource.completion_time = infinity;
        return;
    }
    const double duration = remaining / resource.active_rate;
    resource.completion_time = at + duration;
    Event event{};
    event.time_s = resource.completion_time;
    event.resource = resource_id;
    event.packet = resource.current_id;
    event.generation = static_cast<std::uint32_t>(resource.service_token);
    event.kind = EventKind::service_end;
    if (event.time_s <= horizon_) {
        events_.push(event);
    }
}

void Kernel::Impl::advance_service(Resource& resource, Time at,
                                    Time rate_sample_time) {
    (void)rate_sample_time;
    if (resource.current_kind == CurrentKind::none ||
        at <= resource.active_since) {
        return;
    }
    const Time interval_start = resource.active_since;
    const double elapsed = at - interval_start;
    double consumed;
    if (resource.current_kind == CurrentKind::data) {
        PacketMeta& meta = packet_meta_[resource.current_id];
        Packet& packet = packets_.get(PacketId{resource.current_id});
        if (!(resource.active_rate > 0.0)) {
            if (!std::isfinite(meta.service_pause_since)) {
                meta.service_pause_since = resource.active_since;
            }
            if ((store_ || learning_.model.v2()) && resource.kind == ResourceKind::isl)
                diagnostics_.counts["interrupted_isl_wait_s"] += elapsed;
            add_queue_wait(packet, meta, elapsed, resource.kind);
            meta.service_pause_since = at;
            resource.active_since = at;
            return;
        }
        if (std::isfinite(meta.service_pause_since)) {
            add_queue_wait(packet, meta, at - meta.service_pause_since,
                           resource.kind);
            meta.service_pause_since = infinity;
        }
        const double transmitted = resource.active_rate * elapsed;
        consumed = std::min(meta.remaining_bits, transmitted);
        if (corridor_ && resource.kind == ResourceKind::isl)
            corridor_->stats.header_bits += std::min(consumed, std::max(0.,
                meta.remaining_bits - packets_.get(PacketId{resource.current_id}).arrival.bits));
        meta.remaining_bits -= consumed;
        meta.serialization_s += consumed / resource.active_rate;
        resource.transmitted_bit_seconds += consumed;
    } else {
        const double transmitted = resource.active_rate * elapsed;
        ControlTask& task = control_tasks_[resource.current_id];
        consumed = std::min(task.remaining_bits, transmitted);
        task.remaining_bits -= consumed;
        if (corridor_ && corridor_->returning.contains(task.generation))
            corridor_->stats.feedback_bits += consumed;
        resource.transmitted_bit_seconds += consumed;
        const Time steady_start = std::max(interval_start, config_.warmup_s);
        const double steady_elapsed = std::max(0.0, at - steady_start);
        if (steady_elapsed > 0.0) {
            steady_control_bits_transmitted_ +=
                consumed * std::min(1.0, steady_elapsed / elapsed);
        }
    }
    if (resource.kind == ResourceKind::isl && at > config_.warmup_s) {
        const double warmup_elapsed = std::max(0.0, config_.warmup_s - interval_start);
        const double warmup_bits = std::min(consumed, resource.active_rate * warmup_elapsed);
        resource.steady_transmitted_bits += consumed - warmup_bits;
    }
    resource.active_since = at;
}

void Kernel::Impl::advance_all_services(Time at, Time rate_sample_time) {
    advance_stats_all(at, rate_sample_time < at);
    for (Resource& resource : resources_) {
        advance_service(resource, at, at);
    }
}

double Kernel::Impl::deferred_stats_rate(const Resource& resource) const {
    if (resource.current_kind != CurrentKind::none) {
        return std::max(0.0, resource.active_rate);
    }
    if (resource.idle_rate_valid) {
        return resource.idle_rate;
    }
    return available_rate(resource, resource.capacity_accounted_since);
}

void Kernel::Impl::append_stats_endpoint(Time at) {
    if (stats_endpoints_.size() >= stats_endpoint_capacity_) {
        // Roll the queued endpoint slab without inventing a terminal rate for
        // the caller's new timestamp.  Consume only endpoints that were
        // already accepted, using each resource's deferred base rate.  The
        // caller will append and settle the fresh endpoint with its own
        // boundary semantics below.
        const Time last_queued = stats_endpoints_.back();
        for (Resource& resource : resources_) {
            const double rate = deferred_stats_rate(resource);
            settle_deferred_stats(resource, last_queued, rate, rate);
        }
        stats_endpoints_.clear();
        for (Resource& resource : resources_) {
            resource.stats_endpoint_cursor = 0;
        }
    }
    // Equal timestamps describe one boundary.  Reuse the existing endpoint so
    // repeated local/global hooks cannot create zero-width duplicate splits.
    if (stats_endpoints_.empty() || at > stats_endpoints_.back()) {
        stats_endpoints_.push_back(at);
    }
}

void Kernel::Impl::settle_deferred_stats(Resource& resource, Time at,
                                         double base_rate, double terminal_rate) {
    const auto account_interval = [&](Time end, double rate) {
        const Time start = resource.capacity_accounted_since;
        resource.capacity_bit_seconds += rate * (end - start);
        if (resource.kind == ResourceKind::isl && end > config_.warmup_s) {
            resource.steady_capacity_bits += rate * (end - std::max(start, config_.warmup_s));
        }
        resource.capacity_accounted_since = end;
    };
    while (resource.stats_endpoint_cursor < stats_endpoints_.size()) {
        const Time endpoint = stats_endpoints_[resource.stats_endpoint_cursor];
        if (endpoint > at) {
            break;
        }
        if (endpoint > resource.capacity_accounted_since) {
            const double rate = endpoint == at ? terminal_rate : base_rate;
            account_interval(endpoint, rate);
        }
        ++resource.stats_endpoint_cursor;
    }
    if (at > resource.capacity_accounted_since) {
        account_interval(at, terminal_rate);
    }
}

void Kernel::Impl::settle_all_stats(Time at, bool at_boundary) {
    const Time before = at > 0.0 ? std::nextafter(at, -infinity) : at;
    for (std::uint32_t index = 0; index < resources_.size(); ++index) {
        Resource& resource = resources_[index];
        const double base_rate = deferred_stats_rate(resource);
        double terminal_rate{};
        if (resource.current_kind != CurrentKind::none) {
            terminal_rate = std::max(0.0, resource.active_rate);
        } else if (!at_boundary) {
            terminal_rate = available_rate(resource, at);
        } else if (affected_mask_[index] != 0 || due_mask_[index] != 0) {
            terminal_rate = available_rate(resource, before);
        } else {
            terminal_rate = resource.idle_rate;
        }
        settle_deferred_stats(resource, at, base_rate, terminal_rate);
    }
}

void Kernel::Impl::advance_stats_all(Time at, bool at_boundary) {
    append_stats_endpoint(at);
    settle_all_stats(at, at_boundary);
    stats_endpoints_.clear();
    for (Resource& resource : resources_) {
        resource.stats_endpoint_cursor = 0;
    }
}

void Kernel::Impl::advance_stats_single(Resource& resource, Time at) {
    const double terminal_rate = resource.current_kind == CurrentKind::none
                                     ? available_rate(resource, at)
                                     : std::max(0.0, resource.active_rate);
    settle_deferred_stats(resource, at, deferred_stats_rate(resource),
                          terminal_rate);
}

void Kernel::Impl::refresh_idle_rate(std::uint32_t resource_id, Time at) {
    Resource& resource = resources_.at(resource_id);
    if (resource.current_kind == CurrentKind::none) {
        resource.idle_rate = available_rate(resource, at);
        resource.idle_rate_valid = true;
    }
}

void Kernel::Impl::process_service_end(const Event& event) {
    Resource& resource = resources_.at(event.resource);
    if (resource.current_kind == CurrentKind::none ||
        event.packet != resource.current_id ||
        event.generation != resource.service_token ||
        resource.completion_time != event.time_s) {
        return;
    }
    finish_service(event.resource, event.time_s);
}

void Kernel::Impl::finish_service(std::uint32_t resource_id, Time at) {
    Resource& resource = resources_[resource_id];
    advance_service(resource, at, at);
    advance_stats_single(resource, at);
    if (resource.kind == ResourceKind::gateway) {
        if (resource.current_kind != CurrentKind::data) {
            throw std::logic_error("gateway service requires a data packet");
        }
        terminate_packet(PacketId{resource.current_id}, Fate::delivered, at);
    } else if (resource.current_kind == CurrentKind::data) {
        const std::uint32_t packet_id = resource.current_id;
        PacketMeta& meta = packet_meta_[packet_id];
        if (resource.kind == ResourceKind::isl && !isl_tx_bits_total_.empty()) {
            // Count complete data transmissions, including packets subsequently
            // lost in propagation. Control traffic has its own queue feature.
            isl_tx_bits_total_[resource.sat][resource.direction] +=
                wire_bits(PacketId{packet_id}, resource.kind);
        }
        meta.remaining_bits = 0.0;
        meta.phase = PacketPhase::propagating;
        meta.resource = resource_id;
        meta.propagation_started_at = at;
        meta.propagation_token =
            checked_u32(++propagation_token_counter_, "propagation token");
        if (ddd_) {
            ddd_->depart(PacketId{packet_id});
        }
        append_propagation_ref(false, packet_id, meta.propagation_ref_index);
        const double propagation = task_propagation(resource, at);
        Event event{};
        event.time_s = at + propagation;
        event.resource = resource_id;
        event.packet = packet_id;
        event.generation = static_cast<std::uint32_t>(meta.propagation_token);
        event.kind = EventKind::propagation_end;
        if (event.time_s <= horizon_) {
            events_.push(event);
        }
    } else if (resource.current_kind == CurrentKind::control) {
        const std::uint32_t task_id = resource.current_id;
        ControlTask& task = control_tasks_[task_id];
        task.phase = ControlTask::Phase::propagating;
        task.propagation_token =
            checked_u32(++propagation_token_counter_, "propagation token");
        append_propagation_ref(true, task_id, task.propagation_ref_index);
        const double propagation = task_propagation(resource, at);
        const double extra_aoi_lag =
            (config_.control.extra_aoi_lag_per_hop || task.depth == 1U)
                ? config_.control.extra_aoi_lag_s
                : 0.0;
        Event event{};
        event.time_s = at + propagation + extra_aoi_lag;
        event.resource = resource_id;
        event.packet = task_id;
        event.generation = static_cast<std::uint32_t>(task.propagation_token);
        event.kind = EventKind::control_propagation_end;
        if (event.time_s <= horizon_) {
            events_.push(event);
        }
    }
    resource.current_kind = CurrentKind::none;
    resource.current_id = 0;
    resource.active_rate = 0.0;
    resource.active_since = at;
    resource.completion_time = infinity;
    refresh_idle_rate(resource_id, at);
    pump_resource(resource_id, at);
}

void Kernel::Impl::append_propagation_ref(bool is_control, std::uint32_t id,
                                            std::uint32_t& index_field) {
    if (index_field != std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("propagation reference inserted twice");
    }
    if (id & control_ref_bit) {
        throw std::length_error("propagation reference id exceeds packed range");
    }
    if (propagation_refs_.size() >=
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("propagation reference capacity exhausted");
    }
    index_field = static_cast<std::uint32_t>(propagation_refs_.size());
    propagation_refs_.push_back(id | (is_control ? control_ref_bit : 0U));
}

void Kernel::Impl::remove_propagation_ref(std::uint32_t& index_field,
                                          std::uint32_t expected_ref) {
    if (index_field == std::numeric_limits<std::uint32_t>::max()) {
        return;
    }
    if (index_field >= propagation_refs_.size() ||
        propagation_refs_[index_field] != expected_ref) {
        throw std::logic_error("propagation reference index invariant failed");
    }
    const std::uint32_t last = propagation_refs_.back();
    propagation_refs_[index_field] = last;
    propagation_refs_.pop_back();
    if (index_field < propagation_refs_.size()) {
        const std::uint32_t last_id = last & ~control_ref_bit;
        if ((last & control_ref_bit) != 0) {
            control_tasks_.at(last_id).propagation_ref_index = index_field;
        } else {
            packet_meta_.at(last_id).propagation_ref_index = index_field;
        }
    }
    index_field = std::numeric_limits<std::uint32_t>::max();
}

std::optional<Fate> Kernel::Impl::loss_fate_for_resource(
    const Resource& resource, PacketId packet, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink: {
        const auto& meta = packet_meta_.at(packet.value);
        if (!meta.service_peer) {
            throw std::logic_error("uplink propagation has no bound endpoint");
        }
        if (uplink_rate_to(resource.cell, *meta.service_peer, at) > 0.0) {
            return std::nullopt;
        }
        const bool hard =
            outage_scale_node(*meta.service_peer, at) <= 0.0 ||
            hard_outage_gsl(resource.cell, at);
        return hard ? Fate::outage_loss_in_flight
                    : Fate::geometry_loss_in_flight;
    }
    case ResourceKind::downlink: {
        const CellId destination = packets_.get(packet).arrival.dst_cell;
        if (downlink_rate(SatId{resource.sat}, destination, at) > 0.0) {
            return std::nullopt;
        }
        const bool hard = outage_scale_node(SatId{resource.sat}, at) <= 0.0 ||
                          hard_outage_gsl(destination.value, at);
        return hard ? Fate::outage_loss_in_flight
                    : Fate::geometry_loss_in_flight;
    }
    case ResourceKind::isl: {
        const auto direction = static_cast<Direction>(resource.direction);
        if (isl_available(SatId{resource.sat}, direction, at)) {
            return std::nullopt;
        }
        const bool hard =
            hard_outage_isl(SatId{resource.sat}, direction, at);
        return hard ? Fate::outage_loss_in_flight
                    : Fate::geometry_loss_in_flight;
    }
    case ResourceKind::gateway:
        throw std::logic_error("gateway has no propagation phase");
    }
    throw std::logic_error("unknown resource kind");
}

void Kernel::Impl::cancel_lost_in_flight(Time at) {
    for (std::size_t cursor = propagation_refs_.size(); cursor > 0; --cursor) {
        const std::uint32_t packed = propagation_refs_[cursor - 1U];
        const std::uint32_t id = packed & ~control_ref_bit;
        if ((packed & control_ref_bit) != 0) {
            ControlTask& task = control_tasks_.at(id);
            if (task.phase != ControlTask::Phase::propagating) {
                continue;
            }
            const Resource& resource = resources_.at(task.resource);
            if (!control_path_available(resource, at)) {
                ++control_.dropped;
                release_control_task(id);
            }
            continue;
        }
        PacketMeta& meta = packet_meta_.at(id);
        if (!meta.allocated || meta.phase != PacketPhase::propagating) {
            continue;
        }
        const Resource& resource = resources_.at(meta.resource);
        const auto fate = loss_fate_for_resource(resource, PacketId{id}, at);
        if (fate) {
            if (!std::isfinite(meta.propagation_started_at) ||
                at < meta.propagation_started_at) {
                throw std::logic_error("invalid partial propagation interval");
            }
            packets_.get(PacketId{id}).propagation_s +=
                at - meta.propagation_started_at;
            meta.propagation_started_at = infinity;
            terminate_packet(PacketId{id}, *fate, at);
        }
    }
}

void Kernel::Impl::add_affected_resource(std::uint32_t resource_id) {
    if (resource_id >= resources_.size()) {
        throw std::out_of_range("affected resource id out of range");
    }
    if (affected_mask_[resource_id] == 0) {
        affected_mask_[resource_id] = 1;
        affected_resources_.push_back(resource_id);
    }
}

void Kernel::Impl::clear_affected() {
    for (std::uint32_t resource_id : affected_resources_) {
        affected_mask_[resource_id] = 0;
    }
    affected_resources_.clear();
}

void Kernel::Impl::collect_group_resources(
    std::uint32_t group, std::vector<std::uint8_t>& mask,
    std::vector<std::uint32_t>& ids) {
    auto add = [&](std::uint32_t id) {
        if (mask[id] == 0) {
            mask[id] = 1;
            ids.push_back(id);
        }
    };
    if (group < cell_group_base()) {
        const std::uint32_t sat_index = group / 4U;
        const Direction direction = static_cast<Direction>(group % 4U);
        add(isl_resource_index(SatId{sat_index}, direction));
        const auto peer =
            topology_.neighbors(SatId{sat_index}).at(index(direction));
        if (peer) {
            add(isl_resource_index(*peer, opposite(direction)));
        }
    } else if (group < outage_group_base()) {
        const std::uint32_t cell = group - cell_group_base();
        add(uplink_resource_index(cell));
        for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
            add(downlink_resource_index(SatId{sat}));
        }
    }
    // Outage groups are handled by the outage path; do not widen them here.
}

void Kernel::Impl::clear_due() {
    for (std::uint32_t id : due_resource_ids_) {
        due_mask_[id] = 0;
    }
    due_resource_ids_.clear();
}

void Kernel::Impl::advance_affected_services(Time at) {
    append_stats_endpoint(at);
    const Time before = at > 0.0 ? std::nextafter(at, -infinity) : at;
    for (std::uint32_t resource_id : affected_resources_) {
        Resource& resource = resources_.at(resource_id);
        const double terminal_rate =
            resource.current_kind == CurrentKind::none
                ? available_rate(resource, before)
                : std::max(0.0, resource.active_rate);
        settle_deferred_stats(resource, at, deferred_stats_rate(resource),
                              terminal_rate);
    }
    for (std::uint32_t resource_id : due_resource_ids_) {
        Resource& resource = resources_.at(resource_id);
        const double terminal_rate =
            resource.current_kind == CurrentKind::none
                ? available_rate(resource, before)
                : std::max(0.0, resource.active_rate);
        settle_deferred_stats(resource, at, deferred_stats_rate(resource),
                              terminal_rate);
    }
    for (std::uint32_t resource_id : affected_resources_) {
        advance_service(resources_.at(resource_id), at, at);
    }
    for (std::uint32_t resource_id : affected_resources_) {
        refresh_idle_rate(resource_id, at);
    }
    for (std::uint32_t resource_id : due_resource_ids_) {
        refresh_idle_rate(resource_id, at);
    }
}

void Kernel::Impl::cancel_lost_in_flight_affected(Time at) {
    for (std::size_t cursor = propagation_refs_.size(); cursor > 0; --cursor) {
        const std::uint32_t packed = propagation_refs_[cursor - 1U];
        const std::uint32_t id = packed & ~control_ref_bit;
        const bool is_control = (packed & control_ref_bit) != 0;
        const std::uint32_t resource_id =
            is_control ? control_tasks_.at(id).resource : packet_meta_.at(id).resource;
        if (resource_id >= affected_mask_.size()) {
            throw std::logic_error("affected propagation resource id out of range");
        }
        if (affected_mask_[resource_id] == 0) {
            continue;
        }
        if (is_control) {
            ControlTask& task = control_tasks_.at(id);
            if (task.phase == ControlTask::Phase::propagating &&
                !control_path_available(resources_.at(resource_id), at)) {
                ++control_.dropped;
                release_control_task(id);
            }
            continue;
        }
        PacketMeta& meta = packet_meta_.at(id);
        if (!meta.allocated || meta.phase != PacketPhase::propagating) {
            continue;
        }
        const auto fate = loss_fate_for_resource(
            resources_.at(resource_id), PacketId{id}, at);
        if (fate) {
            if (!std::isfinite(meta.propagation_started_at) ||
                at < meta.propagation_started_at) {
                throw std::logic_error("invalid partial propagation interval");
            }
            packets_.get(PacketId{id}).propagation_s +=
                at - meta.propagation_started_at;
            meta.propagation_started_at = infinity;
            terminate_packet(PacketId{id}, *fate, at);
        }
    }
}

void Kernel::Impl::pump_affected_resources(Time at) {
    for (std::uint32_t resource_id : affected_resources_) {
        if (corridor_) detach_failed_waiters(resources_[resource_id], at);
        pump_resource(resource_id, at);
    }
}

void Kernel::Impl::register_held_sat(std::uint32_t sat) {
    const auto found = std::lower_bound(active_held_sats_.begin(),
                                        active_held_sats_.end(), sat);
    if (found == active_held_sats_.end() || *found != sat) {
        active_held_sats_.insert(found, sat);
    }
}

void Kernel::Impl::unregister_held_sat_if_empty(std::uint32_t sat) {
    if (held_head_[sat] != 0) {
        return;
    }
    const auto found = std::lower_bound(active_held_sats_.begin(),
                                        active_held_sats_.end(), sat);
    if (found != active_held_sats_.end() && *found == sat) {
        active_held_sats_.erase(found);
    }
}

void Kernel::Impl::process_held_at_sat(std::uint32_t sat, Time at, std::uint8_t changed) {
    HeldRouteRetries retries;
    // These policies only consume flow identity or RNG when returning a hop.
    // Stateful selectors and plugins still run on every retry.
    const bool memoizable = !plugin_ &&
        (routing_ == RoutingKind::elb || routing_ == RoutingKind::shortest_hop ||
         routing_ == RoutingKind::shortest_delay || routing_ == RoutingKind::composite_spf ||
         routing_ == RoutingKind::dbpr);
    HeldRouteRetries* memo = memoizable ? &retries : nullptr;
    std::uint32_t encoded = held_head_[sat];
    held_head_[sat] = 0;
    held_tail_[sat] = 0;
    held_admission_interest_[sat] = 0;
    std::uint32_t retained_head = 0;
    std::uint32_t retained_tail = 0;
    while (encoded != 0) {
        const PacketId packet_id{encoded - 1U};
        PacketMeta& meta = packet_meta_[packet_id.value];
        const auto next = meta.queue_next;
        meta.queue_next = 0;
        const auto ports = static_cast<std::uint8_t>(meta.held_admission_ports & changed);
        if ((changed & held_routing_changed) != 0 ||
            (ports != 0 && held_admission_ready(SatId{sat}, packets_.get(packet_id).arrival.bits, ports))) {
            route_packet(packet_id, SatId{sat}, at, memo);
        } else {
            if (retained_tail != 0) {
                packet_meta_[retained_tail - 1U].queue_next = encoded;
            } else {
                retained_head = encoded;
            }
            retained_tail = encoded;
            held_admission_interest_[sat] |= meta.held_admission_ports;
        }
        encoded = next;
    }
    if (retained_head != 0) {
        if (held_tail_[sat] != 0) {
            packet_meta_[held_tail_[sat] - 1U].queue_next = retained_head;
        } else {
            held_head_[sat] = retained_head;
        }
        held_tail_[sat] = retained_tail;
    }
    unregister_held_sat_if_empty(sat);
}

void Kernel::Impl::process_propagation_end(const Event& event) {
    PacketMeta& meta = packet_meta_.at(event.packet);
    // A loss can retire the packet before its scheduled arrival.
    if (meta.phase != PacketPhase::propagating ||
        meta.propagation_token != event.generation ||
        meta.resource != event.resource) {
        return;
    }
    const Resource& resource = resources_.at(event.resource);
    remove_propagation_ref(meta.propagation_ref_index, event.packet);
    if (!std::isfinite(meta.propagation_started_at) ||
        event.time_s < meta.propagation_started_at) {
        throw std::logic_error("invalid propagation interval");
    }
    const PacketId packet_id{event.packet};
    Packet& packet = packets_.get(packet_id);
    packet.propagation_s += event.time_s - meta.propagation_started_at;
    meta.propagation_started_at = infinity;

    const auto loss = loss_fate_for_resource(resource, packet_id, event.time_s);
    if (resource.kind == ResourceKind::downlink) {
        if (!loss && !gateway_destination_mask_.empty() &&
            gateway_destination_mask_[packet.arrival.dst_cell.value] != 0) {
            const auto gateway = checked_u32(resources_.size() - 1U, "gateway resource");
            enqueue_data(gateway, packet_id, event.time_s, Fate::access_queue_full);
        } else {
            terminate_packet(packet_id, loss.value_or(Fate::delivered), event.time_s);
        }
        pump_resource(event.resource, event.time_s);
    } else if (loss) {
        terminate_packet(packet_id, *loss, event.time_s);
    } else if (resource.kind == ResourceKind::uplink) {
        if (packet.arrival.emit_time_s >= config_.warmup_s)
            ++source_connected_.at(packet.arrival.src_cell.value);
        route_arriving_packet(packet_id, meta.service_peer.value(), event.time_s);
    } else {
        const auto neighbor = topology_.neighbors(SatId{resource.sat}).at(resource.direction);
        if (!neighbor) {
            throw std::logic_error("ISL propagation completed without neighbor");
        }
        ++packet.hops;
        if (corridor_) ++corridor_->packets[packet_id.value].wire[CorridorPacketState::cursor];
        meta.previous = SatId{resource.sat};
        if (!history_.empty()) history_.at(packet_id.value).push(*meta.previous);
        if (!recent_.empty()) {
            recent_.at(packet_id.value).push(*meta.previous, learning_.edge_recent_hops);
        }
        if (packet.hops > config_.max_hops) {
            terminate_packet(packet_id, Fate::hop_limit, event.time_s);
        } else {
            route_arriving_packet(packet_id, *neighbor, event.time_s);
        }
    }
}

void Kernel::Impl::process_control_propagation_end(const Event& event) {
    ControlTask& task = control_tasks_.at(event.packet);
    // Expiry or a lost link may cancel an in-flight control transmission.
    if (task.phase != ControlTask::Phase::propagating ||
        task.propagation_token != event.generation ||
        task.resource != event.resource) {
        return;
    }
    const Resource& resource = resources_.at(event.resource);
    remove_propagation_ref(task.propagation_ref_index, event.packet | control_ref_bit);
    const ControlGeneration& generation = control_generations_.at(task.generation);
    if (event.time_s <= generation.advertisement.expires_at &&
        control_path_available(resource, event.time_s)) {
        ++control_.received;
        if (corridor_ && corridor_->returning.contains(task.generation)) {
            relay_feedback(task.generation, SatId{task.destination}, event.time_s);
            release_control_task(event.packet);
            return;
        }
        Advertisement payload = generation.advertisement;
        if (task.depth > 1 && payload.ddd_report) {
            payload.ddd_report.reset();
        }
        if (caches_.at(task.destination).receive(payload, event.time_s,
                                                 task.depth)) {
            if (!isl_tx_bits_at_adv_.empty()) {
                const auto& peers = topology_.neighbors(SatId{task.destination});
                for (std::size_t dir = 0; dir < peers.size(); ++dir) {
                    if (peers[dir] == generation.advertisement.origin) {
                        isl_tx_bits_at_adv_[task.destination][dir] =
                            isl_tx_bits_total_[task.destination][dir];
                    }
                }
            }
            if (corridor_ && corridor_->config().receipt_observer) {
                std::uint8_t failed = 0;
                const auto& peers = topology_.neighbors(payload.origin);
                for (unsigned d = 0; d < 4; ++d)
                    if (peers[d] && !std::isfinite(payload.propagation_s[d])) failed |= 1U << d;
                corridor_->config().receipt_observer({task.destination, payload.origin.value,
                    payload.generated_at, event.time_s, payload.expires_at, failed});
            }
            ++control_.accepted_cache_updates;
            request_held_retry(task.destination, event.time_s, held_routing_changed);
            control_.max_aoi_s = std::max(control_.max_aoi_s,
                                          event.time_s - generation.advertisement.generated_at);
        }
        enqueue_children(task.generation, SatId{task.destination}, event.time_s);
    } else {
        ++control_.expired;
    }
    release_control_task(event.packet);
}

void Kernel::Impl::process_control_expiry(const Event& event) {
    const std::uint32_t generation_id = event.resource;
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active || generation.token != event.generation) {
        return;
    }
    const Time expires = generation.advertisement.expires_at;
    if (event.time_s != std::nextafter(expires, infinity) ||
        generation.task_head == 0) {
        throw std::logic_error("invalid active control expiry");
    }

    expiry_service_resources_.clear();
    expiry_task_ids_.clear();
    for (std::uint32_t next = generation.task_head; next != 0;) {
        const std::uint32_t task_id = next - 1U;
        const ControlTask& task = control_tasks_[task_id];
        switch (task.phase) {
        case ControlTask::Phase::servicing:
            expiry_service_resources_.push_back(task.resource);
            break;
        case ControlTask::Phase::queued:
        case ControlTask::Phase::propagating:
            expiry_task_ids_.push_back(task_id);
            break;
        case ControlTask::Phase::idle:
            throw std::logic_error("control generation contains an idle task");
        }
        next = task.generation_next;
    }
    // Preserve the previous release and event order on affected resources.
    std::sort(expiry_service_resources_.begin(), expiry_service_resources_.end());
    std::sort(expiry_task_ids_.begin(), expiry_task_ids_.end());
    for (std::uint32_t resource_id : expiry_service_resources_) {
        Resource& resource = resources_[resource_id];
        const std::uint32_t task_id = resource.current_id;
        if (resource.current_kind != CurrentKind::control ||
            control_tasks_[task_id].generation != generation_id) {
            throw std::logic_error("expiring control service does not match its resource");
        }
        advance_service(resource, expires, expires);
        advance_stats_single(resource, expires);
        ++control_.expired;
        resource.current_kind = CurrentKind::none;
        resource.current_id = 0;
        resource.active_rate = 0.0;
        resource.completion_time = infinity;
        release_control_task(task_id);
    }

    for (std::uint32_t task_id : expiry_task_ids_) {
        ++control_.expired;
        release_control_task(task_id);
    }
    for (std::uint32_t resource_id : expiry_service_resources_) {
        pump_resource(resource_id, expires);
    }
}

void Kernel::Impl::add_affected_cell(std::uint32_t cell) {
    const auto uplink = uplink_resource_index(cell);
    if (affected_mask_[uplink] == 0) {
        affected_cells_.push_back(cell);
        add_affected_resource(uplink);
    }
}

void Kernel::Impl::add_affected_downlinks() {
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        add_affected_resource(downlink_resource_index(SatId{sat}));
    }
}

void Kernel::Impl::collect_outage_resources(const OutageEvent& outage, Time at) {
    if (outage.kind == OutageKind::isl) {
        const SatId sat{outage.target_id / 4U};
        const auto direction = static_cast<Direction>(outage.target_id % 4U);
        add_affected_resource(isl_resource_index(sat, direction));
        if (config_.orbit.polar_lat_threshold_deg < 90.0) {
            for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
                if (cell_access_[cell] == sat ||
                    geometry_.ground_look(sat, ground_point(CellId{cell}), at)
                        .visible) {
                    add_affected_cell(cell);
                }
            }
        }
        return;
    }
    if (outage.kind == OutageKind::gsl) {
        add_affected_cell(outage.target_id);
        add_affected_downlinks();
        return;
    }

    const SatId target{outage.target_id};
    affected_control_origins_.push_back(target.value);
    for (Direction direction : directions) {
        add_affected_resource(isl_resource_index(target, direction));
        const auto neighbor = topology_.neighbors(target).at(index(direction));
        if (neighbor) {
            add_affected_resource(isl_resource_index(*neighbor, opposite(direction)));
            affected_control_origins_.push_back(neighbor->value);
        }
    }
    add_affected_resource(downlink_resource_index(target));
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        const bool bound = cell_access_[cell] == target;
        if (bound || geometry_.ground_look(target, ground_point(CellId{cell}), at).visible) {
            add_affected_cell(cell);
        }
    }
}

void Kernel::Impl::process_legacy_boundary(const Event& event) {
    if (!legacy_event_pending_ || event.generation != legacy_pending_generation_) {
        return;
    }
    const Time at = event.time_s;
    prev_legacy_time_ = at;
    legacy_event_pending_ = false;
    clear_affected();
    clear_due();
    affected_cells_.clear();
    affected_control_origins_.clear();

    if (event.kind == EventKind::isl_geometry_change) {
        collect_group_resources(event.resource, affected_mask_, affected_resources_);
        for (std::uint32_t resource_id : affected_resources_) {
            const std::uint32_t sat_id = resources_[resource_id].sat;
            affected_control_origins_.push_back(sat_id);
            if (config_.orbit.polar_lat_threshold_deg < 90.0) {
                const SatId sat{sat_id};
                for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
                    if (cell_access_[cell] == sat ||
                        geometry_.ground_look(sat, ground_point(CellId{cell}), at)
                            .visible) {
                        add_affected_cell(cell);
                    }
                }
            }
        }
    } else if (event.kind == EventKind::cell_geometry_change) {
        add_affected_cell(event.resource);
        add_affected_downlinks();
    }
    for (std::uint32_t group : legacy_due_groups_) {
        if (group < outage_group_base()) {
            collect_group_resources(group, due_mask_, due_resource_ids_);
        } else {
            collect_outage_resources(outages_.at((group - outage_group_base()) / 2U), at);
            legacy_reseed(group, at);
        }
    }
    if (config_.orbit.polar_lat_threshold_deg < 90.0) {
        for (std::uint32_t resource_id : due_resource_ids_) {
            const Resource& resource = resources_[resource_id];
            if (resource.kind != ResourceKind::isl) {
                continue;
            }
            const SatId sat{resource.sat};
            for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
                if (cell_access_[cell] == sat ||
                    geometry_.ground_look(sat, ground_point(CellId{cell}), at)
                        .visible) {
                    add_affected_cell(cell);
                }
            }
        }
    }

    advance_affected_services(at);
    if (!pat_states_.empty()) {
        std::vector<PatChange> pat_changes;
        update_pat_states(at, &pat_changes);
        if (!prices_.empty() && !pat_changes.empty()) refresh_pat_prices(at);
        if (!pat_changes.empty()) {
            append_stats_endpoint(at);
        }
        for (const PatChange& change : pat_changes) {
            for (const auto& [resource_id, old_rate] : change.sides) {
                Resource& resource = resources_.at(resource_id);
                if (affected_mask_[resource_id] == 0 &&
                    due_mask_[resource_id] == 0) {
                    const double terminal_rate =
                        resource.current_kind == CurrentKind::none
                            ? old_rate
                            : std::max(0.0, resource.active_rate);
                    settle_deferred_stats(
                        resource, at, deferred_stats_rate(resource),
                        terminal_rate);
                    advance_service(resource, at, at);
                }
                refresh_idle_rate(resource_id, at);
                add_affected_resource(resource_id);
            }
        }
    }
    cancel_lost_in_flight_affected(at);
    for (std::uint32_t cell : affected_cells_) {
        // Only the synchronization tick may pre-empt a healthy incumbent.
        refresh_cell_access(cell, at, false);
        refresh_idle_rate(uplink_resource_index(cell), at);
        schedule_cell_change(cell);
    }
    pump_affected_resources(at);
    request_held_flush(at);

    for (std::uint32_t resource_id : affected_resources_) {
        const Resource& resource = resources_[resource_id];
        if (resource.kind == ResourceKind::isl) {
            schedule_isl_change(resource.sat * 4U + resource.direction);
        }
    }
    legacy_schedule_next();
    std::sort(affected_control_origins_.begin(), affected_control_origins_.end());
    const auto last = std::unique(affected_control_origins_.begin(),
                                  affected_control_origins_.end());
    for (auto origin = affected_control_origins_.begin(); origin != last; ++origin) {
        evaluate_control_trigger(*origin, at);
    }
}

void Kernel::Impl::process_physical_change(Time at) {
    prev_legacy_time_ = at;
    legacy_event_pending_ = false;
    const Time before_boundary = at > 0.0 ? std::nextafter(at, -infinity) : at;
    advance_all_services(at, before_boundary);
    refresh_access(at, false);
    cancel_lost_in_flight(at);
    refresh_rates_and_pump(at);
    schedule_all_physical_changes();
}

void Kernel::Impl::process_access_change(Time at) {
    prev_legacy_time_ = at;
    legacy_event_pending_ = false;
    const Time before_boundary = at > 0.0 ? std::nextafter(at, -infinity) : at;
    advance_all_services(at, before_boundary);
    refresh_access(at, true);
    cancel_lost_in_flight(at);
    refresh_rates_and_pump(at);
    legacy_rebuild();
    legacy_schedule_next();
    schedule_access_tick();
}

void Kernel::Impl::refresh_rates_and_pump(Time at) {
    if (pat_states_.empty()) {
        for (std::uint32_t index = 0; index < resources_.size(); ++index) {
            if (corridor_) detach_failed_waiters(resources_[index], at);
            pump_resource(index, at);
        }
        request_held_flush(at);
        return;
    }
    std::vector<PatChange> pat_changes;
    update_pat_states(at, &pat_changes);
    if (!prices_.empty() && !pat_changes.empty()) refresh_pat_prices(at);
    for (std::uint32_t index = 0; index < resources_.size(); ++index) {
        if (corridor_) detach_failed_waiters(resources_[index], at);
        pump_resource(index, at);
    }
    for (const PatChange& change : pat_changes) {
        for (const auto& [resource_id, old_rate] : change.sides) {
            (void)old_rate;
            refresh_idle_rate(resource_id, at);
        }
    }
    request_held_flush(at);
}

void Kernel::Impl::initialize_pat_states() {
    if (!(config_.orbit.isl_pat_acquisition_s > 0.0)) {
        return;
    }
    pat_states_.assign(isl_group_count(), PatState{});
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        for (Direction direction : directions) {
            const std::uint32_t key = sat * 4U + index(direction);
            const auto neighbor =
                topology_.neighbors(SatId{sat}).at(index(direction));
            if (!neighbor || canonical_isl_key(key) != key) {
                continue;
            }
            pat_states_[key].phase =
                pat_physically_up(SatId{sat}, direction, 0.0)
                    ? PatPhase::locked
                    : PatPhase::down;
        }
    }
}

bool Kernel::Impl::pat_physically_up(SatId sat, Direction direction,
                                     Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        return false;
    }
    if (outage_scale_node(sat, at) <= 0.0 ||
        outage_scale_node(*neighbor, at) <= 0.0) {
        return false;
    }
    if (!geometry_.isl_available(sat, *neighbor, at)) {
        return false;
    }
    std::array<std::uint32_t, 8> ports{};
    const std::size_t count = pat_pair_group_ids(sat, direction, &ports);
    if (count == 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const SatId port_sat{ports[i] / 4U};
        const Direction port_dir =
            static_cast<Direction>(ports[i] % 4U);
        if (outage_scale_isl(port_sat, port_dir, at) <= 0.0) {
            return false;
        }
    }
    return true;
}

std::size_t Kernel::Impl::pat_pair_group_ids(
    SatId sat, Direction direction,
    std::array<std::uint32_t, 8>* output) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        return 0;
    }
    const SatId low{std::min(sat.value, neighbor->value)};
    const SatId high{std::max(sat.value, neighbor->value)};
    std::size_t count = 0;
    const Neighbors& low_peers = topology_.neighbors(low);
    for (Direction port_dir : directions) {
        const auto& peer = low_peers.at(index(port_dir));
        if (peer && peer->value == high.value && count < output->size()) {
            (*output)[count++] =
                low.value * 4U + static_cast<std::uint32_t>(index(port_dir));
        }
    }
    if (high.value != low.value) {
        const Neighbors& high_peers = topology_.neighbors(high);
        for (Direction port_dir : directions) {
            const auto& peer = high_peers.at(index(port_dir));
            if (peer && peer->value == low.value && count < output->size()) {
                (*output)[count++] =
                    high.value * 4U +
                    static_cast<std::uint32_t>(index(port_dir));
            }
        }
    }
    return count;
}

const Kernel::Impl::PatState* Kernel::Impl::pat_state_for(
    SatId sat, Direction direction) const {
    if (pat_states_.empty()) {
        return nullptr;
    }
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        return nullptr;
    }
    const std::uint32_t key = canonical_isl_key(sat.value * 4U + index(direction));
    return &pat_states_[key];
}

bool Kernel::Impl::isl_pat_locked(SatId sat, Direction direction) const {
    if (pat_states_.empty()) {
        return true;
    }
    const PatState* state = pat_state_for(sat, direction);
    return state != nullptr && state->phase == PatPhase::locked;
}

bool Kernel::Impl::isl_pat_acquiring(SatId sat, Direction direction,
                                     Time at) const {
    if (pat_states_.empty()) {
        return false;
    }
    const PatState* state = pat_state_for(sat, direction);
    return state != nullptr && state->phase == PatPhase::acquiring &&
           at < state->ready_at;
}

bool Kernel::Impl::has_pat_acquiring_outgoing(SatId sat, Time at) const {
    if (pat_states_.empty()) {
        return false;
    }
    for (Direction direction : directions) {
        if (isl_pat_acquiring(sat, direction, at)) {
            return true;
        }
    }
    return false;
}

void Kernel::Impl::schedule_pat_completion(std::uint32_t key, Time ready_at) {
    if (!(ready_at <= horizon_)) {
        return;
    }
    Event event{};
    event.time_s = ready_at;
    event.resource = key;
    event.kind = EventKind::geometry_change;
    events_.push(event);
}

void Kernel::Impl::update_pat_states(Time at,
                                     std::vector<PatChange>* changes) {
    if (pat_states_.empty()) {
        return;
    }
    const Time acquisition_s = config_.orbit.isl_pat_acquisition_s;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        for (Direction direction : directions) {
            const std::uint32_t key = sat * 4U + index(direction);
            const auto neighbor =
                topology_.neighbors(SatId{sat}).at(index(direction));
            if (!neighbor || canonical_isl_key(key) != key) {
                continue;
            }
            PatState& state = pat_states_[key];
            const bool up = pat_physically_up(SatId{sat}, direction, at);
            std::array<std::uint32_t, 8> ports{};
            const std::size_t port_count =
                pat_pair_group_ids(SatId{sat}, direction, &ports);
            bool transitioned = false;
            switch (state.phase) {
            case PatPhase::down:
                if (up) {
                    if (changes != nullptr) {
                        PatChange change;
                        for (std::size_t i = 0; i < port_count; ++i) {
                            const SatId port_sat{ports[i] / 4U};
                            const Direction port_dir =
                                static_cast<Direction>(ports[i] % 4U);
                            change.sides.emplace_back(
                                isl_resource_index(port_sat, port_dir),
                                isl_rate(port_sat, port_dir, at));
                        }
                        changes->push_back(std::move(change));
                    }
                    state.phase = PatPhase::acquiring;
                    state.ready_at = at + acquisition_s;
                    ++pat_started_;
                    schedule_pat_completion(key, state.ready_at);
                    transitioned = true;
                }
                break;
            case PatPhase::acquiring:
                if (!up) {
                    if (changes != nullptr) {
                        PatChange change;
                        for (std::size_t i = 0; i < port_count; ++i) {
                            const SatId port_sat{ports[i] / 4U};
                            const Direction port_dir =
                                static_cast<Direction>(ports[i] % 4U);
                            change.sides.emplace_back(
                                isl_resource_index(port_sat, port_dir),
                                isl_rate(port_sat, port_dir, at));
                        }
                        changes->push_back(std::move(change));
                    }
                    state.phase = PatPhase::down;
                    state.ready_at = 0.0;
                    ++pat_aborted_;
                    transitioned = true;
                } else if (at >= state.ready_at) {
                    if (changes != nullptr) {
                        PatChange change;
                        for (std::size_t i = 0; i < port_count; ++i) {
                            const SatId port_sat{ports[i] / 4U};
                            const Direction port_dir =
                                static_cast<Direction>(ports[i] % 4U);
                            change.sides.emplace_back(
                                isl_resource_index(port_sat, port_dir),
                                isl_rate(port_sat, port_dir, at));
                        }
                        changes->push_back(std::move(change));
                    }
                    state.phase = PatPhase::locked;
                    ++pat_completed_;
                    transitioned = true;
                }
                break;
            case PatPhase::locked:
                if (!up) {
                    if (changes != nullptr) {
                        PatChange change;
                        for (std::size_t i = 0; i < port_count; ++i) {
                            const SatId port_sat{ports[i] / 4U};
                            const Direction port_dir =
                                static_cast<Direction>(ports[i] % 4U);
                            change.sides.emplace_back(
                                isl_resource_index(port_sat, port_dir),
                                isl_rate(port_sat, port_dir, at));
                        }
                        changes->push_back(std::move(change));
                    }
                    state.phase = PatPhase::down;
                    state.ready_at = 0.0;
                    transitioned = true;
                }
                break;
            }
            if (transitioned) {
                for (std::size_t i = 0; i < port_count; ++i) {
                    const SatId port_sat{ports[i] / 4U};
                    const Direction port_dir =
                        static_cast<Direction>(ports[i] % 4U);
                    isl_route_physics_[port_sat.value][index(port_dir)].at =
                        -infinity;
                }
            }
        }
    }
}

void Kernel::Impl::process_pat_completion(Time at) {
    std::vector<PatChange> changes;
    update_pat_states(at, &changes);
    if (changes.empty()) {
        return;
    }
    append_stats_endpoint(at);
    for (const PatChange& change : changes) {
        for (const auto& [resource_id, old_rate] : change.sides) {
            Resource& resource = resources_.at(resource_id);
            const double terminal_rate =
                resource.current_kind == CurrentKind::none
                    ? old_rate
                    : std::max(0.0, resource.active_rate);
            settle_deferred_stats(resource, at, deferred_stats_rate(resource),
                                  terminal_rate);
            advance_service(resource, at, at);
            refresh_idle_rate(resource_id, at);
            pump_resource(resource_id, at);
        }
    }
    request_held_flush(at);
}

void Kernel::Impl::refresh_access(Time at, bool scheduled_boundary) {
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        refresh_cell_access(cell, at, scheduled_boundary);
    }
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        refresh_idle_rate(uplink_resource_index(cell), at);
    }
}

void Kernel::Impl::refresh_cell_access(std::uint32_t cell, Time at,
                                       bool scheduled_boundary) {
    const auto candidate = candidate_for_cell(cell, at);
    auto& current = cell_access_[cell];
    if (!current) {
        if (!candidate) {
            return;
        }
        const bool initial_attach = !cell_initialized_[cell];
        current = candidate;
        cell_last_switch_[cell] = at;
        cell_initialized_[cell] = 1;
        if (!initial_attach) {
            cell_blackout_until_[cell] =
                at + config_.access.handover_blackout_s;
        }
        return;
    }
    if (candidate && candidate->value == current->value) {
        return;
    }
    const GroundLook current_look =
        geometry_.ground_look(*current, ground_point(CellId{cell}), at);
    const bool current_visible = current_look.visible &&
                                 outage_scale_node(*current, at) > 0.0;
    const bool polar_isl_degraded =
        config_.orbit.polar_lat_threshold_deg < 90.0 &&
        current_visible && candidate &&
        !has_usable_isl(*current, at) && has_usable_isl(*candidate, at);
    if (!polar_isl_degraded && !scheduled_boundary && current_visible &&
        config_.access.sync_handover_interval_s > 0.0) {
        return;
    }
    const Time dwell_end =
        cell_last_switch_[cell] + config_.access.min_dwell_s;
    if (!polar_isl_degraded && current_visible && candidate && at < dwell_end) {
        return;
    }
    if (!polar_isl_degraded && current_visible && candidate) {
        const GroundLook candidate_look =
            geometry_.ground_look(*candidate, ground_point(CellId{cell}), at);
        if (candidate_look.elevation_deg <=
            current_look.elevation_deg + config_.access.hysteresis_deg) {
            return;
        }
    }
    const auto previous = current;
    current = candidate;
    cell_last_switch_[cell] = at;
    cell_blackout_until_[cell] = at + config_.access.handover_blackout_s;
    if (previous.has_value() && current.has_value() &&
        previous->value != current->value) {
        ++access_handover_count_;
    }
    if (previous) {
        evaluate_control_trigger(previous->value, at);
    }
    if (current) {
        evaluate_control_trigger(current->value, at);
    }
}

void Kernel::Impl::refresh_orbital_links(Time at) {
    // Ingress and policy events share these fixed, causal geometry epochs.
    const Time snapshot_at =
        std::floor(at / orbital_snapshot_interval_s) * orbital_snapshot_interval_s;
    if (snapshot_at == orbital_snapshot_at_) {
        return;
    }
    geometry_.positions(snapshot_at, orbital_positions_);
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        const Neighbors& peers = topology_.neighbors(SatId{sat});
        for (Direction direction : directions) {
            const auto peer = peers[index(direction)];
            if (!peer.has_value()) {
                orbital_link_delay_s_[sat][index(direction)] = infinity;
                continue;
            }
            const auto range = geometry_.available_isl_range(
                SatId{sat}, *peer, snapshot_at, orbital_positions_);
            orbital_link_delay_s_[sat][index(direction)] =
                range.has_value() ? *range / light_km_per_s : infinity;
        }
    }
    refresh_orbital_components();
    orbital_snapshot_at_ = snapshot_at;
}

void Kernel::Impl::refresh_orbital_components() {
    constexpr auto unseen = std::numeric_limits<std::uint32_t>::max();
    std::fill(orbital_components_.begin(), orbital_components_.end(), unseen);
    orbital_component_search_.clear();
    orbital_component_count_ = 0;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        if (orbital_components_[sat] != unseen) {
            continue;
        }
        const auto component = orbital_component_count_++;
        std::size_t head = orbital_component_search_.size();
        orbital_components_[sat] = component;
        orbital_component_search_.push_back(SatId{sat});
        while (head < orbital_component_search_.size()) {
            const SatId current = orbital_component_search_[head++];
            const Neighbors& peers = topology_.neighbors(current);
            for (Direction direction : directions) {
                if (!std::isfinite(orbital_link_delay_s_[current.value][index(direction)])) {
                    continue;
                }
                // Finite orbital propagation implies a known geometric peer.
                const SatId peer = peers[index(direction)].value();
                if (orbital_components_[peer.value] == unseen) {
                    orbital_components_[peer.value] = component;
                    orbital_component_search_.push_back(peer);
                }
            }
        }
    }
}

std::optional<SatId> Kernel::Impl::orbital_anchor_for(CellId cell, SatId source) {
    OrbitalCellAnchors& anchors = orbital_cell_anchors_.at(cell.value);
    if (anchors.snapshot_at != orbital_snapshot_at_) {
        anchors.by_component.assign(orbital_component_count_, std::nullopt);
        anchors.visible_by_component.resize(orbital_component_count_);
        for (auto& vec : anchors.visible_by_component) {
            vec.clear();
        }
        std::fill_n(orbital_anchor_elevation_.begin(), orbital_component_count_, -infinity);
        const GroundPoint site = ground_point(cell);
        for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
            const GroundLook look = geometry_.ground_look(
                SatId{sat}, site, orbital_snapshot_at_, orbital_positions_[sat]);
            const auto component = orbital_components_[sat];
            if (look.visible) {
                anchors.visible_by_component[component].push_back(SatId{sat});
                // In a tie the smallest satellite ID was visited first.
                if (look.elevation_deg > orbital_anchor_elevation_[component]) {
                    anchors.by_component[component] = SatId{sat};
                    orbital_anchor_elevation_[component] = look.elevation_deg;
                }
            }
        }
        anchors.snapshot_at = orbital_snapshot_at_;
    }
    return anchors.by_component[orbital_components_[source.value]];
}

const std::vector<double>& Kernel::Impl::ingress_orbital_delays(
    CellId dst_cell) {
    IngressOrbitalRow& row = ingress_orbital_delay_.at(dst_cell.value);
    if (row.snapshot_at == orbital_snapshot_at_) {
        return row.delay;
    }
    std::fill(row.delay.begin(), row.delay.end(), infinity);
    (void)orbital_anchor_for(dst_cell, SatId{0});
    const OrbitalCellAnchors& anchors =
        orbital_cell_anchors_.at(dst_cell.value);
    using Item = std::pair<double, std::uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    const auto seed = [&](std::uint32_t sat) {
        if (row.delay[sat] == infinity) {
            row.delay[sat] = 0.0;
            queue.emplace(0.0, sat);
        }
    };
    if (config_.routing_params.multi_egress_anycast) {
        for (const auto& visible : anchors.visible_by_component) {
            for (SatId sat : visible) {
                seed(sat.value);
            }
        }
    } else {
        for (const auto& anchor : anchors.by_component) {
            if (anchor.has_value()) {
                seed(anchor->value);
            }
        }
    }
    while (!queue.empty()) {
        const auto [cost, sat] = queue.top();
        queue.pop();
        if (cost > row.delay[sat]) {
            continue;
        }
        const Neighbors& peers = topology_.neighbors(SatId{sat});
        for (Direction direction : directions) {
            const auto& predecessor = peers[index(direction)];
            if (!predecessor.has_value()) {
                continue;
            }
            const Neighbors& pred_peers = topology_.neighbors(*predecessor);
            double propagation = infinity;
            const Direction opp = opposite(direction);
            if (pred_peers[index(opp)] &&
                pred_peers[index(opp)]->value == sat) {
                propagation =
                    orbital_link_delay_s_[predecessor->value][index(opp)];
            } else {
                for (Direction rev : directions) {
                    if (pred_peers[index(rev)] &&
                        pred_peers[index(rev)]->value == sat) {
                        propagation = std::min(
                            propagation,
                            orbital_link_delay_s_[predecessor->value][index(rev)]);
                    }
                }
            }
            if (!std::isfinite(propagation)) {
                continue;
            }
            const double candidate = cost + propagation;
            if (candidate < row.delay[predecessor->value]) {
                row.delay[predecessor->value] = candidate;
                queue.emplace(candidate, predecessor->value);
            }
        }
    }
    row.snapshot_at = orbital_snapshot_at_;
    return row.delay;
}

std::optional<SatId> Kernel::Impl::select_flow_ingress_sat(
    std::uint32_t flow_slot, std::uint32_t src_cell, CellId dst_cell,
    FlowId flow_id, Time at) {
    if (config_.access.flow_ingress_mode ==
        FlowIngressMode::single_highest) {
        return cell_access_[src_cell];
    }
    std::optional<SatId>& sticky = flow_ingress_sat_.at(flow_slot);
    const bool require_isl =
        config_.orbit.polar_lat_threshold_deg < 90.0;
    if (sticky.has_value() &&
        outage_scale_node(*sticky, at) > 0.0 &&
        uplink_rate_to(src_cell, *sticky, at) > 0.0 &&
        (!require_isl || has_usable_isl(*sticky, at))) {
        return *sticky;
    }
    struct Candidate {
        SatId sat;
        double elevation;
    };
    std::vector<Candidate> all_candidates;
    std::vector<Candidate> connected_candidates;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        const SatId candidate{sat};
        if (outage_scale_node(candidate, at) <= 0.0 ||
            !(uplink_rate_to(src_cell, candidate, at) > 0.0)) {
            continue;
        }
        const GroundLook look = geometry_.ground_look(
            candidate, ground_point(CellId{src_cell}), at);
        if (!look.visible) {
            continue;
        }
        const Candidate entry{candidate, look.elevation_deg};
        all_candidates.push_back(entry);
        if (!require_isl || has_usable_isl(candidate, at)) {
            connected_candidates.push_back(entry);
        }
    }
    const std::vector<Candidate>& source =
        require_isl && !connected_candidates.empty()
            ? connected_candidates
            : all_candidates;
    if (source.empty()) {
        sticky.reset();
        return std::nullopt;
    }
    std::vector<Candidate> candidates = source;
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& lhs, const Candidate& rhs) {
                  if (lhs.elevation != rhs.elevation) {
                      return lhs.elevation > rhs.elevation;
                  }
                  return lhs.sat.value < rhs.sat.value;
              });
    const std::size_t limit = std::min<std::size_t>(
        candidates.size(), config_.access.max_ingress_beams);
    candidates.resize(limit);
    refresh_orbital_links(at);
    const std::vector<double>& orbital_delays =
        ingress_orbital_delays(dst_cell);
    double best_d = infinity;
    for (const Candidate& candidate : candidates) {
        best_d = std::min(best_d, orbital_delays[candidate.sat.value]);
    }
    std::vector<Candidate> eligible;
    eligible.reserve(candidates.size());
    if (std::isfinite(best_d)) {
        for (const Candidate& candidate : candidates) {
            if (orbital_delays[candidate.sat.value] <= best_d + 0.025) {
                eligible.push_back(candidate);
            }
        }
    } else {
        eligible = candidates;
    }
    std::uint64_t hash = splitmix64(static_cast<std::uint64_t>(flow_id.value));
    const std::uint64_t endpoints =
        (static_cast<std::uint64_t>(src_cell) << 32U) |
        static_cast<std::uint64_t>(dst_cell.value);
    hash = splitmix64(hash ^ splitmix64(endpoints));
    const SatId chosen =
        eligible[static_cast<std::size_t>(hash % eligible.size())].sat;
    sticky = chosen;
    return chosen;
}

std::optional<SatId> Kernel::Impl::candidate_for_cell(std::uint32_t cell, Time at) const {
    std::optional<SatId> best;
    std::optional<SatId> best_connected;
    double best_elevation = -infinity;
    double best_connected_elevation = -infinity;
    const bool require_isl =
        config_.orbit.polar_lat_threshold_deg < 90.0;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        const SatId candidate{sat};
        if (outage_scale_node(candidate, at) <= 0.0) {
            continue;
        }
        const GroundLook look =
            geometry_.ground_look(candidate, ground_point(CellId{cell}), at);
        if (!look.visible) {
            continue;
        }
        if (!best || look.elevation_deg > best_elevation ||
            (look.elevation_deg == best_elevation && sat < best->value)) {
            best = candidate;
            best_elevation = look.elevation_deg;
        }
        if (!require_isl) {
            continue;
        }
        if (has_usable_isl(candidate, at) &&
            (!best_connected ||
             look.elevation_deg > best_connected_elevation ||
             (look.elevation_deg == best_connected_elevation &&
              sat < best_connected->value))) {
            best_connected = candidate;
            best_connected_elevation = look.elevation_deg;
        }
    }
    return best_connected ? best_connected : best;
}

void Kernel::Impl::schedule_all_physical_changes() {
    legacy_seed_all();
    legacy_schedule_next();
}

std::uint32_t Kernel::Impl::canonical_isl_key(
    std::uint32_t resource_id) const {
    const std::uint32_t sat_index = resource_id / 4U;
    const Direction direction = static_cast<Direction>(resource_id % 4U);
    const auto neighbor = topology_.neighbors(SatId{sat_index}).at(index(direction));
    if (!neighbor) {
        return resource_id;
    }
    const SatId low{std::min(sat_index, neighbor->value)};
    const SatId high{std::max(sat_index, neighbor->value)};
    const Neighbors& peers = topology_.neighbors(low);
    std::uint32_t key = resource_id;
    for (Direction port_dir : directions) {
        const auto& peer = peers.at(index(port_dir));
        if (peer && peer->value == high.value) {
            key = std::min(
                key, low.value * 4U +
                         static_cast<std::uint32_t>(index(port_dir)));
        }
    }
    return key;
}

std::uint32_t Kernel::Impl::isl_group_count() const {
    return static_cast<std::uint32_t>(config_.orbit.satellites) * 4U;
}

std::uint32_t Kernel::Impl::cell_group_base() const {
    return isl_group_count();
}

std::uint32_t Kernel::Impl::outage_group_base() const {
    return cell_group_base() + static_cast<std::uint32_t>(cells_.size());
}

std::optional<Time> Kernel::Impl::next_isl_group_boundary(
    std::uint32_t canonical, Time from) const {
    const std::uint32_t sat_index = canonical / 4U;
    const Direction direction = static_cast<Direction>(canonical % 4U);
    const auto neighbor = topology_.neighbors(SatId{sat_index}).at(index(direction));
    if (!neighbor) {
        return std::nullopt;
    }
    std::optional<Time> next_event;
    auto consider = [&](const std::optional<Time>& candidate) {
        if (!candidate || *candidate <= from + time_epsilon || *candidate > horizon_) {
            return;
        }
        if (!next_event || *candidate < *next_event) {
            next_event = *candidate;
        }
    };
    consider(geometry_.next_isl_change(SatId{sat_index}, *neighbor, from, horizon_));
    if (config_.links[0].rate_model != RateModel::constant) {
        for (double threshold : budgets_[0].thresholds_km()) {
            consider(geometry_.next_isl_rate_crossing(
                SatId{sat_index}, *neighbor, threshold, from, horizon_));
        }
    }
    return next_event;
}

std::optional<Time> Kernel::Impl::next_cell_group_boundary(
    std::uint32_t cell, Time from) const {
    const GroundPoint site = ground_point(CellId{cell});
    std::optional<Time> physical_boundary;
    auto consider_physical = [&](const std::optional<Time>& candidate) {
        if (!candidate || *candidate <= from + time_epsilon || *candidate > horizon_) {
            return;
        }
        if (!physical_boundary || *candidate < *physical_boundary) {
            physical_boundary = *candidate;
        }
    };
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        consider_physical(geometry_.next_gsl_change(SatId{sat}, site, from, horizon_));
        const double range_km = geometry_.ground_look(SatId{sat}, site, from).range_km;
        if (config_.links[1].rate_model != RateModel::constant) {
            const auto thresholds = budgets_[1].thresholds_km();
            if (!thresholds.empty()) {
                const auto upper = std::lower_bound(thresholds.begin(), thresholds.end(),
                                                     range_km);
                if (upper != thresholds.end()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, site, *upper, from, horizon_));
                }
                if (upper != thresholds.begin()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, site, *std::prev(upper), from, horizon_));
                }
            }
        }
        if (config_.links[2].rate_model != RateModel::constant) {
            const auto thresholds = budgets_[2].thresholds_km();
            if (!thresholds.empty()) {
                const auto upper = std::lower_bound(thresholds.begin(), thresholds.end(),
                                                     range_km);
                if (upper != thresholds.end()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, site, *upper, from, horizon_));
                }
                if (upper != thresholds.begin()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, site, *std::prev(upper), from, horizon_));
                }
            }
        }
    }
    std::optional<Time> next_event = physical_boundary;
    auto consider_access = [&](const std::optional<Time>& candidate) {
        if (!candidate || *candidate <= from + time_epsilon || *candidate > horizon_) {
            return;
        }
        if (!next_event || *candidate < *next_event) {
            next_event = *candidate;
        }
    };
    if (cell_blackout_until_[cell] > from + time_epsilon) {
        consider_access(cell_blackout_until_[cell]);
    }
    const bool asynchronous = config_.access.sync_handover_interval_s <= 0.0;
    const auto incumbent = cell_access_[cell];
    if (asynchronous && incumbent) {
        const GroundLook incumbent_look = geometry_.ground_look(*incumbent, site, from);
        const bool incumbent_eligible =
            incumbent_look.visible && outage_scale_node(*incumbent, from) > 0.0;
        if (incumbent_eligible) {
            const Time dwell_end =
                cell_last_switch_[cell] + config_.access.min_dwell_s;
            if (config_.access.min_dwell_s > 0.0 &&
                dwell_end > from + time_epsilon) {
                consider_access(dwell_end);
            }
            const Time preference_limit = physical_boundary.value_or(horizon_);
            for (std::uint32_t challenger = 0;
                 challenger < config_.orbit.satellites; ++challenger) {
                if (challenger == incumbent->value ||
                    outage_scale_node(SatId{challenger}, from) <= 0.0) {
                    continue;
                }
                const GroundLook challenger_look =
                    geometry_.ground_look(SatId{challenger}, site, from);
                if (!challenger_look.visible) {
                    continue;
                }
                consider_access(geometry_.next_gsl_preference_change(
                    *incumbent, SatId{challenger}, site,
                    config_.access.hysteresis_deg, from, preference_limit));
            }
        }
    }
    return next_event;
}

std::optional<Time> Kernel::Impl::next_legacy_group_boundary(
    std::uint32_t group, Time from) const {
    if (group < cell_group_base()) {
        return next_isl_group_boundary(group, from);
    }
    if (group < outage_group_base()) {
        return next_cell_group_boundary(group - cell_group_base(), from);
    }
    const std::uint32_t offset = group - outage_group_base();
    const std::size_t outage_index = offset / 2U;
    const bool is_end = (offset % 2U) != 0U;
    if (outage_index >= outages_.size()) {
        return std::nullopt;
    }
    const Time t = is_end ? outages_[outage_index].t_end
                          : outages_[outage_index].t_start;
    if (t <= from || t > horizon_) {
        return std::nullopt;
    }
    return t;
}

bool Kernel::Impl::legacy_less(std::uint32_t lhs, std::uint32_t rhs) const {
    const Time a = legacy_candidate_time_[lhs];
    const Time b = legacy_candidate_time_[rhs];
    return a != b ? a < b : lhs < rhs;
}

void Kernel::Impl::legacy_sift_up(std::size_t index) {
    while (index > 0) {
        const std::size_t parent = (index - 1U) / 2U;
        if (!legacy_less(legacy_heap_[index], legacy_heap_[parent])) {
            break;
        }
        std::swap(legacy_heap_[index], legacy_heap_[parent]);
        legacy_heap_position_[legacy_heap_[index]] = index;
        legacy_heap_position_[legacy_heap_[parent]] = parent;
        index = parent;
    }
}

void Kernel::Impl::legacy_sift_down(std::size_t index) {
    const std::size_t size = legacy_heap_.size();
    while (true) {
        const std::size_t left = index * 2U + 1U;
        const std::size_t right = left + 1U;
        std::size_t smallest = index;
        if (left < size &&
            legacy_less(legacy_heap_[left], legacy_heap_[smallest])) {
            smallest = left;
        }
        if (right < size &&
            legacy_less(legacy_heap_[right], legacy_heap_[smallest])) {
            smallest = right;
        }
        if (smallest == index) {
            break;
        }
        std::swap(legacy_heap_[index], legacy_heap_[smallest]);
        legacy_heap_position_[legacy_heap_[index]] = index;
        legacy_heap_position_[legacy_heap_[smallest]] = smallest;
        index = smallest;
    }
}

void Kernel::Impl::legacy_heap_update(std::uint32_t group) {
    constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
    const std::size_t position = legacy_heap_position_[group];
    const bool present = position != absent;
    const bool live = legacy_candidate_time_[group] <= horizon_;
    if (present && !live) {
        const std::size_t last = legacy_heap_.size() - 1U;
        std::swap(legacy_heap_[position], legacy_heap_[last]);
        legacy_heap_position_[legacy_heap_[position]] = position;
        legacy_heap_.pop_back();
        legacy_heap_position_[group] = absent;
        if (position < legacy_heap_.size()) {
            legacy_sift_up(position);
            legacy_sift_down(position);
        }
    } else if (!present && live) {
        legacy_heap_position_[group] = legacy_heap_.size();
        legacy_heap_.push_back(group);
        legacy_sift_up(legacy_heap_.size() - 1U);
    } else if (present && live) {
        legacy_sift_up(position);
        legacy_sift_down(position);
    }
}

std::uint32_t Kernel::Impl::legacy_heap_pop() {
    constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
    const std::uint32_t top = legacy_heap_.front();
    const std::size_t last = legacy_heap_.size() - 1U;
    std::swap(legacy_heap_.front(), legacy_heap_[last]);
    legacy_heap_position_[legacy_heap_.front()] = 0U;
    legacy_heap_.pop_back();
    legacy_heap_position_[top] = absent;
    if (!legacy_heap_.empty()) {
        legacy_sift_down(0U);
    }
    return top;
}

std::optional<std::uint32_t>
Kernel::Impl::legacy_second_min_group() const {
    if (legacy_heap_.size() < 2U) {
        return std::nullopt;
    }
    std::optional<std::uint32_t> best;
    for (std::size_t index = 1U;
         index <= 2U && index < legacy_heap_.size(); ++index) {
        const std::uint32_t group = legacy_heap_[index];
        if (!best || legacy_less(group, *best)) {
            best = group;
        }
    }
    return best;
}

void Kernel::Impl::legacy_reseed(std::uint32_t group, Time from) {
    legacy_candidate_time_[group] =
        next_legacy_group_boundary(group, from).value_or(infinity);
    legacy_refined_anchor_[group] = from;
    legacy_heap_update(group);
}

void Kernel::Impl::legacy_seed_all() {
    const std::uint32_t total =
        outage_group_base() + static_cast<std::uint32_t>(outages_.size()) * 2U;
    constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
    legacy_candidate_time_.assign(total, infinity);
    legacy_refined_anchor_.assign(total, -infinity);
    legacy_heap_position_.assign(total, absent);
    legacy_heap_.clear();
    legacy_heap_.reserve(total);
    legacy_cluster_scratch_.reserve(total);
    legacy_cluster_origin_.reserve(total);
    legacy_due_groups_.reserve(total);
    legacy_refined_scratch_.reserve(total);
    prev_legacy_time_ = 0.0;
    legacy_event_pending_ = false;
    legacy_pending_generation_ = 0;
    legacy_pending_group_ = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t group = 0; group < total; ++group) {
        legacy_reseed(group, prev_legacy_time_);
    }
}

void Kernel::Impl::legacy_rebuild() {
    constexpr std::uint32_t absent_group =
        std::numeric_limits<std::uint32_t>::max();
    const std::uint32_t invalidated = legacy_pending_group_;
    legacy_pending_generation_ = 0;
    legacy_pending_group_ = absent_group;
    // Invalidate the queued production event by clearing its group slot, then
    // refresh every Cell from the new accepted anchor.  ISL predictions and the
    // keyed heap stay in place; a stale ISL is re-refined by the next candidate
    // window from prev_legacy_time_ before it can be committed.
    if (invalidated != absent_group) {
        legacy_reseed(invalidated, prev_legacy_time_);
    }
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        legacy_reseed(cell_group_base() + cell, prev_legacy_time_);
    }
}

std::optional<Kernel::Impl::LegacyCandidate>
Kernel::Impl::legacy_next_boundary() {
    while (!legacy_heap_.empty()) {
        // Refine the whole 2*1e-7 competitor window, not just the first two
        // entries: any unrefined member of this window could hide a lower root.
        const Time window_end =
            legacy_candidate_time_[legacy_heap_.front()] + 2.0 * change_tolerance_s;
        legacy_cluster_scratch_.clear();
        legacy_cluster_origin_.clear();
        while (!legacy_heap_.empty() &&
               legacy_candidate_time_[legacy_heap_.front()] <= window_end) {
            const std::uint32_t group = legacy_heap_pop();
            legacy_cluster_scratch_.push_back(group);
            legacy_cluster_origin_.push_back(legacy_candidate_time_[group]);
        }
        for (std::uint32_t group : legacy_cluster_scratch_) {
            if (legacy_refined_anchor_[group] == prev_legacy_time_) {
                continue;
            }
            legacy_candidate_time_[group] =
                next_legacy_group_boundary(group, prev_legacy_time_)
                    .value_or(infinity);
            legacy_refined_anchor_[group] = prev_legacy_time_;
        }
        std::optional<std::uint32_t> best;
        for (std::uint32_t group : legacy_cluster_scratch_) {
            if (!(legacy_candidate_time_[group] <= horizon_)) {
                continue;
            }
            if (!best || legacy_less(group, *best)) {
                best = group;
            }
        }
        // Conservative lower bound of every entry still outside the window.
        Time rest_lower_bound = infinity;
        if (!legacy_heap_.empty()) {
            const std::uint32_t next = legacy_heap_.front();
            rest_lower_bound = legacy_candidate_time_[next];
            if (legacy_refined_anchor_[next] != prev_legacy_time_) {
                rest_lower_bound -= change_tolerance_s;
            }
        }
        if (best.has_value() &&
            legacy_candidate_time_[*best] <= rest_lower_bound) {
            const std::uint32_t chosen = *best;
            const Time committed_time = legacy_candidate_time_[chosen];
            legacy_due_groups_.clear();
            for (std::size_t i = 0; i < legacy_cluster_scratch_.size(); ++i) {
                const std::uint32_t group = legacy_cluster_scratch_[i];
                const Time origin = legacy_cluster_origin_[i];
                // Scheduled outages have exact endpoints. Geometry's root
                // tolerance may not bring an outage forward or discard it.
                const bool due = group >= outage_group_base()
                    ? legacy_candidate_time_[group] == committed_time
                    : origin >= committed_time - 2.0 * change_tolerance_s &&
                      origin <= committed_time + 2.0 * change_tolerance_s;
                if (due) {
                    legacy_due_groups_.push_back(group);
                }
            }
            for (std::uint32_t group : legacy_cluster_scratch_) {
                if (group == chosen) {
                    continue;
                }
                if (std::find(legacy_due_groups_.begin(),
                              legacy_due_groups_.end(),
                              group) != legacy_due_groups_.end()) {
                    // Same-time sibling: merge into this event and re-anchor.
                    legacy_candidate_time_[group] =
                        next_legacy_group_boundary(group, committed_time)
                            .value_or(infinity);
                    legacy_refined_anchor_[group] = committed_time;
                }
                legacy_heap_update(group);
            }
            return LegacyCandidate{committed_time, chosen};
        }
        // A refined root jumped past the rest of the calendar: put everything
        // back and let the next window consider the intermediate roots.
        for (std::uint32_t group : legacy_cluster_scratch_) {
            legacy_heap_update(group);
        }
    }
    return std::nullopt;
}

void Kernel::Impl::legacy_schedule_next() {
    if (legacy_event_pending_) {
        return;
    }
    const auto boundary = legacy_next_boundary();
    if (!boundary) {
        return;
    }
    ++legacy_generation_counter_;
    if (legacy_generation_counter_ == 0) {
        ++legacy_generation_counter_;
    }
    legacy_pending_generation_ = legacy_generation_counter_;
    legacy_pending_group_ = boundary->group;
    Event event{};
    event.time_s = boundary->time;
    event.generation = legacy_pending_generation_;
    if (boundary->group < cell_group_base()) {
        event.kind = EventKind::isl_geometry_change;
        event.resource = boundary->group;
    } else if (boundary->group < outage_group_base()) {
        event.kind = EventKind::cell_geometry_change;
        event.resource = boundary->group - cell_group_base();
    } else {
        event.kind = EventKind::outage_change;
        event.resource = (boundary->group - outage_group_base()) / 2U;
    }
    events_.push(event);
    legacy_event_pending_ = true;
}

void Kernel::Impl::schedule_isl_change(std::uint32_t resource_id) {
    if (resource_id >= isl_group_count()) {
        throw std::out_of_range("ISL event resource out of range");
    }
    legacy_reseed(canonical_isl_key(resource_id), prev_legacy_time_);
}

void Kernel::Impl::schedule_cell_change(std::uint32_t cell) {
    if (cell >= cells_.size()) {
        throw std::out_of_range("cell event resource out of range");
    }
    legacy_reseed(cell_group_base() + cell, prev_legacy_time_);
}

void Kernel::Impl::schedule_access_tick() {
    const double period = config_.access.sync_handover_interval_s;
    if (!(period > 0.0)) {
        return;
    }
    if (next_access_tick_ >
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("access synchronization tick exceeds Event generation");
    }
    const Time next = static_cast<Time>(next_access_tick_) * period;
    if (next <= horizon_ + time_epsilon) {
        Event event{};
        event.time_s = std::min(next, horizon_);
        event.generation = static_cast<std::uint32_t>(next_access_tick_);
        event.kind = EventKind::access_change;
        events_.push(event);
    }
    ++next_access_tick_;
}

double Kernel::Impl::task_rate(const Resource& resource, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            if (!packet.service_peer) {
                throw std::logic_error("active uplink has no bound peer");
            }
            const double physical =
                uplink_rate_to(resource.cell, *packet.service_peer, at);
            return at < cell_blackout_until_[resource.cell] ? 0.0 : physical;
        }
        throw std::logic_error("uplink service requires a data packet");
    case ResourceKind::isl:
        return isl_rate(SatId{resource.sat}, static_cast<Direction>(resource.direction), at);
    case ResourceKind::downlink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            return downlink_rate(SatId{resource.sat},
                                 trace_.at(packet.trace_index).dst_cell, at);
        }
        throw std::logic_error("downlink service requires a data packet");
    case ResourceKind::gateway:
        return config_.access.shared_gateway.value().link.constant_bps;
    }
    throw std::logic_error("unknown resource kind");
}

double Kernel::Impl::available_rate(const Resource& resource, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink:
        return uplink_rate(resource.cell, at);
    case ResourceKind::isl:
        return isl_rate(SatId{resource.sat},
                        static_cast<Direction>(resource.direction), at);
    case ResourceKind::downlink: {
        double best = 0.0;
        for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
            best = std::max(best,
                            downlink_rate(SatId{resource.sat}, CellId{cell}, at));
        }
        return best;
    }
    case ResourceKind::gateway:
        return config_.access.shared_gateway.value().link.constant_bps;
    }
    throw std::logic_error("unknown resource kind");
}

double Kernel::Impl::task_propagation(const Resource& resource, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            if (!packet.service_peer) {
                throw std::logic_error("active uplink has no bound peer");
            }
            return uplink_propagation_to(resource.cell, *packet.service_peer, at);
        }
        throw std::logic_error("uplink propagation requires a data packet");
    case ResourceKind::isl:
        return isl_propagation(SatId{resource.sat}, static_cast<Direction>(resource.direction), at);
    case ResourceKind::downlink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            return downlink_propagation(SatId{resource.sat},
                                        trace_.at(packet.trace_index).dst_cell, at);
        }
        throw std::logic_error("downlink propagation requires a data packet");
    case ResourceKind::gateway:
        throw std::logic_error("gateway has no propagation phase");
    }
    throw std::logic_error("unknown resource kind");
}

bool Kernel::Impl::control_path_available(const Resource& resource, Time at) const {
    if (resource.kind != ResourceKind::isl) {
        throw std::logic_error("control propagation requires an ISL");
    }
    return isl_available(SatId{resource.sat}, static_cast<Direction>(resource.direction), at);
}

bool Kernel::Impl::isl_available(SatId sat, Direction direction, Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        return false;
    }
    if (!isl_pat_locked(sat, direction)) {
        return false;
    }
    if (outage_scale_node(sat, at) <= 0.0 ||
        outage_scale_node(*neighbor, at) <= 0.0) {
        return false;
    }
    return geometry_.isl_available(sat, *neighbor, at) &&
           outage_scale_isl(sat, direction, at) > 0.0;
}

double Kernel::Impl::isl_rate(SatId sat, Direction direction, Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        return 0.0;
    }
    if (!isl_pat_locked(sat, direction)) {
        return 0.0;
    }
    const double s_from = outage_scale_node(sat, at);
    const double s_to = outage_scale_node(*neighbor, at);
    const double s_edge = outage_scale_isl(sat, direction, at);
    if (s_from <= 0.0 || s_to <= 0.0 || s_edge <= 0.0) {
        return 0.0;
    }
    const auto distance = geometry_.available_isl_range(sat, *neighbor, at);
    if (!distance) {
        return 0.0;
    }
    return budgets_[0].rate_bps(*distance) * s_from * s_to * s_edge;
}

double Kernel::Impl::isl_propagation(SatId sat, Direction direction, Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
        throw std::logic_error("propagation queried for absent ISL");
    }
    return geometry_.isl_range_km(sat, *neighbor, at) / light_km_per_s;
}

double Kernel::Impl::downlink_rate(SatId sat, CellId cell, Time at) const {
    if (cell.value >= cells_.size()) {
        throw std::out_of_range("downlink cell out of range");
    }
    const double s_node = outage_scale_node(sat, at);
    if (s_node <= 0.0) {
        return 0.0;
    }
    const double s_gsl = outage_scale_gsl(cell.value, at);
    if (s_gsl <= 0.0) {
        return 0.0;
    }
    const auto [visible, range_km] =
        geometry_.ground_visible_and_range(sat, ground_point(cell), at);
    if (!visible) {
        return 0.0;
    }
    return budgets_[2].rate_bps(range_km) * s_node * s_gsl;
}

double Kernel::Impl::downlink_propagation(SatId sat, CellId cell, Time at) const {
    return geometry_.ground_look(sat, ground_point(cell), at).range_km / light_km_per_s;
}

double Kernel::Impl::uplink_rate(std::uint32_t cell, Time at) const {
    if (!cell_access_.at(cell) || at < cell_blackout_until_[cell]) {
        return 0.0;
    }
    return uplink_rate_to(cell, *cell_access_[cell], at);
}

double Kernel::Impl::uplink_rate_to(std::uint32_t cell, SatId peer, Time at) const {
    if (cell >= cells_.size() || peer.value >= config_.orbit.satellites) {
        throw std::out_of_range("uplink endpoint out of range");
    }
    const double s_node = outage_scale_node(peer, at);
    if (s_node <= 0.0) {
        return 0.0;
    }
    const double s_gsl = outage_scale_gsl(cell, at);
    if (s_gsl <= 0.0) {
        return 0.0;
    }
    const auto [visible, range_km] =
        geometry_.ground_visible_and_range(peer, ground_point(CellId{cell}), at);
    if (!visible) {
        return 0.0;
    }
    double rate = budgets_[1].rate_bps(range_km) * s_node * s_gsl;
    if (config_.access.flow_ingress_mode ==
        FlowIngressMode::flow_sticky_geometry) {
        const double cap = config_.links[1].constant_bps;
        if (std::isfinite(cap) && cap >= 0.0) {
            rate = std::min(rate, cap);
        }
    }
    return rate;
}

double Kernel::Impl::uplink_propagation_to(std::uint32_t cell, SatId peer,
                                            Time at) const {
    if (cell >= cells_.size() || peer.value >= config_.orbit.satellites) {
        throw std::out_of_range("uplink endpoint out of range");
    }
    return geometry_.ground_look(peer, ground_point(CellId{cell}), at).range_km /
           light_km_per_s;
}

double Kernel::Impl::outage_scale_node(SatId sat, Time at) const {
    return node_outages_.empty() ? 1.0 : outage_scale_at(node_outages_.at(sat.value), at);
}

double Kernel::Impl::outage_scale_isl(SatId sat, Direction direction, Time at) const {
    const std::uint32_t target = sat.value * 4U + index(direction);
    return isl_outages_.empty() ? 1.0 : outage_scale_at(isl_outages_.at(target), at);
}

double Kernel::Impl::outage_scale_gsl(std::uint32_t cell, Time at) const {
    return gsl_outages_.empty() ? 1.0 : outage_scale_at(gsl_outages_.at(cell), at);
}

bool Kernel::Impl::hard_outage_isl(SatId sat, Direction direction, Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    return !neighbor || outage_scale_node(sat, at) <= 0.0 ||
           outage_scale_node(*neighbor, at) <= 0.0 ||
           outage_scale_isl(sat, direction, at) <= 0.0;
}

bool Kernel::Impl::hard_outage_gsl(std::uint32_t cell, Time at) const {
    return outage_scale_gsl(cell, at) <= 0.0;
}

RouteView Kernel::Impl::make_route_view(SatId sat, PacketId packet_id, Time at) {
    const Packet& packet = packets_.get(packet_id);
    // §1.2: no per-hop N-scan over the whole constellation.  LocalCache::lookup
    // already increments its own valid_reads() on a real hit; finalize() sums
    // every cache exactly once instead of re-reading here.
    const std::uint32_t downlink = downlink_resource_index(sat);
    const bool orbital_enabled =
        config_.control.use_orbital_target_fallback ||
        routing_ == RoutingKind::skylink_mab ||
        routing_ == RoutingKind::ti_lfa_srdt || routing_ == RoutingKind::dtdr ||
        routing_ == RoutingKind::ddv ||
        routing_ == RoutingKind::ddv_causal_pred ||
        routing_ == RoutingKind::ddv_loop_escape ||
        routing_ == RoutingKind::ddv_selective_escape ||
        routing_ == RoutingKind::brace_control ||
        routing_ == RoutingKind::elb_periodic_control ||
        routing_ == RoutingKind::brace_oracle ||
        routing_ == RoutingKind::elb_transition_control ||
        routing_ == RoutingKind::dbpr_ddd_control ||
        routing_ == RoutingKind::dtdr_local ||
        routing_ == RoutingKind::shortest_propagation ||
        config_.control.enable_ddv ||
        config_.flowlet_asymmetric_hysteresis ||
        learning_.model.observation == ObservationKind::flat_edge_slots ||
        learning_.reward.kind == RewardKind::excess_delay ||
        (learning_.model.observation == ObservationKind::edge_tree &&
         (learning_.mode == LearningMode::train || learning_.model.phys_rel() ||
          learning_.model.edge_horizon_features || learning_.certified_hop_feasibility_mask ||
          learning_.model.edge_kl_alpha > 0.0F));
    RouteView view{sat,
                   packet.arrival.dst_cell,
                   at,
                   packet.arrival.bits,
                   packet_destination_visible(sat, packet.arrival.dst_cell, at) &&
                       (local_telemetry_snapshot_active() ||
                        admits(downlink, packet.arrival.bits)),
                   packet_meta_.at(packet_id.value).previous,
                   {},
                   topology_,
                   caches_.at(sat.value),
                   FlowId{},
                   0U,
                   config_.tie_break,
                   0U,
                   GroundPoint{},
                   GroundPoint{},
                   GroundPoint{},
                   std::nullopt,
                   false,
                   100.0,
                   4.0,
                   std::nullopt,
                   {},
                   -infinity};
    view.flow_id = packet.arrival.flow_id;
    view.hop_count = packet.hops;
    view.tie_break = config_.tie_break;
    const bool brace_routing =
        routing_ == RoutingKind::brace ||
        routing_ == RoutingKind::brace_control ||
        routing_ == RoutingKind::brace_oracle ||
        routing_ == RoutingKind::elb_periodic_control;
    if (config_.granularity == DecisionGranularity::packet &&
        config_.brace_sampling_mode == BraceSamplingMode::packet_sample &&
        brace_routing) {
        const std::uint64_t packet_key =
            (static_cast<std::uint64_t>(packet.arrival.flow_id.value) << 32U) ^
            (packet.flow_sequence * 0x9e3779b97f4a7c15ULL) ^
            (static_cast<std::uint64_t>(packet.hops) << 48U) ^
            (static_cast<std::uint64_t>(config_.seed) * 0xbf58476d1ce4e5b9ULL);
        view.flowlet_id = packet_key;
    } else if (config_.granularity == DecisionGranularity::flowlet &&
        !flowlet_entries_.empty()) {
        const FlowletEntry& entry =
            flowlet_entries_.at(flowlet_index(sat, packet_id));
        view.flowlet_id =
            (static_cast<std::uint64_t>(packet.arrival.flow_id.value) << 32U) ^
            entry.flowlet_seq;
    } else if (routing_ == RoutingKind::flowlet_ecmp && config_.flowlet_gap_s == 0.0 &&
               config_.proc_delay_s > 0.0) {
        // One packet per flowlet. A held retry retains the same tie key.
        view.flowlet_id =
            (static_cast<std::uint64_t>(packet.arrival.flow_id.value) << 32U) ^
            packet.flow_sequence;
    } else {
        view.flowlet_id = packet.arrival.flow_id.value;
    }
    view.source = ground_point(packet.arrival.src_cell);
    view.destination = ground_point(packet.arrival.dst_cell);
    if (routing_ == RoutingKind::dbpr || uses_inference_policy(routing_) ||
        learning_.mode == LearningMode::train) {
        view.subpoint = geometry_.subpoint(sat, at);
    }
    if (routing_ == RoutingKind::llb) {
        view.destination_anchor = cell_destination_anchor_.at(packet.arrival.dst_cell.value);
    }
    view.dbpr_rect_box = config_.dbpr_rect_box;
    view.dbpr_progress_bits_per_km = config_.dbpr_progress_bits_per_km;
    view.brace_kappa = config_.brace_kappa;
    view.elb_warning = config_.elb_warning;
    view.elb_busy = config_.elb_busy;
    view.elb_reduction = config_.elb_reduction;
    view.elb_hysteresis = config_.elb_hysteresis;
    view.elb_recovery_reduction = config_.elb_recovery_reduction;
    view.ddv_diag = &ddv_diag_;
    view.max_hops = config_.max_hops;
    view.p04_params = config_.routing_params;
    if (local_telemetry_snapshot_active()) {
        const LocalTelemetrySnapshot& snapshot =
            local_telemetry_snapshot(sat);
        for (Direction direction : directions) {
            const std::size_t dir = index(direction);
            view.ddv_waiting_bits[dir] =
                snapshot.waiting_data_bits[dir] +
                snapshot.waiting_control_bits[dir];
        }
        view.ddv_snapshot_age_s = std::max(0.0, at - snapshot.time);
        view.ddv_local_queue_from_adv = true;
    } else if (config_.control.ddv_local_queue_from_adv) {
        const LocalQueues& snapshot =
            ddv_local_queue_snapshots_.at(sat.value);
        view.ddv_waiting_bits = snapshot.bits;
        view.ddv_snapshot_age_s = std::max(0.0, at - snapshot.time);
        view.ddv_local_queue_from_adv = true;
    }
    view.brace_a1 = config_.brace_a1;
    view.brace_a2 = config_.brace_a2;
    view.brace_chi1 = config_.brace_chi1;
    view.brace_chi2 = config_.brace_chi2;
    view.brace_epsilon = config_.brace_epsilon;
    view.brace_max_detour_hops = config_.brace_max_detour_hops;
    view.detour_radius = config_.control.vis_k;
    view.brace_history_len = config_.brace_history_len;
    const bool full_tabu =
        config_.tabu_history_mode == TabuHistoryMode::full;
    if (uses_periodic_visited() || full_tabu) {
        const auto found = periodic_visited_.find(packet_id.value);
        if (found != periodic_visited_.end()) {
            view.visited_sats = found->second;
        }
    }
    view.tabu_history_full = full_tabu;
    if (full_tabu || config_.tabu_history_len > 0) {
        view.tabu_fallback_count = &tabu_fallback_count_;
    }
    if (routing_ == RoutingKind::brace_oracle) {
        view.oracle_period_means = period_last_mean_;
    }
    view.attempt_isl_admission =
        local_telemetry_snapshot_active() ||
        config_.routing_params.attempt_isl_admission;
    view.beta_q = config_.control.ddv_beta_q;
    view.dtdr_avoid_ttl_s = config_.control.dtdr_avoid_ttl_s;
    view.beta_tau_max_s = config_.control.ddv_tau_max_s;
    {
        PacketMeta& meta = packet_meta_.at(packet_id.value);
        view.recent_sats =
            std::span<const SatId>(meta.recent_sats.data(), meta.recent_count);
        view.tabu_history_len = config_.tabu_history_len;
        if (routing_ == RoutingKind::ddv_selective_escape) {
            view.p04_best_orbital_delay_s = &meta.best_orbital_delay_s;
            view.p04_stagnation_hops_ptr = &meta.stagnation_hops;
            view.p04_last_stag_hop_ptr = &meta.last_stag_hop;
            view.p04_stagnation_hops = meta.stagnation_hops;
        }
    }
    if (routing_ == RoutingKind::ddv_selective_escape &&
        config_.routing_params.p04_flow_hysteresis_s > 0.0 &&
        !p04_flow_cache_.empty()) {
        const P04FlowSlot& slot = p04_flow_cache_[sat.value][
            p04_slot_index(packet.arrival.flow_id)];
        if (slot.valid && slot.flow_id == packet.arrival.flow_id.value &&
            at - slot.last_seen_s <= config_.routing_params.p04_flow_idle_s) {
            view.p04_flow_preferred_valid = true;
            view.p04_flow_preferred_dir = slot.preferred_dir;
        }
    }
    if (config_.control.enable_ddv && !cells_.empty()) {
        const std::size_t offset = static_cast<std::size_t>(sat.value) * cells_.size();
        if (offset + cells_.size() <= ddv_potential_.size()) {
            view.cell_potential =
                std::span<const float>(ddv_potential_.data() + offset, cells_.size());
        }
    }
    if (orbital_enabled) {
        refresh_orbital_links(at);
        view.orbital_destination_sat = orbital_anchor_for(packet.arrival.dst_cell, sat);
        if (config_.routing_params.multi_egress_anycast &&
            view.orbital_destination_sat.has_value()) {
            const auto component = orbital_components_[sat.value];
            view.orbital_destination_sats =
                orbital_cell_anchors_.at(packet.arrival.dst_cell.value)
                    .visible_by_component.at(component);
        }
        view.orbital_link_delay_s = orbital_link_delay_s_;
        view.orbital_snapshot_at = orbital_snapshot_at_;
        if (routing_ == RoutingKind::dbpr_ddd_control && ddd_ &&
            view.orbital_destination_sat.has_value()) {
            if (ddd_->contains(packet_id)) {
                const SatId ingress = ddd_->source(packet_id);
                const FlowId flow = packet.arrival.flow_id;
                const double local = ddd_->backlog(sat, flow);
                const Neighbors& peers = topology_.neighbors(sat);
                for (Direction direction : directions) {
                    const auto& peer = peers[index(direction)];
                    if (!peer.has_value()) {
                        continue;
                    }
                    if (!grid_rectangle(ingress, *view.orbital_destination_sat,
                                        *peer, config_.orbit)) {
                        continue;
                    }
                    const auto entry = view.cache.lookup(*peer, at);
                    if (!entry.has_value() || entry->hops != 1U ||
                        !entry->advertisement.ddd_report) {
                        continue;
                    }
                    view.ddd_pressure[index(direction)] =
                        local - entry->advertisement.ddd_report->get(flow);
                }
            }
        }
    }
    const LinkConfig& isl_link = config_.links[0];
    const bool snapshot_active = local_telemetry_snapshot_active();
    const LocalTelemetrySnapshot* snapshot =
        snapshot_active ? &local_telemetry_snapshot(sat) : nullptr;
    for (Direction direction : directions) {
        const std::size_t dir = index(direction);
        Bits waiting_data = 0;
        Bits waiting_control = 0;
        bool available = false;
        double delay = infinity;
        double effective_rate = 0.0;
        double propagation = infinity;
        if (snapshot_active) {
            waiting_data = snapshot->waiting_data_bits[dir];
            waiting_control = snapshot->waiting_control_bits[dir];
            available = snapshot->link_available[dir];
            if (available) {
                effective_rate = snapshot_isl_rate_bps(sat, direction, at);
                propagation = snapshot_isl_propagation(sat, direction, at);
                if (!(effective_rate > 0.0) ||
                    !std::isfinite(propagation)) {
                    available = false;
                    effective_rate = 0.0;
                    propagation = infinity;
                } else {
                    delay = static_cast<double>(waiting_data + waiting_control) /
                                effective_rate +
                            propagation;
                }
            }
        } else {
            const std::uint32_t resource =
                isl_resource_index(sat, direction);
            const Resource& queue = resources_.at(resource);
            const auto& physics = isl_route_physics(sat, direction, at);
            waiting_data = queue.waiting_data_bits;
            waiting_control = queue.waiting_control_bits;
            available = physics.available;
            effective_rate = physics.rate_bps;
            propagation = physics.propagation_s;
            delay = physics.rate_bps > 0.0
                ? static_cast<double>(queue_bits_for_route(resource)) /
                          physics.rate_bps +
                      physics.propagation_s
                : infinity;
        }
        view.links[dir] = LinkState{
            waiting_data,
            isl_link.buffer_bits,
            delay,
            available,
            waiting_control,
            isl_link.drop_policy};
        if (learning_.model.observation == ObservationKind::edge_tree ||
            learning_.model.observation == ObservationKind::flat_edge_slots ||
            learning_.reward.kind == RewardKind::excess_delay ||
            config_.flowlet_asymmetric_hysteresis ||
            routing_ == RoutingKind::ddv ||
            predict_rl_queues() ||
            routing_ == RoutingKind::ddv_causal_pred ||
            routing_ == RoutingKind::ddv_loop_escape ||
            routing_ == RoutingKind::ddv_selective_escape ||
            routing_ == RoutingKind::shortest_propagation ||
            routing_ == RoutingKind::dtdr_local ||
            routing_ == RoutingKind::elb_transition_control) {
            view.links[dir].effective_rate_bps = effective_rate;
            view.links[dir].propagation_s = propagation;
        }
    }
    if (routing_ == RoutingKind::ddv_causal_pred ||
        routing_ == RoutingKind::ddv_loop_escape ||
        routing_ == RoutingKind::ddv_selective_escape || predict_rl_queues()) {
        const Bits buffer = config_.links[0].buffer_bits;
        if (snapshot_active ||
            config_.control.ddv_local_queue_from_adv) {
            const CausalQueuePrediction& prediction =
                causal_queue_prediction_.at(sat.value);
            for (Direction direction : directions) {
                const std::size_t dir = index(direction);
                const double rate = view.links[dir].effective_rate_bps;
                const Time elapsed =
                    std::max(0.0, at - prediction.updated_at[dir]);
                const Bits drained = causal_service_bits(rate, elapsed);
                Bits predicted = prediction.bits[dir] > drained
                    ? prediction.bits[dir] - drained : 0;
                if (buffer > 0 && predicted > buffer) {
                    predicted = buffer;
                }
                view.ddv_predicted_waiting_bits[dir] = predicted;
            }
        } else {
            for (Direction direction : directions) {
                const std::size_t dir = index(direction);
                view.ddv_predicted_waiting_bits[dir] = saturated_bits_add(
                    view.links[dir].waiting_bits,
                    view.links[dir].waiting_control_bits);
            }
        }
    }
    if (routing_ == RoutingKind::brace_control ||
        routing_ == RoutingKind::brace_oracle ||
        routing_ == RoutingKind::elb_periodic_control) {
        if (routing_ != RoutingKind::elb_periodic_control) {
            view.brace_diag = &brace_diag_;
        }
        if (config_.brace_freeze_slow_weights) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(sat.value) << 32U) |
                static_cast<std::uint64_t>(packet.arrival.dst_cell.value);
            const Time period_start_s = period_tick_ > 0
                ? static_cast<Time>(period_tick_ - 1U) *
                      config_.brace_period_s
                : 0.0;
            bool allow_period_lock = true;
            if (at < period_start_s + config_.control.interval_s) {
                const Neighbors& peers = topology_.neighbors(sat);
                for (const auto& peer : peers) {
                    if (!peer.has_value()) {
                        continue;
                    }
                    const auto neighbor_entry =
                        view.cache.lookup(*peer, at);
                    if (!neighbor_entry.has_value() ||
                        neighbor_entry->advertisement.generated_at <
                            period_start_s - 1e-9) {
                        allow_period_lock = false;
                        break;
                    }
                }
            }
            const auto found =
                brace_frozen_slow_weights_cache_.find(key);
            if (found != brace_frozen_slow_weights_cache_.end()) {
                view.brace_frozen_slow_weights = found->second;
            } else {
                const std::array<double, 4> weights =
                    route_scratch_.brace_slow_weights(view, routing_);
                bool has_positive = false;
                for (double weight : weights) {
                    if (std::isfinite(weight) && weight > 0.0) {
                        has_positive = true;
                        break;
                    }
                }
                if (has_positive) {
                    if (allow_period_lock) {
                        brace_frozen_slow_weights_cache_.emplace(key, weights);
                    }
                    view.brace_frozen_slow_weights = weights;
                }
            }
        }
    }
    return view;
}

ActionMask Kernel::Impl::action_mask(SatId sat, PacketId packet, Time at) {
    const RouteView view = make_route_view(sat, packet, at);
    return mask_for_route_view(view, packet);
}

ActionMask certified_edges(const ActionMask& physical, const Neighbors& peers,
                           std::span<const std::uint32_t> hops, std::uint32_t remaining) {
    if (physical[0] || !remaining || hops.empty()) return physical;
    ActionMask feasible{};
    for (std::size_t d = 0; d < peers.size(); ++d) {
        if (physical[d+1] && peers[d] && peers[d]->value < hops.size())
            feasible[d+1] = hops[peers[d]->value] < remaining;
    }
    return mask_has_action(feasible) ? feasible : physical;
}

Kernel::Impl::DecisionContext Kernel::Impl::decision_context(
    RouteView& route, const ActionMask& physical_legal, PacketId packet) {
    DecisionContext context;
    context.legal = physical_legal;
    // Apply the same mask at dispatch and at replay settlement, including
    // when the serial processor rebuilds the route after a delay.
    if (learning_.certified_hop_feasibility_mask && !physical_legal[index(Action::deliver)] &&
        route.hop_count < route.max_hops) {
        const auto hops = route_scratch_.orbital_hops(route);
        const auto& peers = topology_.neighbors(route.sat);
        const auto feasible = certified_edges(physical_legal, peers, hops,
                                               route.max_hops - route.hop_count);
        context.legal = feasible;
        if (learning_.model.v2() && !history_.empty()) {
            // Only audit old exclusions after fixing the real mask.
            const auto& history = history_.at(packet.value);
            ActionMask recent{};
            unsigned excluded = 0, kept = 0;
            for (unsigned d = 0; d < 4; ++d) if (physical_legal[d+1]) {
                recent[d+1] = peers[d] && history.visits(*peers[d]).first;
                if (recent[d+1]) ++excluded;
                else ++kept;
            }
            auto& c = diagnostics_.counts;
            c["shadow_excluded"] += excluded;
            c["shadow_fail_open"] += excluded && !kept;
            if (kept && excluded && std::count(feasible.begin(), feasible.end(), true) == 1)
                for (unsigned a = 1; a <= 4; ++a)
                    c["shadow_sole_feasible_removed"] += feasible[a] && recent[a];
        }
    }
    const bool needs_prior =
        routing_ == RoutingKind::residual_bp ||
        (routing_ == RoutingKind::hybrid_table_dql &&
         config_.routing_params.hybrid_residual_prior);
    if (!needs_prior || !mask_has_action(physical_legal)) {
        return context;
    }

    RoutePrior prior = route_scratch_.dbpr_prior(route, physical_legal);
    std::size_t supported = 0;
    for (std::size_t action_index = 0; action_index < prior.support.size();
         ++action_index) {
        supported += prior.support[action_index] ? 1U : 0U;
    }
    if (supported != 0) {
        context.prior.emplace(std::move(prior));
    }
    return context;
}

ActionMask Kernel::Impl::mask_for_route_view(const RouteView& view, PacketId id) const {
    const bool edge_or_slots =
        learning_.model.observation == ObservationKind::edge_tree ||
        learning_.model.observation == ObservationKind::flat_edge_slots;
    ActionMask mask{};
    if (edge_or_slots) {
        // Filter zero-rate links BEFORE legal_actions so Tabu fallback never
        // gets invalidated by post-hoc zero-rate stripping.
        RouteView filtered = view;
        for (Direction direction : directions) {
            if (!(filtered.links[index(direction)].effective_rate_bps > 0.0)) {
                filtered.links[index(direction)].available = false;
            }
        }
        mask = legal_actions(filtered);
    } else {
        mask = legal_actions(view);
    }
    const bool collapse_deliver =
        edge_or_slots ||
        (uses_inference_policy(routing_) &&
         (learning_.mode == LearningMode::frozen ||
          learning_.force_direct_delivery));
    if (collapse_deliver && mask[index(Action::deliver)]) {
        mask = {};
        mask[index(Action::deliver)] = true;
    }
    const Bits bits = view.packet_bits;
    if (mask[index(Action::deliver)]) {
        if (!view.direct_delivery) {
            throw std::logic_error(
                "legal_actions admitted deliver without a visible admitting downlink");
        }
    }
    for (Direction direction : directions) {
        if (!mask[index(action(direction))]) {
            continue;
        }
        const auto neighbor =
            view.topology.neighbors(view.sat).at(index(direction));
        if (!neighbor || !view.links[index(direction)].available ||
            (!view.attempt_isl_admission &&
             !admits(isl_resource_index(view.sat, direction), bits))) {
            throw std::logic_error(
                "legal_actions admitted an unavailable or full ISL direction");
        }
        if (view.tabu_history_len == 0 && !view.tabu_history_full &&
            view.previous && neighbor->value == view.previous->value) {
            throw std::logic_error("legal_actions admitted an immediate reverse hop");
        }
    }
    if (!recent_.empty()) {
        return recent_.at(id.value).filter(mask, view.topology.neighbors(view.sat));
    }
    return mask;
}

std::optional<std::span<const float>> Kernel::Impl::settle_previous_decision(
    PacketId packet_id, SatId sat, const RouteView& route, Time at,
    const ActionMask& next_legal) {
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (learning_.mode != LearningMode::train || !meta.decision.active) {
        return std::nullopt;
    }
    auto& next = decision_state_scratch_.at(
        observation_agent_index(meta.decision.agent));
    ObservationView observation =
        make_observation_view(route, sat, at, packet_id);
    observation.edge_legal = next_legal;
    observation_builder_.build(learning_.model.observation, observation, next);
    finish_decision(packet_id, sat, next, at, std::nullopt, &next_legal);
    return std::span<const float>(next.data(), next.size());
}

Bits Kernel::Impl::wire_bits(PacketId id, ResourceKind kind) const {
    return packets_.get(id).arrival.bits + (corridor_ && kind == ResourceKind::isl ? 256 : 0);
}

CorridorLocal Kernel::Impl::corridor_local(unsigned u, unsigned dst, Time at) const {
    const SatId sat{u};
    CorridorLocal local;
    local.exit_down = downlink_rate(sat,CellId{dst},at) <= 0;
    const auto& prediction = causal_queue_prediction_[u];
    const bool learned_obs = corridor_ && corridor_->is_learned();
    const double isl_buf_bits = static_cast<double>(std::max<Bits>(1, config_.links[0].buffer_bits));
    if (learned_obs && !ddv_potential_.empty()) {
        const std::size_t idx = static_cast<std::size_t>(u) * cells_.size() + dst;
        if (idx < ddv_potential_.size()) {
            local.self_ddv = ddv_potential_[idx];
        }
    }
    for (auto d : directions) {
        const auto i = index(d);
        const auto peer = topology_.neighbors(sat)[i];
        if (!peer) continue;
        // Immediate local hardware alarm. Never probe a remote port.
        if (!isl_available(sat,d,at)) local.failed.emplace(u,peer->value);
        const double rate = local_telemetry_snapshot_active()
            ? snapshot_isl_rate_bps(sat,d,at) : config_.links[0].constant_bps;
        if (rate > 0) {
            const auto drained = causal_service_bits(rate,std::max(0.,at-prediction.updated_at[i]));
            const auto rem_bits = std::max<Bits>(0,prediction.bits[i]-drained);
            local.waits[i] = rem_bits/rate;
            if (learned_obs) {
                local.occ[i] = std::clamp(static_cast<double>(rem_bits) / isl_buf_bits, 0.0, 1.0);
            }
        }
    }
    if (config_.control.enabled) {
        const auto& inbox = caches_.at(u);
        for (auto origin : inbox.known_origins()) {
            const auto entry = inbox.lookup(origin,at);
            if (!entry || origin == sat) continue;
            for (auto d : directions) {
                auto peer = topology_.neighbors(origin)[index(d)];
                if (peer && !std::isfinite(entry->advertisement.propagation_s[index(d)]))
                    local.failed.emplace(origin.value,peer->value);
            }
        }
        if (learned_obs) {
            for (auto d : directions) {
                const auto i = index(d);
                const auto peer = topology_.neighbors(sat)[i];
                if (!peer) continue;
                const auto entry = inbox.lookup(*peer, at);
                if (!entry) continue;
                local.nbr_valid[i] = true;
                local.nbr_aoi[i] = entry->aoi(at);
                if (dst < entry->advertisement.cell_potential.size()) {
                    local.nbr_ddv[i] = entry->advertisement.cell_potential[dst];
                }
                for (auto d2 : directions) {
                    const auto j2 = index(d2);
                    const auto next = topology_.neighbors(*peer)[j2];
                    if (!next) continue;
                    const Bits b2 = entry->advertisement.buffer_bits[j2];
                    if (b2 > 0) {
                        local.second_hop_occ[{peer->value, next->value}] = std::clamp(
                            static_cast<double>(entry->advertisement.queue_bits[j2]) /
                                static_cast<double>(b2),
                            0.0, 1.0);
                    }
                }
            }
        }
    }
    return local;
}

void Kernel::Impl::corridor_forward(PacketId id, SatId sat, Time at) {
    using H = CorridorPacketState;
    const auto& packet = packets_.get(id);
    const auto dst = packet.arrival.dst_cell;
    const auto& h = corridor_->packets[id.value];
    const unsigned j = h.wire[H::cursor];
    if (j != packet.hops || j > h.wire[H::hops])
        throw std::logic_error("corridor cursor/hop mismatch");
    if (outage_scale_node(sat,at) <= 0) {
        terminate_packet(id,Fate::outage_loss_in_flight,at);
        return;
    }
    const bool failed = j == h.wire[H::hops] ? downlink_rate(sat,dst,at) <= 0
                                             : !isl_available(sat,h.direction(j),at);
    if (failed && !corridor_->repair(id,sat.value,dst.value,
                                     corridor_local(sat.value,dst.value,at),at)) {
        terminate_packet(id,Fate::outage_loss_in_flight,at);
        return;
    }
    forward_action(id,sat,j == h.wire[H::hops] ? Action::deliver : action(h.direction(j)),at);
}

void Kernel::Impl::detach_failed_waiters(Resource& r, Time at) {
    if (r.kind != ResourceKind::isl && r.kind != ResourceKind::downlink) return;
    const SatId sat{r.sat};
    if (r.kind == ResourceKind::isl) {
        if (isl_available(sat,static_cast<Direction>(r.direction),at)) return;
        // Cancel queued return packets only. In-service data retains the
        // existing physical pause/loss rules and never gets a free restart.
        unsigned prev_ctrl = 0;
        for (auto next = r.control_head; next;) {
            const unsigned id = next-1;
            auto& task = control_tasks_[id];
            next = task.queue_next;
            if (corridor_->returning.contains(task.generation)) {
                integrate_queue(r, at);
                if (prev_ctrl) control_tasks_[prev_ctrl-1].queue_next = next;
                else r.control_head = next;
                if (!next) r.control_tail = prev_ctrl;
                r.waiting_control_bits -= task.wire_bits;
                if (r.waiting_control_bits < 0) {
                    throw std::logic_error("corridor feedback waiting_control_bits underflow");
                }
                request_held_queue_retry(r, at);
                task.queue_next = 0;
                // Mark detached before release_control_task so it does not attempt a second queue unlink.
                task.phase = ControlTask::Phase::servicing;
                ++control_.dropped;
                release_control_task(id);
            } else {
                prev_ctrl = id+1;
            }
        }
    }
    std::vector<PacketId> retry;
    unsigned previous = 0;
    for (auto next = r.data_head; next;) {
        const PacketId id{next-1};
        auto& meta = packet_meta_[id.value];
        auto& packet = packets_.get(id);
        next = meta.queue_next;
        if (r.kind == ResourceKind::downlink && downlink_rate(sat,packet.arrival.dst_cell,at)>0) {
            previous = id.value+1;
            continue;
        }
        integrate_queue(r,at);
        if (previous) packet_meta_[previous-1].queue_next = next;
        else r.data_head = next;
        if (!next) r.data_tail = previous;
        r.waiting_data_bits -= wire_bits(id,r.kind);
        meta.queue_next = 0;
        add_queue_wait(packet,meta,at-meta.queued_at,r.kind);
        corridor_->packets[id.value].mark_wait(at-meta.queued_at);
        meta.queued_at = infinity;
        retry.push_back(id);
    }
    if (!retry.empty()) update_isl_queue_slope(r,at);
    for (auto id : retry) corridor_forward(id,sat,at);
}

void Kernel::Impl::forward_action(PacketId packet_id, SatId sat,
                                  Action action, Time at) {
    PacketMeta& meta = packet_meta_[packet_id.value];
    meta.path_hash = fnv1a_mix(meta.path_hash, sat.value);
    meta.path_hash = fnv1a_mix(
        meta.path_hash,
        static_cast<std::uint64_t>(static_cast<std::uint8_t>(action)));
    if (action == Action::deliver) {
        meta.path_hash = fnv1a_mix(meta.path_hash, sat.value);
    }
    if (action == Action::deliver) {
        enqueue_data(downlink_resource_index(sat), packet_id, at,
                     Fate::access_queue_full);
        return;
    }
    const Direction direction = directions[index(action) - 1U];
    if (routing_ == RoutingKind::ddv_selective_escape &&
        config_.routing_params.p04_flow_hysteresis_s > 0.0 &&
        !p04_flow_cache_.empty()) {
        const FlowId flow = packets_.get(packet_id).arrival.flow_id;
        P04FlowSlot& slot =
            p04_flow_cache_[sat.value][p04_slot_index(flow)];
        slot.flow_id = flow.value;
        slot.last_seen_s = at;
        slot.preferred_dir = direction;
        slot.valid = true;
    }
    const std::uint32_t resource_id = isl_resource_index(sat, direction);
    double mab_cost_s = infinity;
    if (routing_ == RoutingKind::skylink_mab) {
        const bool snapshot_active = local_telemetry_snapshot_active();
        const double rate = snapshot_active
            ? snapshot_isl_rate_bps(sat, direction, at)
            : isl_rate(sat, direction, at);
        const double propagation = snapshot_active
            ? snapshot_isl_propagation(sat, direction, at)
            : isl_propagation(sat, direction, at);
        if (rate > 0.0 && std::isfinite(rate) && std::isfinite(propagation)) {
            const double local_wait =
                static_cast<double>(queue_bits_for_route(resource_id)) / rate;
            const double transmission =
                static_cast<double>(packets_.get(packet_id).arrival.bits) / rate;
            mab_cost_s = local_wait + transmission + propagation;
        }
    }
    if (routing_ == RoutingKind::ddv_causal_pred ||
        routing_ == RoutingKind::ddv_loop_escape ||
        routing_ == RoutingKind::ddv_selective_escape || corridor_ || predict_rl_queues()) {
        record_causal_dispatch(
            sat, direction, wire_bits(packet_id, ResourceKind::isl), at);
    }
    const bool observe = routing_ == RoutingKind::skylink_mab && std::isfinite(mab_cost_s);
    const bool strict = observe && config_.routing_params.skylink_snapshot_feedback &&
                        local_telemetry_snapshot_active();
    bool penalty = false;
    std::uint64_t evictions_before = 0;
    if (observe) {
        const Bits bits = packets_.get(packet_id).arrival.bits;
        if (strict) {
            penalty = snapshot_isl_would_reject_or_evict(sat, direction, bits);
        } else {
            penalty = !admits(resource_id, bits);
            evictions_before = head_drop_evictions_;
        }
    }
    enqueue_data(resource_id, packet_id, at, Fate::isl_queue_full);
    if (observe) {
        if (penalty || (!strict && head_drop_evictions_ != evictions_before)) {
            ++skylink_feedback_penalties_;
            mab_cost_s += mab_full_queue_penalty_s;
        }
        route_scratch_.observe_mab(sat, direction, mab_cost_s);
    }
}

std::optional<Action> Kernel::Impl::choose_and_forward(
    PacketId packet_id, SatId sat, RouteView& route,
    const ActionMask& legal, const RoutePrior* prior, Time at,
    HeldRouteRetries* held_retries, std::span<const float> prebuilt_obs) {
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    last_sdsrl_pmf_valid_ = false;
    const bool edge_tree = learning_.model.observation == ObservationKind::edge_tree;
    const bool exhausted = packet.hops >= config_.max_hops;
    if ((edge_tree || (exhausted && uses_inference_policy(routing_))) &&
        legal[index(Action::deliver)]) {
        ++decisions_;
        meta.decision_requested_at = infinity;
        if (config_.granularity == DecisionGranularity::flowlet) {
            remember_flowlet(packet_id, sat, meta.sat_arrival_at, Action::deliver,
                             &route);
        }
        forward_action(packet_id, sat, Action::deliver, at);
        return Action::deliver;
    }
    if (exhausted && uses_inference_policy(routing_)) {
        terminate_packet(packet_id, Fate::hop_limit, at);
        return std::nullopt;
    }
    const std::size_t agent_index = observation_agent_index(sat);
    auto& scratch = decision_state_scratch_.at(agent_index);
    if (uses_inference_policy(routing_) || learning_.mode == LearningMode::train) {
        const bool reuse_prebuilt =
            !prebuilt_obs.empty() &&
            config_.proc_delay_s == 0.0 &&
            !edge_tree &&
            routing_ != RoutingKind::hybrid_table_dql &&
            config_.granularity != DecisionGranularity::flowlet &&
            packet.hops < config_.max_hops &&
            prebuilt_obs.size() == scratch.size();
        if (reuse_prebuilt) {
            if (prebuilt_obs.data() != scratch.data()) {
                std::copy(prebuilt_obs.begin(), prebuilt_obs.end(), scratch.begin());
            }
        } else {
            ObservationView observation =
                make_observation_view(route, sat, at, packet_id);
            observation.edge_legal = legal;
            observation_builder_.build(learning_.model.observation, observation, scratch);
        }
    }
    std::optional<Action> selected;
    if (packet.hops >= config_.max_hops) {
        if (!legal[index(Action::deliver)]) {
            terminate_packet(packet_id, Fate::hop_limit, at);
            return std::nullopt;
        }
        selected = Action::deliver;
    } else {
        selected = choose_action(packet_id, route, packet, legal, at, scratch,
                                 prior, held_retries);
    }
    if (!selected) {
        hold_packet(packet_id, route, classify_hold_reason(route, true));
        return std::nullopt;
    }
    if (!is_legal(*selected, legal)) {
        throw std::logic_error("selected forwarding action is outside the kernel mask");
    }
    if (edge_tree) {
        // Settle only at a real ISL decision event. A hold or a forced
        // downlink keeps the transition active until an action or a fate.
        double next_potential = 0.0;
        if (learning_.mode == LearningMode::train && learning_.edge_pbrs_weight > 0) {
            const auto delays = learning_.edge_outage_aware_reward
                ? outage_aware_delays(route)
                : route_scratch_.orbital_delays(route);
            next_potential = topology_potential(delays, sat);
        }
        finish_decision(packet_id, sat, scratch, at, std::nullopt, &legal, next_potential);
        if (learning_.model.v2() || store_) audit_edge(packet_id, route, *selected, legal, scratch);
        if (meta.sample)
            store_->record(*meta.sample, at, scratch, legal, *selected,
                           last_choice_.probability, last_choice_.explored);
        record_edge_decision(packet_id, route, legal, *selected, scratch);
    } else if (config_.proc_delay_s > 0.0) {
        // Only a successful decision_done ends the previous interval. A
        // failed retry, processor queue or hold must not leave a time gap.
        finish_decision(packet_id, sat, scratch, at, std::nullopt, &legal);
    }
    start_decision(packet_id, sat, *selected, legal, scratch, at);
    if (learning_.model.edge_distributional_bins > 0U &&
        learning_.sdsrl_overtaking_weight > 0.0 &&
        !flow_dispatch_cache_.empty() && flow_slot_count_ != 0 &&
        *selected != Action::deliver && last_sdsrl_pmf_valid_) {
        update_flow_dispatch_cache(sat, packet_id, *selected, at,
                                   last_sdsrl_pmf_);
    }
    if (learning_.mode == LearningMode::train &&
        !edge_tree &&
        learning_.reward.kind == RewardKind::excess_delay) {
        double excess = 0.0;
        if (*selected != Action::deliver) {
            const auto& peers = topology_.neighbors(sat);
            const std::size_t dir = index(*selected) - 1U;
            if (peers[dir].has_value()) {
                constexpr double unreachable_s = 0.2;
                const auto delays = outage_aware_delays(route);
                const auto delay_of = [&](SatId s) {
                    return delays.empty() || !std::isfinite(delays[s.value])
                        ? unreachable_s : delays[s.value];
                };
                const double prop = std::isfinite(route.links[dir].propagation_s)
                    ? route.links[dir].propagation_s : 0.0;
                excess = std::max(0.0, prop + delay_of(*peers[dir]) - delay_of(sat));
            }
        }
        meta.decision.excess_delay_s = excess;
    }
    if (config_.granularity == DecisionGranularity::flowlet) {
        remember_flowlet(packet_id, sat, meta.sat_arrival_at, *selected, &route);
    }
    meta.decision_requested_at = infinity;
    forward_action(packet_id, sat, *selected, at);
    return selected;
}

void Kernel::Impl::schedule_decision_done(PacketId packet_id, SatId sat, Time at) {
    if (!(config_.proc_delay_s > 0.0)) {
        throw std::logic_error("zero-delay decision must use the direct path");
    }
    if (decision_token_counter_ ==
        std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("decision token space exhausted");
    }
    PacketMeta& meta = packet_meta_.at(packet_id.value);
    meta.phase = PacketPhase::decision_wait;
    meta.decision_pending = true;
    meta.decision_token = ++decision_token_counter_;
    meta.decision_requested_at = at;

    double delay = config_.proc_delay_s;
    if (config_.proc_jitter_max_scale > 1.0) {
        std::uniform_real_distribution<double> jitter(
            1.0, config_.proc_jitter_max_scale);
        delay *= jitter(jitter_prng_);
    }
    const Time ready_at =
        std::max(at, decision_free_at_.at(sat.value)) + delay;
    if (!std::isfinite(ready_at) || !(ready_at > at)) {
        throw std::logic_error("serial decision completion time is invalid");
    }
    decision_free_at_[sat.value] = ready_at;
    if (ready_at <= horizon_) {
        Event event{};
        event.time_s = ready_at;
        event.resource = sat.value;
        event.packet = packet_id.value;
        event.generation = meta.decision_token;
        event.kind = EventKind::decision_done;
        events_.push(event);
    }
}

void Kernel::Impl::process_decision_done(const Event& event) {
    if (event.resource >= config_.orbit.satellites) {
        throw std::out_of_range("decision event satellite out of range");
    }
    PacketMeta& meta = packet_meta_.at(event.packet);
    if (!meta.allocated || !meta.decision_pending ||
        meta.decision_token != event.generation ||
        meta.current_sat.value_or(SatId{event.resource}).value != event.resource) {
        return;
    }
    if (meta.phase != PacketPhase::decision_wait ||
        !std::isfinite(meta.decision_requested_at) ||
        event.time_s < meta.decision_requested_at) {
        throw std::logic_error("invalid serial-decision completion state");
    }
    const Time wait = event.time_s - meta.decision_requested_at;
    Packet& packet = packets_.get(PacketId{event.packet});
    add_unattributed_wait(packet, meta, wait, false);
    meta.proc_wait_s += wait;
    proc_wait_sum_s_ += wait;
    ++proc_wait_samples_;
    proc_waits_.push_back(wait);
    meta.decision_pending = false;
    meta.decision_token = 0;
    meta.phase = PacketPhase::queued;

    const SatId sat{event.resource};
    RouteView route = make_route_view(sat, PacketId{event.packet}, event.time_s);
    const ActionMask physical_legal = mask_for_route_view(route, PacketId{event.packet});
    const DecisionContext decision = decision_context(route, physical_legal, PacketId{event.packet});
    const RoutePrior* prior = decision.prior ? &*decision.prior : nullptr;
    const std::optional<std::uint32_t> flowlet_slot =
        config_.granularity == DecisionGranularity::flowlet
            ? std::optional<std::uint32_t>{
                  flowlet_index(sat, PacketId{event.packet})}
            : std::nullopt;
    const auto clear_pending = [&] {
        if (!flowlet_slot.has_value()) {
            return;
        }
        flowlet_entries_.at(*flowlet_slot).decision_pending = false;
        flush_flowlet_waiters(sat, *flowlet_slot, event.time_s);
    };
    if (!mask_has_action(decision.legal)) {
        // The normal selector is skipped on hold, including physical dead ends.
        if (routing_ == RoutingKind::dtdr && !plugin_) {
            (void)route_scratch_.select(routing_, route, decision.legal);
        }
        meta.decision_requested_at = infinity;
        clear_pending();
        hold_packet(PacketId{event.packet}, route,
                    classify_hold_reason(route, false));
        return;
    }
    const auto selected =
        choose_and_forward(PacketId{event.packet}, sat, route, decision.legal,
                           prior, event.time_s);
    if (selected) {
        if (flowlet_slot.has_value()) {
            flush_flowlet_waiters(sat, *flowlet_slot, event.time_s);
        }
    } else {
        clear_pending();
    }
}

std::uint32_t Kernel::Impl::flow_slot_for_packet(PacketId packet) const {
    const PacketMeta& meta = packet_meta_.at(packet.value);
    if (meta.trace_index >= flow_slot_by_trace_.size()) {
        throw std::logic_error("packet trace index has no dense flow slot");
    }
    return flow_slot_by_trace_[meta.trace_index];
}

std::uint32_t Kernel::Impl::flowlet_index(SatId sat, PacketId packet) const {
    if (config_.granularity != DecisionGranularity::flowlet ||
        flowlet_entries_.empty()) {
        throw std::logic_error("flowlet table is not enabled");
    }
    const std::size_t index =
        static_cast<std::size_t>(sat.value) * flow_slot_count_ +
        flow_slot_for_packet(packet);
    if (index >= flowlet_entries_.size() ||
        index > std::numeric_limits<std::uint32_t>::max()) {
        throw std::logic_error("flowlet table index out of range");
    }
    return static_cast<std::uint32_t>(index);
}

bool Kernel::Impl::lookup_flowlet(PacketId packet, SatId sat, Time at,
                                  const ActionMask& legal, Action& action,
                                  const RouteView* route) {
    FlowletEntry& entry = flowlet_entries_.at(flowlet_index(sat, packet));
    if (!std::isfinite(entry.last_arrival_s) ||
        at < entry.last_arrival_s ||
        at - entry.last_arrival_s > config_.flowlet_gap_s ||
        !is_legal(entry.action, legal)) {
        return false;
    }
    if (config_.flowlet_max_age_s > 0.0 &&
        (!std::isfinite(entry.started_at_s) ||
         at < entry.started_at_s ||
         at - entry.started_at_s >= config_.flowlet_max_age_s)) {
        return false;
    }
    if (routing_ == RoutingKind::dtdr && entry.action != Action::deliver) {
        const Direction direction = directions[index(entry.action) - 1U];
        const auto& peer = topology_.neighbors(sat)[index(direction)];
        if (peer.has_value() &&
            route_scratch_.is_avoided(
                sat, packets_.get(packet).arrival.dst_cell, *peer, at)) {
            return false;
        }
    }
    entry.broke_for_congestion = false;
    const bool cooldown_ready =
        std::isfinite(entry.started_at_s) &&
        at >= entry.started_at_s &&
        at - entry.started_at_s >= config_.flowlet_break_cooldown_s;
    if (entry.action != Action::deliver && cooldown_ready) {
        const std::size_t dir_idx = index(entry.action) - 1U;
        const CellId dst = packets_.get(packet).arrival.dst_cell;
        if (dead_end_ && dead_end_->is_marked(sat, dst, dir_idx, now_)) {
            return false;
        }
        if (config_.flowlet_ddv_reversal_break &&
            config_.control.enable_ddv &&
            !ddv_potential_.empty()) {
            const auto& peer = topology_.neighbors(sat)[dir_idx];
            const std::size_t cells = cells_.size();
            if (peer.has_value() && cells > 0 && dst.value < cells) {
                const double own = ddv_potential_[
                    static_cast<std::size_t>(sat.value) * cells + dst.value];
                const auto cached = caches_.at(sat.value).lookup(*peer, now_);
                if (cached.has_value() &&
                    cached->advertisement.cell_potential.size() == cells &&
                    cached->advertisement.cell_potential[dst.value] >=
                        own + config_.flowlet_ddv_reversal_margin_s) {
                    return false;
                }
            }
        }
    }
    if (!config_.flowlet_asymmetric_hysteresis &&
        config_.flowlet_congestion_break_ratio > 0.0 &&
        entry.action != Action::deliver &&
        cooldown_ready) {
        const Direction selected = directions[index(entry.action) - 1U];
        if (local_telemetry_snapshot_active()) {
            if (config_.links[0].buffer_bits > 0) {
                const double occupancy =
                    routing_ == RoutingKind::ddv_selective_escape
                        ? causal_predicted_occupancy(sat, selected, now_)
                        : static_cast<double>(
                              snapshot_queue_bits(sat, selected)) /
                              static_cast<double>(config_.links[0].buffer_bits);
                if (occupancy >= config_.flowlet_congestion_break_ratio) {
                    entry.broke_for_congestion = true;
                    return false;
                }
            }
        } else {
            const Resource& isl =
                resources_.at(isl_resource_index(sat, selected));
            if (isl.buffer_bits > 0) {
                const double occupancy =
                    static_cast<double>(isl.waiting_data_bits +
                                        isl.waiting_control_bits) /
                    static_cast<double>(isl.buffer_bits);
                if (occupancy >= config_.flowlet_congestion_break_ratio) {
                    entry.broke_for_congestion = true;
                    return false;
                }
            }
        }
    }
    if (config_.flowlet_asymmetric_hysteresis &&
        entry.action != Action::deliver) {
        ++module_activity_[1];
        const Direction direction = directions[index(entry.action) - 1U];
        double occupancy = 0.0;
        double slope = 0.0;
        if (local_telemetry_snapshot_active()) {
            const Bits buffer = config_.links[0].buffer_bits;
            occupancy = buffer > 0
                ? static_cast<double>(snapshot_queue_bits(sat, direction)) /
                      static_cast<double>(buffer)
                : 0.0;
            slope = snapshot_queue_slope(sat, direction);
        } else {
            const Resource& isl =
                resources_.at(isl_resource_index(sat, direction));
            occupancy = isl.buffer_bits > 0
                ? static_cast<double>(isl.waiting_data_bits +
                                      isl.waiting_control_bits) /
                      static_cast<double>(isl.buffer_bits)
                : 0.0;
            slope = isl_queue_slope(isl, now_);
        }
        const double age = std::isfinite(entry.started_at_s)
            ? at - entry.started_at_s
            : infinity;
        const double gap = at - entry.last_arrival_s;
        double best_alt = infinity;
        if (route != nullptr) {
            const auto delays = !config_.control.enable_ddv
                ? route_scratch_.orbital_delays(*route)
                : std::span<const double>{};
            const Neighbors& peers = topology_.neighbors(sat);
            for (Direction candidate : directions) {
                const auto& peer = peers[index(candidate)];
                const LinkState& link = route->links[index(candidate)];
                if (!peer.has_value() ||
                    !is_legal(leo_core::action(candidate), legal) ||
                    !link.available ||
                    !(link.effective_rate_bps > 0.0) ||
                    !std::isfinite(link.propagation_s)) {
                    continue;
                }
                double suffix = infinity;
                if (config_.control.enable_ddv) {
                    const auto entry_ad = caches_.at(sat.value).lookup(*peer, now_);
                    if (entry_ad.has_value() &&
                        entry_ad->advertisement.cell_potential.size() == cells_.size()) {
                        suffix = entry_ad->advertisement.cell_potential[
                            route->dst.value];
                    }
                }
                if (!std::isfinite(suffix) && !delays.empty() &&
                    std::isfinite(delays[peer->value])) {
                    suffix = delays[peer->value];
                }
                if (!std::isfinite(suffix)) {
                    continue;
                }
                best_alt = std::min(best_alt, link.propagation_s + suffix);
            }
        }
        const double path_difference =
            std::isfinite(best_alt)
                ? std::max(0.0, entry.cached_path_delay_s - best_alt)
                : infinity;
        if (entry.is_detour) {
            const bool shorter_available =
                std::isfinite(best_alt) &&
                best_alt + 1.0e-12 < entry.cached_path_delay_s;
            const bool safe_to_reorder = gap > path_difference;
            if (shorter_available && safe_to_reorder) {
                return false;
            }
        } else {
            const bool congested =
                occupancy >= config_.flowlet_detour_break_occ ||
                (occupancy >= config_.flowlet_slope_break_occ &&
                 slope >= config_.flowlet_slope_break_thresh);
            if (congested && age >= config_.flowlet_detour_cooldown_s) {
                entry.broke_for_congestion = true;
                return false;
            }
        }
    }
    action = entry.action;
    entry.last_arrival_s = at;
    return true;
}

void Kernel::Impl::remember_flowlet(PacketId packet, SatId sat, Time arrival_at,
                                    Action action, const RouteView* route) {
    if (!std::isfinite(arrival_at)) {
        throw std::logic_error("flowlet arrival timestamp must be finite");
    }
    FlowletEntry& entry = flowlet_entries_.at(flowlet_index(sat, packet));
    entry.last_arrival_s = arrival_at;
    entry.started_at_s = arrival_at;
    entry.action = action;
    entry.decision_pending = false;
    entry.is_detour = false;
    entry.broke_for_congestion = false;
    entry.cached_path_delay_s = 0.0;
    if (route == nullptr || action == Action::deliver ||
        !config_.flowlet_asymmetric_hysteresis) {
        return;
    }
    const Direction selected = directions[index(action) - 1U];
    const auto delays = !config_.control.enable_ddv
        ? route_scratch_.orbital_delays(*route)
        : std::span<const double>{};
    double selected_total = infinity;
    double best_alternative = infinity;
    const Neighbors& peers = topology_.neighbors(sat);
    for (Direction candidate : directions) {
        const auto& peer = peers[index(candidate)];
        const LinkState& link = route->links[index(candidate)];
        if (!peer.has_value() ||
            !link.available ||
            !(link.effective_rate_bps > 0.0) ||
            !std::isfinite(link.propagation_s)) {
            continue;
        }
        double suffix = infinity;
        if (config_.control.enable_ddv) {
            const auto entry_ad = caches_.at(sat.value).lookup(*peer, now_);
            if (entry_ad.has_value() &&
                entry_ad->advertisement.cell_potential.size() == cells_.size()) {
                suffix = entry_ad->advertisement.cell_potential[route->dst.value];
            }
        }
        if (!std::isfinite(suffix) && !delays.empty() &&
            std::isfinite(delays[peer->value])) {
            suffix = delays[peer->value];
        }
        if (!std::isfinite(suffix)) {
            continue;
        }
        const double total = link.propagation_s + suffix;
        if (candidate == selected) {
            selected_total = total;
        }
        if (route->previous && peer->value == route->previous->value) {
            continue;
        }
        best_alternative = std::min(best_alternative, total);
    }
    if (!std::isfinite(selected_total)) {
        return;
    }
    entry.cached_path_delay_s = selected_total;
    entry.is_detour =
        std::isfinite(best_alternative) &&
        best_alternative + 1.0e-12 < entry.cached_path_delay_s;
}

void Kernel::Impl::enqueue_flowlet_waiter(PacketId packet, SatId sat,
                                          std::uint32_t index, Time at) {
    PacketMeta& meta = packet_meta_.at(packet.value);
    meta.phase = PacketPhase::flowlet_wait;
    meta.current_sat = sat;
    meta.held_at = at;
    meta.flowlet_next = 0;
    const std::uint32_t encoded = packet.value + 1U;
    if (flowlet_wait_tail_.at(index) != 0) {
        packet_meta_.at(flowlet_wait_tail_.at(index) - 1U).flowlet_next = encoded;
    } else {
        flowlet_wait_head_.at(index) = encoded;
    }
    flowlet_wait_tail_.at(index) = encoded;
}

void Kernel::Impl::flush_flowlet_waiters(SatId sat, std::uint32_t index, Time at) {
    std::uint32_t encoded = flowlet_wait_head_.at(index);
    flowlet_wait_head_.at(index) = 0;
    flowlet_wait_tail_.at(index) = 0;
    while (encoded != 0) {
        const std::uint32_t packet_id = encoded - 1U;
        PacketMeta& meta = packet_meta_.at(packet_id);
        const std::uint32_t next = meta.flowlet_next;
        meta.flowlet_next = 0;
        if (meta.allocated && meta.phase == PacketPhase::flowlet_wait) {
            Packet& packet = packets_.get(PacketId{packet_id});
            if (!std::isfinite(meta.held_at) || at < meta.held_at) {
                throw std::logic_error("flowlet waiter timestamp moved backward");
            }
            add_unattributed_wait(packet, meta, at - meta.held_at, false);
            meta.held_at = infinity;
            meta.phase = PacketPhase::queued;
            route_packet(PacketId{packet_id}, sat, at);
        }
        encoded = next;
    }
}

void Kernel::Impl::route_arriving_packet(PacketId packet_id, SatId sat, Time at) {
    if (ddd_) {
        refresh_orbital_links(at);
        const auto& arrival = packets_.get(packet_id).arrival;
        const auto target = orbital_anchor_for(arrival.dst_cell, sat);
        const Vec3 position = satellite_position(sat, at);
        ddd_->arrive(packet_id, sat, arrival.flow_id, position,
                     target ? satellite_position(*target, at) : position);
    }
    // Set once per hop. Held packets and decision waiters keep this timestamp.
    packet_meta_[packet_id.value].sat_arrival_at = at;
    route_packet(packet_id, sat, at);
}

void Kernel::Impl::route_packet(PacketId packet_id, SatId sat, Time at,
                               HeldRouteRetries* held_retries) {
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    meta.current_sat = sat;
    push_recent_sat(meta, sat);
    const bool full_tabu =
        config_.tabu_history_mode == TabuHistoryMode::full;
    if (uses_periodic_visited() || full_tabu) {
        auto& visited = periodic_visited_[packet_id.value];
        if (visited.empty() || visited.back().value != sat.value) {
            visited.push_back(sat);
        }
    }
    if (corridor_ || config_.diag_track_packet_revisit) {
        auto& visited = revisit_visited_[packet_id.value];
        if (visited.empty() || visited.back().value != sat.value) {
            visited.push_back(sat);
        }
    }

    if (corridor_) {
        if (packet.hops == 0) {
            if (corridor_->is_learned()) {
                ++corridor_epoch_emitted_;
                if (packet.arrival.emit_time_s >= config_.warmup_s) ++corridor_epoch_steady_emitted_;
            }
            if (!corridor_->enter(packet_id, sat.value, packet.arrival, at)) {
                terminate_packet(packet_id, Fate::access_queue_full, at);
                return;
            }
        }
        corridor_forward(packet_id, sat, at);
        return;
    }

    // Bit-for-bit exact fast-path for flowlet delivery and flowlet cache hits:
    // skips full 4-direction RouteView/ActionMask construction when the single
    // cached flowlet egress or direct downlink is provably legal and active.
    if (config_.granularity == DecisionGranularity::flowlet &&
        learning_.mode != LearningMode::train &&
        !uses_periodic_visited() && !full_tabu &&
        !config_.flowlet_asymmetric_hysteresis && !dead_end_ &&
        routing_ != RoutingKind::hybrid_table_dql &&
        routing_ != RoutingKind::residual_bp &&
        recent_.empty() && !learning_.certified_hop_feasibility_mask &&
        packet.hops < config_.max_hops &&
        meta.phase != PacketPhase::held) {
        const bool snapshot_active = local_telemetry_snapshot_active();
        const bool can_deliver =
            packet_destination_visible(sat, packet.arrival.dst_cell, at) &&
            (snapshot_active ||
             admits(downlink_resource_index(sat), packet.arrival.bits));
        if (can_deliver) {
            if (learning_.model.observation == ObservationKind::edge_tree) {
                ++decisions_;
                meta.decision_requested_at = infinity;
                remember_flowlet(packet_id, sat, meta.sat_arrival_at,
                                 Action::deliver, nullptr);
            }
            forward_action(packet_id, sat, Action::deliver, at);
            return;
        }
        FlowletEntry& entry = flowlet_entries_.at(flowlet_index(sat, packet_id));
        const Time arr = meta.sat_arrival_at;
        if (!entry.decision_pending &&
            entry.action != Action::deliver &&
            std::isfinite(entry.last_arrival_s) &&
            arr >= entry.last_arrival_s &&
            arr - entry.last_arrival_s <= config_.flowlet_gap_s &&
            !(config_.flowlet_max_age_s > 0.0 &&
              (!std::isfinite(entry.started_at_s) ||
               arr < entry.started_at_s ||
               arr - entry.started_at_s >= config_.flowlet_max_age_s))) {
            const Direction dir = directions[index(entry.action) - 1U];
            const auto& neighbor = topology_.neighbors(sat)[index(dir)];
            bool dir_ok = neighbor.has_value();
            if (dir_ok) {
                if (config_.tabu_history_len == 0) {
                    dir_ok = !(meta.previous.has_value() &&
                               neighbor->value == meta.previous->value);
                } else {
                    const std::uint8_t count =
                        (meta.recent_count > 0 &&
                         meta.recent_sats[meta.recent_count - 1U].value == sat.value)
                            ? static_cast<std::uint8_t>(meta.recent_count - 1U)
                            : meta.recent_count;
                    const std::uint8_t limit = std::min<std::uint8_t>(
                        count, static_cast<std::uint8_t>(config_.tabu_history_len));
                    for (std::uint8_t k = 0; k < limit; ++k) {
                        if (meta.recent_sats[count - 1U - k].value == neighbor->value) {
                            dir_ok = false;
                            break;
                        }
                    }
                }
            }
            if (dir_ok && routing_ == RoutingKind::dtdr &&
                route_scratch_.is_avoided(
                    sat, packet.arrival.dst_cell, *neighbor, at)) {
                dir_ok = false;
            }
            if (dir_ok) {
                const std::uint32_t res_id = isl_resource_index(sat, dir);
                const bool edge_or_slots =
                    learning_.model.observation == ObservationKind::edge_tree ||
                    learning_.model.observation == ObservationKind::flat_edge_slots;
                bool phys_ok;
                if (snapshot_active) {
                    const bool available =
                        local_telemetry_snapshot(sat).link_available[index(dir)];
                    phys_ok = isl_pat_locked(sat, dir) && available &&
                        (!edge_or_slots ||
                         snapshot_isl_rate_bps(sat, dir, at) > 0.0);
                } else {
                    const auto& physics = isl_route_physics(sat, dir, at);
                    phys_ok = physics.available &&
                        (!edge_or_slots || physics.rate_bps > 0.0) &&
                        (config_.routing_params.attempt_isl_admission ||
                         admits(res_id, packet.arrival.bits));
                }
                if (phys_ok) {
                    bool cong_break = false;
                    const bool cooldown_ready =
                        std::isfinite(entry.started_at_s) &&
                        arr >= entry.started_at_s &&
                        arr - entry.started_at_s >= config_.flowlet_break_cooldown_s;
                    if (cooldown_ready &&
                        config_.flowlet_ddv_reversal_break &&
                        config_.control.enable_ddv &&
                        !ddv_potential_.empty()) {
                        const std::size_t cells = cells_.size();
                        const std::uint32_t dst_val = packet.arrival.dst_cell.value;
                        if (cells > 0 && dst_val < cells) {
                            const double own = ddv_potential_[
                                static_cast<std::size_t>(sat.value) * cells + dst_val];
                            const auto cached = caches_.at(sat.value).lookup(*neighbor, at);
                            if (cached.has_value() &&
                                cached->advertisement.cell_potential.size() == cells &&
                                cached->advertisement.cell_potential[dst_val] >=
                                    own + config_.flowlet_ddv_reversal_margin_s) {
                                cong_break = true;
                            }
                        }
                    }
                    if (!cong_break &&
                        config_.flowlet_congestion_break_ratio > 0.0 &&
                        cooldown_ready) {
                        if (snapshot_active) {
                            if (config_.links[0].buffer_bits > 0) {
                                const double occ =
                                    routing_ == RoutingKind::ddv_selective_escape
                                        ? causal_predicted_occupancy(sat, dir, now_)
                                        : static_cast<double>(
                                              snapshot_queue_bits(sat, dir)) /
                                              static_cast<double>(
                                                  config_.links[0].buffer_bits);
                                if (occ >= config_.flowlet_congestion_break_ratio) {
                                    cong_break = true;
                                }
                            }
                        } else {
                            const Resource& isl = resources_.at(res_id);
                            if (isl.buffer_bits > 0) {
                                const double occ =
                                    static_cast<double>(isl.waiting_data_bits +
                                                        isl.waiting_control_bits) /
                                    static_cast<double>(isl.buffer_bits);
                                if (occ >= config_.flowlet_congestion_break_ratio) {
                                    cong_break = true;
                                }
                            }
                        }
                    }
                    if (!cong_break) {
                        entry.broke_for_congestion = false;
                        entry.last_arrival_s = arr;
                        ++flowlet_reuses_;
                        forward_action(packet_id, sat, entry.action, at);
                        return;
                    }
                }
            }
        }
    }

    RouteView route = make_route_view(sat, packet_id, at);
    // Observe only real packet arrivals, including a blocked arrival before hold.
    // A full local downlink must not turn a visible destination into a dead end.
    if (dead_end_ && route.previous && meta.phase != PacketPhase::held &&
        packet.hops < config_.max_hops && !packet_destination_visible(sat, route.dst, at)) {
        std::array<Vec3, 4> positions{};
        const auto& peers = topology_.neighbors(sat);
        for (std::size_t dir = 0; dir < peers.size(); ++dir) {
            if (peers[dir]) positions[dir] = satellite_position(*peers[dir], at);
        }
        if (dead_end_->observe(route, satellite_position(sat, at), positions)) {
            ++module_activity_[4];
        }
    }
    const ActionMask physical_legal = mask_for_route_view(route, packet_id);
    const DecisionContext decision = decision_context(route, physical_legal, packet_id);
    const RoutePrior* prior = decision.prior ? &*decision.prior : nullptr;
    // Exhaustion is absorbing even at a physical dead end. Never settle a
    // continuation or schedule processing for a nonexistent next decision.
    // A forced downlink keeps the last ISL active until its physical fate.
    if (uses_inference_policy(routing_) && packet.hops >= config_.max_hops) {
        (void)choose_and_forward(packet_id, sat, route, decision.legal, prior, at);
        return;
    }
    if (!mask_has_action(decision.legal)) {
        // The normal selector is skipped on hold, including physical dead ends.
        if (routing_ == RoutingKind::dtdr && !plugin_) {
            (void)route_scratch_.select(routing_, route, decision.legal);
        }
        hold_packet(packet_id, route,
                    classify_hold_reason(route, false));
        return;
    }

    if (meta.phase == PacketPhase::held && std::isfinite(meta.held_at)) {
        if (at < meta.held_at) {
            throw std::logic_error("packet held timestamp moved backward");
        }
        const Time held_wait = at - meta.held_at;
        add_unattributed_wait(packet, meta, held_wait, true);
        attribute_held_wait(meta, held_wait);
        meta.held_at = infinity;
        meta.phase = PacketPhase::queued;
    }

    std::optional<std::span<const float>> settled_observation;
    if (learning_.model.observation == ObservationKind::edge_tree) {
        if (decision.legal[index(Action::deliver)]) {
            (void)choose_and_forward(packet_id, sat, route, decision.legal, prior, at);
            return;
        }
    } else if (config_.proc_delay_s == 0.0) {
        settled_observation =
            settle_previous_decision(packet_id, sat, route, at, decision.legal);
    }

    if (packet.hops >= config_.max_hops) {
        (void)choose_and_forward(packet_id, sat, route, decision.legal, prior, at);
        return;
    }

    if (routing_ == RoutingKind::hybrid_table_dql) {
        const auto table = hybrid_table_action(route, decision.legal, at);
        if (table.has_value()) {
            ++decisions_;
            ++hybrid_table_decisions_;
            record_first_hop_decision(packet_id, *table, at);
            if (config_.granularity == DecisionGranularity::flowlet) {
                remember_flowlet(packet_id, sat, meta.sat_arrival_at, *table, &route);
            }
            forward_action(packet_id, sat, *table, at);
            return;
        }
        ++rl_fallback_decisions_;
    }

    std::optional<std::uint32_t> flowlet_slot;
    if (config_.granularity == DecisionGranularity::flowlet) {
        if (decision.legal[index(Action::deliver)]) {
            forward_action(packet_id, sat, Action::deliver, at);
            return;
        }
        Action cached{};
        const std::uint32_t index = flowlet_index(sat, packet_id);
        flowlet_slot = index;
        if (lookup_flowlet(packet_id, sat, meta.sat_arrival_at, decision.legal, cached,
                           &route)) {
            ++flowlet_reuses_;
            forward_action(packet_id, sat, cached, at);
            return;
        }
        FlowletEntry& entry = flowlet_entries_.at(index);
        if (entry.decision_pending) {
            enqueue_flowlet_waiter(packet_id, sat, index, at);
            return;
        }
        if (entry.flowlet_seq == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("flowlet sequence space exhausted");
        }
        ++entry.flowlet_seq;
        route.flowlet_id =
            (static_cast<std::uint64_t>(packet.arrival.flow_id.value) << 32U) ^
            entry.flowlet_seq;
        entry.decision_pending = true;
    }

    if (config_.proc_delay_s > 0.0) {
        schedule_decision_done(packet_id, sat, at);
        return;
    }
    const std::span<const float> prebuilt_obs =
        settled_observation.has_value() ? *settled_observation
                                        : std::span<const float>{};
    const auto selected = choose_and_forward(
        packet_id, sat, route, decision.legal, prior, at, held_retries,
        prebuilt_obs);
    if (!selected && flowlet_slot.has_value()) {
        flowlet_entries_.at(*flowlet_slot).decision_pending = false;
    }
}

std::optional<Action> Kernel::Impl::hybrid_table_action(
    RouteView& route, const ActionMask& legal, Time at) {
    if (routing_ != RoutingKind::hybrid_table_dql) {
        throw std::logic_error("hybrid table action requested for another policy");
    }
    // The table decision is evaluated on physically usable links but ignores
    // queue fullness. A queue-full preferred port therefore falls through to
    // the learned policy instead of being silently rerouted.
    ActionMask nominal{};
    nominal[index(Action::deliver)] =
        packet_destination_visible(route.sat, route.dst, at);
    for (Direction direction : directions) {
        const auto peer = route.topology.neighbors(route.sat)[index(direction)];
        if (peer.has_value() && route.links[index(direction)].available) {
            nominal[index(action(direction))] = true;
        }
    }
    const std::optional<Action> table = config_.control.enable_ddv
        ? route_scratch_.select(RoutingKind::ddv, route, nominal, nullptr, &prng_)
        : route_scratch_.select(RoutingKind::composite_spf, route, nominal, nullptr,
                                &prng_);
    if (!table.has_value() || !legal[index(*table)]) {
        return std::nullopt;
    }
    if (*table == Action::deliver) {
        return table;
    }
    const Direction direction = directions[index(*table) - 1U];
    const LinkState& link = route.links[index(direction)];
    const bool snapshot_active = local_telemetry_snapshot_active();
    if (snapshot_active) {
        if (!snapshot_isl_admits(route.sat, direction, route.packet_bits)) {
            return std::nullopt;
        }
    } else if (!admits(isl_resource_index(route.sat, direction),
                       route.packet_bits)) {
        return std::nullopt;
    }
    if (config_.control.enable_ddv) {
        // Sparse wakeup: take the fast table only in a quiet local and
        // one-hop neighbourhood; otherwise pay the learned-policy inference.
        double occupancy = 0.0;
        double slope = 0.0;
        if (snapshot_active) {
            const Bits buffer = config_.links[0].buffer_bits;
            occupancy = buffer > 0
                ? static_cast<double>(
                      snapshot_queue_bits(route.sat, direction)) /
                      static_cast<double>(buffer)
                : 0.0;
            slope = snapshot_queue_slope(route.sat, direction);
        } else {
            const Resource& resource =
                resources_[isl_resource_index(route.sat, direction)];
            occupancy = resource.buffer_bits > 0
                ? static_cast<double>(resource.waiting_data_bits +
                                      resource.waiting_control_bits) /
                      static_cast<double>(resource.buffer_bits)
                : 0.0;
            slope = isl_queue_slope(resource, at);
        }
        if (occupancy >= config_.routing_params.hybrid_queue_threshold) {
            return std::nullopt;
        }
        if (slope > 0.15) {
            return std::nullopt;
        }
        double peer_occupancy_sum = 0.0;
        std::size_t peer_count = 0;
        const Neighbors& peers = topology_.neighbors(route.sat);
        for (Direction candidate : directions) {
            const auto& peer = peers[index(candidate)];
            if (!peer.has_value()) {
                continue;
            }
            const auto entry = caches_.at(route.sat.value).lookup(*peer, at);
            if (!entry.has_value()) {
                continue;
            }
            double local_sum = 0.0;
            std::size_t local_count = 0;
            for (std::size_t i = 0; i < directions.size(); ++i) {
                const Bits buffer = entry->advertisement.buffer_bits[i];
                if (buffer > 0) {
                    local_sum += static_cast<double>(
                                     entry->advertisement.queue_bits[i]) /
                                 static_cast<double>(buffer);
                    ++local_count;
                }
            }
            if (local_count != 0) {
                peer_occupancy_sum += local_sum / static_cast<double>(local_count);
                ++peer_count;
            }
        }
        if (peer_count != 0 &&
            peer_occupancy_sum / static_cast<double>(peer_count) >= 0.55) {
            return std::nullopt;
        }
    }
    if (link.buffer_bits == 0) {
        return table;
    }
    const double used = static_cast<double>(link.waiting_bits) +
                        static_cast<double>(link.waiting_control_bits);
    const double ratio = used / static_cast<double>(link.buffer_bits);
    if (!std::isfinite(ratio) || ratio < 0.0) {
        throw std::logic_error("hybrid local queue ratio became invalid");
    }
    return ratio < config_.routing_params.hybrid_queue_threshold
               ? table
               : std::nullopt;
}

void Kernel::Impl::record_first_hop_decision(PacketId packet_id, Action action,
                                             Time at) {
    const Packet& packet = packets_.get(packet_id);
    if (packet.hops != 0 || packet.arrival.emit_time_s < config_.warmup_s ||
        action == Action::deliver) {
        return;
    }
    const std::uint32_t flow = flow_slot_for_packet(packet_id);
    const std::int8_t encoded = static_cast<std::int8_t>(action);
    if (first_hop_seen_.at(flow) == 0) {
        first_hop_seen_.at(flow) = 1;
        ++route_churn_flows_;
    } else if (first_hop_action_.at(flow) != encoded) {
        ++route_churn_switches_;
    }
    first_hop_action_.at(flow) = encoded;
    if (!std::isfinite(at)) {
        throw std::logic_error("first-hop decision time is not finite");
    }
}

std::optional<Action> Kernel::Impl::choose_action(
    PacketId packet_id, RouteView& route, const Packet& packet,
    const ActionMask& legal, Time at,
    std::span<const float> observation, const RoutePrior* prior,
    HeldRouteRetries* held_retries) {
    if (plugin_) {
        const std::optional<Action> candidate =
            plugin_(route, legal, plugin_state_);
        if (!candidate) {
            return std::nullopt;
        }
        if (!is_legal(*candidate, legal)) {
            throw std::logic_error("routing plugin returned an illegal action");
        }
        return candidate;
    }
    if (uses_inference_policy(routing_)) {
        const std::size_t legal_count =
            static_cast<std::size_t>(std::count(legal.begin(), legal.end(), true));
        if (legal_count == 0) {
            throw std::logic_error("inference router called without legal actions");
        }
        if (learning_.model.edge_terminal) {
            auto& meta = packet_meta_[packet_id.value];
            ++rl_actual_inferences_;
            const auto logits = inference_.forward_terminal(observation_agent(route.sat), observation, legal);
            PortValues rate{}, wait{}, tau{}, price{};
            const auto delays = route_scratch_.orbital_delays(route);
            const auto& peers = topology_.neighbors(route.sat);
            for (unsigned d = 0; d < 4; ++d) {
                if (!legal[d+1]) continue;
                rate[d] = route.links[d].effective_rate_bps;
                wait[d] = route.ddv_predicted_waiting_bits[d] / rate[d];
                const auto peer = peers[d]->value;
                tau[d] = route.links[d].propagation_s +
                    (peer < delays.size() && std::isfinite(delays[peer]) ? delays[peer] : .2);
                if (!prices_.empty()) price[d] = prices_[4*route.sat.value+d].lambda;
            }
            last_choice_ = terminal_choice(logits, legal, rate, wait, tau, price,
                config_.links[0].constant_bps, packet.arrival.bits, learning_.edge_capacity_price,
                learning_.edge_flow_marks, learning_.mode == LearningMode::train, config_.seed,
                packet.arrival.flow_id.value, route.sat.value, meta.trace_index, ++meta.ordinal);
            if (!prices_.empty() && diagnostics_.sweep.empty() && legal_count > 1) {
                // One deterministic counterfactual sweep per simulation. Recompute
                // both the learned response and the guard without probing.
                const unsigned d = index(last_choice_.proposal) - 1;
                std::array<float, 204> fixed{};
                std::copy_n(observation.begin(), fixed.size(), fixed.begin());
                for (unsigned k = 0; k <= 16; ++k) {
                    price[d] = k / 4.;
                    fixed[51*d + 28] = static_cast<float>(price[d]/4);
                    auto alternative = terminal_choice(
                        inference_.forward_terminal(observation_agent(route.sat), fixed, legal),
                        legal, rate, wait, tau, price, config_.links[0].constant_bps,
                        packet.arrival.bits, true, learning_.edge_flow_marks, false, config_.seed,
                        packet.arrival.flow_id.value, route.sat.value, meta.trace_index, meta.ordinal);
                    diagnostics_.sweep.push_back({double(d+1), price[d], alternative.actor[d],
                        alternative.charge[d], alternative.sigma, double(index(alternative.action))});
                }
            }
            return last_choice_.action;
        }
        if (learning_.model.edge_distributional_bins > 0U) {
            const SatId agent = observation_agent(route.sat);
            ++rl_actual_inferences_;
            SdsrlFlowContext flow_context;
            if (learning_.sdsrl_overtaking_weight > 0.0 &&
                !flow_dispatch_cache_.empty() && flow_slot_count_ != 0) {
                const auto& sat_cache = flow_dispatch_cache_.at(route.sat.value);
                const auto it = sat_cache.find(flow_slot_for_packet(packet_id));
                if (it != sat_cache.end() && it->second.valid) {
                    const auto& cache = it->second;
                    flow_context.has_prev = true;
                    flow_context.prev_action = cache.prev_action;
                    for (std::size_t atom = 0; atom < sdsrl_atoms; ++atom) {
                        flow_context.prev_pmf[atom] =
                            static_cast<double>(cache.pmf[atom]);
                    }
                    flow_context.delta_s =
                        std::max(0.0, at - cache.t_prev);
                }
            }
            const std::array<double, 5> ext_costs =
                sdsrl_edge_externality_costs(packet, route.sat, legal, at);
            std::mt19937_64* exploration_prng = nullptr;
            double epsilon = 0.0;
            if (learning_.mode == LearningMode::train &&
                learning_.model.policy_mode == PolicyMode::q_greedy) {
                const double decay =
                    learning_.epsilon_decay_s > 0.0
                        ? learning_.epsilon_decay_s : 1.0;
                const double progress = std::min(1.0, at / decay);
                epsilon = learning_.epsilon_start +
                    (learning_.epsilon_end - learning_.epsilon_start) * progress;
                exploration_prng = &prng_;
            }
            const SdsrlChooseResult result = inference_.choose_sdsrl(
                agent, observation, legal, learning_.sdsrl_utility(),
                flow_context, ext_costs, exploration_prng, epsilon);
            last_sdsrl_pmf_ = result.pmf;
            last_sdsrl_pmf_valid_ =
                index(result.action) >= 1 && index(result.action) <= 4;
            return result.action;
        }
        if (learning_.mode == LearningMode::train &&
            learning_.model.policy_mode == PolicyMode::q_greedy) {
            const double decay =
                learning_.epsilon_decay_s > 0.0 ? learning_.epsilon_decay_s : 1.0;
            const double progress = std::min(1.0, at / decay);
            const double epsilon = learning_.epsilon_start +
                (learning_.epsilon_end - learning_.epsilon_start) * progress;
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            if (unit(prng_) < epsilon) {
                std::uniform_int_distribution<std::size_t> pick(0, legal_count - 1);
                const std::size_t selected = pick(prng_);
                std::size_t seen = 0;
                for (std::size_t i = 0; i < legal.size(); ++i) {
                    if (legal[i] && seen++ == selected) {
                        return static_cast<Action>(i);
                    }
                }
                throw std::logic_error("legal-action reservoir invariant failed");
            }
        }
        const SatId agent = observation_agent(route.sat);
        ++rl_actual_inferences_;
        const auto penalties = dead_end_penalties(route.sat, route.dst, at);
        if (learning_.mode == LearningMode::train && learning_.model.edge_kl_alpha > 0.0F &&
            packet.arrival.emit_time_s >= config_.warmup_s) {
            return inference_.choose(agent, observation, legal, prng_, std::nullopt, nullptr, &edge_audit_, penalties);
        }
        if (learning_.edge_kl_diagnostics && learning_.model.edge_kl_alpha > 0.0F &&
            learning_.mode == LearningMode::frozen && packet.arrival.emit_time_s >= config_.warmup_s) {
            double kl = 0.0;
            const Action selected = inference_.choose(agent, observation, legal, prng_, std::nullopt, &kl, &edge_audit_, penalties);
            const auto bin = std::upper_bound(edge_kl_bin_edges.begin(), edge_kl_bin_edges.end(), kl);
            ++edge_kl_histogram_[bin - edge_kl_bin_edges.begin()];
            edge_kl_sum_ += kl;
            return selected;
        }
        if (routing_ == RoutingKind::residual_bp ||
            (routing_ == RoutingKind::hybrid_table_dql &&
             config_.routing_params.hybrid_residual_prior)) {
            if (prior != nullptr) {
                const ResidualPrior residual{prior->scores, learning_.residual_beta};
                return inference_.choose(agent, observation, legal, prng_, residual);
            }
            return inference_.choose(agent, observation, legal, prng_, std::nullopt, nullptr, nullptr, penalties);
        }
        if (learning_.model.edge_prior_gating && packet.arrival.emit_time_s >= config_.warmup_s) {
            return inference_.choose(agent, observation, legal, prng_, std::nullopt, nullptr, &edge_audit_, penalties);
        }
        return inference_.choose(agent, observation, legal, prng_, std::nullopt, nullptr, nullptr, penalties);
    }

    OracleView oracle_view;
    OracleView* oracle = nullptr;
    if (routing_ == RoutingKind::oracle && legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    if (routing_ == RoutingKind::oracle) {
        build_oracle_view(at, packet.arrival.dst_cell);
        oracle_view = OracleView{oracle_links_, oracle_serving_};
        oracle = &oracle_view;
    }
    std::optional<HeldRouteRetries::Inputs> retry_inputs;
    std::uint64_t reads_before_retry = 0;
    if (held_retries != nullptr) {
        std::optional<CellId> rectangular_source;
        if (routing_ == RoutingKind::dbpr && route.dbpr_rect_box) {
            rectangular_source = packet.arrival.src_cell;
        }
        retry_inputs.emplace(HeldRouteRetries::Inputs{
            route.dst, rectangular_source, route.packet_bits, route.previous, route.orbital_destination_sat,
            route.orbital_snapshot_at, legal, route.links,
        });
        for (const auto& miss : held_retries->misses) {
            if (!miss) {
                break;
            }
            if (miss->inputs == *retry_inputs) {
                route.cache.account_reused_reads(miss->logical_reads);
                ++held_policy_miss_reuses_;
                return std::nullopt;
            }
        }
        reads_before_retry = route.cache.valid_reads();
        ++held_policy_calls_;
    }
    const std::optional<Action> selected =
        route_scratch_.select(routing_, route, legal, oracle, &prng_);
    // Successful decisions stay per-packet, including their tie-break draw.
    if (!selected && retry_inputs) {
        held_retries->misses[held_retries->next] =
            HeldRouteRetries::Miss{*retry_inputs, route.cache.valid_reads() - reads_before_retry};
        held_retries->next = (held_retries->next + 1) % held_retries->misses.size();
    }
    if (selected && !is_legal(*selected, legal)) {
        throw std::logic_error("built-in routing selected an illegal action");
    }
    return selected;
}

void Kernel::Impl::audit_edge(PacketId id, const RouteView& route, Action action,
                              const ActionMask& legal, std::span<const float> x) {
    auto& counts = diagnostics_.counts;
    const auto width = x.size() / 4;
    const auto a = index(action);
    unsigned mask = 0;
    double runner_up = -infinity;
    for (unsigned i = 1; i <= 4; ++i) {
        if (!legal[i]) continue;
        mask |= 1U << i;
        const auto row = x.subspan((i-1)*width, width);
        counts["feasible_occupancy_sum"] += row[5];
        ++counts["feasible"];
        if (i == a) counts["selected_occupancy_sum"] += row[5];
        if (row[13]) {
            const auto bin = std::to_string(std::min(9, int(row[5] * 10)));
            ++counts["previous_" + bin];
            counts["agreement_" + bin] += i == a;
        }
        if (width == 51 && row[26] > 0)
            ++counts["revisit_lag_" + std::to_string(9 - int(8*row[26]))];
        if (learning_.model.edge_terminal && i != index(last_choice_.proposal))
            runner_up = std::max(runner_up, last_choice_.score[i-1]);
    }
    if (learning_.model.edge_terminal) {
        ++counts[last_choice_.sigma == 0 ? "greedy" : "marked"];
        counts["chosen_charge_sum"] += last_choice_.charge[a-1];
    }
    ++counts["executed"];
    const auto key = std::to_string(mask);
    ++counts["mask_" + key];
    if (!learning_.model.edge_terminal) return;
    const auto d = index(last_choice_.proposal)-1;
    counts["charge_" + key] += last_choice_.charge[d];
    counts["actor_" + key] += last_choice_.actor[d];
    if (std::isfinite(runner_up)) {
        counts["marked_margin_" + key] += last_choice_.score[d] - runner_up;
        double other = -infinity;
        for (unsigned j = 0; j < 4; ++j)
            if (legal[j+1] && j != d) other = std::max(other, last_choice_.actor[j]);
        counts["actor_margin_" + key] += last_choice_.actor[d] - other;
    }
    counts["explored"] += last_choice_.explored;
    const auto flow = packets_.get(id).arrival.flow_id.value;
    auto& last = choices_[(std::uint64_t(flow) << 32) | route.sat.value];
    if (last.current != action) {
        if (last.previous == action) {
            for (int ms : {10, 50, 200})
                if (route.now - last.change <= ms / 1000.)
                    ++counts["reversals_" + std::to_string(ms) + "ms"];
        }
        last = {route.now, last.current, action};
    }
}

void Kernel::Impl::record_edge_decision(
    PacketId id, const RouteView& route, const ActionMask& legal, Action action,
    std::span<const float> observation) {
    if (!edge_packet_flows_.empty()) {
        auto& entry = edge_packet_flows_.at(
            static_cast<std::size_t>(route.sat.value) * flow_slot_count_ + flow_slot_for_packet(id));
        entry.last_arrival_s = route.now;
        entry.action = action;
    }
    if (learning_.mode != LearningMode::train || learning_.model.edge_terminal) {
        return;
    }

    constexpr double unreachable_s = 0.2;
    const auto delays = learning_.edge_outage_aware_reward
        ? outage_aware_delays(route)
        : route_scratch_.orbital_delays(route);
    const auto delay = [&](SatId sat) {
        return delays.empty() || !std::isfinite(delays[sat.value])
            ? unreachable_s : delays[sat.value];
    };
    auto& record = edge_decisions_.at(id.value);
    const auto& packet = packets_.get(id);
    const auto& peers = topology_.neighbors(route.sat);
    const std::size_t dir = index(action) - 1;
    if (packet.hops == 0 || record.source_delay_s == 0.0) {
        record.source_delay_s = std::max(0.010, delay(route.sat));
    }
    if (learning_.edge_pbrs_weight > 0) {
        record.potential = topology_potential(delays, route.sat);
    }
    record.excess_delay_s = std::max(0.0,
        route.links[dir].propagation_s + delay(*peers[dir]) - delay(route.sat));
    const std::size_t row_width = observation.size() / 4U;
    record.switch_penalty = 0.0F;
    for (std::size_t a = 1; a < legal.size(); ++a) {
        if (a != index(action) && legal[a] &&
            observation[(a - 1) * row_width + 13] != 0.0F) {
            record.switch_penalty = learning_.edge_switch_penalty;
            if (learning_.edge_switch_detour_weight > 0.0F) {
                const auto estimate = [&](std::size_t d) {
                    return route.links[d].propagation_s + delay(*peers[d]);
                };
                record.switch_penalty = learning_.edge_switch_cost(estimate(dir), estimate(a - 1));
            }
        }
    }
    if (learning_.model.edge_kl_alpha > 0.0F) {
        record.log_prior = edge_log_prior(observation, legal, learning_.model.edge_prior_floor,
            dead_end_penalties(route.sat, route.dst, route.now));
    }
    if (learning_.edge_aux_weight == 0.0F) {
        return;
    }
    record.queue_targets = {};
    record.queue_valid = {};
    for (std::size_t a = 0; a < peers.size(); ++a) {
        if (!peers[a].has_value() || observation[a * row_width] == 0.0F) {
            continue;
        }
        const SatId peer = *peers[a];
        const auto& children = topology_.neighbors(peer);
        float min_queue = 1.0F;
        float max_queue = 0.0F;
        for (Direction child_dir : directions) {
            const auto next = children[index(child_dir)];
            const bool child_link_ok = local_telemetry_snapshot_active()
                ? (local_telemetry_snapshot(peer)
                           .link_available[index(child_dir)] &&
                   snapshot_isl_rate_bps(peer, child_dir, route.now) > 0.0)
                : isl_route_physics(peer, child_dir, route.now).rate_bps > 0.0;
            if (!next || *next == route.sat || !child_link_ok) {
                continue;
            }
            const auto resource_id = isl_resource_index(peer, child_dir);
            const Bits buffer_bits = config_.links[0].buffer_bits;
            const Bits scale = buffer_bits > 0 ?
                buffer_bits : learning_.unbounded_queue_norm_bits;
            const auto occupancy = static_cast<float>(std::min(1.0,
                static_cast<double>(queue_bits_for_route(resource_id)) / scale));
            min_queue = std::min(min_queue, occupancy);
            max_queue = std::max(max_queue, occupancy);
            record.queue_valid[a] = 1;
        }
        if (record.queue_valid[a]) {
            record.queue_targets[2 * a] = min_queue;
            record.queue_targets[2 * a + 1] = max_queue;
        }
    }
}

double Kernel::Impl::local_congestion_externality(
    const Packet& packet, SatId sat, Action chosen, Time at) const {
    if (!(learning_.externality_price_per_s > 0.0) ||
        !(learning_.externality_horizon_s > 0.0)) {
        return 0.0;
    }
    const double packet_bits = static_cast<double>(packet.arrival.bits);
    if (!(packet_bits > 0.0) || !std::isfinite(packet_bits)) {
        return 0.0;
    }
    const bool snapshot = local_telemetry_snapshot_active();
    double waiting_bits = 0.0;
    double rate_bps = 0.0;
    if (chosen == Action::deliver) {
        if (snapshot) {
            const LocalTelemetrySnapshot& s = local_telemetry_snapshot(sat);
            waiting_bits = static_cast<double>(
                s.downlink_waiting_data_bits + s.downlink_waiting_control_bits);
            const CellId dst = packet.arrival.dst_cell;
            if (dst.value < s.cell_rate_bps.size() &&
                dst.value < s.cell_available.size() &&
                s.cell_available[dst.value] != 0U) {
                rate_bps = s.cell_rate_bps[dst.value];
            }
        } else {
            const std::uint32_t resource = downlink_resource_index(sat);
            waiting_bits = static_cast<double>(full_queue_bits(resource));
            rate_bps = downlink_rate(sat, packet.arrival.dst_cell, at);
        }
    } else {
        if (index(chosen) == 0 || index(chosen) > directions.size()) {
            return 0.0;
        }
        const Direction direction = directions[index(chosen) - 1U];
        const std::size_t dir = index(direction);
        if (snapshot) {
            const LocalTelemetrySnapshot& s = local_telemetry_snapshot(sat);
            if (s.link_available[dir] && s.link_rate_scale[dir] > 0.0) {
                rate_bps = s.link_rate_bps[dir];
            }
            if (config_.control.rl_use_causal_queue_pred) {
                const CausalQueuePrediction& prediction =
                    causal_queue_prediction_.at(sat.value);
                const Time elapsed =
                    std::max(0.0, at - prediction.updated_at[dir]);
                const Bits drained = causal_service_bits(rate_bps, elapsed);
                Bits predicted = prediction.bits[dir] > drained
                    ? prediction.bits[dir] - drained : 0;
                const Bits buffer = config_.links[0].buffer_bits;
                if (buffer > 0 && predicted > buffer) {
                    predicted = buffer;
                }
                waiting_bits = static_cast<double>(predicted);
            } else {
                waiting_bits =
                    static_cast<double>(snapshot_queue_bits(sat, direction));
            }
        } else {
            const std::uint32_t resource = isl_resource_index(sat, direction);
            waiting_bits = static_cast<double>(full_queue_bits(resource));
            rate_bps = isl_rate(sat, direction, at);
        }
    }
    if (!(rate_bps > 0.0) || !std::isfinite(rate_bps) ||
        !std::isfinite(waiting_bits) || waiting_bits < 0.0) {
        return 0.0;
    }
    const double denominator =
        waiting_bits + rate_bps * learning_.externality_horizon_s;
    if (!(waiting_bits > 0.0) || !(denominator > 0.0) ||
        !std::isfinite(denominator)) {
        return 0.0;
    }
    const double externality =
        (packet_bits / rate_bps) * (waiting_bits / denominator);
    return std::isfinite(externality) && externality >= 0.0
        ? externality : 0.0;
}

std::array<double, 5> Kernel::Impl::sdsrl_edge_externality_costs(
    const Packet& packet, SatId sat, const ActionMask& legal, Time at) const {
    std::array<double, 5> costs{};
    if (learning_.externality_mode != "dispatch_utility" ||
        !(learning_.externality_price_per_s > 0.0)) {
        return costs;
    }
    for (std::size_t action_index = 1; action_index < 5; ++action_index) {
        if (!legal[action_index]) {
            continue;
        }
        const double congestion = local_congestion_externality(
            packet, sat, static_cast<Action>(action_index), at);
        const double cost = learning_.externality_price_per_s *
            (congestion / learning_.externality_time_scale_s);
        costs[action_index] =
            std::isfinite(cost) && cost > 0.0 ? cost : 0.0;
    }
    return costs;
}

void Kernel::Impl::update_flow_dispatch_cache(SatId sat, PacketId packet,
                                              Action action, Time at,
                                              const SdsrlPmf& pmf) {
    if (flow_dispatch_cache_.empty() || flow_slot_count_ == 0 ||
        action == Action::deliver) {
        return;
    }
    FlowDispatchCache& cache =
        flow_dispatch_cache_.at(sat.value)[flow_slot_for_packet(packet)];
    cache.t_prev = at;
    cache.prev_action = static_cast<std::uint8_t>(index(action));
    for (std::size_t atom = 0; atom < sdsrl_atoms; ++atom) {
        cache.pmf[atom] = static_cast<float>(pmf[atom]);
    }
    cache.valid = true;
}

void Kernel::Impl::start_decision(PacketId packet_id, SatId sat,
                                  Action action, const ActionMask& legal,
                                  std::span<const float> state, Time at) {
    ++decisions_;
    record_first_hop_decision(packet_id, action, at);
    if (learning_.model.edge_terminal) return;
    if (learning_.edge_round_replay) {
        const auto emit = packets_.get(packet_id).arrival.emit_time_s;
        if (emit < config_.warmup_s || emit >= (horizon_ == 2 ? 2 : horizon_ - 8)) return;
    }
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (learning_.mode == LearningMode::train) {
        Packet& packet = packets_.get(packet_id);
        meta.decision.active = true;
        meta.decision.agent = observation_agent(sat);
        meta.decision.action = action;
        meta.decision.legal = legal;
        const GroundPoint destination = ground_point(packet.arrival.dst_cell);
        const GroundLook ground =
            geometry_.ground_look(sat, destination, at);
        meta.decision.distance_before_km = ground.range_km;
        meta.decision.queue_s_at_decision = packet.queue_s;
        meta.decision.propagation_s_at_decision = packet.propagation_s;
        meta.decision.decided_at = at;
        meta.decision.congestion_externality_s =
            local_congestion_externality(packet, sat, action, at);
        if (state.size() != decision_width_) {
            throw std::logic_error("decision observation width mismatch");
        }
        const std::size_t offset =
            static_cast<std::size_t>(packet_id.value) * decision_width_;
        std::copy(state.begin(), state.end(),
                  packet_decision_states_.begin() + offset);
    }
}

void Kernel::Impl::finish_decision(PacketId packet_id, SatId sat,
                                   std::span<const float> next_state,
                                   Time at, std::optional<Fate> terminal,
                                   const ActionMask* next_legal_override, double next_potential) {
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (learning_.mode != LearningMode::train || !meta.decision.active) {
        return;
    }
    Packet& packet = packets_.get(packet_id);
    const GroundLook destination_look =
        geometry_.ground_look(sat, ground_point(packet.arrival.dst_cell), at);
    if (packet.queue_s + time_epsilon <
        meta.decision.queue_s_at_decision) {
        throw std::logic_error("packet queue residence moved backward");
    }
    RewardInput input;
    input.wait_s = packet.queue_s - meta.decision.queue_s_at_decision;
    input.distance_before_km = meta.decision.distance_before_km;
    input.distance_after_km = destination_look.range_km;
    input.terminal = terminal;
    input.excess_delay_s = meta.decision.excess_delay_s;
    input.cost_norm_s = learning_.cost_norm_s > 0.0 ? learning_.cost_norm_s : 0.050;
    const bool edge_tree = learning_.model.observation == ObservationKind::edge_tree;
    float value;
    if (edge_tree && learning_.reward.kind != RewardKind::delivery_prob) {
        const auto& record = edge_decisions_.at(packet_id.value);
        const float outcome = !terminal ? 0.0F :
            (*terminal == Fate::delivered ? 1.0F : -1.0F);
        if (learning_.edge_clean_reward) {
            const double scale = learning_.cost_norm_s > 0.0 ? learning_.cost_norm_s : 0.050;
            const double delay_pen = std::clamp(
                (input.wait_s + record.excess_delay_s) / scale, 0.0, 0.8);
            value = outcome - record.switch_penalty - static_cast<float>(delay_pen);
        } else {
            value = outcome - record.switch_penalty -
                static_cast<float>((input.wait_s + record.excess_delay_s) / record.source_delay_s);
        }
        // Terminal states have zero potential. Gamma matches the DDQN target.
        value += learning_.edge_pbrs_weight * static_cast<float>(
            learning_.gamma * next_potential - record.potential);
    } else {
        value = reward(learning_.reward, input);
    }
    float dispatch_cost = 0.0F;
    if (learning_.externality_mode == "dispatch_utility") {
        dispatch_cost = static_cast<float>(learning_.externality_price_per_s *
            (meta.decision.congestion_externality_s / learning_.externality_time_scale_s));
    } else if (learning_.externality_price_per_s > 0.0) {
        value -= static_cast<float>(
            learning_.externality_price_per_s *
            meta.decision.congestion_externality_s);
    }
    if (!std::isfinite(value)) {
        throw std::logic_error("reward produced a non-finite value");
    }
    if (!std::isfinite(meta.decision.decided_at) ||
        at < meta.decision.decided_at) {
        throw std::logic_error("decision timestamp moved backward");
    }
    const float dt_s =
        static_cast<float>(at - meta.decision.decided_at);
    const float decision_time_s =
        static_cast<float>(meta.decision.decided_at);
    const double hop_delay_s =
        learning_.cost_include_propagation
            ? input.wait_s +
                  std::max(0.0, packet.propagation_s -
                                    meta.decision.propagation_s_at_decision)
            : input.wait_s;
    const float wait_cost =
        normalized_wait_cost(hop_delay_s, learning_.cost_norm_s);
    if (!std::isfinite(wait_cost)) {
        throw std::logic_error("queue wait cost produced a non-finite value");
    }
    ActionMask next_legal{};
    if (!terminal) {
        next_legal = next_legal_override != nullptr
                         ? *next_legal_override
                         : action_mask(sat, packet_id, at);
    }
    std::array<float, 17> next_prev_pmf_scratch{};
    std::array<double, 4> next_ext_costs_scratch{};
    std::uint8_t next_has_prev_value = 0;
    std::uint8_t next_prev_action_value = 0;
    double next_prev_delta_value = 0.0;
    if (learning_.sdsrl_selector_context()) {
        if (!terminal && learning_.sdsrl_overtaking_weight > 0.0 &&
            !flow_dispatch_cache_.empty() && flow_slot_count_ != 0) {
            const auto& sat_cache = flow_dispatch_cache_.at(sat.value);
            const auto it = sat_cache.find(flow_slot_for_packet(packet_id));
            if (it != sat_cache.end() && it->second.valid) {
                const auto& cache = it->second;
                next_has_prev_value = 1;
                next_prev_action_value = cache.prev_action;
                next_prev_delta_value = std::max(0.0, at - cache.t_prev);
                for (std::size_t atom = 0; atom < sdsrl_atoms; ++atom) {
                    next_prev_pmf_scratch[atom] = cache.pmf[atom];
                }
            }
        }
        if (!terminal && learning_.externality_mode == "dispatch_utility" &&
            learning_.externality_price_per_s > 0.0) {
            const auto ext_costs =
                sdsrl_edge_externality_costs(packet, sat, next_legal, at);
            std::copy(ext_costs.begin() + 1, ext_costs.end(), next_ext_costs_scratch.begin());
        }
    }
    if (next_state.empty()) {
        std::fill(terminal_state_scratch_.begin(), terminal_state_scratch_.end(), 0.0F);
        next_state = terminal_state_scratch_;
    }
    if (next_state.size() != decision_width_) {
        throw std::logic_error("next observation width mismatch");
    }
    const std::size_t state_offset =
        static_cast<std::size_t>(packet_id.value) * decision_width_;
    const std::span<const float> state(
        packet_decision_states_.data() + state_offset, decision_width_);
    Transition transition{state,
                          next_state,
                          meta.decision.action,
                          value,
                          next_legal,
                          terminal.has_value(),
                          wait_cost};
    transition.legal = meta.decision.legal;
    transition.dt_s = dt_s;
    transition.decision_time_s = decision_time_s;
    transition.cumulative_decision_time_s = clock_offset_s_ + meta.decision.decided_at;
    transition.terminal_delivered = terminal == Fate::delivered;
    transition.dispatch_externality_cost = dispatch_cost;
    transition.regime_id = regime_id_;
    transition.episode_id = episode_id_;
    transition.global_index = next_global_index_++;
    if (store_) transition.packet_trace = meta.trace_index;
    if (learning_.sdsrl_selector_context()) {
        transition.next_has_prev = next_has_prev_value;
        transition.next_prev_action = next_prev_action_value;
        transition.next_prev_delta_s = next_prev_delta_value;
        transition.next_prev_pmf = next_prev_pmf_scratch;
        transition.next_edge_ext_costs = next_ext_costs_scratch;
    }
    QValues next_log_prior{};
    if (edge_tree) {
        const auto& record = edge_decisions_.at(packet_id.value);
        if (learning_.model.edge_kl_alpha > 0.0F) {
            if (!terminal) {
                next_log_prior = edge_log_prior(next_state, next_legal, learning_.model.edge_prior_floor,
                    dead_end_penalties(sat, packet.arrival.dst_cell, at));
            }
            transition.log_prior = record.log_prior;
            transition.next_log_prior = next_log_prior;
        }
        if (learning_.edge_aux_weight > 0.0F) {
            transition.edge_queue_targets = record.queue_targets;
            transition.edge_queue_valid = record.queue_valid;
        }
    }
    const std::size_t agent = observation_agent_index(meta.decision.agent);
    replay_.at(agent)->add(transition);
    ++transitions_;
    if (terminal) {
        ++replay_terminals_[static_cast<std::size_t>(*terminal)];
    }
    meta.decision.active = false;
    maybe_make_training_ready(agent);
}

void Kernel::Impl::maybe_make_training_ready(std::size_t agent) {
    if (learning_.edge_round_replay) return;
    if (learning_.mode != LearningMode::train) {
        return;
    }
    std::uint64_t& settled = settled_transitions_.at(agent);
    ++settled;
    std::uint64_t& trigger = next_ready_at_.at(agent);
    if (settled >= trigger &&
        replay_.at(agent)->size() >= learning_.batch_size) {
        ++pending_ready_batches_.at(agent);
        ++total_pending_ready_batches_;
        trigger = settled + learning_.train_every;
    }
}

bool Kernel::Impl::has_pending_ready() const {
    return total_pending_ready_batches_ != 0;
}

std::span<const SatId> Kernel::Impl::prepare_ready_agents() {
    ready_agents_.clear();
    for (std::size_t agent = 0; agent < pending_ready_batches_.size(); ++agent) {
        if (pending_ready_batches_[agent] != 0) {
            ready_agents_.push_back(SatId{static_cast<std::uint32_t>(agent)});
        }
    }
    return ready_agents_;
}

bool Kernel::Impl::is_legal(Action action, const ActionMask& mask) const {
    return index(action) < mask.size() && mask[index(action)];
}

ObservationView Kernel::Impl::make_observation_view(
    const RouteView& route, SatId sat, Time at, PacketId packet) {
    const Vec3 position = satellite_position(sat, at);
    const bool snapshot_active = local_telemetry_snapshot_active();
    const LocalTelemetrySnapshot* snapshot =
        snapshot_active ? &local_telemetry_snapshot(sat) : nullptr;
    if (learning_.model.observation == ObservationKind::edge_tree ||
        learning_.model.observation == ObservationKind::flat_edge_slots) {
        const bool is_edge_tree = learning_.model.observation == ObservationKind::edge_tree;
        const float initial_access_load = is_edge_tree
            ? 0.0F
            : (snapshot_active ? snapshot->access_load : uplink_load(sat));
        ObservationView view{route, route.subpoint, route.destination, position,
            initial_access_load, 0,
            checked_u32(cells_.size(), "cell count"), config_.control.ttl_s,
            config_.control.vis_k, learning_.unbounded_queue_norm_bits};
        if (learning_.model.v2()) {
            if (!snapshot_active || !predict_rl_queues()) throw std::logic_error("missing causal snapshot");
            view.history = &history_.at(packet.value);
            view.age_s = at - packets_.get(packet).arrival.emit_time_s;
            view.ddv_tau_max_s = config_.control.ddv_tau_max_s;
            if (!prices_.empty()) {
                advance_prices(sat, at);
                for (unsigned d = 0; d < 4; ++d) view.prices[d] = prices_[4*sat.value+d].lambda;
            }
        }
        view.use_predicted_queue = predict_rl_queues();
        view.edge_two_hop = is_edge_tree && learning_.model.edge_two_hop;
        view.edge_use_slack_and_slope =
            is_edge_tree && learning_.model.extended();
        view.edge_best = is_edge_tree && (learning_.model.v2() || learning_.model.phys_rel());
        view.edge_horizon_features = is_edge_tree && learning_.model.edge_horizon_features;
        if (view.edge_horizon_features) {
            view.orbital_hops = route_scratch_.orbital_hops(route);
        }
        view.edge_mask_illegal = is_edge_tree && learning_.model.edge_prior_gating;
        view.nominal_isl_rate_bps = config_.links[0].constant_bps;
        const auto& peers = topology_.neighbors(sat);
        const bool needs_delays =
            !is_edge_tree ||
            learning_.model.edge_kl_alpha > 0.0F ||
            config_.control.enable_ddv ||
            learning_.model.extended();
        const auto delays = needs_delays
            ? route_scratch_.orbital_delays(route) : std::span<const double>{};
        if (view.edge_use_slack_and_slope) ++module_activity_[2];
        const bool ddv_observation =
            config_.control.enable_ddv &&
            route.cell_potential.size() == cells_.size();
        for (std::size_t dir = 0; dir < peers.size(); ++dir) {
            if (peers[dir] && route.links[dir].effective_rate_bps > 0.0) {
                view.edge_peer_positions[dir] = satellite_position(*peers[dir], at);
                if (snapshot_active) {
                    if (learning_.edge_delta_q &&
                        std::isfinite(snapshot->prev_time)) {
                        const Time elapsed = snapshot->time - snapshot->prev_time;
                        if (elapsed > 0.0) {
                            const Bits total =
                                snapshot->waiting_data_bits[dir] +
                                snapshot->waiting_control_bits[dir];
                            view.edge_delta_q[dir] = queue_slope(
                                total - snapshot->prev_total_bits[dir],
                                elapsed, view.nominal_isl_rate_bps);
                        }
                    }
                } else if (!local_queues_.empty()) {
                    const auto& q = local_queues_.at(sat.value);
                    const auto& link = route.links[dir];
                    view.edge_delta_q[dir] = queue_slope(
                        link.waiting_bits + link.waiting_control_bits - q.bits[dir],
                        at - q.time, view.nominal_isl_rate_bps);
                }
                if (view.edge_best) {
                    const double rem =
                        (!delays.empty() && peers[dir]->value < delays.size() &&
                         std::isfinite(delays[peers[dir]->value]))
                            ? delays[peers[dir]->value]
                            : 0.2;
                    view.edge_tau_s[dir] = route.links[dir].propagation_s + rem;
                }
                if (view.history) {
                    ++module_activity_[3]; // V2 computes signed innovation in the builder.
                } else if (ddv_observation) {
                    ++module_activity_[3];
                    double suffix = 0.5;
                    const auto entry =
                        caches_.at(sat.value).lookup(*peers[dir], at);
                    if (entry.has_value() &&
                        entry->advertisement.cell_potential.size() == cells_.size()) {
                        suffix = entry->advertisement.cell_potential[
                            route.dst.value];
                    }
                    const double own =
                        route.cell_potential[route.dst.value];
                    const double propagation = route.orbital_link_delay_s.empty()
                        ? route.links[dir].propagation_s
                        : route.orbital_link_delay_s[sat.value][dir];
                    const double waiting = snapshot_active
                        ? static_cast<double>(view.use_predicted_queue
                              ? route.ddv_predicted_waiting_bits[dir]
                              : snapshot->waiting_data_bits[dir] +
                                snapshot->waiting_control_bits[dir])
                        : static_cast<double>(
                              resources_[isl_resource_index(
                                             sat, directions[dir])]
                                  .waiting_data_bits +
                              resources_[isl_resource_index(
                                             sat, directions[dir])]
                                  .waiting_control_bits);
                    const double local_queue_s = std::min(
                        config_.control.ddv_tau_max_s,
                        waiting / route.links[dir].effective_rate_bps);
                    // Include local beta_q * queue_s matching own D-DV potential,
                    // keeping slack >= 0 and scaled to [0, 1] like geometric slack.
                    const double slack =
                        propagation + config_.control.ddv_beta_q * local_queue_s +
                        suffix - own;
                    view.edge_orbital_slack[dir] = static_cast<float>(
                        std::clamp(slack / std::max(0.010, own), 0.0, 1.0));
                } else if (!delays.empty() && std::isfinite(delays[sat.value]) &&
                           !route.orbital_link_delay_s.empty()) {
                    const double suffix = delays[peers[dir]->value];
                    // Scheduled orbital geometry ignores dynamic damage, actual
                    // remote queue state and future control advertisements.
                    const double prop = route.orbital_link_delay_s[sat.value][dir];
                    const double slack = prop + suffix - delays[sat.value];
                    view.edge_orbital_slack[dir] = static_cast<float>(std::clamp(
                        slack / std::max(0.010, delays[sat.value]), 0.0, 1.0));
                }
                if (snapshot_active) {
                    view.edge_queue_slope[dir] = static_cast<float>(
                        snapshot_queue_slope(sat, directions[dir]));
                    view.edge_bits_since_adv[dir] = 0;
                } else {
                    const Resource& resource = resources_[isl_resource_index(
                        sat, directions[dir])];
                    view.edge_queue_slope[dir] =
                        static_cast<float>(isl_queue_slope(resource, at));
                    const auto delta = isl_tx_bits_total_[sat.value][dir] -
                                       isl_tx_bits_at_adv_[sat.value][dir];
                    view.edge_bits_since_adv[dir] = static_cast<Bits>(std::min(
                        delta, static_cast<std::uint64_t>(
                                   std::numeric_limits<Bits>::max())));
                }
            }
        }
        if (is_edge_tree) {
            const FlowletEntry* previous = nullptr;
            if (!edge_packet_flows_.empty()) {
                previous = &edge_packet_flows_.at(
                    static_cast<std::size_t>(sat.value) * flow_slot_count_ + flow_slot_for_packet(packet));
            } else if (!flowlet_entries_.empty()) {
                previous = &flowlet_entries_.at(flowlet_index(sat, packet));
            }
            const bool suppress_broken =
                learning_.edge_mask_broken_prev_action &&
                previous != nullptr &&
                previous->broke_for_congestion;
            if (previous && !suppress_broken &&
                at >= previous->last_arrival_s &&
                at - previous->last_arrival_s <= config_.flowlet_gap_s &&
                previous->action != Action::deliver) {
                view.edge_previous_action = previous->action;
            }
        }
        return view;
    }
    const std::uint32_t visible_cells = visible_cells_for(sat, at, position);
    float access_load;
    if (learning_.model.observation == ObservationKind::gat) {
        access_load = snapshot_active ? snapshot->access_load : uplink_load(sat);
    } else {
        // Existing non-graph checkpoints use local ISL load in this slot.
        Bits waiting = 0;
        Bits capacity = 0;
        if (snapshot_active) {
            for (Direction direction : directions) {
                waiting += predict_rl_queues()
                    ? route.ddv_predicted_waiting_bits[index(direction)]
                    : snapshot->waiting_data_bits[index(direction)];
                capacity += config_.links[0].buffer_bits;
            }
        } else {
            for (Direction direction : directions) {
                const Resource& resource =
                    resources_[isl_resource_index(sat, direction)];
                waiting += resource.waiting_data_bits;
                capacity += resource.buffer_bits;
            }
        }
        access_load = capacity == 0 ? 0.0F
            : static_cast<float>(static_cast<double>(waiting) / static_cast<double>(capacity));
    }
    ObservationView view{route,
                           route.subpoint,
                           route.destination,
                           position,
                           access_load,
                           visible_cells,
                           checked_u32(cells_.size(), "cell count"),
                           config_.control.ttl_s,
                           config_.control.vis_k,
                           learning_.unbounded_queue_norm_bits};
    view.use_predicted_queue = predict_rl_queues();
    return view;
}

SatId Kernel::Impl::observation_agent(SatId sat) const {
    return learning_.model.scope == AgentScope::shared ? SatId{0} : sat;
}

std::uint32_t Kernel::Impl::visible_cells_for(
    SatId sat, Time at, const Vec3& position) const {
    const bool snapshot_active = local_telemetry_snapshot_active();
    const Time snapshot_time =
        snapshot_active ? local_telemetry_snapshot(sat).time : -infinity;
    if (visible_cells_at_[sat.value] == at &&
        visible_cells_snapshot_time_[sat.value] == snapshot_time) {
        return visible_cells_count_[sat.value];
    }
    std::uint32_t visible_cells = 0;
    const LocalTelemetrySnapshot* snapshot =
        snapshot_active ? &local_telemetry_snapshot(sat) : nullptr;
    const double node_scale = snapshot_active
        ? snapshot->node_rate_scale
        : outage_scale_node(sat, at);
    if (snapshot_active) {
        for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
            if (cell < snapshot->cell_available.size() &&
                snapshot->cell_available[cell] != 0U) {
                ++visible_cells;
            }
        }
    } else if (node_scale > 0.0) {
        for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
            const double gsl_scale = outage_scale_gsl(cell, at);
            if (gsl_scale <= 0.0) {
                continue;
            }
            const GroundLook look =
                geometry_.ground_look(sat, cells_[cell], at, position);
            if (look.visible &&
                budgets_[2].rate_bps(look.range_km) * node_scale * gsl_scale > 0.0) {
                ++visible_cells;
            }
        }
    }
    visible_cells_at_[sat.value] = at;
    visible_cells_snapshot_time_[sat.value] = snapshot_time;
    visible_cells_count_[sat.value] = visible_cells;
    return visible_cells;
}

std::uint32_t Kernel::Impl::visible_cells(SatId sat, Time at) const {
    return visible_cells_for(sat, at, satellite_position(sat, at));
}

std::size_t Kernel::Impl::observation_agent_index(SatId sat) const {
    return learning_.model.scope == AgentScope::shared ? 0U : sat.value;
}

std::uint8_t Kernel::Impl::blocked_admissions(const RouteView& route) const {
    std::uint8_t ports = 0;
    const bool snapshot_active = local_telemetry_snapshot_active();
    const bool downlink_blocked =
        !snapshot_active &&
        !admits(downlink_resource_index(route.sat), route.packet_bits);
    if (!route.direct_delivery && downlink_blocked &&
        packet_destination_visible(route.sat, route.dst, route.now)) {
        ports |= admission_port(Action::deliver);
    }
    if (!route.attempt_isl_admission) {
        const Neighbors& peers = topology_.neighbors(route.sat);
        for (Direction direction : directions) {
            if (route.links[index(direction)].available &&
                (!route.previous || route.previous != peers[index(direction)]) &&
                (snapshot_active
                     ? !snapshot_isl_admits(route.sat, direction,
                                            route.packet_bits)
                     : !admits(isl_resource_index(route.sat, direction),
                               route.packet_bits))) {
                ports |= admission_port(action(direction));
            }
        }
    }
    return ports;
}

bool Kernel::Impl::held_admission_ready(SatId sat, Bits bits, std::uint8_t ports) const {
    const bool snapshot_active = local_telemetry_snapshot_active();
    if ((ports & admission_port(Action::deliver)) != 0 &&
        (snapshot_active || admits(downlink_resource_index(sat), bits))) {
        return true;
    }
    for (Direction direction : directions) {
        if ((ports & admission_port(action(direction))) != 0 &&
            (snapshot_active
                 ? snapshot_isl_admits(sat, direction, bits)
                 : admits(isl_resource_index(sat, direction), bits))) {
            return true;
        }
    }
    return false;
}

void Kernel::Impl::attribute_held_wait(PacketMeta& meta, Time delta) {
    if (!(delta > 0.0)) {
        return;
    }
    const std::size_t reason = static_cast<std::size_t>(meta.hold_reason);
    meta.held_wait_by_reason.at(reason) += delta;
    held_wait_s_.at(reason) += delta;
}

HoldReason Kernel::Impl::classify_hold_reason(const RouteView& route,
                                               bool legal_nonempty) const {
    if (!legal_nonempty) {
        const bool visible =
            packet_destination_visible(route.sat, route.dst, route.now);
        const bool snapshot_active = local_telemetry_snapshot_active();
        const bool downlink_full = !snapshot_active &&
            visible && !admits(downlink_resource_index(route.sat),
                                route.packet_bits);
        const Neighbors& peers = topology_.neighbors(route.sat);
        bool any_physical_isl = false;
        bool any_usable_isl = false;
        for (Direction direction : directions) {
            const auto& peer = peers.at(index(direction));
            if (!peer.has_value() || !route.links[index(direction)].available ||
                (route.previous && route.previous->value == peer->value)) {
                continue;
            }
            any_physical_isl = true;
            if (route.attempt_isl_admission ||
                (snapshot_active
                     ? snapshot_isl_admits(route.sat, direction,
                                            route.packet_bits)
                     : admits(isl_resource_index(route.sat, direction),
                               route.packet_bits))) {
                any_usable_isl = true;
            }
        }
        const bool downlink_usable = visible && !downlink_full;
        if (has_pat_acquiring_outgoing(route.sat, route.now) &&
            !any_usable_isl && !downlink_usable) {
            return HoldReason::pat_acquiring;
        }
        if (downlink_full && !any_usable_isl) {
            return HoldReason::downlink_full;
        }
        if (!visible && !any_physical_isl) {
            return HoldReason::no_physical_exit;
        }
        return HoldReason::other;
    }
    switch (routing_) {
    case RoutingKind::shortest_delay:
    case RoutingKind::composite_spf:
    case RoutingKind::oracle:
        return HoldReason::sp_no_path;
    case RoutingKind::shortest_propagation:
    case RoutingKind::skylink_mab:
    case RoutingKind::ti_lfa_srdt:
    case RoutingKind::dtdr:
    case RoutingKind::dtdr_local:
    case RoutingKind::brace:
    case RoutingKind::brace_control:
    case RoutingKind::brace_oracle:
    case RoutingKind::elb:
    case RoutingKind::elb_periodic_control:
    case RoutingKind::elb_transition_control:
    case RoutingKind::dbpr:
    case RoutingKind::llb:
        return HoldReason::strict_progress_failed;
    default:
        return HoldReason::other;
    }
}

void Kernel::Impl::hold_packet(PacketId packet_id, const RouteView& route,
                               HoldReason reason) {
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (meta.phase != PacketPhase::held) {
        meta.held_at = route.now;
    } else if (meta.hold_reason != reason) {
        if (std::isfinite(meta.held_at)) {
            if (route.now < meta.held_at) {
                throw std::logic_error(
                    "packet held timestamp moved backward");
            }
            const Time held_wait = route.now - meta.held_at;
            add_unattributed_wait(packet, meta, held_wait, true);
            attribute_held_wait(meta, held_wait);
        }
        meta.held_at = route.now;
    }
    meta.hold_reason = reason;
    const std::size_t reason_index = static_cast<std::size_t>(reason);
    ++held_hold_calls_.at(reason_index);
    const std::uint8_t reason_bit =
        static_cast<std::uint8_t>(1U << reason_index);
    if ((meta.hold_reasons_seen & reason_bit) == 0) {
        meta.hold_reasons_seen |= reason_bit;
        ++held_unique_packets_.at(reason_index);
    }
    const std::uint32_t sat = route.sat.value;
    meta.phase = PacketPhase::held;
    meta.held_admission_ports = blocked_admissions(route);
    held_admission_interest_[sat] |= meta.held_admission_ports;
    const std::uint32_t encoded = packet_id.value + 1U;
    meta.queue_next = 0;
    if (held_tail_[sat] != 0) {
        packet_meta_[held_tail_[sat] - 1U].queue_next = encoded;
    } else {
        held_head_[sat] = encoded;
    }
    held_tail_[sat] = encoded;
    register_held_sat(sat);
}

void Kernel::Impl::request_held_flush(Time at) {
    if (!active_held_sats_.empty()) {
        held_flush_all_ = true;
        defer_held_flush(at);
    }
}

void Kernel::Impl::request_held_queue_retry(const Resource& resource, Time at) {
    if (resource.buffer_bits == 0 ||
        (resource.kind != ResourceKind::isl && resource.kind != ResourceKind::downlink)) {
        return;
    }
    const Action changed = resource.kind == ResourceKind::downlink
        ? Action::deliver : action(static_cast<Direction>(resource.direction));
    const auto changed_port = admission_port(changed);
    if ((held_admission_interest_[resource.sat] & changed_port) != 0) {
        request_held_retry(resource.sat, at, changed_port);
    }
}

void Kernel::Impl::request_held_retry(std::uint32_t sat, Time at, std::uint8_t changed) {
    if (held_head_[sat] == 0 || held_flush_all_) {
        return;
    }
    if (held_retry_changes_[sat] == 0) {
        held_retry_sats_.push_back(sat);
    }
    held_retry_changes_[sat] |= changed;
    defer_held_flush(at);
}

void Kernel::Impl::defer_held_flush(Time at) {
    if (!held_flush_pending_ || at > held_flush_time_) {
        held_flush_time_ = at;
    }
    held_flush_pending_ = true;
}

void Kernel::Impl::flush_held() {
    held_flush_pending_ = false;
    const Time at = held_flush_time_;
    std::sort(held_retry_sats_.begin(), held_retry_sats_.end());
    held_retry_work_.clear();
    for (std::uint32_t sat : held_retry_sats_) {
        held_retry_work_.emplace_back(sat, held_retry_changes_[sat]);
        held_retry_changes_[sat] = 0;
    }
    held_retry_sats_.clear();
    if (held_flush_all_) {
        held_flush_all_ = false;
        process_all_held(at);
    } else {
        for (const auto& [sat, changed] : held_retry_work_) {
            process_held_at_sat(sat, at, changed);
        }
    }
}

void Kernel::Impl::process_all_held(Time at) {
    held_sat_scratch_ = active_held_sats_;
    for (std::uint32_t sat : held_sat_scratch_) {
        process_held_at_sat(sat, at, held_routing_changed);
    }
}

void Kernel::Impl::terminate_packet(PacketId packet_id, Fate fate, Time at,
                                    bool shared_gateway_overflow) {
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (!meta.allocated || meta.phase == PacketPhase::terminal) {
        throw std::logic_error("packet terminated without a live allocation");
    }
    if (meta.propagation_ref_index !=
        std::numeric_limits<std::uint32_t>::max()) {
        remove_propagation_ref(
            meta.propagation_ref_index,
            static_cast<std::uint32_t>(packet_id.value) | 0U);
    }
    Packet& packet = packets_.get(packet_id);
    meta.decision_pending = false;
    meta.decision_token = 0;
    meta.decision_requested_at = infinity;
    if ((meta.phase == PacketPhase::held ||
         meta.phase == PacketPhase::flowlet_wait) &&
        std::isfinite(meta.held_at)) {
        if (at < meta.held_at) {
            throw std::logic_error("packet held timestamp moved backward");
        }
        const bool held = meta.phase == PacketPhase::held;
        const Time held_wait = at - meta.held_at;
        add_unattributed_wait(packet, meta, held_wait, held);
        if (held) {
            attribute_held_wait(meta, held_wait);
        }
        meta.held_at = infinity;
    }
    const bool steady = packet.arrival.emit_time_s >= config_.warmup_s;
    if (corridor_ && corridor_->is_learned() && fate != Fate::in_system_at_stop) {
        if (fate == Fate::delivered) {
            ++corridor_epoch_delivered_;
            const double dly = std::max(0.0, at - packet.arrival.emit_time_s);
            corridor_epoch_delay_sum_ += dly;
            corridor_epoch_max_delay_ = std::max(corridor_epoch_max_delay_, dly);
            const bool is_reo = receiver_.observe(packet.arrival.flow_id.value, packet.flow_sequence, steady);
            if (is_reo) ++corridor_epoch_reordered_;
            if (steady) {
                ++corridor_epoch_steady_delivered_;
                corridor_epoch_steady_delay_sum_ += dly;
                corridor_epoch_steady_tail_excess_ += std::max(0.0, dly - 0.22);
                if (is_reo) ++corridor_epoch_steady_reordered_;
            }
        } else if (fate == Fate::isl_queue_full) {
            ++corridor_epoch_isl_drops_;
            if (steady) ++corridor_epoch_steady_isl_drops_;
        } else if (steady) {
            if (fate == Fate::access_queue_full) {
                ++corridor_epoch_steady_access_drops_;
            } else {
                ++corridor_epoch_steady_repair_drops_;
            }
        }
    }
    if (store_ || learning_.model.v2()) {
        const bool reordered = fate == Fate::delivered &&
            receiver_.observe(packet.arrival.flow_id.value, packet.flow_sequence, steady);
        if (meta.sample) store_->settle(*meta.sample, fate, at, reordered);
        if (steady && fate == Fate::delivered) {
            ++diagnostics_.counts["receiver_delivered"];
            diagnostics_.counts["receiver_reordered"] += reordered;
        }
        if (meta.held_s > 0)
            ++diagnostics_.counts["held_fate_" + std::to_string(static_cast<int>(fate))];
    }
    if (config_.diag_track_packet_revisit && fate == Fate::hop_limit &&
        steady) {
        const auto found = revisit_visited_.find(packet_id.value);
        if (found != revisit_visited_.end()) {
            const std::vector<SatId>& visits = found->second;
            std::vector<std::uint32_t> distinct;
            distinct.reserve(visits.size());
            std::uint64_t unique_count = 0;
            bool has_revisit = false;
            for (SatId visited : visits) {
                const bool seen = std::find(distinct.begin(), distinct.end(),
                                            visited.value) != distinct.end();
                if (seen) {
                    has_revisit = true;
                } else {
                    distinct.push_back(visited.value);
                    ++unique_count;
                }
            }
            if (has_revisit) {
                ++steady_hop_limit_with_revisit_;
            }
            ++steady_hop_limit_drop_count_;
            steady_hop_limit_unique_sum_ +=
                static_cast<double>(unique_count);
        }
    }
    if (fate != Fate::in_system_at_stop) {
        std::span<const float> next_state{};
        finish_decision(packet_id, meta.current_sat.value_or(SatId{0}),
                        next_state, at, fate);
        ++ledger_.packets[static_cast<std::size_t>(fate)];
        ledger_.bits[static_cast<std::size_t>(fate)] += packet.arrival.bits;
        if (steady) {
            ++steady_fate_packets_[static_cast<std::size_t>(fate)];
        }
        if (fate == Fate::isl_queue_full) {
            if (std::isnan(first_isl_queue_drop_s_)) {
                first_isl_queue_drop_s_ = at;
            }
            if (steady) {
                ++steady_isl_queue_drops_;
                if (std::isnan(first_steady_isl_queue_drop_s_)) {
                    first_steady_isl_queue_drop_s_ = at;
                }
            }
        }
        if (shared_gateway_overflow) {
            ++shared_gateway_queue_full_;
            if (std::isnan(first_shared_gateway_drop_s_)) {
                first_shared_gateway_drop_s_ = at;
            }
            if (steady) {
                ++steady_shared_gateway_queue_full_;
                if (std::isnan(first_steady_shared_gateway_drop_s_)) {
                    first_steady_shared_gateway_drop_s_ = at;
                }
            }
        }
        if (steady) {
            steady_access_queue_drops_ += fate == Fate::access_queue_full;
        }
        if (fate == Fate::delivered && steady) {
            const double delay = at - packet.arrival.emit_time_s;
            delivered_delays_.push_back(delay);
            delivered_queue_.push_back(packet.queue_s);
            delivered_queue_uplink_.push_back(meta.queue_uplink_s);
            delivered_queue_isl_.push_back(meta.queue_isl_s);
            delivered_queue_downlink_.push_back(meta.queue_downlink_s);
            delivered_serialization_.push_back(meta.serialization_s);
            delivered_held_.push_back(meta.held_s);
            delivered_held_wait_by_reason_.push_back(meta.held_wait_by_reason);
            delivered_proc_wait_.push_back(meta.proc_wait_s);
            delivered_propagation_.push_back(packet.propagation_s);
            delivered_hop_sum_ += packet.hops;
            delivery_order_.emplace_back(packet.arrival.flow_id, packet.flow_sequence);
            delivery_path_hashes_.push_back(meta.path_hash);
            reported_goodput_bits_ += static_cast<double>(packet.arrival.bits);
            const double direct_km = great_circle_km(
                ground_point(packet.arrival.src_cell),
                ground_point(packet.arrival.dst_cell));
            range_delays_[direct_km >= 6000.0].push_back(delay);
            if (direct_km > 1e-9) {
                const double path_km = packet.propagation_s * light_km_per_s;
                const double stretch = path_km / direct_km;
                if (!std::isfinite(stretch) || stretch < 0.0) {
                    throw std::logic_error("delivered path stretch is invalid");
                }
                delivered_stretch_.push_back(stretch);
            }
            const std::uint32_t flow_slot =
                flow_slot_by_trace_.at(meta.trace_index);
            ++flow_delivered_.at(flow_slot);
            flow_last_delivery_s_.at(flow_slot) = std::max(
                flow_last_delivery_s_.at(flow_slot), at);
            if (flow_class_.at(flow_slot) == 1U) {
                elephant_delays_.push_back(delay);
            } else if (flow_class_.at(flow_slot) == 2U) {
                mice_delays_.push_back(delay);
            }
        }
    }
    if (!probe_sample_by_trace_.empty()) {
        const std::uint32_t probe_index = probe_sample_by_trace_.at(meta.trace_index);
        if (probe_index != std::numeric_limits<std::uint32_t>::max()) {
            PacketProbeSample& sample = probe_samples_.at(probe_index);
            sample.fate = fate;
            if (fate == Fate::delivered) {
                sample.one_way_delay_s = at - packet.arrival.emit_time_s;
                const std::uint32_t flow_slot = flow_slot_by_trace_.at(meta.trace_index);
                const std::uint64_t sequence = packet.flow_sequence;
                if (probe_delivery_seen_[flow_slot] != 0 &&
                    sequence < probe_max_delivered_sequence_[flow_slot]) {
                    sample.reordered = true;
                }
                if (probe_delivery_seen_[flow_slot] == 0 ||
                    sequence > probe_max_delivered_sequence_[flow_slot]) {
                    probe_max_delivered_sequence_[flow_slot] = sequence;
                }
                probe_delivery_seen_[flow_slot] = 1;
            } else {
                sample.one_way_delay_s = std::nullopt;
                sample.reordered = false;
            }
        }
    }
    if (ddd_) {
        ddd_->depart(packet_id, true);
    }
    if (uses_periodic_visited() ||
        config_.tabu_history_mode == TabuHistoryMode::full) {
        periodic_visited_.erase(packet_id.value);
    }
    if (corridor_ || config_.diag_track_packet_revisit) {
        if (corridor_) {
            const auto it = revisit_visited_.find(packet_id.value);
            if (it != revisit_visited_.end()) {
                auto& visited = it->second;
                std::ranges::sort(visited);
                if (std::adjacent_find(visited.begin(),visited.end()) != visited.end())
                    ++corridor_->stats.revisit_packets;
            }
        }
        revisit_visited_.erase(packet_id.value);
    }
    meta.phase = PacketPhase::terminal;
    meta.allocated = false;
    packets_.release(packet_id);
}

void Kernel::Impl::build_oracle_view(Time at, CellId destination) {
    const bool snapshot_active = local_telemetry_snapshot_active();
    if (!snapshot_active) {
        geometry_.positions(at, oracle_positions_);
    }
    const GroundPoint site = ground_point(destination);
    const double live_gsl_scale =
        snapshot_active ? 1.0 : outage_scale_gsl(destination.value, at);
    bool any_serving = false;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        const LocalTelemetrySnapshot* snapshot =
            snapshot_active ? &local_telemetry_snapshot(SatId{sat}) : nullptr;
        const double scale = snapshot_active
            ? snapshot->node_rate_scale
            : outage_scale_node(SatId{sat}, at);
        const double gsl_scale = snapshot_active
            ? (destination.value < snapshot->cell_available.size()
                   ? (snapshot->cell_available[destination.value] != 0U ? 1.0 : 0.0)
                   : 0.0)
            : live_gsl_scale;
        oracle_node_scales_[sat] = scale;
        oracle_serving_[sat] = 0;
        if (snapshot_active) {
            const bool serving = scale > 0.0 && gsl_scale > 0.0;
            oracle_serving_[sat] = serving ? 1U : 0U;
            any_serving = any_serving || serving;
        } else if (scale > 0.0 && gsl_scale > 0.0) {
            const auto look = geometry_.ground_look(SatId{sat}, site, at, oracle_positions_[sat]);
            const bool serving = look.visible &&
                budgets_[2].rate_bps(look.range_km) * scale * gsl_scale > 0.0;
            oracle_serving_[sat] = serving ? 1U : 0U;
            any_serving = any_serving || serving;
        }
    }
    if (!any_serving) {
        return;
    }
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        const double from_scale = oracle_node_scales_[sat];
        for (Direction direction : directions) {
            const std::uint32_t resource = isl_resource_index(SatId{sat}, direction);
            const auto neighbor = topology_.neighbors(SatId{sat}).at(index(direction));
            const std::size_t dir = index(direction);
            std::optional<double> range;
            double delay = infinity;
            if (snapshot_active) {
                const LocalTelemetrySnapshot& snapshot =
                    local_telemetry_snapshot(SatId{sat});
                if (neighbor && snapshot.link_available[dir] &&
                    isl_pat_locked(SatId{sat}, direction) &&
                    snapshot.link_rate_scale[dir] > 0.0) {
                    const double rate = snapshot.link_rate_bps[dir];
                    if (rate > 0.0 &&
                        std::isfinite(snapshot.link_propagation_s[dir])) {
                        range = snapshot.link_propagation_s[dir] * light_km_per_s;
                        delay = static_cast<double>(
                                    queue_bits_for_route(resource)) /
                                    rate +
                                snapshot.link_propagation_s[dir];
                    }
                }
            } else {
                const double edge_scale =
                    outage_scale_isl(SatId{sat}, direction, at);
                if (neighbor && from_scale > 0.0 &&
                    isl_pat_locked(SatId{sat}, direction) &&
                    oracle_node_scales_[neighbor->value] > 0.0 &&
                    edge_scale > 0.0) {
                    range = geometry_.available_isl_range(
                        SatId{sat}, *neighbor, at, oracle_positions_);
                    if (range) {
                        const double rate = budgets_[0].rate_bps(*range) * from_scale *
                            oracle_node_scales_[neighbor->value] * edge_scale;
                        if (rate > 0.0) {
                            delay = static_cast<double>(
                                        queue_bits_for_route(resource)) / rate +
                                *range / light_km_per_s;
                        }
                    }
                }
            }
            Bits waiting_data = 0;
            Bits waiting_control = 0;
            if (snapshot_active) {
                waiting_data =
                    local_telemetry_snapshot(SatId{sat}).waiting_data_bits[dir];
                waiting_control =
                    local_telemetry_snapshot(SatId{sat}).waiting_control_bits[dir];
            } else {
                const Resource& queue = resources_.at(resource);
                waiting_data = queue.waiting_data_bits;
                waiting_control = queue.waiting_control_bits;
            }
            oracle_links_[sat][index(direction)] = LinkState{
                waiting_data, config_.links[0].buffer_bits, delay,
                range.has_value(),
                waiting_control, config_.links[0].drop_policy};
        }
    }
}

Bits Kernel::Impl::full_queue_bits(std::uint32_t resource_id) const {
    const Resource& resource = resources_[resource_id];
    return resource.waiting_data_bits + resource.waiting_control_bits;
}

Bits Kernel::Impl::queue_bits_for_route(std::uint32_t resource_id) const {
    if (local_telemetry_snapshot_active()) {
        const std::size_t base = cells_.size();
        if (resource_id >= base) {
            const std::size_t offset = resource_id - base;
            const std::size_t sat = offset / 5U;
            const std::size_t dir = offset % 5U;
            if (sat < config_.orbit.satellites && dir < directions.size()) {
                return snapshot_queue_bits(
                    SatId{static_cast<std::uint32_t>(sat)},
                    directions[dir]);
            }
        }
    }
    return full_queue_bits(resource_id);
}

bool Kernel::Impl::local_telemetry_snapshot_active() const {
    return config_.control.local_telemetry_mode ==
           LocalTelemetryMode::snapshot;
}

const LocalTelemetrySnapshot& Kernel::Impl::local_telemetry_snapshot(
    SatId sat) const {
    return local_telemetry_snapshots_.at(sat.value);
}

void Kernel::Impl::reset_causal_queue_prediction(
    std::uint32_t origin, const std::array<Bits, 4>& bits, Time at) {
    if (origin >= snapshot_dispatched_bits_.size() ||
        origin >= causal_queue_prediction_.size()) {
        return;
    }
    snapshot_dispatched_bits_[origin].fill(0);
    causal_queue_prediction_[origin].bits = bits;
    causal_queue_prediction_[origin].updated_at.fill(at);
}

void Kernel::Impl::advance_prices(SatId sat, Time at, bool telemetry) {
    for (auto dir : directions) {
        const auto d = index(dir), port = 4 * sat.value + d;
        auto& p = prices_.at(port);
        p.advance(at, &diagnostics_.ticks, port);
        if (telemetry) {
            const auto& q = local_telemetry_snapshot(sat);
            p.observe(snapshot_isl_rate_bps(sat, dir, at),
                      double(q.waiting_data_bits[d]) + q.waiting_control_bits[d]);
        }
    }
}

void Kernel::Impl::refresh_pat_prices(Time at) {
    // Fixed topology. A PAT event changes local availability, never backlog.
    for (std::uint32_t s = 0; s < config_.orbit.satellites; ++s) {
        advance_prices(SatId{s}, at);
        for (auto dir : directions)
            prices_[4*s+index(dir)].observe(snapshot_isl_rate_bps(SatId{s}, dir, at), 0);
    }
}

void Kernel::Impl::record_causal_dispatch(
    SatId sat, Direction direction, Bits bits, Time at) {
    if (!prices_.empty()) {
        advance_prices(sat, at);
        prices_[4*sat.value + index(direction)].dispatch(bits);
    }
    if (sat.value >= snapshot_dispatched_bits_.size() ||
        sat.value >= causal_queue_prediction_.size()) {
        return;
    }
    const std::size_t dir = index(direction);
    snapshot_dispatched_bits_[sat.value][dir] = saturated_bits_add(
        snapshot_dispatched_bits_[sat.value][dir], bits);
    const bool prediction_active =
        local_telemetry_snapshot_active() ||
        config_.control.ddv_local_queue_from_adv;
    if (!prediction_active) {
        return;
    }
    double rate = 0.0;
    if (local_telemetry_snapshot_active()) {
        rate = snapshot_isl_rate_bps(sat, direction, at);
    } else {
        rate = isl_route_physics(sat, direction, at).rate_bps;
    }
    CausalQueuePrediction& prediction =
        causal_queue_prediction_[sat.value];
    const Time elapsed =
        std::max(0.0, at - prediction.updated_at[dir]);
    const Bits drained = causal_service_bits(rate, elapsed);
    const Bits residual = prediction.bits[dir] > drained
        ? prediction.bits[dir] - drained : 0;
    Bits updated = saturated_bits_add(residual, bits);
    const Bits buffer = config_.links[0].buffer_bits;
    if (buffer > 0 && updated > buffer) {
        updated = buffer;
    }
    prediction.bits[dir] = updated;
    prediction.updated_at[dir] =
        std::max(prediction.updated_at[dir], at);
}

Bits Kernel::Impl::snapshot_queue_bits(SatId sat, Direction direction) const {
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    const std::size_t dir = index(direction);
    return snapshot.waiting_data_bits[dir] +
           snapshot.waiting_control_bits[dir];
}

double Kernel::Impl::causal_predicted_occupancy(
    SatId sat, Direction direction, Time at) const {
    const Bits buffer = config_.links[0].buffer_bits;
    if (buffer <= 0) {
        return 0.0;
    }
    const CausalQueuePrediction& prediction =
        causal_queue_prediction_.at(sat.value);
    const std::size_t dir = index(direction);
    const double rate = snapshot_isl_rate_bps(sat, direction, at);
    const Time elapsed =
        std::max(0.0, at - prediction.updated_at[dir]);
    const Bits drained = causal_service_bits(rate, elapsed);
    Bits predicted = prediction.bits[dir] > drained
        ? prediction.bits[dir] - drained : 0;
    if (predicted > buffer) {
        predicted = buffer;
    }
    return static_cast<double>(predicted) / static_cast<double>(buffer);
}

double Kernel::Impl::snapshot_queue_slope(SatId sat,
                                          Direction direction) const {
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    if (!std::isfinite(snapshot.prev_time)) {
        return 0.0;
    }
    const Time elapsed = snapshot.time - snapshot.prev_time;
    if (!(elapsed > 0.0)) {
        return 0.0;
    }
    const std::size_t dir = index(direction);
    const Bits total = snapshot.waiting_data_bits[dir] +
                       snapshot.waiting_control_bits[dir];
    return static_cast<double>(queue_slope(
        total - snapshot.prev_total_bits[dir], elapsed,
        config_.links[0].constant_bps));
}

bool Kernel::Impl::snapshot_isl_would_reject_or_evict(
    SatId sat, Direction direction, Bits bits) const {
    const Bits buffer = config_.links[0].buffer_bits;
    // Both drop policies incur the same penalty if waiting space is insufficient.
    return buffer > 0 && bits > buffer - snapshot_queue_bits(sat, direction);
}

bool Kernel::Impl::snapshot_isl_admits(SatId sat, Direction direction,
                                       Bits bits) const {
    if (bits <= 0) {
        throw std::logic_error("data packet bits must be positive");
    }
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    const std::size_t dir = index(direction);
    const LinkConfig& link = config_.links[0];
    if (link.buffer_bits == 0) {
        return true;
    }
    switch (link.drop_policy) {
    case DropPolicy::drop_tail: {
        const Bits room = link.buffer_bits -
            snapshot.waiting_control_bits[dir] -
            snapshot.waiting_data_bits[dir];
        return bits <= room;
    }
    case DropPolicy::head_drop:
        return bits <= link.buffer_bits - snapshot.waiting_control_bits[dir];
    }
    throw std::logic_error("unknown link drop policy");
}

double Kernel::Impl::snapshot_isl_rate_bps(SatId sat, Direction direction,
                                           Time at) const {
    (void)at;
    if (!isl_pat_locked(sat, direction)) {
        return 0.0;
    }
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    const std::size_t dir = index(direction);
    if (!snapshot.link_available[dir] ||
        !(snapshot.link_rate_scale[dir] > 0.0)) {
        return 0.0;
    }
    return snapshot.link_rate_bps[dir];
}

double Kernel::Impl::snapshot_isl_propagation(SatId sat, Direction direction,
                                              Time at) const {
    (void)at;
    if (!isl_pat_locked(sat, direction)) {
        return infinity;
    }
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    const std::size_t dir = index(direction);
    if (!snapshot.link_available[dir] ||
        !(snapshot.link_rate_scale[dir] > 0.0)) {
        return infinity;
    }
    return snapshot.link_propagation_s[dir];
}

const Kernel::Impl::IslRoutePhysics& Kernel::Impl::isl_route_physics(
    SatId sat, Direction direction, Time at) const {
    auto& sample = isl_route_physics_[sat.value][index(direction)];
    if (sample.at != at) {
        // Geometry and outages are functions of exact simulation time. Keep
        // queue state out of this cache so equal-time arrivals still see it.
        const auto neighbor = topology_.neighbors(sat).at(index(direction));
        if (!neighbor || !isl_pat_locked(sat, direction)) {
            sample = IslRoutePhysics{at, 0.0, infinity, false};
        } else {
            const double s_from = outage_scale_node(sat, at);
            const double s_to = outage_scale_node(*neighbor, at);
            const double s_edge = outage_scale_isl(sat, direction, at);
            if (s_from <= 0.0 || s_to <= 0.0 || s_edge <= 0.0) {
                sample = IslRoutePhysics{at, 0.0, infinity, false};
            } else if (const auto distance =
                           geometry_.available_isl_range(sat, *neighbor, at)) {
                const double rate =
                    budgets_[0].rate_bps(*distance) * s_from * s_to * s_edge;
                const bool carries_data = rate > 0.0;
                sample = IslRoutePhysics{
                    at, rate, carries_data ? (*distance / light_km_per_s) : infinity,
                    true};
            } else {
                sample = IslRoutePhysics{at, 0.0, infinity, false};
            }
        }
    }
    return sample;
}

double Kernel::Impl::route_delay(std::uint32_t resource_id, Time at,
                                 double* propagation_out) const {
    if (propagation_out != nullptr) {
        *propagation_out = infinity;
    }
    const Resource& resource = resources_[resource_id];
    if (resource.kind != ResourceKind::isl) {
        return infinity;
    }
    const auto direction = static_cast<Direction>(resource.direction);
    const auto& physics = isl_route_physics(SatId{resource.sat}, direction, at);
    if (!(physics.rate_bps > 0.0)) {
        return infinity;
    }
    const double propagation = physics.propagation_s;
    if (propagation_out != nullptr) {
        if (!std::isfinite(propagation) || propagation < 0.0) {
            throw std::logic_error("ISL propagation snapshot is invalid");
        }
        *propagation_out = propagation;
    }
    return static_cast<double>(queue_bits_for_route(resource_id)) / physics.rate_bps +
           propagation;
}

std::uint32_t Kernel::Impl::isl_resource_index(SatId sat, Direction direction) const {
    const std::uint32_t base = checked_u32(cells_.size(), "cell count");
    return base + sat.value * 5U + index(direction);
}

std::uint32_t Kernel::Impl::downlink_resource_index(SatId sat) const {
    const std::uint32_t base = checked_u32(cells_.size(), "cell count");
    return base + sat.value * 5U + 4U;
}

std::uint32_t Kernel::Impl::uplink_resource_index(std::uint32_t cell) const {
    return cell;
}

bool Kernel::Impl::has_neighbor(SatId sat, Direction direction) const {
    return topology_.neighbors(sat).at(index(direction)).has_value();
}

bool Kernel::Impl::packet_destination_visible(SatId sat, CellId cell, Time at) const {
    if (!local_telemetry_snapshot_active()) {
        return downlink_rate(sat, cell, at) > 0.0;
    }
    if (cell.value >= cells_.size()) {
        throw std::out_of_range("downlink cell out of range");
    }
    const LocalTelemetrySnapshot& snapshot = local_telemetry_snapshot(sat);
    return cell.value < snapshot.cell_available.size() &&
           snapshot.cell_available[cell.value] != 0U;
}

GroundPoint Kernel::Impl::ground_point(CellId cell) const {
    if (cell.value >= cells_.size()) {
        throw std::out_of_range("ground cell out of range");
    }
    return cells_[cell.value];
}

Vec3 Kernel::Impl::satellite_position(SatId sat, Time at) const {
    return geometry_.ecef(sat, at);
}

double Kernel::Impl::ground_distance(const RouteView& view, Time at) const {
    return geometry_.ground_look(view.sat, ground_point(view.dst), at).range_km;
}

float Kernel::Impl::uplink_load(SatId sat) const {
    double waiting = 0.0;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        if (cell_access_[cell] == sat) {
            waiting += static_cast<double>(resources_[uplink_resource_index(cell)].waiting_data_bits);
        }
    }
    // This feature uses one configured uplink buffer as the unit for all
    // uplinks attached to the satellite, matching its advertisements.
    const Bits capacity = config_.links[1].buffer_bits;
    const Bits unit =
        capacity > 0 ? capacity : learning_.unbounded_queue_norm_bits;
    const double ratio =
        unit > 0 ? waiting / static_cast<double>(unit) : waiting;
    const double bounded =
        std::isfinite(ratio) ? ratio : (ratio > 0.0 ? 1.0 : 0.0);
    return static_cast<float>(std::clamp(bounded, 0.0, 1.0));
}

std::array<Bits, 4> Kernel::Impl::queue_snapshot(SatId sat) const {
    std::array<Bits, 4> output{};
    for (Direction direction : directions) {
        output[index(direction)] = full_queue_bits(isl_resource_index(sat, direction));
    }
    return output;
}

std::array<double, 4> Kernel::Impl::delay_snapshot(
    SatId sat, Time at, std::array<double, 4>* propagation_out,
    std::array<Bits, 4>* buffer_out) const {
    std::array<double, 4> output{};
    output.fill(infinity);
    if (propagation_out != nullptr) {
        propagation_out->fill(infinity);
    }
    for (Direction direction : directions) {
        const std::uint32_t resource = isl_resource_index(sat, direction);
        double propagation = infinity;
        output[index(direction)] =
            route_delay(resource, at, propagation_out != nullptr ? &propagation : nullptr);
        if (propagation_out != nullptr) {
            (*propagation_out)[index(direction)] = propagation;
        }
        if (buffer_out != nullptr) {
            const Bits capacity = resources_.at(resource).buffer_bits;
            if (capacity < 0) {
                throw std::logic_error("ISL buffer capacity snapshot is negative");
            }
            (*buffer_out)[index(direction)] = capacity;
        }
    }
    return output;
}

std::uint32_t Kernel::Impl::served_mask_word_count() const {
    return checked_u32((cells_.size() + 63U) / 64U, "served mask word count");
}

ReplayBatch Kernel::Impl::sample_replay(SatId agent, std::size_t count) {
    if (learning_.edge_round_replay)
        throw std::logic_error("round collection barrier");
    require_replay_owner();
    if (count == 0) {
        throw std::invalid_argument("sample_replay requires a positive count");
    }
    if (agent.value >= replay_.size()) {
        throw std::out_of_range("replay agent out of range");
    }
    if (agent.value >= pending_ready_batches_.size() ||
        pending_ready_batches_[agent.value] == 0) {
        throw std::logic_error("replay agent has no completed readiness trigger");
    }
    ReplayBatch batch = replay_[agent.value]->sample(count, prng_);
    --pending_ready_batches_[agent.value];
    if (total_pending_ready_batches_ == 0) {
        throw std::logic_error("ready-batch accounting underflow");
    }
    --total_pending_ready_batches_;
    ++training_batches_;
    ready_agents_.clear();
    return batch;
}

void Kernel::Impl::set_episode_metadata(std::uint32_t episode_id, std::uint16_t regime_id,
                                        Time offset) {
    require_replay_owner();
    if (events_processed_ || now_ != 0.0 || final_summary_ready_) {
        throw std::logic_error("episode metadata must precede event processing");
    }
    if (regime_id >= learning_.replay_strata || !finite_nonnegative(offset)) {
        throw std::invalid_argument("invalid replay regime or clock offset");
    }
    episode_id_ = episode_id;
    regime_id_ = regime_id;
    clock_offset_s_ = offset;
    if (learning_.edge_round_replay) {
        if (store_ || episode_id % 4 != regime_id || offset != episode_id * horizon_)
            throw std::invalid_argument("round metadata mismatch");
        store_ = std::make_unique<RoundStore>();
        store_->episode = episode_id;
        store_->regime = regime_id;
        store_->seed = config_.seed;
        if (learning_.model.edge_terminal) store_->select(trace_, config_.warmup_s, horizon_);
    }
}

std::span<const ReplayCounters> Kernel::Impl::replay_counters(SatId agent) const {
    if (learning_.edge_round_replay && (learning_.model.edge_terminal || final_summary_ready_))
        throw std::logic_error("round counters belong to store");
    require_replay_owner();
    return replay_.at(agent.value)->counters();
}

void Kernel::Impl::adopt_replay_from(Kernel::Impl& other) {
    if (learning_.edge_round_replay || other.learning_.edge_round_replay)
        throw std::logic_error("round collection barrier");
    require_replay_owner();
    other.require_replay_owner();
    if (this == &other) throw std::invalid_argument("cannot adopt own replay");
    if (!other.done() || (!other.final_summary_ready_ &&
        std::any_of(other.packet_meta_.begin(), other.packet_meta_.end(),
                    [](const PacketMeta& m) { return m.allocated && m.decision.active; }))) {
        throw std::logic_error("source must finish before replay adoption");
    }
    if (events_processed_ || final_summary_ready_ || next_global_index_ ||
        std::any_of(replay_.begin(), replay_.end(), [](const auto& b) { return b->seen(); })) {
        throw std::logic_error("destination must be fresh before replay adoption");
    }
    struct ReplaySchema {
        std::size_t shards, width, capacity, max_batch, stride;
        ReplayOptions options;
        bool with_prior, with_edge_targets;
        ObservationKind obs_kind;
        RewardKind reward_kind;
        float reward_queue_weight, reward_queue_beta, reward_forward_penalty;
        float reward_delivery, reward_drop, reward_progress_per_km;
        double cost_norm_s;
        bool cost_include_propagation;
        float edge_prior_floor, edge_switch_penalty, edge_pbrs_weight, edge_switch_detour_weight;
        std::uint32_t edge_recent_hops;
        bool edge_outage_aware_reward, edge_clean_reward, edge_mask_broken_prev_action, edge_delta_q;
        std::string externality_mode;
        double externality_price, externality_horizon, externality_time_scale;
        std::uint32_t edge_distributional_bins;
        std::string sdsrl_utility_kind;
        double sdsrl_deadline_s, sdsrl_tail_tau_s, sdsrl_tail_lambda;
        double sdsrl_cvar_alpha, sdsrl_overtaking_weight;
        std::string sdsrl_overtaking_gate;
        bool certified_hop_feasibility_mask, sdsrl_context;
        bool operator==(const ReplaySchema&) const = default;
    };
    const auto schema = [](const Impl& k) -> ReplaySchema {
        const auto& l = k.learning_;
        return {k.replay_.size(), k.decision_width_, l.replay_capacity_per_agent,
                std::max<std::size_t>(1U, l.batch_size), l.replay_insert_stride,
                l.replay_options(), l.model.edge_kl_alpha > 0, l.edge_aux_weight > 0,
                l.model.observation, l.reward.kind,
                l.reward.queue_weight, l.reward.queue_beta_per_s, l.reward.forward_penalty,
                l.reward.delivery_reward, l.reward.drop_reward, l.reward.progress_per_km,
                l.cost_norm_s, l.cost_include_propagation,
                l.model.edge_prior_floor, l.edge_switch_penalty, l.edge_pbrs_weight,
                l.edge_switch_detour_weight, l.edge_recent_hops,
                l.edge_outage_aware_reward, l.edge_clean_reward,
                l.edge_mask_broken_prev_action, l.edge_delta_q,
                l.externality_mode, l.externality_price_per_s,
                l.externality_horizon_s, l.externality_time_scale_s,
                l.model.edge_distributional_bins, l.sdsrl_utility_kind,
                l.sdsrl_deadline_s, l.sdsrl_tail_tau_s, l.sdsrl_tail_lambda,
                l.sdsrl_cvar_alpha, l.sdsrl_overtaking_weight,
                l.sdsrl_overtaking_gate, l.certified_hop_feasibility_mask,
                l.sdsrl_selector_context()};
    };
    if (replay_.empty() || schema(*this) != schema(other)) {
        throw std::invalid_argument("replay schema mismatch");
    }
    // Cache the source summary before transferring the buffers and RNGs.
    if (!other.final_summary_ready_) other.finalize();
    replay_ = std::move(other.replay_);
    next_global_index_ = other.next_global_index_;
    other.replay_adopted_out_ = true;
}

void Kernel::Impl::sync_weights(std::span<const float> weights,
                                std::span<const SatId> sat_ids) {
    if (learning_.edge_round_replay && (!store_ || round_synced_ || events_processed_))
        throw std::logic_error("invalid round weight sync");
    inference_.sync(weights, sat_ids);
    if (learning_.edge_round_replay) round_synced_ = true;
}

void Kernel::Impl::set_flow_classes(std::span<const FlowId> elephant,
                                      std::span<const FlowId> mice) {
    if (events_processed_ != 0 || now_ != 0.0 || final_summary_ready_) {
        throw std::logic_error("flow classes must be configured before event processing");
    }
    if (elephant.empty() && mice.empty()) {
        throw std::invalid_argument("at least one flow class must be configured");
    }
    if (std::any_of(flow_class_.begin(), flow_class_.end(),
                    [](std::uint8_t value) { return value != 0; })) {
        throw std::logic_error("flow classes are already configured");
    }
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(elephant.size() + mice.size());
    const auto assign = [&](std::span<const FlowId> ids, std::uint8_t klass) {
        for (const FlowId id : ids) {
            if (!seen.insert(id.value).second) {
                throw std::invalid_argument("flow class IDs must be disjoint and distinct");
            }
            const auto found = flow_slot_by_id_.find(id.value);
            if (found == flow_slot_by_id_.end()) {
                throw std::out_of_range("flow class ID has no trace arrivals");
            }
            flow_class_.at(found->second) = klass;
        }
    };
    assign(elephant, 1U);
    assign(mice, 2U);
}

void Kernel::Impl::set_probe_flows(std::span<const FlowId> flow_ids) {
    if (probes_configured_) {
        throw std::logic_error("probe flows are already configured");
    }
    if (events_processed_ != 0 || now_ != 0.0 || final_summary_ready_) {
        throw std::logic_error("probe flows must be configured before event processing");
    }
    if (flow_ids.empty()) {
        throw std::invalid_argument("probe flow set must not be empty");
    }

    std::unordered_set<std::uint32_t> unique;
    unique.reserve(flow_ids.size());
    std::unordered_map<std::uint32_t, std::size_t> requested;
    requested.reserve(flow_ids.size());
    for (std::size_t index = 0; index < flow_ids.size(); ++index) {
        const std::uint32_t flow_id = flow_ids[index].value;
        if (!unique.insert(flow_id).second) {
            throw std::invalid_argument("probe flow IDs must be distinct");
        }
        requested.emplace(flow_id, index);
    }
    std::vector<std::uint8_t> found(flow_ids.size(), 0);
    for (std::uint32_t index : arrival_indices_) {
        const auto match = requested.find(trace_[index].flow_id.value);
        if (match != requested.end()) {
            found[match->second] = 1;
        }
    }
    if (std::any_of(found.begin(), found.end(), [](std::uint8_t value) {
            return value == 0;
        })) {
        throw std::out_of_range(
            "probe flow ID has no emitted arrival at or before the horizon");
    }

    std::size_t sample_count = 0;
    for (std::uint32_t index : arrival_indices_) {
        if (requested.contains(trace_[index].flow_id.value)) {
            ++sample_count;
        }
    }
    probe_samples_.resize(sample_count);
    probe_sample_by_trace_.assign(
        trace_.size(), std::numeric_limits<std::uint32_t>::max());
    probe_max_delivered_sequence_.assign(flow_slot_count_, 0);
    probe_delivery_seen_.assign(flow_slot_count_, 0);

    std::size_t sample_index = 0;
    for (std::uint32_t index : arrival_indices_) {
        if (!requested.contains(trace_[index].flow_id.value)) {
            continue;
        }
        probe_sample_by_trace_[index] = checked_u32(sample_index, "probe sample index");
        PacketProbeSample sample;
        sample.emit_time_s = trace_[index].emit_time_s;
        sample.flow_id = trace_[index].flow_id;
        sample.flow_sequence = flow_sequence_[index];
        sample.fate = Fate::in_system_at_stop;
        sample.one_way_delay_s = std::nullopt;
        sample.reordered = false;
        probe_samples_[sample_index] = sample;
        ++sample_index;
    }
    if (sample_index != probe_samples_.size()) {
        throw std::logic_error("probe sample allocation count changed");
    }
    probes_configured_ = true;
}

std::span<const PacketProbeSample> Kernel::Impl::probe_trace() const {
    if (!final_summary_ready_) {
        throw std::logic_error("probe_trace requires a completed finalize");
    }
    return probe_samples_;
}

bool Kernel::Impl::done() const {
    return final_summary_ready_ ||
           (now_ >= horizon_ && !has_pending_ready() &&
            (!corridor_ || !corridor_->awaiting_actions()) &&
            (events_.empty() || events_.peek().time_s > horizon_));
}

RunSummary Kernel::Impl::finalize() {
    if (final_summary_ready_) {
        return final_summary_;
    }
    if (!done()) {
        throw std::logic_error(
            "finalize requires horizon events and pending replay batches to be consumed");
    }
    for (std::size_t i = 0; i < prices_.size(); ++i)
        prices_[i].advance(horizon_, &diagnostics_.ticks, i);
    advance_all_services(horizon_, horizon_);
    for (std::uint32_t id = 0; id < packet_meta_.size(); ++id) {
        PacketMeta& meta = packet_meta_[id];
        if (!meta.allocated || meta.phase != PacketPhase::held ||
            !std::isfinite(meta.held_at) || horizon_ < meta.held_at) {
            continue;
        }
        const Time held_wait = horizon_ - meta.held_at;
        const std::size_t reason = static_cast<std::size_t>(meta.hold_reason);
        meta.held_wait_by_reason.at(reason) += held_wait;
        held_wait_s_.at(reason) += held_wait;
        meta.held_at = horizon_;
    }
    RunSummary summary{};
    const double measurement_window_s = horizon_ - config_.warmup_s;
    summary.end_s = horizon_;
    summary.events = events_processed_;
    summary.decisions = decisions_;
    summary.transitions = transitions_;
    summary.replay_insertions = transitions_;
    summary.replay_terminal_delivered = replay_terminals_[static_cast<std::size_t>(Fate::delivered)];
    summary.replay_terminal_hop_limit = replay_terminals_[static_cast<std::size_t>(Fate::hop_limit)];
    summary.replay_terminal_isl_drop = replay_terminals_[static_cast<std::size_t>(Fate::isl_queue_full)];
    summary.replay_stored_rows = 0;
    summary.replay_span_s = 0.0;
    for (const auto& buffer : replay_) {
        if (!buffer) {
            continue;
        }
        summary.replay_stored_rows += buffer->size();
        summary.replay_span_s =
            std::max(summary.replay_span_s, buffer->span_s());
    }
    summary.replay_terminal_other = 0;
    for (std::size_t idx = 0; idx < fate_count; ++idx) {
        const auto fate = static_cast<Fate>(idx);
        if (fate != Fate::delivered && fate != Fate::hop_limit &&
            fate != Fate::isl_queue_full && fate != Fate::in_system_at_stop) {
            summary.replay_terminal_other += replay_terminals_[idx];
        }
    }
    summary.training_batches = training_batches_;
    summary.ledger = ledger_;
    summary.peak_live_packets = peak_live_packets_;
    summary.peak_pending_events = events_.peak_size();
    summary.held_policy_calls = held_policy_calls_;
    summary.held_policy_miss_reuses = held_policy_miss_reuses_;
    summary.steady_emitted_packets = steady_emitted_packets_;
    summary.steady_isl_queue_drops = steady_isl_queue_drops_;
    summary.steady_access_queue_drops = steady_access_queue_drops_;
    summary.steady_fate_packets = steady_fate_packets_;
    summary.steady_in_system_at_stop_packets = finalize_live_ledger(summary.ledger);
    summary.steady_fate_packets[static_cast<std::size_t>(
        Fate::in_system_at_stop)] = summary.steady_in_system_at_stop_packets;
    assert_conservation(summary.ledger);
    summary.control = control_;
    std::uint64_t cache_valid_reads = 0;
    for (const LocalCache& cache : caches_) {
        cache_valid_reads += cache.valid_reads();
    }
    summary.control.valid_cache_reads = cache_valid_reads;
    summary.control.emitted_control_bits =
        static_cast<std::uint64_t>(std::llround(steady_control_bits_transmitted_));
    summary.control.control_overhead_bps =
        static_cast<double>(summary.control.emitted_control_bits) /
        measurement_window_s;
    std::vector<double> sorted_delays;
    if (!delivered_delays_.empty()) {
        sorted_delays = delivered_delays_;
        std::sort(sorted_delays.begin(), sorted_delays.end());
    }
    if (!delivered_delays_.empty()) {
        double delay_sum = 0.0;
        double queue_sum = 0.0;
        double propagation_sum = 0.0;
        double queue_uplink_sum = 0.0;
        double queue_isl_sum = 0.0;
        double queue_downlink_sum = 0.0;
        double serialization_sum = 0.0;
        double held_sum = 0.0;
        double max_delay = 0.0;
        for (std::size_t i = 0; i < delivered_delays_.size(); ++i) {
            delay_sum += delivered_delays_[i];
            queue_sum += delivered_queue_[i];
            propagation_sum += delivered_propagation_[i];
            queue_uplink_sum += delivered_queue_uplink_[i];
            queue_isl_sum += delivered_queue_isl_[i];
            queue_downlink_sum += delivered_queue_downlink_[i];
            serialization_sum += delivered_serialization_[i];
            held_sum += delivered_held_[i];
            max_delay = std::max(max_delay, delivered_delays_[i]);
        }
        const double count = static_cast<double>(delivered_delays_.size());
        summary.mean_delay_s = delay_sum / count;
        summary.mean_queue_s = queue_sum / count;
        summary.mean_propagation_s = propagation_sum / count;
        summary.mean_queue_uplink_s = queue_uplink_sum / count;
        summary.mean_queue_isl_s = queue_isl_sum / count;
        summary.mean_queue_downlink_s = queue_downlink_sum / count;
        summary.mean_serialization_s = serialization_sum / count;
        summary.mean_held_s = held_sum / count;
        summary.max_delay_s = max_delay;
        summary.p50_delay_s = sorted_quantile(sorted_delays, 0.50);
        summary.p95_delay_s = sorted_quantile(sorted_delays, 0.95);
        summary.p99_delay_s = sorted_quantile(sorted_delays, 0.99);
        const std::size_t tail_count = std::max<std::size_t>(
            1, static_cast<std::size_t>(
                   std::ceil(0.01 * static_cast<double>(
                                       delivered_delays_.size()))));
        std::vector<std::size_t> order(delivered_delays_.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](std::size_t lhs,
                                                  std::size_t rhs) {
            if (delivered_delays_[lhs] != delivered_delays_[rhs]) {
                return delivered_delays_[lhs] > delivered_delays_[rhs];
            }
            return lhs < rhs;
        });
        double tail_delay_sum = 0.0;
        double tail_propagation_sum = 0.0;
        double tail_queue_sum = 0.0;
        double tail_serialization_sum = 0.0;
        double tail_held_sum = 0.0;
        double tail_proc_wait_sum = 0.0;
        std::array<double, 6> tail_held_reason_sum{};
        for (std::size_t i = 0; i < tail_count; ++i) {
            const std::size_t index = order[i];
            tail_delay_sum += delivered_delays_[index];
            tail_propagation_sum += delivered_propagation_[index];
            // Delivered queue_s also contains held and processor-wait spans;
            // the additive tail decomposition reports those separately.
            tail_queue_sum += delivered_queue_[index] -
                              delivered_held_[index] -
                              delivered_proc_wait_[index];
            tail_serialization_sum += delivered_serialization_[index];
            tail_held_sum += delivered_held_[index];
            tail_proc_wait_sum += delivered_proc_wait_[index];
            if (index < delivered_held_wait_by_reason_.size()) {
                for (std::size_t reason = 0; reason < 6; ++reason) {
                    tail_held_reason_sum[reason] +=
                        delivered_held_wait_by_reason_[index][reason];
                }
            }
        }
        const double tail_divisor = static_cast<double>(tail_count);
        summary.tail1pct_mean_delay_s = tail_delay_sum / tail_divisor;
        summary.tail1pct_mean_propagation_s =
            tail_propagation_sum / tail_divisor;
        summary.tail1pct_mean_queue_s = tail_queue_sum / tail_divisor;
        summary.tail1pct_mean_serialization_s =
            tail_serialization_sum / tail_divisor;
        summary.tail1pct_mean_held_s = tail_held_sum / tail_divisor;
        summary.tail1pct_mean_proc_wait_s =
            tail_proc_wait_sum / tail_divisor;
        for (std::size_t reason = 0; reason < 6; ++reason) {
            tail1pct_held_wait_s_[reason] =
                tail_held_reason_sum[reason] / tail_divisor;
        }
    }
    // Censored worst-1% CVaR matching CorridorFluidSim (BLOCKER 111-H2):
    // ALL non-delivered steady packets (drops + unresolved terminal in-system) carry kDropCapS = 0.50 s.
    {
        const std::uint64_t steady_emitted = summary.steady_emitted_packets;
        const std::uint64_t steady_delivered = static_cast<std::uint64_t>(delivered_delays_.size());
        const std::uint64_t steady_undelivered =
            steady_emitted >= steady_delivered ? (steady_emitted - steady_delivered) : 0ULL;
        const std::uint64_t total_cohort = steady_delivered + steady_undelivered;
        if (total_cohort > 0) {
            const std::uint64_t c_tail = std::max<std::uint64_t>(
                1ULL, static_cast<std::uint64_t>(std::ceil(0.01 * static_cast<double>(total_cohort))));
            constexpr double kDropCapS = 0.50;
            std::vector<double> sorted_d = delivered_delays_;
            std::sort(sorted_d.begin(), sorted_d.end(), std::greater<double>());
            std::uint64_t rem = c_tail;
            double wsum = 0.0;
            std::size_t di = 0;
            std::uint64_t undeliv_rem = steady_undelivered;
            while (rem > 0) {
                const bool has_d = di < sorted_d.size();
                if (undeliv_rem > 0 && (!has_d || kDropCapS >= sorted_d[di])) {
                    const std::uint64_t take = std::min<std::uint64_t>(rem, undeliv_rem);
                    wsum += kDropCapS * static_cast<double>(take);
                    undeliv_rem -= take;
                    rem -= take;
                } else if (has_d) {
                    wsum += sorted_d[di++];
                    --rem;
                } else {
                    break;
                }
            }
            summary.censored_cvar1_s = wsum / static_cast<double>(c_tail);
        } else {
            summary.censored_cvar1_s = 0.50;
        }
    }
    double capacity = 0.0;
    double transmitted = 0.0;
    for (const Resource& resource : resources_) {
        capacity += resource.capacity_bit_seconds;
        transmitted += resource.transmitted_bit_seconds;
        if (resource.kind == ResourceKind::isl && resource.steady_capacity_bits > 0.0) {
            summary.steady_max_isl_utilization = std::max(
                summary.steady_max_isl_utilization,
                resource.steady_transmitted_bits / resource.steady_capacity_bits);
        }
        if (resource.capacity_bit_seconds > 0.0) {
            const double utilization =
                resource.transmitted_bit_seconds / resource.capacity_bit_seconds;
            summary.max_utilization = std::max(summary.max_utilization, utilization);
            if (resource.kind == ResourceKind::isl) {
                summary.max_isl_utilization = std::max(
                    summary.max_isl_utilization, utilization);
            }
        }
    }
    summary.mean_utilization = capacity > 0.0 ? transmitted / capacity : 0.0;
    summary.load_balance_jain = jain_index();
    summary.physical_fifo_service_violations = physical_fifo_service_violations_;
    summary.skylink_feedback_penalties = skylink_feedback_penalties_;
    summary.head_drop_evictions = head_drop_evictions_;
    summary.isl_head_drop_evictions = isl_head_drop_evictions_;
    summary.shared_gateway_queue_full = shared_gateway_queue_full_;
    summary.first_isl_queue_drop_s = first_isl_queue_drop_s_;
    summary.first_shared_gateway_drop_s = first_shared_gateway_drop_s_;
    summary.steady_shared_gateway_queue_full = steady_shared_gateway_queue_full_;
    summary.first_steady_isl_queue_drop_s = first_steady_isl_queue_drop_s_;
    summary.first_steady_shared_gateway_drop_s = first_steady_shared_gateway_drop_s_;
    summary.head_drop_bits = head_drop_bits_;
    summary.steady_delivery_rate =
        steady_emitted_packets_ == 0
            ? 0.0
            : static_cast<double>(delivered_delays_.size()) /
                  static_cast<double>(steady_emitted_packets_);
    summary.steady_in_system_at_stop_rate =
        steady_emitted_packets_ == 0
            ? 0.0
            : static_cast<double>(summary.steady_in_system_at_stop_packets) /
                  static_cast<double>(steady_emitted_packets_);
    summary.ecn_marked_rate =
        steady_emitted_packets_ == 0
            ? 0.0
            : static_cast<double>(steady_ecn_marked_packets_) /
                  static_cast<double>(steady_emitted_packets_);
    summary.goodput_bps = reported_goodput_bits_ / measurement_window_s;
    summary.reordering_rate = reordering_rate();
    {
        const std::size_t delivery_count = delivery_order_.size();
        std::vector<std::uint8_t> reordered(delivery_count, 0);
        std::unordered_map<std::uint32_t, std::uint64_t> maximum;
        for (std::size_t i = 0; i < delivery_count; ++i) {
            const auto& [flow, sequence] = delivery_order_[i];
            auto& observed = maximum[flow.value];
            if (sequence < observed) {
                reordered[i] = 1;
            } else {
                observed = sequence;
            }
        }
        std::unordered_map<std::uint32_t, std::vector<std::size_t>> by_flow;
        for (std::size_t i = 0; i < delivery_count; ++i) {
            by_flow[delivery_order_[i].first.value].push_back(i);
        }
        std::uint64_t with_prev = 0;
        std::uint64_t switches = 0;
        std::uint64_t reordered_after_switch = 0;
        std::uint64_t reordered_same_path = 0;
        for (auto& [flow_id, indices] : by_flow) {
            (void)flow_id;
            std::sort(indices.begin(), indices.end(),
                      [&](std::size_t lhs, std::size_t rhs) {
                          const std::uint64_t lhs_sequence =
                              delivery_order_[lhs].second;
                          const std::uint64_t rhs_sequence =
                              delivery_order_[rhs].second;
                          if (lhs_sequence != rhs_sequence) {
                              return lhs_sequence < rhs_sequence;
                          }
                          return lhs < rhs;
                      });
            for (std::size_t k = 1; k < indices.size(); ++k) {
                const std::size_t previous = indices[k - 1U];
                const std::size_t current = indices[k];
                ++with_prev;
                const bool switched =
                    delivery_path_hashes_[current] !=
                    delivery_path_hashes_[previous];
                if (switched) {
                    ++switches;
                    if (reordered[current] != 0) {
                        ++reordered_after_switch;
                    }
                } else if (reordered[current] != 0) {
                    ++reordered_same_path;
                }
            }
        }
        summary.steady_delivered_with_prev_in_flow = with_prev;
        summary.steady_path_switches = switches;
        summary.steady_reordered_after_switch = reordered_after_switch;
        summary.steady_reordered_same_path = reordered_same_path;
        summary.path_switch_rate =
            with_prev == 0
                ? 0.0
                : static_cast<double>(switches) /
                      static_cast<double>(with_prev);
        summary.reorder_given_switch_rate =
            switches == 0
                ? std::numeric_limits<double>::quiet_NaN()
                : static_cast<double>(reordered_after_switch) /
                      static_cast<double>(switches);
        const std::uint64_t same_path_count = with_prev - switches;
        summary.reorder_given_same_path_rate =
            same_path_count == 0
                ? std::numeric_limits<double>::quiet_NaN()
                : static_cast<double>(reordered_same_path) /
                      static_cast<double>(same_path_count);
    }
    {
        struct SamePathKey {
            std::uint32_t flow{};
            std::uint64_t path_hash{};
            bool operator==(const SamePathKey&) const = default;
        };
        struct SamePathKeyHash {
            std::size_t operator()(const SamePathKey& key) const noexcept {
                const std::size_t flow_hash =
                    std::hash<std::uint32_t>{}(key.flow);
                const std::size_t path_hash =
                    std::hash<std::uint64_t>{}(key.path_hash);
                return flow_hash ^
                       (path_hash + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) +
                        (flow_hash << 6U) + (flow_hash >> 2U));
            }
        };
        struct SamePathGroup {
            bool initialized{};
            std::uint64_t max_sequence{};
        };
        std::unordered_map<SamePathKey, SamePathGroup, SamePathKeyHash> groups;
        std::uint64_t pairs = 0;
        std::uint64_t violations = 0;
        const std::size_t delivery_count = delivery_order_.size();
        for (std::size_t i = 0; i < delivery_count; ++i) {
            const SamePathKey key{delivery_order_[i].first.value,
                                  delivery_path_hashes_[i]};
            SamePathGroup& group = groups[key];
            const std::uint64_t sequence = delivery_order_[i].second;
            if (!group.initialized) {
                group.initialized = true;
                group.max_sequence = sequence;
                continue;
            }
            ++pairs;
            if (sequence < group.max_sequence) {
                ++violations;
            } else {
                group.max_sequence = sequence;
            }
        }
        summary.steady_same_path_fifo_pairs = pairs;
        summary.steady_same_path_fifo_violations = violations;
        summary.same_path_fifo_violation_rate =
            pairs == 0
                ? std::numeric_limits<double>::quiet_NaN()
                : static_cast<double>(violations) /
                      static_cast<double>(pairs);
    }
    summary.mean_hops = delivered_delays_.empty()
                            ? 0.0
                            : static_cast<double>(delivered_hop_sum_) /
                                  static_cast<double>(delivered_delays_.size());
    summary.cvar_delay_s = cvar_delay(sorted_delays, config_.cvar_alpha);
    // filtered_delay_s keeps its original meaning: the mean delay of the best
    // `filtered_fraction` of everything that was *emitted*. It is only defined
    // when that many packets actually arrived, so a run with heavy loss reports
    // infinity -- correctly, since the target fraction is unreachable. That
    // contract is what stops a lossy run from looking like a clean one, so it
    // is deliberately left alone.
    //
    // filtered_delay_served_s is the companion reading for the runs where the
    // emitted-relative target cannot be met. It asks for the mean delay of the
    // best `filtered_fraction` of what was *delivered*, conditional only on at
    // least one packet having arrived. Heavy loss is exactly when survivorship
    // correction matters most, but a zero-delivery cohort remains missing.
    if (steady_emitted_packets_ == 0) {
        summary.filtered_delay_s = 0.0;
    } else {
        const std::size_t required = static_cast<std::size_t>(std::ceil(
            config_.filtered_fraction *
            static_cast<double>(steady_emitted_packets_)));
        if (delivered_delays_.size() < required) {
            summary.filtered_delay_s = infinity;
        } else {
            double sum = 0.0;
            for (std::size_t i = 0; i < required; ++i) {
                sum += sorted_delays[i];
            }
            summary.filtered_delay_s =
                required == 0 ? 0.0 : sum / static_cast<double>(required);
        }
    }
    if (delivered_delays_.empty()) {
        summary.filtered_delay_served_s =
            std::numeric_limits<double>::quiet_NaN();
    } else {
        const std::size_t served = static_cast<std::size_t>(std::ceil(
            config_.filtered_fraction * static_cast<double>(sorted_delays.size())));
        double sum = 0.0;
        for (std::size_t i = 0; i < served; ++i) {
            sum += sorted_delays[i];
        }
        summary.filtered_delay_served_s =
            served == 0 ? 0.0 : sum / static_cast<double>(served);
    }
    summary.mean_proc_wait_s =
        proc_wait_samples_ == 0
            ? 0.0
            : proc_wait_sum_s_ / static_cast<double>(proc_wait_samples_);
    summary.proc_wait_p99_s = quantile(proc_waits_, 0.99);
    if (delivered_delays_.size() >= 200U) {
        constexpr std::size_t tail_count = 200U;
        const std::size_t begin = delivered_delays_.size() - tail_count;
        const double mean_x = static_cast<double>(tail_count - 1U) * 0.5;
        double mean_y = 0.0;
        for (std::size_t i = 0; i < tail_count; ++i) {
            mean_y += delivered_delays_[begin + i];
        }
        mean_y /= static_cast<double>(tail_count);
        double sxx = 0.0;
        double sxy = 0.0;
        double syy = 0.0;
        for (std::size_t i = 0; i < tail_count; ++i) {
            const double dx = static_cast<double>(i) - mean_x;
            const double dy = delivered_delays_[begin + i] - mean_y;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        const double slope = sxy / sxx;
        const double sse = std::max(0.0, syy - slope * sxy);
        const double variance = sse / static_cast<double>(tail_count - 2U);
        const double standard_error = std::sqrt(variance / sxx);
        summary.tail200_delay_slope = slope;
        if (std::isfinite(standard_error) && standard_error > 0.0) {
            summary.tail200_slope_t_stat = slope / standard_error;
        }
    }
    if (!delivered_stretch_.empty()) {
        double sum = 0.0;
        for (double value : delivered_stretch_) {
            sum += value;
        }
        summary.mean_path_stretch =
            sum / static_cast<double>(delivered_stretch_.size());
    }
    summary.route_churn_per_flow_s =
        route_churn_flows_ == 0
            ? 0.0
            : static_cast<double>(route_churn_switches_) /
                  static_cast<double>(route_churn_flows_) /
                  measurement_window_s;
    const std::uint64_t hybrid_decisions =
        hybrid_table_decisions_ + rl_fallback_decisions_;
    summary.hybrid_table_decisions = hybrid_table_decisions_;
    summary.rl_fallback_attempts = rl_fallback_decisions_;
    summary.rl_actual_inferences = rl_actual_inferences_;
    summary.edge_kl_histogram = edge_kl_histogram_;
    summary.edge_kl_sum = edge_kl_sum_;
    summary.module_activity = module_activity_;
    summary.dead_end_enabled = dead_end_.has_value();
    summary.edge_audit = edge_audit_;
    summary.source_emitted = source_emitted_;
    summary.source_rejected = source_rejected_;
    summary.source_connected = source_connected_;
    summary.range_emitted = range_emitted_;
    for (std::size_t i = 0; i < range_delays_.size(); ++i) {
        summary.range_delivered[i] = range_delays_[i].size();
        if (!range_delays_[i].empty()) summary.range_p99_s[i] = quantile(range_delays_[i], 0.99);
    }
    summary.rl_fallback_rate =
        hybrid_decisions == 0
            ? 0.0
            : static_cast<double>(rl_fallback_decisions_) /
                  static_cast<double>(hybrid_decisions);
    summary.access_handover_count = access_handover_count_;
    const auto cohort_stats = [&](std::uint8_t klass) {
        std::uint64_t emitted = 0;
        std::uint64_t delivered = 0;
        for (std::uint32_t flow = 0; flow < flow_slot_count_; ++flow) {
            if (flow_class_.at(flow) != klass) {
                continue;
            }
            emitted += flow_steady_emitted_.at(flow);
            delivered += flow_delivered_.at(flow);
            if (flow_steady_emitted_.at(flow) > 0 &&
                flow_delivered_.at(flow) == flow_steady_emitted_.at(flow)) {
                const double fct = flow_last_delivery_s_.at(flow) -
                                   flow_first_emit_s_.at(flow);
                if (!std::isfinite(fct) || fct < 0.0) {
                    throw std::logic_error("complete flow FCT is invalid");
                }
                (klass == 1U ? elephant_fct_ : mice_fct_).push_back(fct);
            }
        }
        (void)emitted;
        (void)delivered;
    };
    cohort_stats(1U);
    cohort_stats(2U);
    const auto mean_or_nan = [](const std::vector<double>& values) {
        if (values.empty()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double sum = 0.0;
        for (double value : values) {
            sum += value;
        }
        return sum / static_cast<double>(values.size());
    };
    const auto rate_or_nan = [&](std::uint8_t klass) {
        std::uint64_t emitted = 0;
        std::uint64_t delivered = 0;
        for (std::uint32_t flow = 0; flow < flow_slot_count_; ++flow) {
            if (flow_class_.at(flow) == klass) {
                emitted += flow_steady_emitted_.at(flow);
                delivered += flow_delivered_.at(flow);
            }
        }
        return emitted == 0
                   ? std::numeric_limits<double>::quiet_NaN()
                   : static_cast<double>(delivered) / static_cast<double>(emitted);
    };
    summary.elephant_delivery_rate = rate_or_nan(1U);
    summary.mice_delivery_rate = rate_or_nan(2U);
    summary.elephant_mean_fct_s = mean_or_nan(elephant_fct_);
    summary.mice_mean_fct_s = mean_or_nan(mice_fct_);
    summary.elephant_p99_delay_s =
        elephant_delays_.empty()
            ? std::numeric_limits<double>::quiet_NaN()
            : quantile(elephant_delays_, 0.99);
    summary.mice_p99_delay_s =
        mice_delays_.empty()
            ? std::numeric_limits<double>::quiet_NaN()
            : quantile(mice_delays_, 0.99);
    summary.flowlet_reuses = flowlet_reuses_;
    summary.brace_diag = brace_diag_;
    if (ddv_diag_.local_queue_age_samples != 0) {
        ddv_diag_.mean_local_queue_age_s =
            ddv_diag_.local_queue_age_sum /
            static_cast<double>(ddv_diag_.local_queue_age_samples);
    }
    if (corridor_) summary.corridor = std::make_shared<CorridorDiagnostics>(corridor_->stats);
    summary.ddv_diag = ddv_diag_;
    summary.steady_hop_limit_with_revisit_packets =
        steady_hop_limit_with_revisit_;
    summary.steady_hop_limit_mean_unique_sats =
        steady_hop_limit_drop_count_ == 0
            ? 0.0
            : steady_hop_limit_unique_sum_ /
                  static_cast<double>(steady_hop_limit_drop_count_);
    summary.tabu_fallback_count = tabu_fallback_count_;
    summary.held_reason_diag.hold_calls = held_hold_calls_;
    summary.held_reason_diag.unique_held_packets = held_unique_packets_;
    summary.held_reason_diag.held_wait_s = held_wait_s_;
    summary.held_reason_diag.tail1pct_held_wait_s = tail1pct_held_wait_s_;
    summary.pat_started = pat_started_;
    summary.pat_completed = pat_completed_;
    summary.pat_aborted = pat_aborted_;
    final_summary_ = summary;
    if (store_ || learning_.model.v2()) {
        for (const auto& meta : packet_meta_) if (meta.allocated) {
            if (meta.held_s > 0 || meta.phase == PacketPhase::held)
                ++diagnostics_.counts["held_fate_" + std::to_string(int(Fate::in_system_at_stop))];
            ++diagnostics_.counts["stop_phase_" + std::to_string(int(meta.phase))];
        }
    }
    if (store_) {
        if (!learning_.model.edge_terminal) store_->replay = std::move(replay_.front());
        store_->close();
    }
    final_summary_ready_ = true;
    return final_summary_;
}

std::uint64_t Kernel::Impl::finalize_live_ledger(FateLedger& ledger) const {
    std::uint64_t steady_live_packets = 0;
    for (std::uint32_t id = 0; id < packet_meta_.size(); ++id) {
        if (!packet_meta_[id].allocated ||
            packet_meta_[id].phase == PacketPhase::terminal) {
            continue;
        }
        const Packet& packet = packets_.get(PacketId{id});
        steady_live_packets += packet.arrival.emit_time_s >= config_.warmup_s;
        ++ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)];
        ledger.bits[static_cast<std::size_t>(Fate::in_system_at_stop)] +=
            packet.arrival.bits;
    }
    return steady_live_packets;
}

void Kernel::Impl::assert_conservation(const FateLedger& ledger) const {
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += ledger.packets[i];
        bits += ledger.bits[i];
    }
    if (packets != ledger.emitted_packets || bits != ledger.emitted_bits) {
        throw std::logic_error("packet or bit fate conservation failed");
    }
}

double Kernel::Impl::quantile(std::vector<double> values, double q) const {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    return sorted_quantile(values, q);
}

double Kernel::Impl::sorted_quantile(const std::vector<double>& values, double q) const {
    const double rank = q * static_cast<double>(values.size() - 1U);
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(rank));
    if (lower == upper || upper >= values.size()) {
        return values[lower];
    }
    return values[lower] + (values[upper] - values[lower]) * (rank - lower);
}

double Kernel::Impl::cvar_delay(const std::vector<double>& values, double alpha) const {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t count = std::min(
        values.size(),
        std::max<std::size_t>(1, static_cast<std::size_t>(
            std::ceil(alpha * static_cast<double>(values.size())))));
    const std::size_t begin = values.size() - count;
    double sum = 0.0;
    for (std::size_t i = begin; i < values.size(); ++i) {
        sum += values[i];
    }
    return sum / static_cast<double>(count);
}

double Kernel::Impl::jain_index() const {
    double sum = 0.0;
    double squares = 0.0;
    std::size_t count = 0;
    for (const Resource& resource : resources_) {
        if (resource.kind != ResourceKind::isl || resource.capacity_bit_seconds <= 0.0) {
            continue;
        }
        sum += resource.transmitted_bit_seconds;
        squares += resource.transmitted_bit_seconds * resource.transmitted_bit_seconds;
        ++count;
    }
    if (count == 0 || squares == 0.0) {
        return 0.0;
    }
    return (sum * sum) / (static_cast<double>(count) * squares);
}

double Kernel::Impl::reordering_rate() const {
    if (delivery_order_.empty()) {
        return 0.0;
    }
    std::unordered_map<std::uint32_t, std::uint64_t> maximum;
    std::uint64_t reordered = 0;
    for (const auto& [flow, sequence] : delivery_order_) {
        auto& observed = maximum[flow.value];
        if (sequence < observed) {
            ++reordered;
        } else {
            observed = sequence;
        }
    }
    return static_cast<double>(reordered) /
           static_cast<double>(delivery_order_.size());
}

Kernel::Kernel(SimConfig config, std::span<const GroundPoint> cells,
               std::span<const PacketArrival> trace,
               std::span<const OutageEvent> outages, RoutingKind routing,
               LearningConfig learning, RoutingPlugin plugin, void* plugin_state,
               std::optional<EphemerisTable> ephemeris,
               std::optional<Topology> topology,
               std::shared_ptr<const CorridorConfig> corridor)
    : impl_(std::make_unique<Impl>(std::move(config), cells, trace, outages, routing,
                                   std::move(learning), plugin, plugin_state,
                                   std::move(ephemeris), std::move(topology),
                                   std::move(corridor))) {}

Kernel::~Kernel() = default;
Kernel::Kernel(Kernel&&) noexcept = default;
Kernel& Kernel::operator=(Kernel&&) noexcept = default;

void Kernel::run_until(Time t) { impl_->run_until(t); }
CorridorEpochBatch Kernel::run_until_corridor_epoch(bool include_critic) {
    return impl_->run_until_corridor_epoch(include_critic);
}
void Kernel::install_corridor_actions(std::uint64_t epoch,
                                      std::span<const CorridorSelection> actions) {
    impl_->install_corridor_actions(epoch, actions);
}
std::span<const SatId> Kernel::run_until_train_ready() {
    return impl_->run_until_train_ready();
}
ReplayBatch Kernel::sample_replay(SatId agent, std::size_t count) {
    return impl_->sample_replay(agent, count);
}
void Kernel::set_episode_metadata(std::uint32_t episode_id, std::uint16_t regime_id,
                                  Time clock_offset_s) {
    impl_->set_episode_metadata(episode_id, regime_id, clock_offset_s);
}
std::span<const ReplayCounters> Kernel::replay_counters(SatId agent) const {
    return impl_->replay_counters(agent);
}
std::unique_ptr<RoundStore> Kernel::Impl::take_round_store() {
    if (!final_summary_ready_ || !store_) throw std::logic_error("round store unavailable");
    return std::move(store_);
}

bool Kernel::round_enabled() const { return impl_->round_enabled(); }
std::unique_ptr<RoundStore> Kernel::take_round_store() { return impl_->take_round_store(); }
const EdgeDiagnostics& Kernel::edge_diagnostics() const { return impl_->edge_diagnostics(); }

void Kernel::adopt_replay_from(Kernel& other) {
    impl_->adopt_replay_from(*other.impl_);
}
void Kernel::sync_weights(std::span<const float> weights,
                          std::span<const SatId> sat_ids) {
    impl_->sync_weights(weights, sat_ids);
}
void Kernel::set_probe_flows(std::span<const FlowId> flow_ids) {
    impl_->set_probe_flows(flow_ids);
}
void Kernel::set_flow_classes(std::span<const FlowId> elephant,
                              std::span<const FlowId> mice) {
    impl_->set_flow_classes(elephant, mice);
}
std::span<const PacketProbeSample> Kernel::probe_trace() const {
    return impl_->probe_trace();
}
bool Kernel::done() const { return impl_->done(); }
Time Kernel::now() const { return impl_->now(); }
std::uint32_t Kernel::visible_cells(SatId sat, Time at) const {
    return impl_->visible_cells(sat, at);
}
RunSummary Kernel::finalize() { return impl_->finalize(); }

} // namespace leo_core
