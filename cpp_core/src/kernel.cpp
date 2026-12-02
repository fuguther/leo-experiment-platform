#include "leo_core/kernel.hpp"

#include "leo_core/control_cache.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace leo_core {
namespace {

constexpr double time_epsilon = 1e-12;

[[nodiscard]] bool finite_nonnegative(double value) {
    return std::isfinite(value) && value >= 0.0;
}

[[nodiscard]] std::uint32_t checked_u32(std::size_t value, const char* what) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error(std::string(what) + " exceeds uint32_t");
    }
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::size_t last_index(const RunSummary&) = delete;

} // namespace

class Kernel::Impl {
public:
    enum class ResourceKind : std::uint8_t { uplink, isl, downlink };
    enum class CurrentKind : std::uint8_t { none, data, control };
    enum class PacketPhase : std::uint8_t { held, queued, propagating, terminal };

    struct Resource {
        ResourceKind kind{};
        std::uint32_t sat{};
        std::uint32_t cell{};
        std::uint32_t direction{};
        Bits buffer_bits{};
        Bits waiting_data_bits{};
        Bits waiting_control_bits{};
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
        Time capacity_accounted_since{};
    };

    struct DecisionRecord {
        bool active{};
        SatId agent{};
        Action action{Action::deliver};
        double distance_before_km{};
        double queue_s_at_decision{};
    };

    struct PacketMeta {
        bool allocated{};
        PacketPhase phase{PacketPhase::terminal};
        std::uint64_t trace_index{};
        std::uint32_t resource{std::numeric_limits<std::uint32_t>::max()};
        std::uint32_t queue_next{};
        std::uint32_t held_next{};
        double remaining_bits{};
        double original_bits{};
        Time queued_at{infinity};
        Time held_at{infinity};
        Time service_pause_since{infinity};
        Time propagation_started_at{infinity};
        std::uint64_t propagation_token{};
        std::optional<SatId> previous;
        std::optional<SatId> current_sat;
        std::optional<SatId> service_peer;
        std::uint32_t propagation_ref_index{
            std::numeric_limits<std::uint32_t>::max()};
        DecisionRecord decision;
    };

    struct ControlTreeEdge {
        std::uint32_t from{};
        std::uint32_t to{};
        std::uint32_t depth{};
        std::uint8_t direction{};
    };

    struct ControlGeneration {
        bool active{};
        Advertisement advertisement{};
        std::uint32_t root{};
        std::uint32_t task_count{};
        std::size_t tree_offset{};
        std::uint32_t edge_count{};
        std::size_t cell_offset{};
    };

    struct ControlTask {
        enum class Phase : std::uint8_t { idle, queued, servicing, propagating };
        Phase phase{Phase::idle};
        std::uint32_t generation{};
        std::uint32_t resource{};
        std::uint32_t destination{};
        std::uint32_t depth{};
        std::uint32_t queue_next{};
        double remaining_bits{};
        Time queued_at{};
        std::uint64_t propagation_token{};
        std::uint32_t propagation_ref_index{
            std::numeric_limits<std::uint32_t>::max()};
    };

    Impl(SimConfig config, std::span<const GroundPoint> cells,
         std::span<const PacketArrival> trace, std::span<const OutageEvent> outages,
         RoutingKind routing, LearningConfig learning, RoutingPlugin plugin,
         void* plugin_state);
    ~Impl() = default;

    void run_until(Time target);
    std::span<const SatId> run_until_train_ready();
    ReplayBatch sample_replay(SatId agent, std::size_t count);
    void sync_weights(std::span<const float> weights, std::span<const SatId> sat_ids);
    bool done() const;
    Time now() const { return now_; }
    RunSummary finalize();

private:
    Time advance_loop(Time target, bool stop_training);
    void process_event(const Event& event);
    void process_arrival(std::uint32_t trace_index);
    void generate_control(std::uint32_t origin, std::uint32_t wave);
    void schedule_next_control_wave(std::uint32_t origin, std::uint32_t wave);
    void process_service_end(const Event& event);
    void process_propagation_end(const Event& event);
    void process_control_expiry(const Event& event);
    void process_physical_change(Time at);
    void process_access_change(Time at);
    void cancel_lost_in_flight(Time at);
    void append_propagation_ref(bool control, std::uint32_t id,
                                std::uint32_t& index_field);
    void remove_propagation_ref(std::uint32_t& index_field,
                                std::uint32_t expected_ref);
    [[nodiscard]] std::optional<Fate> loss_fate_for_resource(
        const Resource& resource, PacketId packet, Time at) const;

    void advance_all_services(Time at, Time rate_sample_time);
    void advance_service(Resource& resource, Time at, Time rate_sample_time);
    void refresh_rates_and_pump(Time at);
    void reschedule_service(std::uint32_t resource_id, Time at);
    void pump_resource(std::uint32_t resource_id, Time at);
    void start_current(Resource& resource, Time at);
    void finish_service(std::uint32_t resource_id, Time at);
    void enqueue_data(std::uint32_t resource_id, PacketId packet, Time at,
                      Fate overflow_fate);
    void enqueue_control(std::uint32_t resource_id, ControlTask& task, Time at);
    void remove_expired_controls(Time at);
    void expire_control_task(std::uint32_t task_id, Time at);
    void enqueue_children(std::uint32_t generation, SatId receiver, Time at);

    void route_packet(PacketId packet, SatId sat, Time at);
    void hold_packet(PacketId packet, SatId sat);
    void process_all_held(Time at);
    [[nodiscard]] ActionMask action_mask(SatId sat, PacketId packet, Time at);
    [[nodiscard]] std::optional<Action> choose_action(
        RouteView& route, const Packet& packet, const ActionMask& legal, Time at,
        std::span<const float> observation);
    [[nodiscard]] RouteView make_route_view(SatId sat, PacketId packet, Time at);
    [[nodiscard]] ObservationView make_observation_view(
        const RouteView& route, SatId sat, const Packet& packet, Time at);
    [[nodiscard]] SatId observation_agent(SatId sat) const;
    [[nodiscard]] std::size_t observation_agent_index(SatId sat) const;

    void start_decision(PacketId packet, SatId sat, Action action,
                        std::span<const float> state, Time at);
    void finish_decision(PacketId packet, SatId sat, std::span<const float> next_state,
                         Time at, std::optional<Fate> terminal);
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
    [[nodiscard]] double uplink_propagation(std::uint32_t cell, Time at) const;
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
    [[nodiscard]] bool task_path_available(const Resource& resource, Time at) const;
    [[nodiscard]] bool packet_path_available(const Resource& resource,
                                              PacketId packet, Time at) const;

    void refresh_access(Time at, bool scheduled_boundary);
    [[nodiscard]] std::optional<SatId> candidate_for_cell(std::uint32_t cell, Time at) const;
    void schedule_geometry_change();
    void schedule_access_tick();

    void terminate_packet(PacketId packet, Fate fate, Time at);
    [[nodiscard]] Bits queue_bits_for_route(std::uint32_t resource_id) const;
    [[nodiscard]] double route_delay(std::uint32_t resource_id, Time at) const;
    [[nodiscard]] std::uint32_t resource_index(ResourceKind kind, std::uint32_t sat,
                                               std::uint32_t direction,
                                               std::uint32_t cell) const;
    [[nodiscard]] std::uint32_t isl_resource_index(SatId sat, Direction direction) const;
    [[nodiscard]] std::uint32_t uplink_resource_index(std::uint32_t cell) const;
    [[nodiscard]] std::uint32_t downlink_resource_index(SatId sat) const;

    void build_oracle_view(Time at, CellId destination);
    [[nodiscard]] ActionMask mask_for_route_view(const RouteView& view) const;
    [[nodiscard]] Bits full_queue_bits(std::uint32_t resource_id) const;
    [[nodiscard]] bool admits(std::uint32_t resource_id, Bits bits) const;
    [[nodiscard]] std::array<Bits, 4> queue_snapshot(SatId sat) const;
    [[nodiscard]] std::array<double, 4> delay_snapshot(SatId sat, Time at) const;
    std::uint32_t acquire_control_generation();
    void release_control_generation(std::uint32_t generation_id, Time at);
    void release_control_task(std::uint32_t task_id);
    [[nodiscard]] std::uint32_t served_mask_word_count() const;
    [[nodiscard]] bool packet_destination_visible(SatId sat, CellId cell, Time at) const;
    [[nodiscard]] GroundPoint ground_point(CellId cell) const;
    [[nodiscard]] Vec3 satellite_position(SatId sat, Time at) const;
    [[nodiscard]] double ground_distance(const RouteView& view, Time at) const;
    void validate_inputs(std::span<const GroundPoint> cells) const;
    void schedule_initial_events(const std::vector<std::uint32_t>& arrivals);
    void finalize_live_ledger(FateLedger& ledger) const;
    [[nodiscard]] double quantile(std::vector<double> values, double q) const;
    [[nodiscard]] double jain_index() const;
    [[nodiscard]] double reordering_rate() const;
    void assert_conservation(const FateLedger& ledger) const;

    SimConfig config_;
    std::vector<GroundPoint> cells_;
    std::vector<PacketArrival> trace_;
    std::vector<OutageEvent> outages_;
    RoutingKind routing_;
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

    std::vector<Resource> resources_;
    std::vector<PacketMeta> packet_meta_;
    std::vector<ControlTask> control_tasks_;
    std::vector<std::uint32_t> free_control_tasks_;
    std::vector<ControlGeneration> control_generations_;
    std::vector<std::uint32_t> free_control_generations_;
    std::vector<ControlTreeEdge> control_tree_edges_;
    std::vector<std::uint64_t> control_cell_arena_;
    std::size_t control_generation_capacity_{};
    std::size_t control_task_capacity_{};
    std::size_t control_tree_edge_capacity_{};
    std::size_t served_mask_words_{};
    std::size_t decision_width_{};

    std::vector<std::optional<SatId>> cell_access_;
    std::vector<Time> cell_last_switch_;
    std::vector<Time> cell_blackout_until_;
    std::vector<std::uint8_t> cell_initialized_;

    std::vector<std::uint32_t> held_head_;
    std::vector<std::uint32_t> held_tail_;
    std::vector<std::uint32_t> tree_queue_;
    std::vector<std::uint32_t> tree_depth_;
    std::vector<std::uint8_t> tree_seen_;

    std::vector<std::vector<float>> decision_state_scratch_;
    std::vector<float> packet_decision_states_;
    std::vector<float> terminal_state_scratch_;
    std::vector<std::array<LinkState, 4>> oracle_links_;
    std::vector<std::uint8_t> oracle_serving_;
    std::vector<std::unique_ptr<ReplayBuffer>> replay_;
    std::vector<SatId> ready_agents_;
    std::vector<std::uint64_t> settled_transitions_;
    std::vector<std::uint64_t> next_ready_at_;
    std::vector<std::uint64_t> pending_ready_batches_;
    std::uint64_t total_pending_ready_batches_{};

    std::vector<double> delivered_delays_;
    std::vector<double> delivered_queue_;
    std::vector<double> delivered_propagation_;
    std::uint64_t delivered_hop_sum_{};
    std::vector<std::pair<FlowId, std::uint64_t>> delivery_order_;
    std::vector<std::uint64_t> flow_sequence_;

    FateLedger ledger_{};
    ControlStats control_{};
    std::uint64_t events_processed_{};
    std::uint64_t decisions_{};
    std::uint64_t transitions_{};
    std::uint64_t training_batches_{};
    double reported_goodput_bits_{};
    Time now_{};
    Time horizon_;
    bool physical_event_scheduled_{};
    std::uint32_t physical_event_generation_{};
    bool final_summary_ready_{};
    RunSummary final_summary_{};
    std::uint64_t propagation_token_counter_{};
    std::uint64_t service_token_counter_{};
    std::uint64_t next_access_tick_{1};
    std::vector<std::uint32_t> propagation_refs_;
    static constexpr std::uint32_t control_ref_bit = 0x80000000U;
};

Kernel::Impl::Impl(SimConfig config, std::span<const GroundPoint> cells,
                   std::span<const PacketArrival> trace,
                   std::span<const OutageEvent> outages,
                   RoutingKind routing, LearningConfig learning,
                   RoutingPlugin plugin, void* plugin_state)
    : config_(std::move(config)),
      cells_(cells.begin(), cells.end()),
      trace_(trace.begin(), trace.end()),
      outages_(outages.begin(), outages.end()),
      routing_(routing),
      learning_(std::move(learning)),
      plugin_(plugin),
      plugin_state_(plugin_state),
      events_(config_.max_pending_events),
      packets_(config_.packet_pool_capacity),
      geometry_(config_.orbit),
      topology_(config_.orbit),
      budgets_{LinkBudget{config_.links[0]}, LinkBudget{config_.links[1]},
                LinkBudget{config_.links[2]}},
      route_scratch_(config_.orbit.satellites),
      inference_(learning_.model, config_.orbit.satellites),
      observation_builder_(config_.orbit.satellites),
      prng_(config_.seed),
      packet_meta_(config_.packet_pool_capacity),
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
    if (!finite_nonnegative(config_.duration_s) || config_.duration_s <= 0.0) {
        throw std::invalid_argument("Kernel requires a positive finite duration");
    }
    if (config_.orbit.satellites > config_.orbit.planes * config_.orbit.satellites) {
        throw std::logic_error("satellite count invariant failed");
    }
    if (config_.control.enabled && !(config_.control.interval_s > 0.0 &&
                                     std::isfinite(config_.control.interval_s))) {
        throw std::invalid_argument("enabled control requires a positive finite interval");
    }
    if (config_.control.enabled && (!(config_.control.ttl_s > 0.0) ||
                                    !(config_.control.packet_bits > 0))) {
        throw std::invalid_argument("enabled control requires positive TTL and bits");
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
    if (routing_ == RoutingKind::learned && learning_.mode == LearningMode::off) {
        throw std::invalid_argument("learned routing requires train or frozen learning mode");
    }

    const std::size_t resource_count =
        cells_.size() + static_cast<std::size_t>(config_.orbit.satellites) * 5U;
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

    caches_.reserve(config_.orbit.satellites);
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        caches_.emplace_back(config_.orbit.satellites,
                             checked_u32(cells_.size(), "cell count"));
    }

    served_mask_words_ = served_mask_word_count();
    if (config_.control.enabled) {
        const double waves_d = std::ceil(config_.control.ttl_s /
                                         config_.control.interval_s) + 2.0;
        if (!std::isfinite(waves_d) ||
            waves_d > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::length_error("control generation capacity exceeds uint32_t");
        }
        const std::size_t active_waves = static_cast<std::size_t>(waves_d);
        if (config_.orbit.satellites >
            std::numeric_limits<std::size_t>::max() / active_waves) {
            throw std::length_error("control generation capacity overflow");
        }
        control_generation_capacity_ = active_waves * config_.orbit.satellites;
        if (control_generation_capacity_ >
            std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("control generation slot capacity exceeds uint32_t");
        }
        control_generations_.resize(control_generation_capacity_);
        free_control_generations_.reserve(control_generation_capacity_);
        for (std::size_t i = control_generation_capacity_; i > 0; --i) {
            free_control_generations_.push_back(static_cast<std::uint32_t>(i - 1U));
        }
        if (served_mask_words_ != 0 &&
            control_generation_capacity_ >
                std::numeric_limits<std::size_t>::max() / served_mask_words_) {
            throw std::length_error("control cell-mask storage overflow");
        }
        control_cell_arena_.resize(control_generation_capacity_ * served_mask_words_, 0);
        std::size_t max_tree_edges = 0;
        if (config_.orbit.satellites > 1U) {
            const std::uint64_t k = std::min<std::uint64_t>(
                config_.control.vis_k, config_.orbit.satellites - 1U);
            const std::uint64_t ball_edges = 2U * k * (k + 1U);
            max_tree_edges = static_cast<std::size_t>(
                std::min<std::uint64_t>(config_.orbit.satellites - 1U,
                                        ball_edges));
        }
        if (max_tree_edges != 0 &&
            control_generation_capacity_ >
                std::numeric_limits<std::size_t>::max() / max_tree_edges) {
            throw std::length_error("control tree-edge storage overflow");
        }
        control_tree_edge_capacity_ =
            control_generation_capacity_ * max_tree_edges;
        control_tree_edges_.resize(control_tree_edge_capacity_);
        control_task_capacity_ = control_tree_edge_capacity_;
        control_tasks_.reserve(control_task_capacity_);
        free_control_tasks_.reserve(control_task_capacity_);
    }

    const std::size_t agents = learning_.model.scope == AgentScope::shared
                                   ? 1U : config_.orbit.satellites;
    decision_width_ = observation_width(learning_.model.observation);
    ready_agents_.reserve(agents);
    delivered_delays_.reserve(config_.packet_pool_capacity);
    delivered_queue_.reserve(config_.packet_pool_capacity);
    delivered_propagation_.reserve(config_.packet_pool_capacity);
    delivery_order_.reserve(config_.packet_pool_capacity);
    propagation_refs_.reserve(config_.packet_pool_capacity);
    decision_state_scratch_.reserve(agents);
    for (std::size_t agent = 0; agent < agents; ++agent) {
        decision_state_scratch_.emplace_back(decision_width_, 0.0F);
    }
    if (learning_.mode == LearningMode::train) {
        if (config_.packet_pool_capacity >
            std::numeric_limits<std::size_t>::max() / decision_width_) {
            throw std::length_error("decision-state storage overflow");
        }
        packet_decision_states_.assign(
            static_cast<std::size_t>(config_.packet_pool_capacity) * decision_width_,
            0.0F);
        terminal_state_scratch_.assign(decision_width_, 0.0F);
        settled_transitions_.assign(agents, 0);
        next_ready_at_.assign(agents, learning_.batch_size);
        pending_ready_batches_.assign(agents, 0);
        replay_.reserve(agents);
        for (std::size_t agent = 0; agent < agents; ++agent) {
            replay_.push_back(std::make_unique<ReplayBuffer>(
                learning_.replay_capacity_per_agent, decision_width_,
                std::max<std::size_t>(1, learning_.batch_size)));
        }
    }
    for (std::size_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        oracle_links_.push_back({});
    }
    oracle_serving_.assign(config_.orbit.satellites, 0);

    refresh_access(0.0, false);
    refresh_rates_and_pump(0.0);
    schedule_geometry_change();
    schedule_access_tick();

    std::vector<std::uint32_t> arrivals;
    arrivals.reserve(trace_.size());
    for (std::uint32_t i = 0; i < trace_.size(); ++i) {
        const PacketArrival& arrival = trace_[i];
        if (!finite_nonnegative(arrival.emit_time_s) || arrival.bits <= 0 ||
            arrival.src_cell.value >= cells_.size() ||
            arrival.dst_cell.value >= cells_.size()) {
            throw std::invalid_argument("PacketArrival violates constructor contract");
        }
        if (arrival.emit_time_s <= horizon_) {
            arrivals.push_back(i);
        }
    }
    std::stable_sort(arrivals.begin(), arrivals.end(),
                     [&](std::uint32_t lhs, std::uint32_t rhs) {
                         return trace_[lhs].emit_time_s < trace_[rhs].emit_time_s;
                     });
    std::unordered_map<std::uint32_t, std::uint64_t> flow_next;
    for (std::uint32_t index : arrivals) {
        flow_sequence_[index] = flow_next[trace_[index].flow_id.value]++;
    }
    schedule_initial_events(arrivals);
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
    for (std::uint32_t index : arrivals) {
        Event event{};
        event.time_s = trace_[index].emit_time_s;
        event.resource = index;
        event.kind = EventKind::arrival;
        events_.push(event);
    }
    for (std::uint32_t index = 0; index < outages_.size(); ++index) {
        const OutageEvent& outage = outages_[index];
        if (outage.t_start <= horizon_) {
            Event event{};
            event.time_s = outage.t_start;
            event.resource = index;
            event.kind = EventKind::outage_change;
            events_.push(event);
        }
        if (outage.t_end <= horizon_) {
            Event event{};
            event.time_s = outage.t_end;
            event.resource = index;
            event.kind = EventKind::outage_change;
            events_.push(event);
        }
    }
    if (config_.control.enabled) {
        for (std::uint32_t origin = 0; origin < config_.orbit.satellites; ++origin) {
            Event event{};
            event.time_s = 0.0;
            event.resource = origin;
            event.generation = 0;
            event.kind = EventKind::advertise;
            events_.push(event);
        }
    }
}

void Kernel::Impl::run_until(Time target) {
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot advance after finalize");
    }
    if (std::isnan(target) || target < now_) {
        throw std::invalid_argument("run_until requires non-NaN nondecreasing time");
    }
    advance_loop(std::min(target, horizon_), false);
}

std::span<const SatId> Kernel::Impl::run_until_train_ready() {
    if (final_summary_ready_) {
        throw std::logic_error("Kernel cannot advance after finalize");
    }
    if (has_pending_ready()) {
        return prepare_ready_agents();
    }
    advance_loop(horizon_, true);
    return prepare_ready_agents();
}

Time Kernel::Impl::advance_loop(Time target, bool stop_training) {
    if (target < now_) {
        throw std::logic_error("advance_loop target moved backward");
    }

    while (true) {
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
        now_ = event.time_s;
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
    case EventKind::control_expire:
        process_control_expiry(event);
        break;
    case EventKind::outage_change:
        process_physical_change(event.time_s);
        break;
    case EventKind::geometry_change:
        if (event.generation == 0 ||
            event.generation != physical_event_generation_) {
            return;
        }
        process_physical_change(event.time_s);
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
    PacketMeta& meta = packet_meta_[packet_id.value];
    meta = PacketMeta{};
    meta.allocated = true;
    meta.trace_index = trace_index;
    meta.remaining_bits = static_cast<double>(arrival.bits);
    meta.original_bits = static_cast<double>(arrival.bits);
    meta.queued_at = now_;
    ++ledger_.emitted_packets;
    ledger_.emitted_bits += arrival.bits;

    const std::uint32_t resource = uplink_resource_index(arrival.src_cell.value);
    if (!admits(resource, arrival.bits)) {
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
    generation = ControlGeneration{};
    generation.active = true;
    const std::size_t max_edges = control_task_capacity_ == 0
                                      ? 0
                                      : control_task_capacity_ /
                                            control_generation_capacity_;
    generation.tree_offset =
        static_cast<std::size_t>(id) * max_edges;
    generation.cell_offset =
        static_cast<std::size_t>(id) * served_mask_words_;
    generation.edge_count = 0;
    std::fill_n(control_cell_arena_.begin() + generation.cell_offset,
                served_mask_words_, std::uint64_t{0});
    return id;
}

void Kernel::Impl::release_control_generation(std::uint32_t generation_id, Time at) {
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active) {
        throw std::logic_error("releasing an inactive control generation");
    }
    if (generation.task_count != 0) {
        throw std::logic_error("releasing a control generation with live tasks");
    }
    if (served_mask_words_ != 0) {
        generation.advertisement.serve_cells =
            std::span<const std::uint64_t>(control_cell_arena_.data() +
                                               generation.cell_offset,
                                           served_mask_words_);
    }
    generation.active = false;
    generation.advertisement = Advertisement{};
    free_control_generations_.push_back(generation_id);
    (void)at;
}

void Kernel::Impl::release_control_task(std::uint32_t task_id) {
    ControlTask& task = control_tasks_.at(task_id);
    if (task.phase == ControlTask::Phase::idle) {
        return;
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
                resource.waiting_control_bits -= config_.control.packet_bits;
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
    task = ControlTask{};
    free_control_tasks_.push_back(task_id);
    ControlGeneration& generation = control_generations_.at(generation_id);
    if (!generation.active || generation.task_count == 0) {
        throw std::logic_error("control task generation accounting underflow");
    }
    --generation.task_count;
    if (generation.task_count == 0) {
        release_control_generation(generation_id, now_);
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

void Kernel::Impl::generate_control(std::uint32_t origin, std::uint32_t wave) {
    if (!config_.control.enabled || origin >= config_.orbit.satellites) {
        return;
    }
    schedule_next_control_wave(origin, wave);
    const std::uint32_t generation_id = acquire_control_generation();
    ControlGeneration& generation = control_generations_[generation_id];
    generation.root = origin;
    std::fill(tree_seen_.begin(), tree_seen_.end(), 0);
    std::fill(tree_depth_.begin(), tree_depth_.end(),
              std::numeric_limits<std::uint32_t>::max());

    std::size_t queue_begin = 0;
    std::size_t queue_end = 0;
    tree_queue_[queue_end++] = origin;
    tree_seen_[origin] = 1;
    tree_depth_[origin] = 0;

    while (queue_begin < queue_end) {
        const std::uint32_t sat = tree_queue_[queue_begin++];
        const std::uint32_t depth_now = tree_depth_[sat];
        if (depth_now >= config_.control.vis_k) {
            continue;
        }
        for (Direction direction : directions) {
            const auto neighbor = topology_.neighbors(SatId{sat}).at(index(direction));
            if (!neighbor || tree_seen_[neighbor->value] != 0) {
                continue;
            }
            if (!isl_available(SatId{sat}, direction, now_)) {
                continue;
            }
            const std::size_t edge_index =
                static_cast<std::size_t>(generation.tree_offset) +
                generation.edge_count;
            if (edge_index >= control_tree_edges_.size()) {
                throw std::logic_error(
                    "control BFS exceeded the frozen +Grid tree-edge capacity");
            }
            control_tree_edges_[edge_index] = ControlTreeEdge{
                sat, neighbor->value, depth_now + 1U,
                static_cast<std::uint8_t>(index(direction))};
            ++generation.edge_count;
            tree_seen_[neighbor->value] = 1;
            tree_depth_[neighbor->value] = depth_now + 1U;
            tree_queue_[queue_end++] = neighbor->value;
        }
    }

    std::uint64_t* served_cells =
        control_cell_arena_.data() + generation.cell_offset;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        if (cell_access_[cell] && cell_access_[cell]->value == origin) {
            const std::size_t word = cell / 64U;
            const std::uint8_t bit = static_cast<std::uint8_t>(cell % 64U);
            served_cells[word] |= (std::uint64_t{1} << bit);
        }
    }
    generation.advertisement.origin = SatId{origin};
    generation.advertisement.generated_at = now_;
    generation.advertisement.expires_at = now_ + config_.control.ttl_s;
    generation.advertisement.queue_bits = queue_snapshot(SatId{origin});
    generation.advertisement.delay_s = delay_snapshot(SatId{origin}, now_);
    generation.advertisement.position_km = satellite_position(SatId{origin}, now_);
    Bits access_waiting = 0;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        const Resource& uplink = resources_[uplink_resource_index(cell)];
        if (cell_access_[cell] && cell_access_[cell]->value == origin) {
            access_waiting += uplink.waiting_data_bits;
        }
    }
    generation.advertisement.access_load =
        config_.links[1].buffer_bits == 0
            ? static_cast<float>(access_waiting)
            : static_cast<float>(static_cast<double>(access_waiting) /
                                 static_cast<double>(config_.links[1].buffer_bits));
    generation.advertisement.serve_cells =
        std::span<const std::uint64_t>(served_cells, served_mask_words_);
    ++control_.generated;

    enqueue_children(generation_id, SatId{origin}, now_);
    if (generation.task_count == 0) {
        release_control_generation(generation_id, now_);
        return;
    }
    Event expiry{};
    expiry.time_s = std::nextafter(generation.advertisement.expires_at, infinity);
    expiry.resource = generation_id;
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
    for (std::uint32_t edge = 0; edge < generation.edge_count; ++edge) {
        const ControlTreeEdge& tree_edge =
            control_tree_edges_.at(generation.tree_offset + edge);
        if (tree_edge.from != receiver.value) {
            continue;
        }
        const Direction selected =
            static_cast<Direction>(tree_edge.direction);
        if (!isl_available(receiver, selected, at)) {
            continue;
        }
        const std::uint32_t dest = tree_edge.to;
        std::uint32_t task_id{};
        if (free_control_tasks_.empty()) {
            if (control_tasks_.size() >= control_task_capacity_) {
                ++control_.dropped;
                continue;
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
        task.destination = dest;
        task.depth = tree_edge.depth;
        task.remaining_bits = static_cast<double>(config_.control.packet_bits);
        task.queued_at = at;
        ++generation.task_count;
        enqueue_control(isl_resource_index(receiver, selected), task, at);
        if (task.phase == ControlTask::Phase::idle) {
            release_control_task(task_id);
            if (!generation.active) {
                break;
            }
        }
    }
}

void Kernel::Impl::enqueue_control(std::uint32_t resource_id, ControlTask& task,
                                   Time at) {
    Resource& resource = resources_.at(resource_id);
    if (!admits(resource_id, config_.control.packet_bits)) {
        ++control_.dropped;
        task.phase = ControlTask::Phase::idle;
        return;
    }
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
    resource.waiting_control_bits += config_.control.packet_bits;
    pump_resource(resource_id, at);
}

void Kernel::Impl::enqueue_data(std::uint32_t resource_id, PacketId packet_id,
                                Time at, Fate overflow_fate) {
    Resource& resource = resources_.at(resource_id);
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (!admits(resource_id, packet.arrival.bits)) {
        terminate_packet(packet_id, overflow_fate, at);
        return;
    }
    meta.phase = PacketPhase::queued;
    meta.resource = resource_id;
    meta.remaining_bits = static_cast<double>(packet.arrival.bits);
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
    resource.waiting_data_bits += packet.arrival.bits;
    pump_resource(resource_id, at);
}

bool Kernel::Impl::admits(std::uint32_t resource_id, Bits bits) const {
    const Resource& resource = resources_.at(resource_id);
    if (resource.buffer_bits == 0) {
        return true;
    }
    const Bits waiting = resource.waiting_data_bits + resource.waiting_control_bits;
    return bits <= resource.buffer_bits - waiting;
}

void Kernel::Impl::pump_resource(std::uint32_t resource_id, Time at) {
    Resource& resource = resources_.at(resource_id);
    if (resource.current_kind != CurrentKind::none) {
        const double old_rate = resource.active_rate;
        advance_service(resource, at, at);
        const double new_rate = task_rate(resource, at);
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
    while (resource.current_kind == CurrentKind::none) {
        if (resource.control_head != 0) {
            const std::uint32_t task_id = resource.control_head - 1U;
            ControlTask& task = control_tasks_.at(task_id);
            const auto& generation = control_generations_.at(task.generation);
            if (at > generation.advertisement.expires_at ||
                task.phase != ControlTask::Phase::queued) {
                expire_control_task(task_id, at);
                continue;
            }
            break;
        }
        if (resource.data_head != 0) {
            if (resource.kind == ResourceKind::uplink && !cell_access_[resource.cell]) {
                return;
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
    if (resource.control_head != 0) {
        const std::uint32_t task_id = resource.control_head - 1U;
        ControlTask& task = control_tasks_[task_id];
        resource.control_head = task.queue_next;
        if (resource.control_head == 0) {
            resource.control_tail = 0;
        }
        resource.waiting_control_bits -= config_.control.packet_bits;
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
        resource.data_head = meta.queue_next;
        if (resource.data_head == 0) {
            resource.data_tail = 0;
        }
        Packet& packet = packets_.get(PacketId{packet_id});
        resource.waiting_data_bits -= packet.arrival.bits;
        if (!std::isfinite(meta.queued_at) || at < meta.queued_at) {
            throw std::logic_error("data service start has invalid queue timestamp");
        }
        packet.queue_s += at - meta.queued_at;
        meta.queued_at = infinity;
        meta.phase = PacketPhase::queued;
        resource.current_kind = CurrentKind::data;
        resource.current_id = packet_id;
        if (resource.kind == ResourceKind::uplink) {
            if (!cell_access_[resource.cell]) {
                throw std::logic_error("uplink service started without an access peer");
            }
            meta.service_peer = cell_access_[resource.cell];
            resource.sat = meta.service_peer->value;
        }
        resource.active_since = at;
        resource.active_rate = task_rate(resource, at);
        meta.service_pause_since =
            resource.active_rate > 0.0 ? infinity : at;
        ++service_token_counter_;
        resource.service_token = service_token_counter_;
    }
    reschedule_service(resource_id, at);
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
    if (at <= resource.capacity_accounted_since) {
        return;
    }
    const double elapsed = at - resource.capacity_accounted_since;
    const double capacity_rate = resource.current_kind == CurrentKind::none
                                     ? available_rate(resource, rate_sample_time)
                                     : std::max(0.0, resource.active_rate);
    resource.capacity_bit_seconds += capacity_rate * elapsed;
    resource.capacity_accounted_since = at;

    if (resource.current_kind == CurrentKind::data) {
        PacketMeta& meta = packet_meta_[resource.current_id];
        Packet& packet = packets_.get(PacketId{resource.current_id});
        if (!(resource.active_rate > 0.0)) {
            if (!std::isfinite(meta.service_pause_since)) {
                meta.service_pause_since = resource.active_since;
            }
            packet.queue_s += elapsed;
            meta.service_pause_since = at;
            resource.active_since = at;
            return;
        }
        if (std::isfinite(meta.service_pause_since)) {
            packet.queue_s += at - meta.service_pause_since;
            meta.service_pause_since = infinity;
        }
        const double transmitted = resource.active_rate * elapsed;
        const double consumed = std::min(meta.remaining_bits, transmitted);
        meta.remaining_bits -= consumed;
        resource.transmitted_bit_seconds += consumed;
    } else if (resource.current_kind == CurrentKind::control) {
        const double transmitted = resource.active_rate * elapsed;
        ControlTask& task = control_tasks_[resource.current_id];
        const double consumed = std::min(task.remaining_bits, transmitted);
        task.remaining_bits -= consumed;
        resource.transmitted_bit_seconds += consumed;
    }
    resource.active_since = at;
}

void Kernel::Impl::advance_all_services(Time at, Time rate_sample_time) {
    for (Resource& resource : resources_) {
        advance_service(resource, at, rate_sample_time);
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
    if (resource.current_kind == CurrentKind::data) {
        const std::uint32_t packet_id = resource.current_id;
        PacketMeta& meta = packet_meta_[packet_id];
        meta.remaining_bits = 0.0;
        meta.phase = PacketPhase::propagating;
        meta.resource = resource_id;
        meta.propagation_started_at = at;
        meta.propagation_token = ++propagation_token_counter_;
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
        task.propagation_token = ++propagation_token_counter_;
        append_propagation_ref(true, task_id, task.propagation_ref_index);
        const double propagation = task_propagation(resource, at);
        Event event{};
        event.time_s = at + propagation;
        event.resource = resource_id;
        event.packet = task_id;
        event.generation = static_cast<std::uint32_t>(task.propagation_token);
        event.kind = EventKind::propagation_end;
        if (event.time_s <= horizon_) {
            events_.push(event);
        }
    }
    resource.current_kind = CurrentKind::none;
    resource.current_id = 0;
    resource.active_rate = 0.0;
    resource.active_since = at;
    resource.completion_time = infinity;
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
            if (!task_path_available(resource, at)) {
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

void Kernel::Impl::process_propagation_end(const Event& event) {
    Resource& resource = resources_.at(event.resource);
    if (resource.kind == ResourceKind::downlink) {
        PacketMeta& meta = packet_meta_.at(event.packet);
        if (meta.phase != PacketPhase::propagating ||
            event.generation != meta.propagation_token ||
            meta.resource != event.resource) {
            return;
        }
        remove_propagation_ref(
            meta.propagation_ref_index,
            static_cast<std::uint32_t>(event.packet) | 0U);
        if (!std::isfinite(meta.propagation_started_at) ||
            event.time_s < meta.propagation_started_at) {
            throw std::logic_error("invalid propagation interval");
        }
        packets_.get(PacketId{event.packet}).propagation_s +=
            event.time_s - meta.propagation_started_at;
        meta.propagation_started_at = infinity;
        if (!packet_path_available(resource, PacketId{event.packet}, event.time_s)) {
            const CellId destination =
                packets_.get(PacketId{event.packet}).arrival.dst_cell;
            const Fate fate = hard_outage_gsl(destination.value, event.time_s)
                                  ? Fate::outage_loss_in_flight
                                  : Fate::geometry_loss_in_flight;
            terminate_packet(PacketId{event.packet}, fate, event.time_s);
            pump_resource(event.resource, event.time_s);
            return;
        }
        terminate_packet(PacketId{event.packet}, Fate::delivered, event.time_s);
        pump_resource(event.resource, event.time_s);
        return;
    }
    if (resource.kind == ResourceKind::uplink || resource.kind == ResourceKind::isl) {
        if (event.packet < control_tasks_.size()) {
            ControlTask& maybe_control = control_tasks_[event.packet];
            if (maybe_control.phase == ControlTask::Phase::propagating &&
                maybe_control.propagation_token == event.generation &&
                maybe_control.resource == event.resource) {
                remove_propagation_ref(
                    maybe_control.propagation_ref_index,
                    static_cast<std::uint32_t>(event.packet) | control_ref_bit);
                const ControlGeneration& generation =
                    control_generations_.at(maybe_control.generation);
                if (event.time_s <= generation.advertisement.expires_at &&
                    task_path_available(resource, event.time_s)) {
                    ++control_.received;
                    if (caches_.at(maybe_control.destination)
                            .receive(generation.advertisement, event.time_s,
                                     maybe_control.depth)) {
                        ++control_.accepted_cache_updates;
                        control_.max_aoi_s =
                            std::max(control_.max_aoi_s,
                                     event.time_s - generation.advertisement.generated_at);
                    }
                    enqueue_children(maybe_control.generation,
                                     SatId{maybe_control.destination}, event.time_s);
                } else {
                    ++control_.expired;
                }
                release_control_task(event.packet);
                return;
            }
        }
        PacketMeta& meta = packet_meta_.at(event.packet);
        if (meta.phase != PacketPhase::propagating ||
            meta.propagation_token != event.generation ||
            meta.resource != event.resource) {
            return;
        }
        remove_propagation_ref(
            meta.propagation_ref_index,
            static_cast<std::uint32_t>(event.packet) | 0U);
        if (!std::isfinite(meta.propagation_started_at) ||
            event.time_s < meta.propagation_started_at) {
            throw std::logic_error("invalid propagation interval");
        }
        packets_.get(PacketId{event.packet}).propagation_s +=
            event.time_s - meta.propagation_started_at;
        meta.propagation_started_at = infinity;
        PacketId packet_id{event.packet};
        if (!packet_path_available(resource, packet_id, event.time_s)) {
            const bool hard = resource.kind == ResourceKind::isl
                                  ? hard_outage_isl(SatId{resource.sat},
                                                    static_cast<Direction>(resource.direction), event.time_s)
                                  : hard_outage_gsl(resource.kind == ResourceKind::uplink
                                                        ? resource.cell
                                                        : packets_.get(packet_id).arrival.dst_cell.value,
                                                    event.time_s);
            terminate_packet(packet_id,
                             hard ? Fate::outage_loss_in_flight
                                  : Fate::geometry_loss_in_flight,
                             event.time_s);
            return;
        }
        if (resource.kind == ResourceKind::uplink) {
            if (!meta.service_peer) {
                throw std::logic_error("uplink propagation lacks its bound peer");
            }
            route_packet(packet_id, *meta.service_peer, event.time_s);
        } else {
            const auto source = topology_.neighbors(SatId{resource.sat})
                                    .at(resource.direction);
            if (!source) {
                throw std::logic_error("ISL propagation completed without neighbor");
            }
            Packet& packet = packets_.get(packet_id);
            ++packet.hops;
            meta.previous = SatId{resource.sat};
            if (packet.hops > config_.max_hops) {
                terminate_packet(packet_id, Fate::hop_limit, event.time_s);
            } else {
                route_packet(packet_id, *source, event.time_s);
            }
        }
    }
}

void Kernel::Impl::process_control_expiry(const Event& event) {
    const std::uint32_t generation_id = event.resource;
    if (generation_id >= control_generations_.size()) {
        return;
    }
    ControlGeneration& generation = control_generations_[generation_id];
    if (!generation.active) {
        return;
    }
    const Time expires = generation.advertisement.expires_at;
    if (event.time_s < expires) {
        return;
    }

    for (std::uint32_t resource_id = 0; resource_id < resources_.size(); ++resource_id) {
        Resource& resource = resources_[resource_id];
        if (resource.current_kind != CurrentKind::control) {
            continue;
        }
        const std::uint32_t task_id = resource.current_id;
        const ControlTask& task = control_tasks_[task_id];
        if (task.generation != generation_id) {
            continue;
        }
        advance_service(resource, expires, expires);
        ++control_.expired;
        resource.current_kind = CurrentKind::none;
        resource.current_id = 0;
        resource.active_rate = 0.0;
        resource.completion_time = infinity;
        release_control_task(task_id);
    }

    for (std::uint32_t task_id = 0; task_id < control_tasks_.size(); ++task_id) {
        const ControlTask& task = control_tasks_[task_id];
        if (task.generation == generation_id &&
            (task.phase == ControlTask::Phase::queued ||
             task.phase == ControlTask::Phase::propagating)) {
            ++control_.expired;
            release_control_task(task_id);
        }
    }
    if (generation.active && generation.task_count == 0) {
        release_control_generation(generation_id, expires);
    }
    for (std::uint32_t resource_id = 0; resource_id < resources_.size(); ++resource_id) {
        pump_resource(resource_id, expires);
    }
}

void Kernel::Impl::remove_expired_controls(Time at) {
    for (std::uint32_t task_id = 0; task_id < control_tasks_.size(); ++task_id) {
        const ControlTask& task = control_tasks_[task_id];
        if (task.phase == ControlTask::Phase::queued &&
            at > control_generations_[task.generation].advertisement.expires_at) {
            ++control_.expired;
            release_control_task(task_id);
        }
    }
    for (std::uint32_t resource_id = 0; resource_id < resources_.size(); ++resource_id) {
        pump_resource(resource_id, at);
    }
}

void Kernel::Impl::expire_control_task(std::uint32_t task_id, Time at) {
    if (task_id >= control_tasks_.size()) {
        throw std::out_of_range("control task id out of range");
    }
    const ControlTask& task = control_tasks_[task_id];
    if (task.phase != ControlTask::Phase::queued) {
        return;
    }
    ++control_.expired;
    release_control_task(task_id);
    (void)at;
}

void Kernel::Impl::process_physical_change(Time at) {
    const Time before_boundary = at > 0.0 ? std::nextafter(at, -infinity) : at;
    advance_all_services(at, before_boundary);
    physical_event_scheduled_ = false;
    refresh_access(at, false);
    cancel_lost_in_flight(at);
    refresh_rates_and_pump(at);
    schedule_geometry_change();
}

void Kernel::Impl::process_access_change(Time at) {
    const Time before_boundary = at > 0.0 ? std::nextafter(at, -infinity) : at;
    advance_all_services(at, before_boundary);
    refresh_access(at, true);
    cancel_lost_in_flight(at);
    refresh_rates_and_pump(at);
    physical_event_scheduled_ = false;
    schedule_geometry_change();
    schedule_access_tick();
}

void Kernel::Impl::refresh_rates_and_pump(Time at) {
    for (std::uint32_t index = 0; index < resources_.size(); ++index) {
        pump_resource(index, at);
    }
    process_all_held(at);
}

void Kernel::Impl::refresh_access(Time at, bool scheduled_boundary) {
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        const auto candidate = candidate_for_cell(cell, at);
        auto& current = cell_access_[cell];
        if (!current) {
            if (!candidate) {
                continue;
            }
            const bool initial_attach = !cell_initialized_[cell];
            current = candidate;
            cell_last_switch_[cell] = at;
            cell_initialized_[cell] = 1;
            if (!initial_attach) {
                cell_blackout_until_[cell] =
                    at + config_.access.handover_blackout_s;
            }
            continue;
        }
        if (candidate && candidate->value == current->value) {
            continue;
        }
        const GroundLook current_look =
            geometry_.ground_look(*current, ground_point(CellId{cell}), at);
        const bool current_visible = current_look.visible &&
                                     outage_scale_node(*current, at) > 0.0;
        if (!scheduled_boundary && current_visible &&
            config_.access.sync_handover_interval_s > 0.0) {
            continue;
        }
        const Time dwell_end =
            cell_last_switch_[cell] + config_.access.min_dwell_s;
        if (current_visible && candidate && at < dwell_end) {
            continue;
        }
        if (current_visible && candidate) {
            const GroundLook candidate_look =
                geometry_.ground_look(*candidate, ground_point(CellId{cell}), at);
            if (candidate_look.elevation_deg <=
                current_look.elevation_deg + config_.access.hysteresis_deg) {
                continue;
            }
        }
        current = candidate;
        cell_last_switch_[cell] = at;
        cell_blackout_until_[cell] = at + config_.access.handover_blackout_s;
    }
}

std::optional<SatId> Kernel::Impl::candidate_for_cell(std::uint32_t cell, Time at) const {
    std::optional<SatId> best;
    double best_elevation = -infinity;
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        if (outage_scale_node(SatId{sat}, at) <= 0.0) {
            continue;
        }
        const GroundLook look =
            geometry_.ground_look(SatId{sat}, ground_point(CellId{cell}), at);
        if (!look.visible) {
            continue;
        }
        if (!best || look.elevation_deg > best_elevation ||
            (look.elevation_deg == best_elevation && sat < best->value)) {
            best = SatId{sat};
            best_elevation = look.elevation_deg;
        }
    }
    return best;
}

void Kernel::Impl::schedule_geometry_change() {
    if (physical_event_scheduled_) {
        return;
    }

    std::optional<Time> physical_boundary;
    const Time search_end = horizon_;
    auto consider_physical = [&](const std::optional<Time>& candidate) {
        if (!candidate || *candidate <= now_ + time_epsilon || *candidate > search_end) {
            return;
        }
        if (!physical_boundary || *candidate < *physical_boundary) {
            physical_boundary = *candidate;
        }
    };

    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
            consider_physical(geometry_.next_gsl_change(
                SatId{sat}, ground_point(CellId{cell}), now_, search_end));
            if (config_.links[1].rate_model != RateModel::constant) {
                for (double threshold : budgets_[1].thresholds_km()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, ground_point(CellId{cell}), threshold,
                        now_, search_end));
                }
            }
            if (config_.links[2].rate_model != RateModel::constant) {
                for (double threshold : budgets_[2].thresholds_km()) {
                    consider_physical(geometry_.next_gsl_rate_crossing(
                        SatId{sat}, ground_point(CellId{cell}), threshold,
                        now_, search_end));
                }
            }
        }
    }
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        for (Direction direction : directions) {
            const auto neighbor = topology_.neighbors(SatId{sat}).at(index(direction));
            if (!neighbor || neighbor->value < sat) {
                continue;
            }
            consider_physical(geometry_.next_isl_change(
                SatId{sat}, *neighbor, now_, search_end));
            if (config_.links[0].rate_model != RateModel::constant) {
                for (double threshold : budgets_[0].thresholds_km()) {
                    consider_physical(geometry_.next_isl_rate_crossing(
                        SatId{sat}, *neighbor, threshold, now_, search_end));
                }
            }
        }
    }

    Time preference_limit =
        physical_boundary.value_or(search_end);
    for (const OutageEvent& outage : outages_) {
        if (outage.t_start > now_ + time_epsilon) {
            preference_limit = std::min(preference_limit, outage.t_start);
        }
        if (outage.t_end > now_ + time_epsilon) {
            preference_limit = std::min(preference_limit, outage.t_end);
        }
    }
    preference_limit = std::min(preference_limit, search_end);

    const bool asynchronous =
        config_.access.sync_handover_interval_s <= 0.0;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        if (cell_blackout_until_[cell] > now_ + time_epsilon &&
            cell_blackout_until_[cell] < preference_limit) {
            preference_limit = cell_blackout_until_[cell];
        }
        if (!asynchronous || !cell_access_[cell]) {
            continue;
        }
        const GroundLook incumbent_look = geometry_.ground_look(
            *cell_access_[cell], ground_point(CellId{cell}), now_);
        if (!incumbent_look.visible ||
            outage_scale_node(*cell_access_[cell], now_) <= 0.0) {
            continue;
        }
        const Time dwell_end =
            cell_last_switch_[cell] + config_.access.min_dwell_s;
        if (config_.access.min_dwell_s > 0.0 &&
            dwell_end > now_ + time_epsilon && dwell_end < preference_limit) {
            preference_limit = dwell_end;
        }
    }

    std::optional<Time> next_event = physical_boundary;
    auto consider_access = [&](const std::optional<Time>& candidate) {
        if (!candidate || *candidate <= now_ + time_epsilon ||
            *candidate > preference_limit || *candidate > search_end) {
            return;
        }
        if (!next_event || *candidate < *next_event) {
            next_event = *candidate;
        }
    };

    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        consider_access(std::optional<Time>{cell_blackout_until_[cell]});
        const auto incumbent = cell_access_[cell];
        if (!asynchronous || !incumbent) {
            continue;
        }

        const GroundPoint site = ground_point(CellId{cell});
        const GroundLook incumbent_look =
            geometry_.ground_look(*incumbent, site, now_);
        const bool incumbent_eligible =
            incumbent_look.visible &&
            outage_scale_node(*incumbent, now_) > 0.0;
        if (!incumbent_eligible) {
            continue;
        }

        const Time dwell_end =
            cell_last_switch_[cell] + config_.access.min_dwell_s;
        if (config_.access.min_dwell_s > 0.0 &&
            dwell_end > now_ + time_epsilon) {
            consider_access(std::optional<Time>{dwell_end});
        }

        for (std::uint32_t challenger = 0;
             challenger < config_.orbit.satellites; ++challenger) {
            if (challenger == incumbent->value) {
                continue;
            }
            if (outage_scale_node(SatId{challenger}, now_) <= 0.0) {
                continue;
            }
            const GroundLook challenger_look =
                geometry_.ground_look(SatId{challenger}, site, now_);
            if (!challenger_look.visible) {
                continue;
            }
            consider_access(geometry_.next_gsl_preference_change(
                *incumbent, SatId{challenger}, site,
                config_.access.hysteresis_deg, now_, preference_limit));
        }
    }

    ++physical_event_generation_;
    if (physical_event_generation_ == 0) {
        physical_event_generation_ = 1;
    }

    if (!next_event) {
        return;
    }
    Event event{};
    event.time_s = *next_event;
    event.generation = physical_event_generation_;
    event.kind = EventKind::geometry_change;
    events_.push(event);
    physical_event_scheduled_ = true;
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
                return 0.0;
            }
            const double physical =
                uplink_rate_to(resource.cell, *packet.service_peer, at);
            return at < cell_blackout_until_[resource.cell] ? 0.0 : physical;
        }
        return uplink_rate(resource.cell, at);
    case ResourceKind::isl:
        return isl_rate(SatId{resource.sat}, static_cast<Direction>(resource.direction), at);
    case ResourceKind::downlink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            return downlink_rate(SatId{resource.sat},
                                 trace_.at(packet.trace_index).dst_cell, at);
        }
        return 0.0;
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
    }
    throw std::logic_error("unknown resource kind");
}

double Kernel::Impl::task_propagation(const Resource& resource, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            if (!packet.service_peer) {
                return 0.0;
            }
            return uplink_propagation_to(resource.cell, *packet.service_peer, at);
        }
        return uplink_propagation(resource.cell, at);
    case ResourceKind::isl:
        return isl_propagation(SatId{resource.sat}, static_cast<Direction>(resource.direction), at);
    case ResourceKind::downlink:
        if (resource.current_kind == CurrentKind::data) {
            const auto& packet = packet_meta_.at(resource.current_id);
            return downlink_propagation(SatId{resource.sat},
                                        trace_.at(packet.trace_index).dst_cell, at);
        }
        return 0.0;
    }
    throw std::logic_error("unknown resource kind");
}

bool Kernel::Impl::packet_path_available(const Resource& resource,
                                         PacketId packet, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink: {
        const auto& packet_meta = packet_meta_.at(packet.value);
        if (!packet_meta.service_peer) {
            return false;
        }
        return uplink_rate_to(resource.cell, *packet_meta.service_peer, at) > 0.0;
    }
    case ResourceKind::downlink:
        return downlink_rate(SatId{resource.sat},
                             packets_.get(packet).arrival.dst_cell, at) > 0.0;
    case ResourceKind::isl:
        return isl_available(SatId{resource.sat},
                             static_cast<Direction>(resource.direction), at) &&
               outage_scale_isl(SatId{resource.sat},
                                static_cast<Direction>(resource.direction), at) > 0.0;
    }
    return false;
}

bool Kernel::Impl::task_path_available(const Resource& resource, Time at) const {
    switch (resource.kind) {
    case ResourceKind::uplink:
        return uplink_rate(resource.cell, at) > 0.0;
    case ResourceKind::downlink:
        return true;
    case ResourceKind::isl:
        return isl_available(SatId{resource.sat}, static_cast<Direction>(resource.direction), at) &&
               outage_scale_isl(SatId{resource.sat}, static_cast<Direction>(resource.direction), at) > 0.0;
    }
    return false;
}

bool Kernel::Impl::isl_available(SatId sat, Direction direction, Time at) const {
    const auto neighbor = topology_.neighbors(sat).at(index(direction));
    if (!neighbor) {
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
    if (!neighbor || !isl_available(sat, direction, at)) {
        return 0.0;
    }
    const double distance = geometry_.isl_range_km(sat, *neighbor, at);
    return budgets_[0].rate_bps(distance) * outage_scale_node(sat, at) *
           outage_scale_node(*neighbor, at) *
           outage_scale_isl(sat, direction, at);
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
    const GroundLook look = geometry_.ground_look(sat, ground_point(cell), at);
    if (!look.visible || outage_scale_node(sat, at) <= 0.0 ||
        outage_scale_gsl(cell.value, at) <= 0.0) {
        return 0.0;
    }
    return budgets_[2].rate_bps(look.range_km) *
           outage_scale_node(sat, at) *
           outage_scale_gsl(cell.value, at);
}

double Kernel::Impl::downlink_propagation(SatId sat, CellId cell, Time at) const {
    return geometry_.ground_look(sat, ground_point(cell), at).range_km / light_km_per_s;
}

double Kernel::Impl::uplink_rate(std::uint32_t cell, Time at) const {
    if (cell >= cells_.size() || !cell_access_[cell] ||
        at < cell_blackout_until_[cell]) {
        return 0.0;
    }
    return uplink_rate_to(cell, *cell_access_[cell], at);
}

double Kernel::Impl::uplink_rate_to(std::uint32_t cell, SatId peer, Time at) const {
    if (cell >= cells_.size() || peer.value >= config_.orbit.satellites) {
        throw std::out_of_range("uplink endpoint out of range");
    }
    const GroundLook look = geometry_.ground_look(peer, ground_point(CellId{cell}), at);
    if (!look.visible || outage_scale_node(peer, at) <= 0.0 ||
        outage_scale_gsl(cell, at) <= 0.0) {
        return 0.0;
    }
    return budgets_[1].rate_bps(look.range_km) * outage_scale_node(peer, at) *
           outage_scale_gsl(cell, at);
}

double Kernel::Impl::uplink_propagation(std::uint32_t cell, Time at) const {
    if (!cell_access_[cell]) {
        return 0.0;
    }
    return uplink_propagation_to(cell, *cell_access_[cell], at);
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
    double scale = 1.0;
    for (const OutageEvent& outage : outages_) {
        if (at >= outage.t_start && at < outage.t_end &&
            outage.kind == OutageKind::node && outage.target_id == sat.value) {
            scale *= outage.rate_scale;
        }
    }
    return scale;
}

double Kernel::Impl::outage_scale_isl(SatId sat, Direction direction, Time at) const {
    double scale = 1.0;
    const std::uint32_t target = sat.value * 4U + index(direction);
    for (const OutageEvent& outage : outages_) {
        if (at >= outage.t_start && at < outage.t_end &&
            outage.kind == OutageKind::isl && outage.target_id == target) {
            scale *= outage.rate_scale;
        }
    }
    return scale;
}

double Kernel::Impl::outage_scale_gsl(std::uint32_t cell, Time at) const {
    double scale = 1.0;
    for (const OutageEvent& outage : outages_) {
        if (at >= outage.t_start && at < outage.t_end &&
            outage.kind == OutageKind::gsl && outage.target_id == cell) {
            scale *= outage.rate_scale;
        }
    }
    return scale;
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
    for (std::uint32_t origin = 0; origin < config_.orbit.satellites; ++origin) {
        if (caches_.at(sat.value).lookup(SatId{origin}, at)) {
            ++control_.valid_cache_reads;
        }
    }
    RouteView view{sat,
                   packet.arrival.dst_cell,
                   at,
                   packet.arrival.bits,
                   packet_destination_visible(sat, packet.arrival.dst_cell, at),
                   packet_meta_.at(packet_id.value).previous,
                   {},
                   topology_,
                   caches_.at(sat.value)};
    for (Direction direction : directions) {
        const std::uint32_t resource =
            isl_resource_index(sat, direction);
        const Neighbors& neighbors = topology_.neighbors(sat);
        const auto neighbor = neighbors.at(index(direction));
        view.links[index(direction)] = LinkState{
            full_queue_bits(resource),
            config_.links[0].buffer_bits,
            route_delay(resource, at),
            neighbor && isl_available(sat, direction, at)};
    }
    return view;
}

ActionMask Kernel::Impl::action_mask(SatId sat, PacketId packet, Time at) {
    const RouteView view = make_route_view(sat, packet, at);
    return mask_for_route_view(view);
}

ActionMask Kernel::Impl::mask_for_route_view(const RouteView& view) const {
    const ActionMask mask = legal_actions(view);
    const Bits bits = view.packet_bits;
    if (mask[index(Action::deliver)]) {
        const std::uint32_t resource = downlink_resource_index(view.sat);
        if (!packet_destination_visible(view.sat, view.dst, view.now) ||
            !admits(resource, bits)) {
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
            !admits(isl_resource_index(view.sat, direction), bits)) {
            throw std::logic_error(
                "legal_actions admitted an unavailable or full ISL direction");
        }
        if (view.previous && neighbor->value == view.previous->value) {
            throw std::logic_error("legal_actions admitted an immediate reverse hop");
        }
    }
    return mask;
}

void Kernel::Impl::route_packet(PacketId packet_id, SatId sat, Time at) {
    Packet& packet = packets_.get(packet_id);
    PacketMeta& meta = packet_meta_[packet_id.value];
    meta.current_sat = sat;

    RouteView route = make_route_view(sat, packet_id, at);
    const ActionMask legal = mask_for_route_view(route);
    const bool any = std::any_of(legal.begin(), legal.end(), [](bool value) {
        return value;
    });
    if (!any) {
        hold_packet(packet_id, sat);
        return;
    }

    if (meta.phase == PacketPhase::held && std::isfinite(meta.held_at)) {
        if (at < meta.held_at) {
            throw std::logic_error("packet held timestamp moved backward");
        }
        packet.queue_s += at - meta.held_at;
        meta.held_at = infinity;
        meta.phase = PacketPhase::queued;
    }

    if (learning_.mode == LearningMode::train && meta.decision.active) {
        auto& next = decision_state_scratch_.at(
            observation_agent_index(meta.decision.agent));
        const ObservationView observation = make_observation_view(route, sat, packet, at);
        observation_builder_.build(learning_.model.observation, observation, next);
        finish_decision(packet_id, sat, next, at, std::nullopt);
    }

    const std::size_t agent_index = observation_agent_index(sat);
    auto& scratch = decision_state_scratch_.at(agent_index);
    if (routing_ == RoutingKind::learned || learning_.mode == LearningMode::train) {
        const ObservationView observation = make_observation_view(route, sat, packet, at);
        observation_builder_.build(learning_.model.observation, observation, scratch);
    }
    std::optional<Action> selected;
    if (packet.hops >= config_.max_hops) {
        if (!legal[index(Action::deliver)]) {
            terminate_packet(packet_id, Fate::hop_limit, at);
            return;
        }
        selected = Action::deliver;
    } else {
        selected = choose_action(route, packet, legal, at, scratch);
    }
    if (!selected) {
        hold_packet(packet_id, sat);
        return;
    }
    start_decision(packet_id, sat, *selected, scratch, at);

    if (*selected == Action::deliver) {
        enqueue_data(downlink_resource_index(sat), packet_id, at,
                     Fate::access_queue_full);
        return;
    }
    const Direction direction = directions[index(*selected) - 1U];
    enqueue_data(isl_resource_index(sat, direction), packet_id, at,
                 Fate::isl_queue_full);
}

std::optional<Action> Kernel::Impl::choose_action(
    RouteView& route, const Packet& packet, const ActionMask& legal, Time at,
    std::span<const float> observation) {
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
    if (routing_ == RoutingKind::learned) {
        const std::size_t legal_count =
            static_cast<std::size_t>(std::count(legal.begin(), legal.end(), true));
        if (legal_count == 0) {
            throw std::logic_error("learned router called without legal actions");
        }
        if (learning_.mode == LearningMode::train) {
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
        return legal_argmax(inference_.forward(agent, observation), legal);
    }

    OracleView oracle_view;
    OracleView* oracle = nullptr;
    if (routing_ == RoutingKind::oracle) {
        build_oracle_view(at, packet.arrival.dst_cell);
        oracle_view = OracleView{oracle_links_, oracle_serving_};
        oracle = &oracle_view;
    }
    const std::optional<Action> selected =
        route_scratch_.select(routing_, route, legal, oracle);
    if (selected && !is_legal(*selected, legal)) {
        throw std::logic_error("built-in routing selected an illegal action");
    }
    return selected;
}

void Kernel::Impl::start_decision(PacketId packet_id, SatId sat,
                                  Action action, std::span<const float> state,
                                  Time at) {
    ++decisions_;
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (learning_.mode == LearningMode::train) {
        Packet& packet = packets_.get(packet_id);
        meta.decision.active = true;
        meta.decision.agent = observation_agent(sat);
        meta.decision.action = action;
        const GroundPoint destination = ground_point(packet.arrival.dst_cell);
        const GroundLook ground =
            geometry_.ground_look(sat, destination, at);
        meta.decision.distance_before_km = ground.range_km;
        meta.decision.queue_s_at_decision = packet.queue_s;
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
                                   Time at, std::optional<Fate> terminal) {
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
    const float value = reward(learning_.reward, input);
    if (!std::isfinite(value)) {
        throw std::logic_error("reward produced a non-finite value");
    }
    ActionMask next_legal{};
    if (!terminal) {
        next_legal = action_mask(sat, packet_id, at);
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
                          terminal.has_value()};
    const std::size_t agent = observation_agent_index(meta.decision.agent);
    replay_.at(agent)->add(transition);
    ++transitions_;
    meta.decision.active = false;
    maybe_make_training_ready(agent);
}

void Kernel::Impl::maybe_make_training_ready(std::size_t agent) {
    if (learning_.mode != LearningMode::train) {
        return;
    }
    std::uint64_t& settled = settled_transitions_.at(agent);
    ++settled;
    std::uint64_t& trigger = next_ready_at_.at(agent);
    if (settled >= trigger) {
        ++pending_ready_batches_.at(agent);
        ++total_pending_ready_batches_;
        trigger += learning_.train_every;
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
    const RouteView& route, SatId sat, const Packet& packet, Time at) {
    const GroundPoint destination = ground_point(packet.arrival.dst_cell);
    Vec3 position = satellite_position(sat, at);
    Vec3 subpoint = geometry_.ecef(sat, at);
    (void)subpoint;
    std::uint32_t visible_cells = 0;
    for (std::uint32_t cell = 0; cell < cells_.size(); ++cell) {
        if (packet_destination_visible(sat, CellId{cell}, at)) {
            ++visible_cells;
        }
    }
    Bits waiting = 0;
    Bits capacity = 0;
    for (Direction direction : directions) {
        const Resource& resource = resources_[isl_resource_index(sat, direction)];
        waiting += resource.waiting_data_bits;
        capacity += resource.buffer_bits;
    }
    const float access_load = capacity == 0
                                  ? 0.0F
                                  : static_cast<float>(static_cast<double>(waiting) /
                                                       static_cast<double>(capacity));
    return ObservationView{route,
                           geometry_.subpoint(sat, at),
                           destination,
                           position,
                           access_load,
                           visible_cells,
                           checked_u32(cells_.size(), "cell count"),
                           config_.control.ttl_s,
                           config_.control.vis_k,
                           learning_.unbounded_queue_norm_bits};
}

SatId Kernel::Impl::observation_agent(SatId sat) const {
    return learning_.model.scope == AgentScope::shared ? SatId{0} : sat;
}

std::size_t Kernel::Impl::observation_agent_index(SatId sat) const {
    return learning_.model.scope == AgentScope::shared ? 0U : sat.value;
}

void Kernel::Impl::hold_packet(PacketId packet_id, SatId sat) {
    PacketMeta& meta = packet_meta_[packet_id.value];
    if (meta.phase != PacketPhase::held) {
        meta.held_at = now_;
    }
    meta.phase = PacketPhase::held;
    meta.queue_next = held_head_[sat.value];
    held_head_[sat.value] = packet_id.value + 1U;
    if (held_tail_[sat.value] == 0) {
        held_tail_[sat.value] = packet_id.value + 1U;
    }
}

void Kernel::Impl::process_all_held(Time at) {
    for (std::uint32_t sat = 0; sat < held_head_.size(); ++sat) {
        std::uint32_t encoded = held_head_[sat];
        held_head_[sat] = 0;
        held_tail_[sat] = 0;
        while (encoded != 0) {
            const std::uint32_t packet_id = encoded - 1U;
            const std::uint32_t next = packet_meta_[packet_id].queue_next;
            packet_meta_[packet_id].queue_next = 0;
            route_packet(PacketId{packet_id}, SatId{sat}, at);
            encoded = next;
        }
    }
}

void Kernel::Impl::terminate_packet(PacketId packet_id, Fate fate, Time at) {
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
    if (meta.phase == PacketPhase::held && std::isfinite(meta.held_at)) {
        if (at < meta.held_at) {
            throw std::logic_error("packet held timestamp moved backward");
        }
        packet.queue_s += at - meta.held_at;
        meta.held_at = infinity;
    }
    if (fate != Fate::in_system_at_stop) {
        std::span<const float> next_state{};
        finish_decision(packet_id, meta.current_sat.value_or(SatId{0}),
                        next_state, at, fate);
        ++ledger_.packets[static_cast<std::size_t>(fate)];
        ledger_.bits[static_cast<std::size_t>(fate)] += packet.arrival.bits;
        if (fate == Fate::delivered) {
            const double delay = at - packet.arrival.emit_time_s;
            delivered_delays_.push_back(delay);
            delivered_queue_.push_back(packet.queue_s);
            delivered_propagation_.push_back(packet.propagation_s);
            delivered_hop_sum_ += packet.hops;
            delivery_order_.emplace_back(packet.arrival.flow_id, packet.flow_sequence);
            reported_goodput_bits_ += static_cast<double>(packet.arrival.bits);
        }
    }
    meta.phase = PacketPhase::terminal;
    meta.allocated = false;
    packets_.release(packet_id);
}

void Kernel::Impl::build_oracle_view(Time at, CellId destination) {
    for (std::uint32_t sat = 0; sat < config_.orbit.satellites; ++sat) {
        oracle_links_[sat] = {};
        for (Direction direction : directions) {
            const std::uint32_t resource = isl_resource_index(SatId{sat}, direction);
            const auto neighbor = topology_.neighbors(SatId{sat}).at(index(direction));
            oracle_links_[sat][index(direction)] = LinkState{
                full_queue_bits(resource), config_.links[0].buffer_bits,
                route_delay(resource, at),
                neighbor && isl_available(SatId{sat}, direction, at)};
        }
        oracle_serving_[sat] =
            packet_destination_visible(SatId{sat}, destination, at) ? 1 : 0;
    }
}

Bits Kernel::Impl::full_queue_bits(std::uint32_t resource_id) const {
    const Resource& resource = resources_[resource_id];
    return resource.waiting_data_bits + resource.waiting_control_bits;
}

Bits Kernel::Impl::queue_bits_for_route(std::uint32_t resource_id) const {
    return full_queue_bits(resource_id);
}

double Kernel::Impl::route_delay(std::uint32_t resource_id, Time at) const {
    const Resource& resource = resources_[resource_id];
    if (resource.kind != ResourceKind::isl) {
        return infinity;
    }
    const auto direction = static_cast<Direction>(resource.direction);
    if (!has_neighbor(SatId{resource.sat}, direction)) {
        return infinity;
    }
    const double rate = isl_rate(SatId{resource.sat}, direction, at);
    if (!(rate > 0.0)) {
        return infinity;
    }
    const double propagation =
        isl_propagation(SatId{resource.sat}, direction, at);
    return static_cast<double>(queue_bits_for_route(resource_id)) / rate +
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

std::uint32_t Kernel::Impl::resource_index(ResourceKind kind, std::uint32_t sat,
                                           std::uint32_t direction,
                                           std::uint32_t cell) const {
    switch (kind) {
    case ResourceKind::uplink: return uplink_resource_index(cell);
    case ResourceKind::isl: return isl_resource_index(SatId{sat}, static_cast<Direction>(direction));
    case ResourceKind::downlink: return downlink_resource_index(SatId{sat});
    }
    throw std::logic_error("unknown resource kind");
}

bool Kernel::Impl::has_neighbor(SatId sat, Direction direction) const {
    return topology_.neighbors(sat).at(index(direction)).has_value();
}

bool Kernel::Impl::packet_destination_visible(SatId sat, CellId cell, Time at) const {
    return downlink_rate(sat, cell, at) > 0.0;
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

std::array<Bits, 4> Kernel::Impl::queue_snapshot(SatId sat) const {
    std::array<Bits, 4> output{};
    for (Direction direction : directions) {
        output[index(direction)] = full_queue_bits(isl_resource_index(sat, direction));
    }
    return output;
}

std::array<double, 4> Kernel::Impl::delay_snapshot(SatId sat, Time at) const {
    std::array<double, 4> output{};
    for (Direction direction : directions) {
        output[index(direction)] = route_delay(isl_resource_index(sat, direction), at);
    }
    return output;
}

std::uint32_t Kernel::Impl::served_mask_word_count() const {
    return checked_u32((cells_.size() + 63U) / 64U, "served mask word count");
}

ReplayBatch Kernel::Impl::sample_replay(SatId agent, std::size_t count) {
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

void Kernel::Impl::sync_weights(std::span<const float> weights,
                                std::span<const SatId> sat_ids) {
    inference_.sync(weights, sat_ids);
}

bool Kernel::Impl::done() const {
    return final_summary_ready_ ||
           (now_ >= horizon_ && !has_pending_ready() &&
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
    advance_all_services(horizon_, horizon_);
    RunSummary summary{};
    summary.end_s = horizon_;
    summary.events = events_processed_;
    summary.decisions = decisions_;
    summary.transitions = transitions_;
    summary.training_batches = training_batches_;
    summary.ledger = ledger_;
    finalize_live_ledger(summary.ledger);
    assert_conservation(summary.ledger);
    summary.control = control_;
    if (!delivered_delays_.empty()) {
        double delay_sum = 0.0;
        double queue_sum = 0.0;
        double propagation_sum = 0.0;
        double max_delay = 0.0;
        for (std::size_t i = 0; i < delivered_delays_.size(); ++i) {
            delay_sum += delivered_delays_[i];
            queue_sum += delivered_queue_[i];
            propagation_sum += delivered_propagation_[i];
            max_delay = std::max(max_delay, delivered_delays_[i]);
        }
        const double count = static_cast<double>(delivered_delays_.size());
        summary.mean_delay_s = delay_sum / count;
        summary.mean_queue_s = queue_sum / count;
        summary.mean_propagation_s = propagation_sum / count;
        summary.max_delay_s = max_delay;
        summary.p95_delay_s = quantile(delivered_delays_, 0.95);
        summary.p99_delay_s = quantile(delivered_delays_, 0.99);
    }
    double capacity = 0.0;
    double transmitted = 0.0;
    for (const Resource& resource : resources_) {
        capacity += resource.capacity_bit_seconds;
        transmitted += resource.transmitted_bit_seconds;
        if (resource.capacity_bit_seconds > 0.0) {
            summary.max_utilization = std::max(
                summary.max_utilization,
                resource.transmitted_bit_seconds / resource.capacity_bit_seconds);
        }
    }
    summary.mean_utilization = capacity > 0.0 ? transmitted / capacity : 0.0;
    summary.load_balance_jain = jain_index();
    summary.goodput_bps = reported_goodput_bits_ / horizon_;
    summary.reordering_rate = reordering_rate();
    summary.mean_hops = delivered_delays_.empty()
                            ? 0.0
                            : static_cast<double>(delivered_hop_sum_) /
                                  static_cast<double>(delivered_delays_.size());
    final_summary_ = summary;
    final_summary_ready_ = true;
    return final_summary_;
}

void Kernel::Impl::finalize_live_ledger(FateLedger& ledger) const {
    for (std::uint32_t id = 0; id < packet_meta_.size(); ++id) {
        if (!packet_meta_[id].allocated ||
            packet_meta_[id].phase == PacketPhase::terminal) {
            continue;
        }
        const Packet& packet = packets_.get(PacketId{id});
        ++ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)];
        ledger.bits[static_cast<std::size_t>(Fate::in_system_at_stop)] +=
            packet.arrival.bits;
    }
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
    const double rank = q * static_cast<double>(values.size() - 1U);
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(rank));
    if (lower == upper || upper >= values.size()) {
        return values[lower];
    }
    return values[lower] + (values[upper] - values[lower]) * (rank - lower);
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
               LearningConfig learning, RoutingPlugin plugin, void* plugin_state)
    : impl_(std::make_unique<Impl>(std::move(config), cells, trace, outages, routing,
                                   std::move(learning), plugin, plugin_state)) {}

Kernel::~Kernel() = default;
Kernel::Kernel(Kernel&&) noexcept = default;
Kernel& Kernel::operator=(Kernel&&) noexcept = default;

void Kernel::run_until(Time t) { impl_->run_until(t); }
std::span<const SatId> Kernel::run_until_train_ready() {
    return impl_->run_until_train_ready();
}
ReplayBatch Kernel::sample_replay(SatId agent, std::size_t count) {
    return impl_->sample_replay(agent, count);
}
void Kernel::sync_weights(std::span<const float> weights,
                          std::span<const SatId> sat_ids) {
    impl_->sync_weights(weights, sat_ids);
}
bool Kernel::done() const { return impl_->done(); }
Time Kernel::now() const { return impl_->now(); }
RunSummary Kernel::finalize() { return impl_->finalize(); }

} // namespace leo_core
