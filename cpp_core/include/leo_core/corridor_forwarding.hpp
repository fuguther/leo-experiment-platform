#pragma once

#include "leo_core/corridor_feedback.hpp"
#include "leo_core/corridor_observation.hpp"
#include <functional>
#include <set>
#include <span>
#include <string>

namespace leo_core {

struct CorridorSchedule {
    Time start_s{};
    unsigned source_cell{}, destination_cell{}, flow_id{};
    CorridorPath path;
    double rate_bps{};
};

// Optional C++ parity fixture. Production never reads a packet-simulator trace.
struct CorridorReceipt {
    unsigned receiver, origin;
    Time generated, received, expires;
    std::uint8_t failed;
};

struct CorridorConfig {
    std::string policy = "C0";
    unsigned k = 12;
    double edge_penalty = 10, node_penalty = 2;
    bool feedback_enabled = true, repair_enabled = true;
    double min_dwell_s = 0.2;
    std::vector<CorridorSchedule> schedule;
    bool actor_v2{false}, fluid_failure_ads{false};
    bool buffer_norm_wait{false};
    std::uint64_t identity_salt{};
    std::function<void(CorridorReceipt)> receipt_observer{};
    std::optional<std::vector<CorridorReceipt>> injected_receipts{};
};

struct CorridorDiagnostics {
    std::uint64_t repairs{}, repair_drops{}, steady_repair_drops{}, revisit_packets{}, switches{};
    std::uint64_t shaped_drops{}, unreachable{}, feedback_received{}, feedback_timeouts{};
    double header_bits{}, feedback_bits{};
    double weight_tv_sum{};
    std::uint64_t weight_updates{}, slot_remaps{}, pool_churn_events{};
};

using FailedEdges = std::set<std::pair<unsigned,unsigned>>;
struct CorridorLocal {
    std::array<double, 4> waits{};
    FailedEdges failed;
    bool exit_down{};
    // Strictly causal local & vis_k<=2 cached telemetry for Stage 1B observations.
    std::array<double, 4> occ{};
    std::array<bool, 4> nbr_valid{};
    std::array<double, 4> nbr_ddv{infinity, infinity, infinity, infinity};
    std::array<double, 4> nbr_aoi{};
    double self_ddv = infinity;
    std::map<std::pair<unsigned, unsigned>, double> second_hop_occ;
};

class CorridorRepair {
    using Key = std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned,FailedEdges,bool>;
    struct Entry { Time at; CorridorPool suffixes; };
    std::map<Key, Entry> cache_;
public:
    bool repair(CorridorPacketState&, const Topology&, const CorridorGraph&,
                unsigned sat, unsigned cell, const CorridorLocal&, unsigned limit, Time now);
};

class CorridorForwarding {
    struct Key {
        unsigned src, dst, flow;
        auto operator<=>(const Key&) const = default;
    };
    struct Flow {
        unsigned version{}, token{};
        std::uint32_t episode_generation{};
        Time last = -infinity;
        double rate{}, bits{}, credit{}, refill_at{};
        // Stage 1B learned-policy causal state (never alters Stage 1A C0/O1/H).
        double ewma_rate{}, prev_rate_250{}, recent_bits{}, timeout_ewma{};
        std::array<double, 5> rate_ring{};
        unsigned rate_ring_pos{};
        Time installed_at = -infinity;
        Time last_switch_at = -infinity;
        Time last_feedback_at = -infinity;
        const CorridorSchedule* scheduled{};
        CorridorPath installed;
        CorridorPacketState pinned;
        std::map<unsigned, CorridorFeedbackCache> feedback;
        std::map<unsigned, std::pair<Time,unsigned>> pending;
        std::map<unsigned, std::uint64_t> version_hash;
        std::map<std::uint64_t, CorridorPathTelemetry> path_telemetry;
        Time last_probe = -infinity;
    };
    struct PendingLearnedEpoch {
        bool active{false};
        std::uint64_t epoch{};
        Time time_s{};
        unsigned max_slots{};
        std::vector<std::array<unsigned, 4>> flow_keys;
        std::vector<std::uint8_t> valid;
        std::vector<std::vector<CorridorPath>> candidate_paths;
    };
    const Topology& topology_;
    const Geometry& geometry_;
    std::span<const GroundPoint> cells_;
    CorridorConfig cfg_;
    CorridorGenerator generator_;
    std::uint64_t seed_;
    bool geo_v3_;
    double capacity_;
    double isl_buffer_bits_;
    double min_elev_rad_;
    Time horizon_;
    bool strict_paper_mode_{false};
    Time epoch_s_{0.05};
    struct PathFeedback {
        double ewma_wait{};
        double timeout_ewma{};
        Time last_update = -infinity;
    };
    struct EdgeFeedback {
        double ewma_wait{};
        double timeout_ewma{};
        Time last_update = -infinity;
    };
    struct SlotTable {
        static constexpr unsigned kSlots = 256;
        std::array<std::uint64_t, kSlots> slots{};
        std::map<std::uint64_t, double> weights;
        bool initialized{false};
    };
    std::map<unsigned, std::map<std::uint64_t, PathFeedback>> ingress_path_fb_;
    std::map<unsigned, std::map<std::pair<unsigned, unsigned>, EdgeFeedback>> ingress_edge_fb_;
    std::map<unsigned, std::map<std::uint64_t, CorridorPath>> ingress_paths_;
    std::map<unsigned, std::map<std::uint64_t, std::pair<unsigned, unsigned>>> ingress_path_bn_;
    std::map<unsigned, double> sat_rtt_ewma_;
    std::map<std::pair<unsigned, unsigned>, SlotTable> slot_tables_;
    std::map<unsigned, IngressMemory> memory_;
    std::map<unsigned, std::map<Key,Flow>> ingress_;
    std::map<std::pair<unsigned,Key>, std::vector<CorridorSchedule>> schedules_;
    std::map<unsigned,CorridorGraph> graphs_;
    std::map<std::pair<unsigned,unsigned>,CorridorPool> pools_;
    unsigned geometry_epoch_ = ~0U;
    CorridorRepair repair_;
    PendingLearnedEpoch pending_learned_;
    const CorridorGraph& graph(unsigned dst, Time);
    const CorridorPool& candidates(unsigned sat, unsigned dst, Time);
    void install(Flow&, const CorridorPath&, Time now = -infinity);
    double lifetime(const CorridorPath&, unsigned dst, Time) const;
public:
    CorridorForwarding(const SimConfig&, const Geometry&, const Topology&, std::span<const GroundPoint>,
                       std::shared_ptr<const CorridorConfig> corridor = {});
    using Local = std::function<CorridorLocal(unsigned,unsigned)>;
    std::vector<CorridorPacketState> packets;
    CorridorDiagnostics stats;
    std::map<unsigned, CorridorFeedback> returning;
    std::vector<unsigned> free_returns;
    unsigned tick = 1;
    Time next_epoch() const { return tick * epoch_s_; }
    Time epoch_s() const noexcept { return epoch_s_; }
    double wait_quantum_s() const noexcept {
        return (cfg_.policy == "C0_plus" || cfg_.policy == "WCMP_EWMA" ||
                cfg_.policy == "WCMP_CONG" || cfg_.policy == "TE_CLASSIC")
            ? 0.0005 : 0.0001;
    }
    Time feedback_ttl_s() const noexcept {
        return (cfg_.policy == "WCMP_EWMA" || cfg_.policy == "WCMP_CONG" ||
                cfg_.policy == "TE_CLASSIC")
            ? 1.0 : 0.5;
    }
    bool is_learned() const noexcept { return cfg_.policy == "learned"; }
    const CorridorConfig& config() const noexcept { return cfg_; }
    bool awaiting_actions() const noexcept { return pending_learned_.active; }
    void refresh(Time, const Local&);
    CorridorEpochBatch begin_learned_epoch(Time, const Local&);
    void apply_learned_actions(std::uint64_t epoch, std::span<const CorridorSelection> actions, Time now);
    bool enter(PacketId, unsigned sat, const PacketArrival&, Time);
    bool repair(PacketId, unsigned sat, unsigned dst, const CorridorLocal&, Time, bool steady = false);
    void admitted(PacketId, const PacketArrival&, Time);
    void receive(const CorridorFeedback&, unsigned sat, Time);
};

} // namespace leo_core
