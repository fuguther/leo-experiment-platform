#pragma once

#include "leo_core/corridor_feedback.hpp"
#include <functional>
#include <string>
#include <set>

namespace leo_core {

struct CorridorSchedule {
    Time start_s{};
    unsigned source_cell{}, destination_cell{}, flow_id{};
    CorridorPath path;
    double rate_bps{};
};

struct CorridorConfig {
    std::string policy = "C0";
    unsigned k = 12;
    double edge_penalty = 10, node_penalty = 2;
    bool feedback_enabled = true, repair_enabled = true;
    std::vector<CorridorSchedule> schedule;
};

struct CorridorDiagnostics {
    std::uint64_t repairs{}, repair_drops{}, revisit_packets{}, switches{};
    std::uint64_t shaped_drops{}, unreachable{}, feedback_received{}, feedback_timeouts{};
    double header_bits{}, feedback_bits{};
};

using FailedEdges = std::set<std::pair<unsigned,unsigned>>;
struct CorridorLocal {
    std::array<double, 4> waits{};
    FailedEdges failed;
    bool exit_down{};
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
        Time last = -infinity;
        double rate{}, bits{}, credit{}, refill_at{};
        const CorridorSchedule* scheduled{};
        CorridorPath installed;
        CorridorPacketState pinned;
        std::map<unsigned, CorridorFeedbackCache> feedback;
        std::map<unsigned, std::pair<Time,unsigned>> pending;
        Time last_probe = -infinity;
    };
    const Topology& topology_;
    const Geometry& geometry_;
    std::span<const GroundPoint> cells_;
    CorridorConfig cfg_;
    CorridorGenerator generator_;
    std::uint64_t seed_;
    double capacity_;
    Time horizon_;
    std::map<unsigned, std::map<Key,Flow>> ingress_;
    std::map<std::pair<unsigned,Key>, std::vector<CorridorSchedule>> schedules_;
    std::map<unsigned,CorridorGraph> graphs_;
    std::map<std::pair<unsigned,unsigned>,CorridorPool> pools_;
    unsigned geometry_epoch_ = ~0U;
    CorridorRepair repair_;
    const CorridorGraph& graph(unsigned dst, Time);
    const CorridorPool& candidates(unsigned sat, unsigned dst, Time);
    void install(Flow&, const CorridorPath&);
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
    Time next_epoch() const { return tick/20.; }
    void refresh(Time, const Local&);
    bool enter(PacketId, unsigned sat, const PacketArrival&, Time);
    bool repair(PacketId, unsigned sat, unsigned dst, const CorridorLocal&, Time);
    void admitted(PacketId, const PacketArrival&, Time);
    void receive(const CorridorFeedback&, unsigned sat, Time);
};

} // namespace leo_core
