#pragma once

#include "leo_core/types.hpp"

#include <span>
#include <vector>

namespace leo_core {

enum class EventKind : std::uint8_t {
    arrival, access_change, outage_change, geometry_change, advertise,
    service_end, propagation_end, control_expire, retry, control_propagation_end,
    isl_geometry_change, cell_geometry_change, decision_done, control_trigger
};

struct Event {
    Time time_s;
    std::uint64_t seq_id; // Assigned by EventQueue::push.
    std::uint32_t resource;
    // Propagation events index the data pool or control pool according to kind.
    std::uint32_t packet;
    std::uint32_t generation;
    EventKind kind;
};
static_assert(sizeof(Event) == 32);

class EventQueue {
public:
    explicit EventQueue(std::size_t capacity);
    // All times finite, nonnegative, and not earlier than the last pop.
    // Exhaustion is a hard error. Equal times are popped in insertion order.
    void push(Event event);
    // Both buffers must remain immutable and alive until the last arrival pops.
    void push_arrivals(std::span<const PacketArrival> trace,
                       std::span<const std::uint32_t> sorted_indices);
    [[nodiscard]] const Event& peek() const;
    [[nodiscard]] Event pop();
    [[nodiscard]] bool empty() const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] std::size_t peak_size() const noexcept { return peak_size_; }

private:
    bool arrival_first() const;
    std::span<const PacketArrival> trace_;
    std::span<const std::uint32_t> arrivals_;
    Event next_arrival_{};
    std::vector<Event> heap_;
    std::size_t capacity_;
    std::size_t peak_size_{};
    std::uint64_t next_seq_{};
    Time last_popped_{};
};

struct Packet {
    PacketArrival arrival;
    std::uint64_t flow_sequence{};
    std::uint32_t hops{};
    double queue_s{}, propagation_s{};
    bool ecn_marked{};
};

class PacketPool {
public:
    explicit PacketPool(std::uint32_t capacity);
    [[nodiscard]] PacketId acquire(Packet packet);
    [[nodiscard]] Packet& get(PacketId id);
    [[nodiscard]] const Packet& get(PacketId id) const;
    void release(PacketId id);
    [[nodiscard]] std::size_t live() const;
    [[nodiscard]] std::size_t capacity() const noexcept { return limit_; }

private:
    std::uint32_t limit_;
    std::vector<Packet> packets_;
    std::vector<PacketId> free_;
    std::vector<std::uint8_t> live_;
};

} // namespace leo_core
