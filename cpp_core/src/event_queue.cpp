#include "leo_core/event_queue.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace leo_core {
namespace {

struct LaterEvent {
    [[nodiscard]] bool operator()(const Event& lhs, const Event& rhs) const noexcept {
        if (lhs.time_s != rhs.time_s) {
            return lhs.time_s > rhs.time_s;
        }
        return lhs.seq_id > rhs.seq_id;
    }
};

void require_packet_id(std::size_t value, std::size_t size, const char* operation) {
    if (value >= size) {
        throw std::out_of_range(std::string(operation) + ": packet id out of range");
    }
}

} // namespace

EventQueue::EventQueue(std::size_t capacity) : capacity_(capacity) {}

void EventQueue::push(Event event) {
    if (!std::isfinite(event.time_s) || event.time_s < 0.0) {
        throw std::invalid_argument("EventQueue::push requires a finite nonnegative time");
    }
    if (event.time_s < last_popped_) {
        throw std::logic_error("EventQueue::push attempted to schedule before the last pop");
    }
    if (size() == capacity_) {
        throw std::length_error("EventQueue capacity exhausted at " +
                                std::to_string(capacity_) + " pending events");
    }
    if (next_seq_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("EventQueue sequence exhausted");
    }

    if (heap_.size() == heap_.capacity()) {
        const auto growth = std::max<std::size_t>(heap_.capacity(), 64);
        heap_.reserve(heap_.capacity() + std::min(growth, capacity_ - heap_.capacity()));
    }
    event.seq_id = next_seq_++;
    heap_.push_back(event);
    peak_size_ = std::max(peak_size_, size());
    std::push_heap(heap_.begin(), heap_.end(), LaterEvent{});
}

void EventQueue::push_arrivals(std::span<const PacketArrival> trace,
                               std::span<const std::uint32_t> sorted_indices) {
    if (sorted_indices.empty()) return;
    if (!arrivals_.empty()) throw std::logic_error("arrival stream already active");
    if (sorted_indices.size() > capacity_ - size()) {
        throw std::length_error("EventQueue capacity exhausted at " +
                                std::to_string(capacity_) + " pending events");
    }
    if (sorted_indices.size() > std::numeric_limits<std::uint64_t>::max() - next_seq_) {
        throw std::overflow_error("EventQueue sequence exhausted");
    }
    Time previous = last_popped_;
    for (auto index : sorted_indices) {
        if (index >= trace.size() || !std::isfinite(trace[index].emit_time_s) ||
            trace[index].emit_time_s < previous) {
            throw std::invalid_argument("invalid or unordered arrival stream");
        }
        previous = trace[index].emit_time_s;
    }
    trace_ = trace;
    arrivals_ = sorted_indices;
    const auto id = arrivals_.front();
    next_arrival_ = Event{trace_[id].emit_time_s, next_seq_, id, 0, 0, EventKind::arrival};
    // Reserve the exact sequence interval formerly assigned by individual pushes.
    next_seq_ += arrivals_.size();
    peak_size_ = std::max(peak_size_, size());
}

bool EventQueue::arrival_first() const {
    return !arrivals_.empty() &&
           (heap_.empty() || LaterEvent{}(heap_.front(), next_arrival_));
}

const Event& EventQueue::peek() const {
    if (arrival_first()) return next_arrival_;
    if (heap_.empty()) {
        throw std::logic_error("EventQueue::peek on an empty queue");
    }
    return heap_.front();
}

Event EventQueue::pop() {
    if (arrival_first()) {
        const Event event = next_arrival_;
        arrivals_ = arrivals_.subspan(1);
        if (!arrivals_.empty()) {
            next_arrival_.resource = arrivals_.front();
            next_arrival_.time_s = trace_[arrivals_.front()].emit_time_s;
            ++next_arrival_.seq_id;
        }
        last_popped_ = std::max(last_popped_, event.time_s);
        return event;
    }
    if (heap_.empty()) {
        throw std::logic_error("EventQueue::pop on an empty queue");
    }

    std::pop_heap(heap_.begin(), heap_.end(), LaterEvent{});
    Event event = heap_.back();
    heap_.pop_back();
    last_popped_ = std::max(last_popped_, event.time_s);
    return event;
}

bool EventQueue::empty() const { return heap_.empty() && arrivals_.empty(); }

std::size_t EventQueue::size() const { return heap_.size() + arrivals_.size(); }

PacketPool::PacketPool(std::uint32_t capacity)
    : limit_(capacity) {
    // Reserve address space for stable references, but touch only live high-water slots.
    packets_.reserve(limit_);
    live_.reserve(limit_);
    free_.reserve(limit_);
}

PacketId PacketPool::acquire(Packet packet) {
    if (free_.empty() && packets_.size() == limit_) {
        throw std::length_error(
            "PacketPool capacity exhausted at " + std::to_string(packets_.size()) +
            " live packets (emit_s=" + std::to_string(packet.arrival.emit_time_s) +
            ", flow_id=" + std::to_string(packet.arrival.flow_id.value) + ")");
    }
    if (!std::isfinite(packet.arrival.emit_time_s) || packet.arrival.emit_time_s < 0.0) {
        throw std::invalid_argument("PacketPool::acquire requires a finite nonnegative emit time");
    }
    if (packet.arrival.bits <= 0) {
        throw std::invalid_argument("PacketPool::acquire requires positive packet bits");
    }
    if (!std::isfinite(packet.queue_s) || packet.queue_s < 0.0 ||
        !std::isfinite(packet.propagation_s) || packet.propagation_s < 0.0) {
        throw std::invalid_argument("PacketPool::acquire requires finite nonnegative timing");
    }

    // Unused IDs form the implicit tail of the original LIFO free list.
    if (free_.empty()) {
        const PacketId id{static_cast<std::uint32_t>(packets_.size())};
        packets_.push_back(std::move(packet));
        live_.push_back(1);
        return id;
    }
    const PacketId id = free_.back();
    free_.pop_back();
    if (live_[id.value] != 0) {
        throw std::logic_error("PacketPool free-list/live-state invariant violated");
    }
    packets_[id.value] = std::move(packet);
    live_[id.value] = 1;
    return id;
}

Packet& PacketPool::get(PacketId id) {
    require_packet_id(id.value, limit_, "PacketPool::get");
    if (id.value >= live_.size() || live_[id.value] == 0) {
        throw std::logic_error("PacketPool::get on a released packet");
    }
    return packets_[id.value];
}

const Packet& PacketPool::get(PacketId id) const {
    require_packet_id(id.value, limit_, "PacketPool::get");
    if (id.value >= live_.size() || live_[id.value] == 0) {
        throw std::logic_error("PacketPool::get on a released packet");
    }
    return packets_[id.value];
}

void PacketPool::release(PacketId id) {
    require_packet_id(id.value, limit_, "PacketPool::release");
    if (id.value >= live_.size() || live_[id.value] == 0) {
        throw std::logic_error("PacketPool::release on a released packet");
    }
    live_[id.value] = 0;
    packets_[id.value] = Packet{};
    free_.push_back(id);
}

std::size_t PacketPool::live() const {
    return packets_.size() - free_.size();
}

} // namespace leo_core
