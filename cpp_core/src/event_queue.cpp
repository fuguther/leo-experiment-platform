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
    if (heap_.size() == capacity_) {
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
    peak_size_ = std::max(peak_size_, heap_.size());
    std::push_heap(heap_.begin(), heap_.end(), LaterEvent{});
}

const Event& EventQueue::peek() const {
    if (heap_.empty()) {
        throw std::logic_error("EventQueue::peek on an empty queue");
    }
    return heap_.front();
}

Event EventQueue::pop() {
    if (heap_.empty()) {
        throw std::logic_error("EventQueue::pop on an empty queue");
    }

    std::pop_heap(heap_.begin(), heap_.end(), LaterEvent{});
    Event event = heap_.back();
    heap_.pop_back();
    last_popped_ = std::max(last_popped_, event.time_s);
    return event;
}

bool EventQueue::empty() const { return heap_.empty(); }

std::size_t EventQueue::size() const { return heap_.size(); }

PacketPool::PacketPool(std::uint32_t capacity)
    : packets_(capacity), free_(), live_(capacity, 0) {
    free_.reserve(capacity);
    for (std::uint32_t i = capacity; i > 0; --i) {
        free_.push_back(PacketId{i - 1});
    }
}

PacketId PacketPool::acquire(Packet packet) {
    if (free_.empty()) {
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
    require_packet_id(id.value, packets_.size(), "PacketPool::get");
    if (live_[id.value] == 0) {
        throw std::logic_error("PacketPool::get on a released packet");
    }
    return packets_[id.value];
}

const Packet& PacketPool::get(PacketId id) const {
    require_packet_id(id.value, packets_.size(), "PacketPool::get");
    if (live_[id.value] == 0) {
        throw std::logic_error("PacketPool::get on a released packet");
    }
    return packets_[id.value];
}

void PacketPool::release(PacketId id) {
    require_packet_id(id.value, packets_.size(), "PacketPool::release");
    if (live_[id.value] == 0) {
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
