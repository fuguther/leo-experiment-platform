#include "leo_core/corridor_feedback.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace leo_core {

void CorridorPacketState::put(unsigned offset, unsigned value, unsigned width) {
    while (width) {
        wire.at(offset + --width) = static_cast<std::uint8_t>(value);
        value >>= 8;
    }
    if (value) throw std::overflow_error("corridor header overflow");
}

unsigned CorridorPacketState::get(unsigned offset, unsigned width) const {
    unsigned result = 0;
    while (width--) result = (result << 8) | wire.at(offset++);
    return result;
}

Direction CorridorPacketState::direction(unsigned j) const {
    if (j >= corridor_limit) throw std::out_of_range("corridor direction");
    return directions[(wire[j/4] >> (2*(j%4))) & 3U];
}

void CorridorPacketState::set_direction(unsigned j, Direction d) {
    if (j >= corridor_limit) throw std::out_of_range("corridor direction");
    const unsigned shift = 2*(j%4);
    wire[j/4] = (wire[j/4] & ~(3U << shift)) | (index(d) << shift);
}

void CorridorPacketState::install(const Topology& t, const CorridorPath& p, unsigned start) {
    if (p.empty() || start > corridor_limit || p.size()-1 > corridor_limit-start)
        throw std::invalid_argument("invalid corridor length");
    if (!start) put(source, p.front());
    for (unsigned i = 1; i < p.size(); ++i)
        set_direction(start+i-1, corridor_port(t, p[i-1], p[i]));
    wire[hops] = start+p.size()-1;
}

CorridorPath CorridorPacketState::reconstruct(const Topology& t, unsigned count) const {
    if (count > wire[hops]) throw std::logic_error("corridor cursor exceeded path");
    CorridorPath p{get(source)};
    for (unsigned i = 0; i < count; ++i)
        p.push_back(t.neighbors(SatId{p.back()})[index(direction(i))].value().value);
    return p;
}

void CorridorPacketState::mark_wait(Time seconds, double quantum_s) {
    if (!(wire[flags] & probe)) return;
    const double code = std::ceil(seconds / quantum_s);
    if (code > 255) wire[flags] |= saturated;
    if (code > wire[queue_code]) {
        wire[queue_code] = static_cast<std::uint8_t>(std::min(255., code));
        wire[bottleneck] = wire[cursor];
    }
}

CorridorFeedback CorridorFeedback::reply(const Topology& t, const CorridorPacketState& p, Time now, Time epoch_s) {
    using H = CorridorPacketState;
    const unsigned seq = p.get(H::epoch);
    CorridorFeedback result{p, seq, seq * epoch_s, now};
    result.header.wire[H::cursor] = 0;
    const unsigned h = p.wire[H::hops];
    const auto path = p.reconstruct(t, h);
    for (unsigned i = 0; i < h; ++i)
        result.header.set_direction(i, corridor_port(t, path[h-i], path[h-1-i]));
    return result;
}

bool CorridorFeedbackCache::accept(const CorridorFeedback& fb, Time now, double quantum_s, Time ttl_s) {
    using H = CorridorPacketState;
    if (now < fb.generated || now < fb.sent || now-fb.sent > ttl_s ||
        (std::isfinite(received) && fb.sequence <= sequence)) return false;
    maximum = fb.header.wire[H::queue_code] * quantum_s;
    const double old = ewma;
    ewma = std::isfinite(received) ? .5*(maximum+old) : maximum;
    slope = now > received ? (ewma-old)/(now-received) : 0;
    bottleneck_fraction = double(fb.header.wire[H::bottleneck]) /
                          std::max(1U, unsigned(fb.header.wire[H::hops]));
    repaired = fb.header.wire[H::flags] & H::repaired;
    sequence = fb.sequence;
    sampled = fb.sent;
    received = now;
    return true;
}

CorridorEstimate CorridorFeedbackCache::estimate(Time now) const {
    if (now < received || now-sampled > .5) return {};
    return {ewma, false};
}
} // namespace leo_core
