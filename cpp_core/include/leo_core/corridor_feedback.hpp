#pragma once

#include "leo_core/corridor_path.hpp"
#include <map>

namespace leo_core {

// Network byte order. Offsets are independent of compiler packing.
struct CorridorPacketState {
    std::array<std::uint8_t, 32> wire{};
    enum Offset { source = 16, version = 18, epoch = 22, token = 24, hops = 26,
                  cursor, flags, repairs, queue_code, bottleneck };
    enum Flag { probe = 1, saturated = 2, repaired = 4, replied = 8 };
    void put(unsigned offset, unsigned value, unsigned width = 2);
    unsigned get(unsigned offset, unsigned width = 2) const;
    Direction direction(unsigned hop) const;
    void set_direction(unsigned hop, Direction d);
    void install(const Topology&, const CorridorPath&, unsigned start = 0);
    CorridorPath reconstruct(const Topology&, unsigned count) const;
    void mark_wait(Time seconds, double quantum_s = 0.0001);
};
static_assert(sizeof(CorridorPacketState) == 32);

struct CorridorFeedback {
    // Reverse directions occupy the first 16 bytes. The other fields are
    // decoded simulator metadata. Exactly 48 bytes are serialized on each hop.
    static constexpr Bits bits = 384;
    CorridorPacketState header;
    unsigned sequence;
    Time sent, generated;
    static CorridorFeedback reply(const Topology&, const CorridorPacketState&, Time now, Time epoch_s = 0.05);
};

struct CorridorEstimate {
    double seconds = .002;
    bool missing = true;
};

struct CorridorFeedbackCache {
    unsigned sequence = 0;
    Time sampled = -infinity, received = -infinity;
    double maximum = 0, ewma = 0, slope = 0, bottleneck_fraction = 0;
    bool repaired = false;
    bool accept(const CorridorFeedback&, Time now, double quantum_s = 0.0001, Time ttl_s = 0.5);
    CorridorEstimate estimate(Time now) const;
};

} // namespace leo_core
