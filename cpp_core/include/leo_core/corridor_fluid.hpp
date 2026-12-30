#pragma once

#include "leo_core/corridor_forwarding.hpp"
#include "leo_core/corridor_observation.hpp"
#include "leo_core/geometry.hpp"
#include "leo_core/routing.hpp"
#include "leo_core/types.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace leo_core {

struct CorridorFluidSummary {
    bool operator==(const CorridorFluidSummary&) const = default;
    double steady_delivery_rate{};
    double mean_delay_s{};
    double p99_delay_s{};
    double tail1pct_mean_delay_s{};
    double censored_cvar1_s{};
    double reordering_rate{};
    double mean_hops{};
    std::uint64_t steady_emitted_packets{};
    std::uint64_t steady_delivered_packets{};
    std::uint64_t steady_isl_queue_drops{};
    std::uint64_t steady_repair_drops{};
    std::uint64_t steady_access_drops{};
    std::uint64_t steady_in_system_packets{};
    std::uint64_t corridor_repairs{};
    std::uint64_t corridor_switches{};
    std::uint64_t corridor_shaped_drops{};
    std::uint64_t corridor_feedback_received{};
    std::uint64_t corridor_feedback_timeouts{};
    std::uint64_t conservation_residual{};
};

class CorridorFluidSim {
public:
    CorridorFluidSim(SimConfig config,
                     std::span<const GroundPoint> cells,
                     std::span<const PacketArrival> trace,
                     std::span<const OutageEvent> outages,
                     std::optional<EphemerisTable> ephemeris = std::nullopt,
                     std::optional<Topology> topology = std::nullopt,
                     std::shared_ptr<const CorridorConfig> corridor = {},
                     double step_ms = 1.0);
    ~CorridorFluidSim();
    CorridorFluidSim(CorridorFluidSim&&) noexcept;
    CorridorFluidSim& operator=(CorridorFluidSim&&) noexcept;
    CorridorFluidSim(const CorridorFluidSim&) = delete;
    CorridorFluidSim& operator=(const CorridorFluidSim&) = delete;

    void run_until(Time t);
    [[nodiscard]] CorridorEpochBatch run_until_corridor_epoch(bool include_critic = false);
    void install_corridor_actions(std::uint64_t epoch, std::span<const CorridorSelection> actions);
    [[nodiscard]] bool done() const noexcept;
    [[nodiscard]] Time now() const noexcept;
    [[nodiscard]] CorridorFluidSummary finalize();

    // Stage 1B v2 (PR #115): isolated branch replay & training-only cohort/edge attribution.
    [[nodiscard]] CorridorFluidSim clone(bool keep_attribution = false) const;
    void enable_attribution();
    [[nodiscard]] FluidAttributionChunk take_attribution();
    [[nodiscard]] FluidReconciliation reconciliation() const;

private:
    class Impl;
    explicit CorridorFluidSim(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

} // namespace leo_core
