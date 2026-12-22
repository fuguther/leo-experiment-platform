#include "leo_core/event_queue.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef LEO_QUEUE_ONLY
#include <span>
#else
#include "leo_core/dead_end.hpp"
#include "leo_core/control_cache.hpp"
#include "leo_core/kernel.hpp"
#include "leo_core/edge_diagnostics.hpp"
#include "leo_core/routing.hpp"

#include <algorithm>
#include <array>
#include <optional>
#endif

namespace {

template<class Exception, class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

leo_core::Packet make_packet(double emit_time, std::int64_t bits) {
    leo_core::Packet packet{};
    packet.arrival.emit_time_s = emit_time;
    packet.arrival.src_cell = leo_core::CellId{0};
    packet.arrival.dst_cell = leo_core::CellId{1};
    packet.arrival.bits = bits;
    packet.arrival.flow_id = leo_core::FlowId{0};
    return packet;
}

void test_merged_arrivals() {
    using namespace leo_core;
    std::vector<PacketArrival> trace;
    std::vector<std::uint32_t> ids;
    for (std::uint32_t i = 0; i < 4096; ++i) {
        trace.push_back(make_packet((i / 8) * 0.125, 100).arrival);
        ids.push_back(i ^ 1U);  // Ties preserve the supplied order, not index order.
    }
    EventQueue heap(4098), merged(4098);
    Event before{0, 0, 1, 0, 0, EventKind::advertise};
    heap.push(before);
    merged.push(before);
    for (const auto id : ids) {
        heap.push({trace[id].emit_time_s, 0, id, 0, 0, EventKind::arrival});
    }
    merged.push_arrivals(trace, ids);
    heap.push(before);
    merged.push(before);
    expect_throw<std::length_error>([&] { merged.push(before); }, "missing logical capacity");
    while (!heap.empty()) {
        require(heap.size() == merged.size() && heap.peek().seq_id == merged.peek().seq_id,
                "merged queue size or peek mismatch");
        const Event a = heap.pop();
        const Event b = merged.pop();
        require(a.time_s == b.time_s && a.seq_id == b.seq_id && a.kind == b.kind &&
                a.resource == b.resource && a.packet == b.packet && a.generation == b.generation,
                "arrival stream changed event order");
        if (a.kind == EventKind::arrival && a.resource % 3 == 0) {
            Event next{a.time_s + (a.resource % 2) * 0.0625, 0, 7, 8, 9, EventKind::retry};
            heap.push(next);
            merged.push(next);
        }
    }
    require(merged.empty() && merged.peak_size() == heap.peak_size(), "merged peak mismatch");

    PacketPool pool(10000);
    expect_throw<std::logic_error>([&] { (void)pool.get(PacketId{9000}); }, "unused ID");
    const auto first = pool.acquire(make_packet(0, 100));
    const auto* stable = &pool.get(first);
    for (std::uint32_t i = 1; i < 4097; ++i) {
        require(pool.acquire(make_packet(0, 100)).value == i, "new slot order");
    }
    pool.release(PacketId{1024});
    pool.release(PacketId{17});
    for (auto id : {17U, 1024U, 4097U}) {
        require(pool.acquire(make_packet(0, 100)).value == id, "recycle order");
    }
    require(pool.capacity() == 10000 && pool.live() == 4098 && &pool.get(first) == stable,
            "packet slot growth changed capacity, count or references");
}

void test_event_queue_order_and_reuse() {
    using namespace leo_core;
    EventQueue queue(6);
    Event first{};
    first.time_s = 1.0;
    first.resource = 11;
    first.kind = EventKind::arrival;
    Event second{};
    second.time_s = 1.0;
    second.resource = 22;
    second.kind = EventKind::service_end;
    Event later{};
    later.time_s = 2.0;
    later.resource = 33;
    later.kind = EventKind::retry;
    queue.push(first);
    queue.push(second);
    queue.push(later);
    require(queue.size() == 3, "event queue accepted size mismatch");

    const Event popped_first = queue.pop();
    const Event popped_second = queue.pop();
    require(popped_first.resource == 11 && popped_first.seq_id < popped_second.seq_id,
            "equal-time events did not preserve insertion order");
    require(queue.peek().resource == 33, "event queue did not retain the later event");
    (void)queue.pop();
    require(queue.peak_size() == 3 && queue.empty(), "event high-water mark was not retained");

    Event stale{};
    stale.time_s = 1.5;
    stale.kind = EventKind::arrival;
    expect_throw<std::logic_error>(
        [&] { queue.push(stale); },
        "event queue accepted a time earlier than the last pop");

    Event infinite{};
    infinite.time_s = std::numeric_limits<double>::infinity();
    infinite.kind = EventKind::arrival;
    expect_throw<std::invalid_argument>(
        [&] { queue.push(infinite); },
        "event queue accepted a non-finite time");

    PacketPool pool(2);
    const PacketId original = pool.acquire(make_packet(0.0, 100));
    require(original.value == 0 && pool.live() == 1, "packet pool first acquisition mismatch");
    pool.release(original);
    require(pool.live() == 0, "packet pool release did not decrement live count");
    expect_throw<std::logic_error>(
        [&] { (void)pool.get(original); },
        "packet pool returned a released packet");

    const PacketId reused = pool.acquire(make_packet(1.0, 200));
    require(reused.value == 0, "packet pool did not reuse slot zero");
    require(pool.get(reused).arrival.bits == 200, "reused packet retained stale contents");
    const PacketId second_live = pool.acquire(make_packet(2.0, 300));
    expect_throw<std::length_error>(
        [&] { (void)pool.acquire(make_packet(3.0, 400)); },
        "packet pool exceeded capacity");
    pool.release(reused);
    pool.release(second_live);
}

#ifdef LEO_QUEUE_ONLY

} // namespace


int main() {
    try {
        test_merged_arrivals();
        test_event_queue_order_and_reuse();
        std::cout << "event_queue_smoke=pass packets=3 reuse_slot=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "event_queue_smoke=fail: " << error.what() << '\n';
        return 1;
    }
}

#else

using namespace leo_core;

SimConfig make_config() {
    SimConfig config;
    config.orbit.satellites = 6;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000;
    config.orbit.max_isl_inter_km = 20'000;
    config.links[0].constant_bps = 400'000;
    config.links[1].constant_bps = 400'000;
    config.links[2].constant_bps = 400'000;
    config.links[0].buffer_bits = 240'000;
    config.links[1].buffer_bits = 240'000;
    config.links[2].buffer_bits = 240'000;
    config.control.interval_s = 0.05;
    config.control.ttl_s = 0.2;
    config.control.packet_bits = 1600;
    config.control.vis_k = 2;
    config.duration_s = 0.55;
    config.max_pending_events = 100'000;
    config.max_processed_events = 1'000'000;
    config.packet_pool_capacity = 64;
    return config;
}

struct Fixture {
    std::vector<GroundPoint> cells{{0.0, 0.0}, {20.0, 20.0}};
    std::vector<PacketArrival> trace;
    std::vector<OutageEvent> outages;
    SimConfig config = make_config();
};

Fixture make_fixture(bool with_outages) {
    Fixture fixture;
    for (std::uint32_t i = 0; i < 24; ++i) {
        fixture.trace.push_back(PacketArrival{
            static_cast<Time>(i) * 0.01,
            CellId{0},
            CellId{1},
            12'000,
            FlowId{i % 2U}});
    }
    if (with_outages) {
        fixture.outages.push_back(OutageEvent{
            OutageKind::node, 0, 0.02, 0.16, 0.5});
        fixture.outages.push_back(OutageEvent{
            OutageKind::isl, 1, 0.04, 0.18, 0.0});
        fixture.outages.push_back(OutageEvent{
            OutageKind::gsl, 0, 0.06, 0.14, 0.5});
    }
    return fixture;
}

RunSummary run_fixture(const Fixture& fixture, LearningConfig learning = {}) {
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop, learning);
    kernel.run_until(fixture.config.duration_s);
    return kernel.finalize();
}

std::vector<float> constant_output_weights(const ModelConfig& model,
                                           const QValues& output) {
    std::vector<float> weights(weights_per_agent(model), 0.0F);
    require(weights.size() >= output.size(),
            "constant-output model is smaller than its action head");
    std::copy(output.begin(), output.end(), weights.end() - output.size());
    return weights;
}

struct ReplayRun {
    std::vector<float> costs;
    std::vector<float> rewards;
    std::vector<std::uint8_t> actions;
    RunSummary summary{};
};

ReplayRun run_replay_trace(RoutingKind routing, PolicyMode policy_mode,
                           std::uint64_t seed, Time cost_norm_s,
                           float residual_beta) {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 0.40;
    fixture.config.seed = seed;
    fixture.trace.resize(12);
    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.observation = ObservationKind::flat_mean;
    training.model.scope = AgentScope::shared;
    training.model.hidden1 = 2;
    training.model.hidden2 = 2;
    training.model.policy_mode = policy_mode;
    training.batch_size = 1;
    training.train_every = 1;
    training.replay_capacity_per_agent = 64;
    training.cost_norm_s = cost_norm_s;
    training.residual_beta = residual_beta;

    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  routing, training);
    const std::vector<float> weights = constant_output_weights(
        training.model, QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F});
    kernel.sync_weights(weights);

    ReplayRun run;
    run.rewards.reserve(fixture.trace.size());
    run.costs.reserve(fixture.trace.size());
    run.actions.reserve(fixture.trace.size());
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            continue;
        }
        require(ready.size() == 1 && ready.front().value == 0,
                "shared M3 policy returned an unexpected replay agent");
        const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
        require(batch.costs.size() == batch.rewards.size() &&
                    batch.costs.size() == batch.count,
                "replay costs must have the reward dimensionality");
        run.rewards.insert(run.rewards.end(), batch.rewards.begin(), batch.rewards.end());
        run.costs.insert(run.costs.end(), batch.costs.begin(), batch.costs.end());
        run.actions.insert(run.actions.end(), batch.actions.begin(), batch.actions.end());
    }
    run.summary = kernel.finalize();
    return run;
}

void require_same_replay(const ReplayRun& lhs, const ReplayRun& rhs) {
    require(lhs.costs.size() == rhs.costs.size() &&
                lhs.rewards.size() == rhs.rewards.size() &&
                lhs.actions.size() == rhs.actions.size(),
            "same-seed replay dimensions diverged");
    require(lhs.costs == rhs.costs && lhs.rewards == rhs.rewards &&
                lhs.actions == rhs.actions,
            "same-seed replay contents diverged");
}

void require_conservation(const RunSummary& summary) {
    std::uint64_t packets = 0;
    Bits bits = 0;
    for (std::size_t i = 0; i < fate_count; ++i) {
        packets += summary.ledger.packets[i];
        bits += summary.ledger.bits[i];
    }
    require(packets == summary.ledger.emitted_packets,
            "packet fate ledger does not conserve");
    require(bits == summary.ledger.emitted_bits,
            "bit fate ledger does not conserve");
    require(summary.control.max_aoi_s >= 0.0 &&
                summary.control.max_aoi_s <= 0.2,
            "control AoI exceeded configured TTL");
}

void require_same_summary(const RunSummary& lhs, const RunSummary& rhs,
                          const char* message) {
    const bool equal =
        lhs.end_s == rhs.end_s && lhs.events == rhs.events &&
        lhs.decisions == rhs.decisions && lhs.transitions == rhs.transitions &&
        lhs.training_batches == rhs.training_batches &&
        lhs.ledger.emitted_packets == rhs.ledger.emitted_packets &&
        lhs.ledger.emitted_bits == rhs.ledger.emitted_bits &&
        lhs.ledger.packets == rhs.ledger.packets &&
        lhs.ledger.bits == rhs.ledger.bits &&
        lhs.control.generated == rhs.control.generated &&
        lhs.control.transmissions == rhs.control.transmissions &&
        lhs.control.received == rhs.control.received &&
        lhs.control.expired == rhs.control.expired &&
        lhs.control.dropped == rhs.control.dropped &&
        lhs.control.accepted_cache_updates == rhs.control.accepted_cache_updates &&
        lhs.control.valid_cache_reads == rhs.control.valid_cache_reads &&
        lhs.control.max_aoi_s == rhs.control.max_aoi_s &&
        lhs.control.emitted_control_bits == rhs.control.emitted_control_bits &&
        lhs.control.control_overhead_bps == rhs.control.control_overhead_bps &&
        lhs.mean_delay_s == rhs.mean_delay_s && lhs.p95_delay_s == rhs.p95_delay_s &&
        lhs.p99_delay_s == rhs.p99_delay_s && lhs.max_delay_s == rhs.max_delay_s &&
        lhs.mean_queue_s == rhs.mean_queue_s &&
        lhs.mean_propagation_s == rhs.mean_propagation_s &&
        lhs.max_utilization == rhs.max_utilization &&
        lhs.mean_utilization == rhs.mean_utilization &&
        lhs.load_balance_jain == rhs.load_balance_jain &&
        lhs.mean_hops == rhs.mean_hops && lhs.goodput_bps == rhs.goodput_bps &&
        lhs.reordering_rate == rhs.reordering_rate &&
        lhs.head_drop_evictions == rhs.head_drop_evictions &&
        lhs.head_drop_bits == rhs.head_drop_bits &&
        lhs.flowlet_reuses == rhs.flowlet_reuses &&
        lhs.steady_delivery_rate == rhs.steady_delivery_rate &&
        lhs.filtered_delay_s == rhs.filtered_delay_s &&
        lhs.cvar_delay_s == rhs.cvar_delay_s &&
        lhs.ecn_marked_rate == rhs.ecn_marked_rate &&
        lhs.mean_proc_wait_s == rhs.mean_proc_wait_s;
    require(equal, message);
}

void test_control_cache_isolation_and_ttl() {
    LocalCache first(2, 2);
    LocalCache second(2, 2);
    const std::array<std::uint64_t, 1> cells_a{0b01ULL};
    const std::array<std::uint64_t, 1> cells_b{0b10ULL};
    Advertisement ad_a{};
    ad_a.origin = SatId{0};
    ad_a.generated_at = 1.0;
    ad_a.expires_at = 2.0;
    ad_a.serve_cells = cells_a;
    Advertisement ad_b{};
    ad_b.origin = SatId{1};
    ad_b.generated_at = 1.0;
    ad_b.expires_at = 1.5;
    ad_b.serve_cells = cells_b;

    require(!first.lookup(SatId{0}, 1.0).has_value(),
            "cache exposed an advertisement before arrival");
    require(first.receive(ad_a, 1.1, 1), "first receiver rejected fresh advertisement");
    require(second.receive(ad_b, 1.1, 1), "second receiver rejected fresh advertisement");
    require(first.lookup(SatId{0}, 1.2)->serves(CellId{0}),
            "first receiver lost its advertised cells");
    require(!first.lookup(SatId{0}, 1.2)->serves(CellId{1}),
            "first receiver leaked another receiver's cells");
    require(second.lookup(SatId{1}, 1.2)->serves(CellId{1}),
            "second receiver did not retain its own cells");
    require(!second.lookup(SatId{0}, 1.2).has_value(),
            "second receiver leaked first receiver origin");
    require(first.lookup(SatId{0}, 2.0).has_value(),
            "cache expiry boundary was not inclusive");
    require(!first.lookup(SatId{0}, std::nextafter(2.0, infinity)).has_value(),
            "cache retained an advertisement after its inclusive TTL");
}

void require_same_summary(const RunSummary& lhs, const RunSummary& rhs) {
    require(lhs.end_s == rhs.end_s && lhs.events == rhs.events &&
                lhs.decisions == rhs.decisions &&
                lhs.transitions == rhs.transitions &&
                lhs.training_batches == rhs.training_batches,
            "deterministic rerun diverged in counters");
    require(lhs.ledger.emitted_packets == rhs.ledger.emitted_packets &&
                lhs.ledger.emitted_bits == rhs.ledger.emitted_bits,
            "deterministic rerun diverged in emissions");
    require(lhs.ledger.packets == rhs.ledger.packets &&
                lhs.ledger.bits == rhs.ledger.bits,
            "deterministic rerun diverged in fate ledger");
    require(lhs.control.generated == rhs.control.generated &&
                lhs.control.received == rhs.control.received &&
                lhs.control.accepted_cache_updates ==
                    rhs.control.accepted_cache_updates &&
                lhs.control.max_aoi_s == rhs.control.max_aoi_s,
            "deterministic rerun diverged in control state");
}

void test_kernel_conservation_determinism_and_frozen() {
    const Fixture fixture = make_fixture(true);
    const RunSummary first = run_fixture(fixture);
    const RunSummary second = run_fixture(fixture);
    require_conservation(first);
    require_same_summary(first, second);
    require(first.ledger.emitted_packets == fixture.trace.size(),
            "kernel did not emit every trace row");
    require(first.ledger.emitted_bits ==
                static_cast<Bits>(fixture.trace.size() * 12'000U),
            "kernel emitted the wrong bit total");
    require(first.control.generated > 0 && first.control.received > 0 &&
                first.control.accepted_cache_updates > 0 &&
                first.control.valid_cache_reads > 0,
            "control/cache path did not complete in the smoke case");

    LearningConfig frozen;
    frozen.mode = LearningMode::frozen;
    frozen.model.scope = AgentScope::per_satellite;
    const RunSummary frozen_summary = run_fixture(fixture, frozen);
    require_conservation(frozen_summary);
    require(frozen_summary.transitions == 0 &&
                frozen_summary.training_batches == 0,
            "frozen branch wrote learning state");
}

void test_training_readiness_and_replay() {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 0.25;
    fixture.trace.resize(8);
    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.observation = ObservationKind::flat_mean;
    training.model.scope = AgentScope::shared;
    training.model.hidden1 = 4;
    training.model.hidden2 = 4;
    training.batch_size = 1;
    training.train_every = 1;
    training.replay_capacity_per_agent = 32;
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::learned, training);
    std::vector<float> weights(weights_per_agent(training.model), 0.0F);
    kernel.sync_weights(weights);
    bool saw_ready = false;
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            continue;
        }
        saw_ready = true;
        require(ready.front().value == 0,
                "shared learned policy returned a non-shared agent shard");
        const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
        require(batch.count == 1 && batch.width == observation_width(
                    ObservationKind::flat_mean),
                "replay batch shape mismatch");
        for (std::size_t row = 0; row < batch.count; ++row) {
            bool any_next = false;
            for (std::size_t action = 0; action < 5; ++action) {
                any_next = any_next ||
                          batch.next_legal[row * 5 + action] != 0;
            }
            if (batch.dones[row] == 0) {
                require(any_next,
                        "nonterminal transition stored an empty next-action mask");
            }
        }
        break;
    }
    require(saw_ready, "learned training branch never produced a readiness batch");
}

void test_two_terminal_transitions_yield_two_replay_updates() {
    SimConfig config;
    config.orbit.satellites = 6;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.2;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.05, CellId{0}, CellId{0}, 12'000, FlowId{1}}};
    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.scope = AgentScope::shared;
    training.model.hidden1 = 4;
    training.model.hidden2 = 4;
    training.batch_size = 1;
    training.train_every = 1;
    training.replay_capacity_per_agent = 8;
    Kernel kernel(config, cells, trace, {}, RoutingKind::learned, training);
    std::vector<float> weights(weights_per_agent(training.model), 0.0F);
    kernel.sync_weights(weights);

    std::size_t updates = 0;
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            break;
        }
        require(ready.size() == 1 && ready.front().value == 0,
                "shared readiness did not return one stable agent shard");
        const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
        require(batch.count == 1,
                "ready shared shard did not provide one replay transition");
        ++updates;
    }
    const RunSummary summary = kernel.finalize();
    require(summary.transitions == 2,
            "two independent terminal packets did not settle two transitions");
    require(updates == 2 && summary.training_batches == 2,
            "two settled transitions did not yield two consumed replay batches");
    require_conservation(summary);
}

void test_queue_metric_excludes_serialization_and_counts_contention() {
    SimConfig config;
    config.orbit.satellites = 3;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.02;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}};

    const std::array one{
        PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}}};
    Kernel uncontended(config, cells, one, {}, RoutingKind::shortest_hop);
    uncontended.run_until(config.duration_s);
    const RunSummary single = uncontended.finalize();
    require(single.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "uncontended metric fixture did not deliver");
    require(std::abs(single.mean_queue_s) <= 1e-15,
            "positive-rate serialization was charged to queue delay");
    require(single.mean_propagation_s > 0.0,
            "uncontended direct packet lost its propagation segment");
    const double expected_serialization =
        2.0 * 800.0 / config.links[1].constant_bps;
    require(std::abs(single.mean_delay_s - single.mean_queue_s -
                     single.mean_propagation_s - expected_serialization) <= 1e-12,
            "uncontended delay did not separate queue, propagation, and serialization");

    const std::array two{
        PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}},
        PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{1}}};
    Kernel contended(config, cells, two, {}, RoutingKind::shortest_hop);
    contended.run_until(config.duration_s);
    const RunSummary queued = contended.finalize();
    require(queued.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
            "contended metric fixture did not deliver both packets");
    const double expected_queue =
        0.5 * (800.0 / config.links[1].constant_bps);
    require(std::abs(queued.mean_queue_s - expected_queue) <= 1e-12,
            "contended queue wait does not match the known service rate");
    require(std::abs(queued.reordering_rate) <= 1e-15,
            "same-stamp same-flow-order packets were reported out of order");
    require_conservation(queued);
}

void test_paused_service_wait_is_not_serialization() {
    SimConfig config;
    config.orbit.satellites = 3;
    config.orbit.planes = 1;
    config.orbit.min_elevation_deg = 0.0;
    config.control.enabled = false;
    config.duration_s = 0.01;
    config.packet_pool_capacity = 4;
    config.max_pending_events = 10'000;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}}};
    const Time pause_start = 0.000001;
    const Time pause_end = 0.005;
    const std::array outages{
        OutageEvent{OutageKind::gsl, 0, pause_start, pause_end, 0.0}};
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "paused-service fixture did not deliver");
    require(std::abs(summary.mean_queue_s - (pause_end - pause_start)) <= 1e-12,
            "zero-rate service pause was not counted as waiting");
}

void test_stats_endpoint_rollover_preserves_utilization() {
    const auto run = [](std::size_t pending_capacity) {
        SimConfig config = make_config();
        config.control.enabled = false;
        config.duration_s = 1.0;
        config.max_pending_events = pending_capacity;
        config.max_processed_events = 10'000;
        const std::array cells{GroundPoint{0.0, 0.0}};
        const std::array trace{
            PacketArrival{0.002, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
        std::vector<OutageEvent> outages;
        for (std::uint32_t i = 0; i < 32; ++i) {
            const Time start = 0.01 + 0.03 * static_cast<Time>(i);
            outages.push_back(OutageEvent{
                OutageKind::gsl, 0, start, start + 0.005, 0.5});
        }
        Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
        kernel.run_until(config.duration_s);
        return kernel.finalize();
    };
    const RunSummary small = run(64);
    const RunSummary large = run(256);
    require(small.events > 64,
            "stats rollover fixture did not exercise enough local endpoints");
    require(small.end_s == large.end_s && small.events == large.events,
            "stats rollover changed event processing");
    require(small.ledger.packets == large.ledger.packets &&
                small.ledger.bits == large.ledger.bits,
            "stats rollover changed the fate ledger");
    require(small.mean_utilization == large.mean_utilization &&
                small.max_utilization == large.max_utilization,
            "stats rollover changed utilization accumulation");
}

void test_no_legal_next_action_holds_without_transition() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.duration_s = 0.25;
    fixture.trace.resize(1);
    fixture.outages.clear();
    for (std::uint32_t sat = 0; sat < fixture.config.orbit.satellites; ++sat) {
        for (std::uint32_t direction = 0; direction < 4; ++direction) {
            fixture.outages.push_back(OutageEvent{
                OutageKind::isl, sat * 4U + direction, 0.0,
                fixture.config.duration_s, 0.0});
        }
    }
    fixture.outages.push_back(OutageEvent{
        OutageKind::gsl, 1, 0.0, fixture.config.duration_s, 0.0});
    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.observation = ObservationKind::flat_mean;
    training.model.scope = AgentScope::shared;
    training.batch_size = 1;
    training.train_every = 1;
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop, training);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.decisions == 0 && summary.transitions == 0,
            "hold without a legal action created a decision or transition");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)] == 1,
            "held packet was not reconciled as in system at stop");
}

struct CaptureAccessState {
    std::vector<SatId> routed_from;
};

struct CaptureFlowletState {
    std::vector<std::uint64_t> flowlet_ids;
};

std::optional<Action> capture_access_plugin(const RouteView& view,
                                             ActionMask legal, void* opaque) {
    auto& state = *static_cast<CaptureAccessState*>(opaque);
    state.routed_from.push_back(view.sat);
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    for (Direction direction : directions) {
        if (legal[index(action(direction))]) {
            return action(direction);
        }
    }
    return std::nullopt;
}

std::optional<Action> capture_flowlet_plugin(const RouteView& view,
                                             ActionMask legal, void* opaque) {
    auto& state = *static_cast<CaptureFlowletState*>(opaque);
    state.flowlet_ids.push_back(view.flowlet_id);
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    for (Direction direction : directions) {
        if (legal[index(action(direction))]) {
            return action(direction);
        }
    }
    return std::nullopt;
}

SatId highest_candidate_or_throw(const Geometry& geometry,
                                 const OrbitConfig& orbit, const GroundPoint& site,
                                 Time at, std::optional<SatId> excluded = std::nullopt) {
    std::optional<SatId> best;
    double elevation = -infinity;
    for (std::uint32_t sat = 0; sat < orbit.satellites; ++sat) {
        if (excluded && excluded->value == sat) {
            continue;
        }
        const GroundLook look = geometry.ground_look(SatId{sat}, site, at);
        if (look.visible && look.elevation_deg > elevation) {
            best = SatId{sat};
            elevation = look.elevation_deg;
        }
    }
    if (!best) {
        throw std::runtime_error("fixture has no access candidate");
    }
    return *best;
}

struct RouteObservation {
    SatId peer;
    std::uint64_t events;
};

RouteObservation capture_first_route(SimConfig config,
                                     std::span<const GroundPoint> cells,
                                     Time emit_time,
                                     std::span<const OutageEvent> outages = {}) {
    CaptureAccessState capture;
    std::array trace{
        PacketArrival{emit_time, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop,
                  LearningConfig{}, capture_access_plugin, &capture);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(!capture.routed_from.empty(),
            "crossover fixture produced no post-uplink route decision");
    return RouteObservation{capture.routed_from.front(), summary.events};
}

SimConfig make_crossover_config() {
    SimConfig config;
    config.orbit.satellites = 8;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.control.enabled = false;
    config.duration_s = 5.0;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 20'000;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    return config;
}

void test_asynchronous_visible_crossover_switches_without_storm() {
    SimConfig config = make_crossover_config();
    const std::array cells{GroundPoint{0.0, 22.6},
                           GroundPoint{0.0, 22.6001}};
    Geometry geometry(config.orbit);
    const GroundLook start0 = geometry.ground_look(SatId{0}, cells[0], 0.0);
    const GroundLook start1 = geometry.ground_look(SatId{1}, cells[0], 0.0);
    const GroundLook later0 = geometry.ground_look(SatId{0}, cells[0], 3.0);
    const GroundLook later1 = geometry.ground_look(SatId{1}, cells[0], 3.0);
    require(start0.visible && start1.visible && later0.visible && later1.visible &&
                start1.elevation_deg > start0.elevation_deg &&
                later0.elevation_deg > later1.elevation_deg,
            "crossover fixture lost its visibility-only preference inversion");

    const RouteObservation observation = capture_first_route(config, cells, 3.0);
    require(observation.peer.value == 0,
            "asynchronous kernel retained incumbent sat1 after visible crossover");
    require(observation.events < 256,
            "access preference scheduling produced a reschedule storm");
}

void test_hysteresis_threshold_and_dwell_delay() {
    SimConfig config = make_crossover_config();
    const std::array cells{GroundPoint{0.0, 22.6},
                           GroundPoint{0.0, 22.6001}};
    Geometry geometry(config.orbit);
    config.access.hysteresis_deg = 0.25;
    const auto crossing = geometry.next_gsl_preference_change(
        SatId{1}, SatId{0}, cells[0], config.access.hysteresis_deg, 0.0, 5.0);
    require(crossing.has_value() && *crossing > 0.2 && *crossing < 4.5,
            "fixture did not expose a bounded hysteresis crossing");

    const RouteObservation before_threshold =
        capture_first_route(config, cells, *crossing - 0.1);
    const RouteObservation after_threshold =
        capture_first_route(config, cells, *crossing + 0.1);
    require(before_threshold.peer.value == 1,
            "hysteresis threshold switched before the strict crossing");
    require(after_threshold.peer.value == 0,
            "hysteresis threshold did not permit the qualifying challenger");

    config.access.min_dwell_s = *crossing + 0.4;
    const RouteObservation before_dwell =
        capture_first_route(config, cells, *crossing + 0.1);
    const RouteObservation after_dwell =
        capture_first_route(config, cells, *crossing + 0.5);
    require(before_dwell.peer.value == 1,
            "dwell did not delay an otherwise qualified challenger");
    require(after_dwell.peer.value == 0,
            "dwell expiry did not trigger asynchronous reconsideration");
}

void test_synchronized_access_ignores_preference_crossing() {
    SimConfig config = make_crossover_config();
    const std::array cells{GroundPoint{0.0, 22.6},
                           GroundPoint{0.0, 22.6001}};
    Geometry geometry(config.orbit);
    require(geometry.ground_look(SatId{0}, cells[0], 3.2).visible &&
                geometry.ground_look(SatId{1}, cells[0], 3.2).visible,
            "synchronized fixture lost dual visibility before the preference crossover");
    config.access.sync_handover_interval_s = 4.0;
    const RouteObservation before_tick = capture_first_route(config, cells, 3.2);
    const RouteObservation after_tick = capture_first_route(config, cells, 4.1);
    require(before_tick.peer.value == 1,
            "synchronized access switched on a preference event before its tick");
    require(after_tick.peer.value == 0,
            "synchronized access did not switch at the next tick");

    const std::array attenuation{OutageEvent{OutageKind::gsl, 0, 3.0, 3.5, 0.5}};
    const std::array incumbent_loss{OutageEvent{OutageKind::node, 1, 3.0, 3.5, 0.0}};
    require(capture_first_route(config, cells, 3.2, attenuation).peer.value == 1,
            "GSL attenuation triggered an elective switch before the sync tick");
    require(capture_first_route(config, cells, 3.2, incumbent_loss).peer.value == 0,
            "synchronized access failed to switch on a hard incumbent outage");
}

void test_dwell_expiry_switch_keeps_uplink_peer_bound() {
    SimConfig config;
    config.orbit.satellites = 12;
    config.orbit.planes = 12;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.access.min_dwell_s = 0.05;
    config.control.enabled = false;
    config.duration_s = 0.09;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 20'000;
    config.links[1].constant_bps = 1'000'000'000;
    const std::array cells{GroundPoint{0.0, 10.0}, GroundPoint{1.0, 1.0}};
    const std::array outage{
        OutageEvent{OutageKind::node, 0, 0.01, 0.02, 0.0}};
    Geometry geometry(config.orbit);
    const SatId alternate =
        highest_candidate_or_throw(geometry, config.orbit, cells[0], 0.01,
                                   SatId{0});
    require(highest_candidate_or_throw(geometry, config.orbit, cells[0], 0.02)
                    .value == 0,
            "fixture did not recover the original highest-elevation satellite");

    const auto capture_route_peer = [&](Time emit_time) {
        CaptureAccessState capture;
        const std::array trace{
            PacketArrival{emit_time, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
        Kernel kernel(config, cells, trace, outage, RoutingKind::shortest_hop,
                      LearningConfig{}, capture_access_plugin, &capture);
        kernel.run_until(config.duration_s);
        require(!capture.routed_from.empty(),
                "fixture expected a post-uplink route decision");
        return capture.routed_from.front();
    };

    const SatId before_dwell_expiry = capture_route_peer(0.059);
    const SatId after_dwell_expiry = capture_route_peer(0.061);
    require(before_dwell_expiry.value == alternate.value,
            "in-flight uplink rebound to a peer selected at arrival");
    require(after_dwell_expiry.value == 0,
            "dwell expiry did not schedule the next access handover");
}

void test_access_reattaches_after_complete_outage() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.access.handover_blackout_s = 0.05;
    fixture.cells = {GroundPoint{0.0, 0.0}};
    fixture.trace = {
        PacketArrival{0.021, CellId{0}, CellId{0}, 12'000, FlowId{0}}};
    fixture.outages.clear();
    for (std::uint32_t sat = 0; sat < fixture.config.orbit.satellites; ++sat) {
        fixture.outages.push_back(OutageEvent{
            OutageKind::node, sat, 0.01, 0.02, 0.0});
    }

    fixture.config.duration_s = 0.069;
    Kernel before_blackout_end(fixture.config, fixture.cells, fixture.trace,
                               fixture.outages, RoutingKind::shortest_hop);
    before_blackout_end.run_until(fixture.config.duration_s);
    const RunSummary blocked = before_blackout_end.finalize();
    require(blocked.decisions == 0,
            "reconnected access ignored the post-loss handover blackout");
    require(blocked.ledger.packets[
                static_cast<std::size_t>(Fate::in_system_at_stop)] == 1,
            "blackout packet was not retained in system");

    fixture.config.duration_s = 0.2;
    Kernel after_blackout_end(fixture.config, fixture.cells, fixture.trace,
                              fixture.outages, RoutingKind::shortest_hop);
    after_blackout_end.run_until(fixture.config.duration_s);
    const RunSummary recovered = after_blackout_end.finalize();
    require(recovered.decisions > 0,
            "access did not reattach after candidates returned");
    require_conservation(recovered);
}

void test_expired_control_events_do_not_access_the_data_pool() {
    SimConfig config = make_config();
    config.duration_s = 0.055;
    config.control.interval_s = 0.01;
    config.control.ttl_s = 0.005;
    config.control.packet_bits = 800;
    config.control.vis_k = 1;
    config.packet_pool_capacity = 1;
    const std::array cells{GroundPoint{0.0, 0.0}};

    Kernel kernel(config, cells, {}, {}, RoutingKind::shortest_hop, LearningConfig{});
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.control.generated == 36, "missing periodic control waves");
    require(summary.control.transmissions > 1 && summary.control.expired > 1,
            "multiple in-flight controls must expire beyond the data pool capacity");
    require(summary.control.received == 0 && summary.control.accepted_cache_updates == 0,
            "expired in-flight control reached a local cache");
    require(summary.ledger.emitted_packets == 0 && summary.ledger.emitted_bits == 0,
            "stale control events changed the data ledger");
}

void test_control_queue_rejections_recycle_generation_slots() {
    SimConfig config = make_config();
    config.duration_s = 0.18;
    config.control.interval_s = 0.01;
    config.control.ttl_s = 0.02;
    config.control.vis_k = 1;
    config.links[0].buffer_bits = config.control.packet_bits - 1;
    const std::array cells{GroundPoint{0.0, 0.0}};

    Kernel kernel(config, cells, {}, {}, RoutingKind::shortest_hop);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.control.generated == 19U * config.orbit.satellites,
            "rejected control tasks prevented later advertisements");
    require(summary.control.dropped == 2U * summary.control.generated,
            "control queue rejection was not accounted for per link");
    require(summary.control.transmissions == 0 && summary.control.expired == 0,
            "rejected control tasks occupied service or expiry");
    require_conservation(summary);
}

void test_control_tree_capacity_for_external_topology() {
    // A reciprocal degree-four tree has 16 peers within two hops of its root.
    // The corresponding toroidal Manhattan bound is only 12.
    SimConfig config = make_config();
    config.orbit.satellites = 17;
    config.duration_s = 0.10;
    config.control.interval_s = 0.20;
    config.control.vis_k = 2;
    const std::array cells{GroundPoint{0.0, 0.0}};
    std::vector<Neighbors> adjacency(config.orbit.satellites);
    for (Direction direction : directions) {
        const std::uint32_t branch = 1U + index(direction);
        const Direction parent = opposite(direction);
        adjacency[0][index(direction)] = SatId{branch};
        adjacency[branch][index(parent)] = SatId{0};
        std::uint32_t leaf = 5U + 3U * index(direction);
        for (Direction child_direction : directions) {
            if (child_direction != parent) {
                adjacency[branch][index(child_direction)] = SatId{leaf};
                adjacency[leaf++][index(opposite(child_direction))] = SatId{branch};
            }
        }
    }
    EphemerisTable ephemeris{config.duration_s, 2, config.orbit.satellites, {}};
    for (std::uint32_t step = 0; step < ephemeris.steps; ++step) {
        for (std::uint32_t sat = 0; sat < ephemeris.satellites; ++sat) {
            ephemeris.ecef_km.push_back(Vec3{6921.0, 2.0 * sat, 0.0});
        }
    }
    Kernel kernel(config, cells, {}, {}, RoutingKind::shortest_hop,
                  {}, nullptr, nullptr, std::move(ephemeris),
                  Topology(std::move(adjacency)));
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    constexpr std::uint64_t expected = 16U + 4U * 7U + 12U * 4U;
    require(summary.control.generated == config.orbit.satellites,
            "external topology did not generate one wave");
    require(summary.control.received == expected &&
                summary.control.accepted_cache_updates == expected,
            "control trees overlapped between external-topology generations");
    require_conservation(summary);
}

void test_shared_gateway_serializes_distinct_downlinks() {
    SimConfig config = make_config();
    config.orbit.satellites = 2;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 10.0;
    config.control.enabled = false;
    config.duration_s = 2.1;
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.01, CellId{0}, CellId{0}, 1'000, FlowId{0}},
        PacketArrival{0.02, CellId{1}, CellId{1}, 1'000, FlowId{1}},
        PacketArrival{0.03, CellId{0}, CellId{0}, 1'000, FlowId{0}},
        PacketArrival{0.04, CellId{1}, CellId{1}, 1'000, FlowId{1}},
    };
    Kernel independent(config, cells, trace, {}, RoutingKind::shortest_hop);
    independent.run_until(config.duration_s);
    require(independent.finalize().ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 4,
            "each cell must have an uncongested physical downlink");

    LinkConfig gateway_link;
    gateway_link.constant_bps = 1'000.0;
    gateway_link.buffer_bits = 1'000;
    config.access.shared_gateway = SharedGatewayConfig{{0, 1}, gateway_link};
    Kernel coupled(config, cells, trace, {}, RoutingKind::shortest_hop);
    const std::array probed{FlowId{0}, FlowId{1}};
    coupled.set_probe_flows(probed);
    coupled.run_until(config.duration_s);
    const RunSummary summary = coupled.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
            "the shared gateway did not serialize both cells");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::access_queue_full)] == 2,
            "the shared waiting buffer did not enforce aggregate capacity");
    const auto probe = coupled.probe_trace();
    require(probe[0].one_way_delay_s && probe[1].one_way_delay_s,
            "the first packet from each cell must pass");
    const double first_at = probe[0].emit_time_s + *probe[0].one_way_delay_s;
    const double second_at = probe[1].emit_time_s + *probe[1].one_way_delay_s;
    require(std::abs(second_at - first_at - 1.0) < 1e-12,
            "gateway departures are closer than one packet's serialization time");

    config.warmup_s = 0.031;
    Kernel warmed(config, cells, trace, {}, RoutingKind::shortest_hop);
    warmed.run_until(config.duration_s);
    const RunSummary steady = warmed.finalize();
    require_conservation(steady);
    require(steady.shared_gateway_queue_full == 2 &&
                steady.steady_shared_gateway_queue_full == 1 &&
                steady.steady_access_queue_drops == 1,
            "gateway loss was not attributed to the steady emission cohort");
    require(steady.first_shared_gateway_drop_s >= config.warmup_s &&
                steady.first_steady_shared_gateway_drop_s > steady.first_shared_gateway_drop_s,
            "a late drop of a pre-warmup packet was counted as a steady gateway drop");
}

void test_control_waves_respect_pending_event_bound() {
    SimConfig config;
    config.orbit.satellites = 100;
    config.orbit.planes = 10;
    config.control.enabled = true;
    config.control.interval_s = 0.01;
    config.control.ttl_s = 0.02;
    config.control.vis_k = 2;
    config.duration_s = 1.0;
    config.max_pending_events = 1'000;
    config.packet_pool_capacity = 1;
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::span<const PacketArrival> trace;
    const std::span<const OutageEvent> outages;
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
    require(kernel.now() == 0.0,
            "lazy control wave construction advanced simulation time");
}

void test_outage_inside_propagation_is_in_flight_loss() {
    SimConfig config;
    config.orbit.satellites = 3;
    config.orbit.planes = 1;
    config.control.enabled = false;
    config.duration_s = 0.01;
    config.packet_pool_capacity = 10;
    config.max_pending_events = 1'000;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array<GroundPoint, 2> cells{{{0.0, 0.0}, {0.0, 1.0}}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    const std::array outages{
        OutageEvent{OutageKind::gsl, 0, 0.0005, 0.0010, 0.0}};
    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.emitted_packets == 1,
            "in-flight outage fixture did not emit one packet");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 0,
            "packet delivered despite a hard outage wholly inside propagation");
    require(summary.ledger.packets[
                static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
            "in-flight outage was not charged to outage_loss_in_flight");
    require_conservation(summary);
}

void test_two_gsl_outages_preserve_start_and_end_boundaries() {
    SimConfig config;
    config.orbit.satellites = 3;
    config.orbit.planes = 1;
    config.control.enabled = false;
    config.duration_s = 0.012;
    config.packet_pool_capacity = 10;
    for (auto& link : config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 1.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0, CellId{1}, CellId{1}, 12'000, FlowId{1}},
        PacketArrival{0.0007, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.0007, CellId{1}, CellId{1}, 12'000, FlowId{1}},
    };
    const auto check = [&](Time offset_s, Time sync_interval_s) {
        config.access.sync_handover_interval_s = sync_interval_s;
        const std::array outages{
            OutageEvent{OutageKind::gsl, 0, 0.0005, 0.0010, 0.0},
            OutageEvent{OutageKind::gsl, 1, 0.0005 + offset_s, 0.0010 + offset_s, 0.0},
        };
        Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[
                    static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 2,
                "a GSL outage start did not cancel its in-flight uplink");
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 2,
                "a GSL outage end did not restart its queued uplink");
    };
    check(0.0, 0.0);
    check(1e-8, 0.0);
    check(0.0, 0.0005);
}

void test_same_time_physical_handover_does_not_rebind_uplink() {
    SimConfig config;
    config.orbit.satellites = 12;
    config.orbit.planes = 12;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.control.enabled = false;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 10'000;
    config.links[1].constant_bps = 100'000'000;
    const GroundPoint site{0.0, 10.0};
    Geometry geometry(config.orbit);
    const GroundLook look = geometry.ground_look(SatId{0}, site, 0.0);
    require(look.visible, "same-time handover fixture lost its initial access");
    const Bits bits = 12'000;
    const Time service_s =
        static_cast<Time>(bits) / config.links[1].constant_bps;
    const GroundLook propagation_start_look =
        geometry.ground_look(SatId{0}, site, service_s);
    const Time boundary_s =
        service_s + propagation_start_look.range_km / light_km_per_s;
    const Time outage_end_s = boundary_s + 0.0005;
    const Time duration_s = outage_end_s + 0.0005;
    config.duration_s = duration_s;
    const std::array cells{site};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, bits, FlowId{0}}};
    const std::array outages{
        OutageEvent{OutageKind::node, 0, boundary_s, outage_end_s, 0.0}};

    std::optional<SatId> alternate;
    double alternate_elevation = -infinity;
    for (std::uint32_t sat = 1; sat < config.orbit.satellites; ++sat) {
        const GroundLook candidate = geometry.ground_look(SatId{sat}, site, boundary_s);
        if (candidate.visible && candidate.elevation_deg > alternate_elevation) {
            alternate = SatId{sat};
            alternate_elevation = candidate.elevation_deg;
        }
    }
    require(alternate.has_value(),
            "physical boundary did not expose an alternate access candidate");

    Kernel kernel(config, cells, trace, outages, RoutingKind::shortest_hop);
    kernel.run_until(duration_s);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.packets[
                static_cast<std::size_t>(Fate::outage_loss_in_flight)] == 1,
            "same-time handover rebound or delivered an uplink bound to its old peer");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 0,
            "same-time handover incorrectly preserved the old-peer packet");
    require_conservation(summary);
}

void test_head_drop_ecn_and_drop_tail_stats() {
    Fixture head_drop = make_fixture(false);
    head_drop.config.control.enabled = false;
    head_drop.config.links[1].buffer_bits = 36'000;
    head_drop.config.links[1].drop_policy = DropPolicy::head_drop;
    head_drop.config.links[1].ecn_threshold_bits = 24'000;
    head_drop.config.packet_pool_capacity = 16;
    head_drop.trace.clear();
    for (std::uint32_t i = 0; i < 8; ++i) {
        head_drop.trace.push_back(PacketArrival{
            0.0, CellId{0}, CellId{1}, 12'000, FlowId{i}});
    }
    Kernel head_kernel(head_drop.config, head_drop.cells, head_drop.trace,
                       head_drop.outages, RoutingKind::shortest_hop);
    head_kernel.run_until(head_drop.config.duration_s);
    const RunSummary head_summary = head_kernel.finalize();
    require_conservation(head_summary);
    require(head_summary.head_drop_evictions == 4,
            "head-drop did not evict exactly the four queued packets");
    require(head_summary.head_drop_bits == 48'000,
            "head-drop bit accounting mismatch");
    require(head_summary.ledger.packets[
                static_cast<std::size_t>(Fate::access_queue_full)] ==
                head_summary.head_drop_evictions,
            "head-drop terminated a new packet instead of evicting queued data");
    require(std::abs(head_summary.ecn_marked_rate - 0.75) < 1e-12,
            "ECN marking rate did not count newly admitted packets");

    Fixture tail_drop = head_drop;
    tail_drop.config.links[1].drop_policy = DropPolicy::drop_tail;
    tail_drop.config.links[1].ecn_threshold_bits = 0;
    Kernel tail_kernel(tail_drop.config, tail_drop.cells, tail_drop.trace,
                       tail_drop.outages, RoutingKind::shortest_hop);
    tail_kernel.run_until(tail_drop.config.duration_s);
    const RunSummary tail_summary = tail_kernel.finalize();
    require_conservation(tail_summary);
    require(tail_summary.head_drop_evictions == 0 &&
                tail_summary.head_drop_bits == 0,
            "drop-tail reported head-drop evictions");
    require(tail_summary.ecn_marked_rate == 0.0,
            "disabled ECN produced marked packets");
    require(tail_summary.ledger.packets[
                static_cast<std::size_t>(Fate::access_queue_full)] == 4,
            "drop-tail did not reject the four excess packets");
    require(std::isinf(tail_summary.filtered_delay_s),
            "filtered delay ignored non-delivered steady packets");
    require(tail_summary.cvar_delay_s >= tail_summary.mean_delay_s,
            "CVaR did not represent the worst delivered tail");
    require(std::isnan(tail_summary.filtered_delay_served_s),
            "zero delivered packets produced a rankable served-relative filtered delay");
    SimConfig delivered_config;
    delivered_config.orbit.satellites = 1;
    delivered_config.orbit.planes = 1;
    delivered_config.control.enabled = false;
    delivered_config.duration_s = 0.02;
    delivered_config.packet_pool_capacity = 8;
    for (LinkConfig& link : delivered_config.links) {
        link.constant_bps = 100'000'000;
    }
    const std::array delivered_cells{GroundPoint{0.0, 0.0}};
    const std::array delivered_trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 800, FlowId{0}}};
    Kernel delivered_kernel(delivered_config, delivered_cells, delivered_trace, {},
                            RoutingKind::shortest_hop);
    delivered_kernel.run_until(delivered_config.duration_s);
    const RunSummary delivered = delivered_kernel.finalize();
    require(delivered.ledger.packets[static_cast<std::size_t>(Fate::delivered)] > 0,
            "nonempty delivery fixture did not deliver packets");
    require(std::isfinite(delivered.filtered_delay_served_s),
            "served-relative filtered delay must stay finite for a nonempty delivery cohort");
    require(delivered.filtered_delay_served_s >= 0.0,
            "served-relative filtered delay must be a real duration");
    require(delivered.filtered_delay_served_s <= delivered.max_delay_s,
            "served-relative filtered delay cannot exceed the worst delivered delay");

    Fixture no_delivery = make_fixture(false);
    no_delivery.config.duration_s = 0.05;
    no_delivery.config.control.enabled = false;
    no_delivery.trace.resize(1);
    Kernel no_delivery_kernel(no_delivery.config, no_delivery.cells, no_delivery.trace,
                              no_delivery.outages, RoutingKind::shortest_hop);
    no_delivery_kernel.run_until(no_delivery.config.duration_s);
    const RunSummary no_delivery_summary = no_delivery_kernel.finalize();
    require(no_delivery_summary.steady_emitted_packets > 0 &&
                no_delivery_summary.ledger.packets[
                    static_cast<std::size_t>(Fate::delivered)] == 0,
            "zero-delivery fixture did not emit an undelivered steady packet");
    require(std::isnan(no_delivery_summary.filtered_delay_served_s),
            "zero delivered packets produced a rankable served-relative filtered delay");
}

void test_isl_drop_policies_on_forwarding_attempt() {
    Fixture fixture = make_fixture(false);
    fixture.config.orbit.satellites = 16;
    fixture.config.orbit.min_elevation_deg = 20.0;
    fixture.config.orbit.geometry_loss = true;
    fixture.config.control.enabled = false;
    fixture.config.routing_params.attempt_isl_admission = true;
    fixture.config.links[0].buffer_bits = 24'000;
    fixture.config.links[1].constant_bps = 120'000'000;
    fixture.config.links[2].constant_bps = 120'000'000;
    const Geometry geometry{fixture.config.orbit};
    fixture.cells = {geometry.subpoint(SatId{0}, 0.0),
                     geometry.subpoint(SatId{1}, 0.0)};
    fixture.trace.clear();
    for (std::uint32_t flow = 0; flow < 8; ++flow) {
        fixture.trace.push_back(PacketArrival{0.0, CellId{0}, CellId{1},
                                              12'000, FlowId{flow}});
    }

    const std::size_t isl_drop = static_cast<std::size_t>(Fate::isl_queue_full);
    const std::size_t delivered = static_cast<std::size_t>(Fate::delivered);
    const RunSummary tail = run_fixture(fixture);
    require_conservation(tail);
    require(tail.ledger.packets[isl_drop] == 5 &&
                tail.ledger.bits[isl_drop] == 60'000 &&
                tail.ledger.packets[delivered] == 3 &&
                tail.isl_head_drop_evictions == 0,
            "drop-tail did not reject the excess packets at the selected ISL");
    require(tail.steady_isl_queue_drops == 5 && tail.steady_access_queue_drops == 0 &&
                tail.steady_max_isl_utilization == tail.max_isl_utilization &&
                std::isfinite(tail.first_steady_isl_queue_drop_s) &&
                tail.first_steady_isl_queue_drop_s == tail.first_isl_queue_drop_s,
            "zero warmup must include all ISL queue drops and transmissions");

    Fixture warmup_only = fixture;
    warmup_only.config.warmup_s = 0.001;
    const RunSummary warmed = run_fixture(warmup_only);
    require_conservation(warmed);
    require(warmed.ledger.packets[isl_drop] == 5 && warmed.steady_isl_queue_drops == 0 &&
                std::isnan(warmed.first_steady_isl_queue_drop_s),
            "losses of pre-warmup emissions entered the steady cohort");

    LearningConfig learning;
    learning.mode = LearningMode::frozen;
    learning.model.scope = AgentScope::shared;
    learning.model.hidden1 = 2;
    learning.model.hidden2 = 2;
    QValues scores{};
    scores[index(Action::deliver)] = 20.0F;
    const Topology topology{fixture.config.orbit};
    for (Direction direction : directions) {
        if (topology.neighbors(SatId{0})[index(direction)] == SatId{1}) {
            scores[index(action(direction))] = 10.0F;
        }
    }
    const auto run_learned = [&](bool attempt) {
        SimConfig config = fixture.config;
        config.routing_params.attempt_isl_admission = attempt;
        Kernel kernel(config, fixture.cells, fixture.trace, fixture.outages,
                      RoutingKind::learned, learning);
        kernel.sync_weights(constant_output_weights(learning.model, scores));
        kernel.run_until(config.duration_s);
        return kernel.finalize();
    };
    const RunSummary masked = run_learned(false);
    const RunSummary attempted = run_learned(true);
    require_conservation(masked);
    require_conservation(attempted);
    require(masked.ledger.packets[isl_drop] == 0 && attempted.ledger.packets[isl_drop] == 5,
            "frozen inference ignored the explicit ISL admission policy");

    fixture.config.links[0].drop_policy = DropPolicy::head_drop;
    fixture.config.links[0].ecn_threshold_bits = 24'000;
    const RunSummary head = run_fixture(fixture);
    require_conservation(head);
    require(head.ledger.packets[isl_drop] == 5 &&
                head.ledger.bits[isl_drop] == 60'000 &&
                head.ledger.packets[delivered] == 3 &&
                head.isl_head_drop_evictions == 5 &&
                head.ecn_marked_rate > 0.0,
            "head-drop did not evict at the selected ISL and mark ECN");
}

void test_flowlet_reuse_and_serial_decision_wait() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.duration_s = 2.0;
    fixture.config.packet_pool_capacity = 64;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
    }
    fixture.trace.clear();
    for (std::uint32_t i = 0; i < 16; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.05, CellId{0}, CellId{1}, 12'000, FlowId{7}});
    }

    Fixture packet = fixture;
    packet.config.granularity = DecisionGranularity::packet;
    const RunSummary packet_summary = run_fixture(packet);

    Fixture flowlet = fixture;
    flowlet.config.granularity = DecisionGranularity::flowlet;
    flowlet.config.flowlet_gap_s = 10.0;
    const RunSummary flowlet_summary = run_fixture(flowlet);
    require_conservation(flowlet_summary);
    require(flowlet_summary.flowlet_reuses > 0,
            "flowlet mode never reused a cached action");
    require(flowlet_summary.decisions < packet_summary.decisions,
            "flowlet mode did not reduce routing decisions");

    Fixture packet_proc = packet;
    packet_proc.config.proc_delay_s = 0.001;
    const RunSummary packet_proc_summary = run_fixture(packet_proc);

    Fixture flowlet_proc = flowlet;
    flowlet_proc.config.proc_delay_s = 0.001;
    const RunSummary flowlet_proc_summary = run_fixture(flowlet_proc);
    require(packet_proc_summary.mean_proc_wait_s > 0.0,
            "serial decision path did not account processing wait");
    require(flowlet_proc_summary.mean_proc_wait_s <
                packet_proc_summary.mean_proc_wait_s,
            "flowlet reuse did not reduce serial decision waiting");
    require(flowlet_proc_summary.flowlet_reuses > 0,
            "serial decision path disabled flowlet reuse");
}

void test_flowlet_id_changes_only_when_segment_changes() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.duration_s = 2.0;
    fixture.config.packet_pool_capacity = 64;
    fixture.config.proc_delay_s = 0.001;
    fixture.config.granularity = DecisionGranularity::flowlet;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
    }
    fixture.trace.clear();
    for (std::uint32_t i = 0; i < 8; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.05, CellId{0}, CellId{1}, 12'000, FlowId{7}});
    }
    for (std::uint32_t i = 0; i < 8; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.50, CellId{0}, CellId{1}, 12'000, FlowId{7}});
    }
    CaptureFlowletState capture;
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop, LearningConfig{},
                  capture_flowlet_plugin, &capture);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.flowlet_reuses > 0,
            "flowlet sequence probe did not exercise reuse");
    require(!capture.flowlet_ids.empty(),
            "flowlet sequence probe captured no routed decision");
    std::vector<std::uint64_t> unique_ids;
    for (std::uint64_t id : capture.flowlet_ids) {
        if (std::find(unique_ids.begin(), unique_ids.end(), id) ==
            unique_ids.end()) {
            unique_ids.push_back(id);
        }
    }
    require(unique_ids.size() == 2,
            "flowlet_id did not advance once per flowlet segment");
}

void test_flowlet_gap_survives_serial_decision_queueing() {
    // Two packets arrive 5 ms apart -- inside the 20 ms flowlet gap -- but the
    // serial decision queue holds the first one for far longer than the gap.
    // The gap must be judged on physical arrival, so both share one flowlet.
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.duration_s = 2.0;
    fixture.config.packet_pool_capacity = 64;
    fixture.config.granularity = DecisionGranularity::flowlet;
    fixture.config.flowlet_gap_s = 0.020;
    fixture.config.proc_delay_s = 0.025;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
    }
    fixture.trace.clear();
    fixture.trace.push_back(PacketArrival{
        0.050, CellId{0}, CellId{1}, 12'000, FlowId{7}});
    fixture.trace.push_back(PacketArrival{
        0.055, CellId{0}, CellId{1}, 12'000, FlowId{7}});

    const auto check_segments = [](const Fixture& test, std::size_t expected) {
        CaptureFlowletState capture;
        Kernel kernel(test.config, test.cells, test.trace, test.outages,
                      RoutingKind::shortest_hop, LearningConfig{},
                      capture_flowlet_plugin, &capture);
        kernel.run_until(test.config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.mean_proc_wait_s > 0.020 && summary.flowlet_reuses > 0,
                "serial flowlet probe did not exercise delayed reuse");
        std::vector<std::uint64_t> unique_ids;
        for (std::uint64_t id : capture.flowlet_ids) {
            if (std::find(unique_ids.begin(), unique_ids.end(), id) == unique_ids.end()) {
                unique_ids.push_back(id);
            }
        }
        require(unique_ids.size() == expected,
                "queueing delay changed the number of physical flowlet segments");
    };
    check_segments(fixture, 1);

    // The second burst waits behind the first burst's decision. When the
    // second packet opens a new flowlet its original arrival must survive a
    // second trip through the decision queue, so the third packet reuses it.
    fixture.config.proc_delay_s = 0.100;
    fixture.trace[1].emit_time_s = 0.090;
    fixture.trace.push_back(PacketArrival{
        0.095, CellId{0}, CellId{1}, 12'000, FlowId{7}});
    check_segments(fixture, 2);
}

void test_decision_done_uses_satellite_bound_not_packet_pool_bound() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.control.vis_k = 3;
    fixture.config.control.interval_s = 0.02;
    fixture.config.control.ttl_s = 0.5;
    fixture.config.duration_s = 1.5;
    fixture.config.packet_pool_capacity = 1;
    fixture.config.proc_delay_s = 0.001;
    fixture.cells = {{0.0, 0.0}, {0.0, 180.0}};
    fixture.config.orbit.inclination_deg = 0.0;
    fixture.config.orbit.geometry_loss = false;
    fixture.config.orbit.max_isl_intra_km = 20'000;
    fixture.config.orbit.max_isl_inter_km = 20'000;
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 480'000;
    }
    fixture.trace = {
        PacketArrival{0.2, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.decisions > 0,
            "decision_done smoke made no forwarding decision");
}

void test_accepted_control_update_wakes_held_packet() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.control.use_orbital_target_fallback = false;
    fixture.config.duration_s = 0.20;
    fixture.config.packet_pool_capacity = 8;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    fixture.trace = {
        PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
    fixture.outages.clear();
    const RunSummary summary = run_fixture(fixture);
    require_conservation(summary);
    require(summary.control.accepted_cache_updates > 0,
            "cache wakeup fixture produced no accepted updates");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "accepted control information did not unblock held routing");
}

void test_repeated_elb_misses_preserve_control_wakeup() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.control.use_orbital_target_fallback = false;
    fixture.config.control.interval_s = 0.005;
    fixture.config.duration_s = 0.20;
    fixture.config.packet_pool_capacity = 16;
    fixture.config.tie_break = TieBreak::random;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    fixture.cells.push_back(GroundPoint{90.0, 0.0});
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    fixture.trace.clear();
    for (std::uint32_t flow = 0; flow < 8; ++flow) {
        fixture.trace.push_back(PacketArrival{0.001, CellId{0}, CellId{2}, 12'000, FlowId{flow}});
    }
    fixture.trace.push_back(PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{8}});
    fixture.outages.clear();

    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages, RoutingKind::elb);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.control.accepted_cache_updates > 0 && summary.control.valid_cache_reads > 0,
            "ELB retry fixture never read accepted advertisements");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "a failed retry suppressed routing to the serving destination");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)] == 8,
            "retrying an unserved destination changed its packet fates");
}

void test_downlink_queue_vacancy_wakes_held_packet() {
    SimConfig config;
    config.orbit.satellites = 1;
    config.orbit.planes = 1;
    config.control.enabled = false;
    config.duration_s = 0.08;
    config.packet_pool_capacity = 8;
    config.links[1].constant_bps = 1'000'000'000;
    config.links[2].constant_bps = 1'000'000;
    config.links[2].buffer_bits = 12'000;
    const std::array cells{GroundPoint{0.0, 0.0}};
    const std::array trace{
        PacketArrival{0.0, CellId{0}, CellId{0}, 12'000, FlowId{0}},
        PacketArrival{0.001, CellId{0}, CellId{0}, 12'000, FlowId{1}},
        PacketArrival{0.002, CellId{0}, CellId{0}, 12'000, FlowId{2}},
    };
    Kernel kernel(config, cells, trace, {}, RoutingKind::shortest_hop);
    kernel.run_until(config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 3,
            "held packet failed to retry when its only downlink gained capacity");
    require(summary.peak_live_packets == 3,
            "packet-pool peak did not include packets waiting for routing");
}

void test_orbital_target_fallback_routes_without_control_cache() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.control.use_orbital_target_fallback = true;
    fixture.config.duration_s = 0.20;
    fixture.config.packet_pool_capacity = 8;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    fixture.trace = {
        PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{1}}};
    const RunSummary summary = run_fixture(fixture);
    require(summary.control.valid_cache_reads == 0,
            "orbital fallback was contaminated by control cache state");
    require(summary.decisions > 0,
            "orbital fallback made no routing decision");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
            "orbital fallback did not route a cache-blind packet");
}

void test_zero_cost_metrics_and_flow_cohorts() {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 1.0;
    fixture.config.warmup_s = 0.05;
    fixture.config.control.enabled = false;
    fixture.config.control.use_orbital_target_fallback = true;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_delay);
    const std::array<FlowId, 1> elephant{FlowId{0}};
    const std::array<FlowId, 1> mice{FlowId{1}};
    kernel.set_flow_classes(elephant, mice);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require(std::isfinite(summary.p50_delay_s), "p50 delay is not finite");
    require(std::isfinite(summary.proc_wait_p99_s), "proc-wait p99 is not finite");
    require(std::isfinite(summary.mean_path_stretch),
            "path stretch is not finite");
    require(std::isfinite(summary.route_churn_per_flow_s),
            "route churn is not finite");
    require(summary.rl_fallback_rate == 0.0,
            "non-hybrid routing reported an RL fallback");
    require(std::isfinite(summary.elephant_delivery_rate) &&
                std::isfinite(summary.mice_delivery_rate),
            "flow cohort rates were not populated");
    require(std::isnan(summary.tail200_delay_slope) ==
                (summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] < 200U),
            "tail200 slope availability is inconsistent with delivery count");
}

void test_orbital_anchor_is_reachable_on_the_588_satellite_constellation() {
    SimConfig config;
    config.orbit.satellites = 588;
    config.orbit.planes = 12;
    config.orbit.altitude_km = 1200.0;
    config.orbit.inclination_deg = 87.9;
    config.orbit.polar_lat_threshold_deg = 70.0;
    config.control.enabled = false;
    config.duration_s = 0.5;
    config.packet_pool_capacity = 8;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 120'000'000;
    }
    // At this snapshot New York and London's highest satellite are in
    // different orbital components. Other London downlinks are reachable.
    const std::array cells{
        GroundPoint{40.7128, -74.0060}, GroundPoint{51.5074, -0.1278}};
    const std::array trace{
        PacketArrival{0.001, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    for (RoutingKind kind : {RoutingKind::oracle, RoutingKind::shortest_delay}) {
        Kernel kernel(config, cells, trace, {}, kind);
        kernel.run_until(config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] == 1,
                "orbital fallback ignored a reachable London downlink");
    }
}

void test_hybrid_table_and_frozen_inference_path() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = false;
    fixture.config.control.use_orbital_target_fallback = true;
    fixture.config.duration_s = 1.0;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 240'000;
    }
    LearningConfig learning;
    learning.mode = LearningMode::frozen;
    learning.model.observation = ObservationKind::flat_mean;
    learning.model.scope = AgentScope::shared;
    learning.model.hidden1 = 2;
    learning.model.hidden2 = 2;
    const auto run = [&] {
        Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                      RoutingKind::hybrid_table_dql, learning);
        kernel.sync_weights(constant_output_weights(
            learning.model, QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F}));
        kernel.run_until(fixture.config.duration_s);
        return kernel.finalize();
    };
    const RunSummary summary = run();
    require(summary.rl_fallback_rate >= 0.0 && summary.rl_fallback_rate <= 1.0,
            "hybrid RL fallback rate is outside [0,1]");
    require(summary.hybrid_table_decisions > 0 && summary.decisions > 0,
            "hybrid policy table made no decisions");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] > 0,
            "hybrid policy delivered no packets");

    fixture.config.routing_params.hybrid_queue_threshold = 0.0;
    const RunSummary forced = run();
    require(forced.rl_actual_inferences > 0 &&
                forced.rl_actual_inferences <= forced.rl_fallback_attempts,
            "hybrid count omitted real inference or included non-inference decisions");
}

void test_max_hops_applies_before_flowlet_cache_hit() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.duration_s = 0.5;
    fixture.config.max_hops = 1;
    fixture.config.packet_pool_capacity = 16;
    fixture.config.granularity = DecisionGranularity::flowlet;
    fixture.config.flowlet_gap_s = 10.0;
    fixture.cells[1] = GroundPoint{30.0, 120.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
    }
    fixture.trace = {
        PacketArrival{0.10, CellId{0}, CellId{1}, 12'000, FlowId{9}},
        PacketArrival{0.11, CellId{0}, CellId{1}, 12'000, FlowId{9}}};

    Fixture packet = fixture;
    packet.config.granularity = DecisionGranularity::packet;
    const RunSummary packet_summary = run_fixture(packet);
    const RunSummary flowlet_summary = run_fixture(fixture);
    require(flowlet_summary.ledger.packets[
                static_cast<std::size_t>(Fate::hop_limit)] == 2,
            "max_hops did not terminate both packets");
    require(flowlet_summary.flowlet_reuses > 0,
            "max-hops probe did not exercise a flowlet cache hit");
    require(flowlet_summary.events == packet_summary.events,
            "flowlet cache hit forwarded beyond the max-hop hard limit");
    require(flowlet_summary.decisions < packet_summary.decisions,
            "flowlet max-hops probe did not reduce decisions");
}

void test_threshold_voi_control_and_warmup_ecn_cohort() {
    Fixture voi = make_fixture(false);
    voi.trace.clear();
    voi.config.duration_s = 0.55;
    voi.config.control.enabled = true;
    voi.config.control.trigger = ControlTrigger::threshold_voi;
    voi.config.control.interval_s = 0.05;
    voi.config.control.min_trigger_interval_s = 0.005;
    voi.config.control.max_heartbeat_s = 0.10;
    voi.config.control.ttl_s = 0.20;
    const RunSummary voi_summary = run_fixture(voi);
    require(voi_summary.control.generated > 0,
            "threshold/VoI control emitted no generation");
    require(voi_summary.control.emitted_control_bits > 0,
            "threshold/VoI control transmitted no control bits");
    require(voi_summary.control.control_overhead_bps > 0.0,
            "threshold/VoI control overhead was not computed");

    Fixture ecn = make_fixture(false);
    ecn.config.control.enabled = false;
    ecn.config.duration_s = 0.55;
    ecn.config.links[1].ecn_threshold_bits = 24'000;
    ecn.trace.clear();
    for (std::uint32_t i = 0; i < 4; ++i) {
        ecn.trace.push_back(PacketArrival{
            0.0, CellId{0}, CellId{1}, 12'000, FlowId{i}});
    }
    const RunSummary early = run_fixture(ecn);
    require(early.ecn_marked_rate > 0.0,
            "ECN did not mark the measured cohort");
    Fixture warmed = ecn;
    warmed.config.warmup_s = 0.10;
    const RunSummary steady = run_fixture(warmed);
    require_conservation(steady);
    require(steady.ecn_marked_rate == 0.0 &&
                steady.steady_delivery_rate == 0.0,
            "warmup did not exclude the pre-window ECN cohort");
}

void test_two_arrivals_exactly_at_horizon() {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 0.25;
    fixture.config.control.enabled = false;
    fixture.config.packet_pool_capacity = std::numeric_limits<std::uint32_t>::max();
    fixture.trace = {
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{0}},
        PacketArrival{0.25, CellId{0}, CellId{1}, 13'000, FlowId{1}}};
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop);
    kernel.run_until(0.25);
    const RunSummary summary = kernel.finalize();
    require(summary.ledger.emitted_packets == 2,
            "co-timed arrivals at the run bound were not both emitted");
    require(summary.ledger.emitted_bits == 25'000,
            "co-timed horizon arrivals changed the emitted bit total");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)] == 2,
            "instant-horizon arrivals should remain in system at stop");
    require(summary.steady_emitted_packets == 2 &&
                summary.steady_in_system_at_stop_packets == 2 &&
                summary.steady_in_system_at_stop_rate == 1.0 &&
                summary.steady_delivery_rate == 0.0,
            "steady censoring must remain separate from delivery");
    require_conservation(summary);
}

void test_unbounded_access_queue_and_horizon() {
    Fixture fixture = make_fixture(true);
    fixture.config.links[1].buffer_bits = 0;
    fixture.config.control.enabled = false;
    fixture.config.duration_s = fixture.trace.back().emit_time_s;
    fixture.outages.clear();
    for (std::uint32_t sat = 0; sat < fixture.config.orbit.satellites; ++sat) {
        fixture.outages.push_back(OutageEvent{
            OutageKind::node, sat, 0.0, fixture.config.duration_s, 0.0});
    }
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop);
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.control.generated == 0,
            "disabled control generated packets");
    require(summary.ledger.packets[static_cast<std::size_t>(Fate::in_system_at_stop)] > 0,
            "hard node power-off did not leave buffered packets in system at stop");
}

} // namespace

std::vector<Neighbors> diamond_topology() {
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::north)] = SatId{1};
    adjacency[0][index(Direction::south)] = SatId{2};
    adjacency[1][index(Direction::south)] = SatId{0};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[2][index(Direction::north)] = SatId{0};
    adjacency[2][index(Direction::south)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    adjacency[3][index(Direction::north)] = SatId{2};
    return adjacency;
}

Advertisement make_tie_advertisement(SatId origin, Time generated_at,
                                    Time expires_at,
                                    std::span<const std::uint64_t> serve_cells) {
    Advertisement advertisement{};
    advertisement.origin = origin;
    advertisement.generated_at = generated_at;
    advertisement.expires_at = expires_at;
    advertisement.queue_bits.fill(0);
    advertisement.delay_s.fill(infinity);
    advertisement.propagation_s.fill(infinity);
    advertisement.position_km = Vec3{0.0, 0.0, 0.0};
    advertisement.access_load = 0.0F;
    advertisement.serve_cells = serve_cells;
    return advertisement;
}

RouteView make_tie_view(const Topology& topology, const LocalCache& cache,
                        TieBreak tie_break) {
    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{0, 10'000, 0.01, true};
    }
    return RouteView{
        SatId{0}, CellId{0}, 5.0, 100, false, std::nullopt, links, topology, cache,
        FlowId{0}, 0U, tie_break, 0U,
        GroundPoint{}, GroundPoint{}, GroundPoint{}, std::nullopt,
        false, 100.0, 4.0};
}

void test_dead_end_crankback() {
    // Diamond 2 -> 0 -> 1 -> 3. At 1 the only closer satellite (3)
    // fails, while the link back to 0 remains physically available.
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    auto route = make_tie_view(topology, cache, TieBreak::flow_hash);
    route.sat = SatId{1};
    route.previous = SatId{0};
    route.destination = GroundPoint{};
    const Vec3 tip{7000, 1000, 0}, middle{7000, 2000, 0};
    const std::array<Vec3, 4> tip_peers{Vec3{7000, 0, 0}, middle, Vec3{}, Vec3{}};
    const std::array<Vec3, 4> middle_peers{tip, Vec3{7000, 3000, 0}, Vec3{}, Vec3{}};
    auto config = make_config();
    config.dead_end_crankback_ttl_s = 0.4;
    config.dead_end_crankback_capacity = 2;
    DeadEndCache feedback(4, config);
    for (auto& link : route.links) {
        link.waiting_bits = link.buffer_bits;
        link.effective_rate_bps = 1000;
    }
    require(!feedback.observe(route, tip, tip_peers), "full queues triggered crankback");
    route.links[0].available = false;
    require(feedback.observe(route, tip, tip_peers), "failed tip did not signal sender");
    const auto costs = feedback.penalties(SatId{0}, route.dst, route.now);
    require(costs[1] == 3.0F && costs[2] == 0.0F &&
            feedback.penalties(SatId{0}, CellId{1}, route.now)[1] == 0.0F,
            "feedback escaped its direction or cell");
    const ActionMask legal{false, true, true, false, false};
    const std::array<float, edge_observation_width> obs{};
    const auto base = edge_log_prior(obs, legal, 0.05F);
    const auto adjusted = edge_log_prior(obs, legal, 0.05F, costs);
    require(adjusted[1] == base[1] - 3.0F && adjusted[2] == base[2],
            "wrong dead-end log prior");

    auto upstream = make_tie_view(topology, cache, TieBreak::flow_hash);
    upstream.previous = SatId{2};
    upstream.now += 0.2;
    require(std::abs(feedback.penalties(upstream.sat, route.dst, upstream.now)[1] -
                     1.5F) < 1e-5F, "expected half-life penalty");
    require(feedback.observe(upstream, middle, middle_peers) &&
            feedback.penalties(SatId{2}, route.dst, upstream.now)[1] == 3.0F,
            "missing second reverse hop");
    upstream.now += 0.5;
    require(!feedback.observe(upstream, middle, middle_peers) &&
            feedback.penalties(SatId{2}, route.dst, upstream.now)[1] == 0.0F,
            "expired dead end still blocked progress");

    route.now = upstream.now;
    for (unsigned cell : {0U, 1U, 2U}) {
        route.dst = CellId{cell};
        if (cell == 2) (void)feedback.penalties(SatId{0}, CellId{0}, route.now);
        require(feedback.observe(route, tip, tip_peers), "LRU insertion failed");
    }
    require(feedback.penalties(SatId{0}, CellId{1}, route.now)[1] == 0.0F &&
            feedback.penalties(SatId{0}, CellId{0}, route.now)[1] > 0.0F,
            "LRU evicted recently read cell");
}

void test_random_tiebreak_selects_with_prng() {
    using namespace leo_core;
    Topology topology(diamond_topology());
    LocalCache cache(4, 64);
    const std::array<std::uint64_t, 1> serve{1ULL};
    const Advertisement advertisement =
        make_tie_advertisement(SatId{3}, 5.0, 10.0, serve);
    require(cache.receive(advertisement, 5.0, 1), "tie cache receive failed");

    RouteScratch scratch(4);
    const RouteView view = make_tie_view(topology, cache, TieBreak::random);
    const ActionMask mask = legal_actions(view);

    // Before the kernel passed &prng_, the tied-select path threw here.
    expect_throw<std::invalid_argument>([&] {
        (void)scratch.select(RoutingKind::shortest_hop, view, mask, nullptr);
    }, "random tie break must require a deterministic prng");

    std::mt19937_64 first_prng(7);
    std::mt19937_64 second_prng(7);
    const auto first =
        scratch.select(RoutingKind::shortest_hop, view, mask, nullptr, &first_prng);
    const auto second =
        scratch.select(RoutingKind::shortest_hop, view, mask, nullptr, &second_prng);
    require(first.has_value() && first == second,
            "random tie break must be reproducible for the same seed");
    require(*first == Action::north || *first == Action::south,
            "random tie break chose a non-tied direction");

    // Kernel path: the configured random policy must run end-to-end, not throw.
    Fixture fixture = make_fixture(false);
    fixture.config.tie_break = TieBreak::random;
    const RunSummary summary = run_fixture(fixture);
    require_conservation(summary);
    require(summary.ledger.emitted_packets == fixture.trace.size(),
            "random tie-break kernel path dropped the trace");
}

void test_m3_llb_static_anchor_and_zero_cache_reads() {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 0.40;
    fixture.config.control.enabled = false;
    fixture.trace.resize(12);
    Kernel first(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                 RoutingKind::llb);
    first.run_until(fixture.config.duration_s);
    const RunSummary first_summary = first.finalize();
    Kernel second(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::llb);
    second.run_until(fixture.config.duration_s);
    const RunSummary second_summary = second.finalize();
    require_conservation(first_summary);
    require_same_summary(first_summary, second_summary);
    require(first_summary.ledger.emitted_packets == fixture.trace.size(),
            "LLB kernel did not emit the full trace");
    require(first_summary.control.valid_cache_reads == 0,
            "LLB kernel read dynamic control-cache state");
}

void test_m3_replay_seed_mask_and_cost_scale() {
    ModelConfig mask_model;
    mask_model.observation = ObservationKind::flat_mean;
    mask_model.scope = AgentScope::shared;
    mask_model.hidden1 = 1;
    mask_model.hidden2 = 1;
    mask_model.policy_mode = PolicyMode::stochastic_logits;
    InferenceEngine engine(mask_model, 1);
    const std::vector<float> mask_weights = constant_output_weights(
        mask_model, QValues{0.0F, 100.0F, 100.0F, -100.0F, -100.0F});
    engine.sync(mask_weights);
    require(std::equal(mask_weights.begin(), mask_weights.end(), engine.weights().begin(),
                       engine.weights().end()),
            "synchronized inference weights were not preserved exactly");
    const std::vector<float> input(observation_width(mask_model.observation), 0.0F);
    const ActionMask mask{false, true, true, false, false};
    std::mt19937_64 mask_prng(7301);
    for (std::size_t sample = 0; sample < 512; ++sample) {
        const Action selected =
            engine.choose(SatId{0}, input, mask, mask_prng);
        require(mask[index(selected)],
                "stochastic policy selected an action outside the kernel mask");
    }
    require(std::equal(mask_weights.begin(), mask_weights.end(), engine.weights().begin(),
                       engine.weights().end()),
            "masked frozen inference mutated its synchronized weights");

    const ReplayRun first = run_replay_trace(
        RoutingKind::learned, PolicyMode::q_greedy, 41, 0.020, 0.25F);
    const ReplayRun repeat = run_replay_trace(
        RoutingKind::learned, PolicyMode::q_greedy, 41, 0.020, 0.25F);
    require_same_replay(first, repeat);
    require_conservation(first.summary);
    require(!first.costs.empty(), "training run produced no queue-cost replay rows");

    const ReplayRun stochastic_first = run_replay_trace(
        RoutingKind::primal_cvar, PolicyMode::stochastic_logits, 41, 0.020, 0.25F);
    const ReplayRun stochastic_repeat = run_replay_trace(
        RoutingKind::primal_cvar, PolicyMode::stochastic_logits, 41, 0.020, 0.25F);
    require_same_replay(stochastic_first, stochastic_repeat);
    require(!stochastic_first.actions.empty(),
            "stochastic policy produced no seeded replay actions");
    bool positive_cost = false;
    for (float cost : first.costs) {
        require(std::isfinite(cost) && cost >= 0.0F,
                "replay contains an invalid normalized queue cost");
        positive_cost = positive_cost || cost > 0.0F;
    }
    require(positive_cost, "single-hop queue-cost replay was identically zero");

    const ReplayRun scaled = run_replay_trace(
        RoutingKind::learned, PolicyMode::q_greedy, 41, 0.040, 0.25F);
    require(scaled.costs.size() == first.costs.size(),
            "cost-scale replay size diverged");
    for (std::size_t row = 0; row < first.costs.size(); ++row) {
        const double expected = static_cast<double>(first.costs[row]) * 0.5;
        require(std::abs(static_cast<double>(scaled.costs[row]) - expected) <= 1e-6,
                "queue cost was not divided by cost_norm_s");
    }
}

void test_m3_residual_and_primal_frozen_paths() {
    Fixture fixture = make_fixture(false);
    fixture.config.duration_s = 0.40;
    fixture.trace.resize(12);

    LearningConfig residual;
    residual.mode = LearningMode::frozen;
    residual.model.observation = ObservationKind::flat_mean;
    residual.model.scope = AgentScope::shared;
    residual.model.hidden1 = 2;
    residual.model.hidden2 = 2;
    residual.model.policy_mode = PolicyMode::q_greedy;
    residual.residual_beta = 0.125F;
    Kernel residual_kernel(fixture.config, fixture.cells, fixture.trace,
                           fixture.outages, RoutingKind::residual_bp, residual);
    residual_kernel.sync_weights(
        constant_output_weights(residual.model, QValues{0.5F, 0.0F, 0.0F, 0.0F, 0.0F}));
    residual_kernel.run_until(fixture.config.duration_s);
    const RunSummary residual_summary = residual_kernel.finalize();
    require_conservation(residual_summary);
    require(residual_summary.transitions == 0,
            "frozen residual_bp wrote training transitions");

    LearningConfig primal = residual;
    primal.model.policy_mode = PolicyMode::stochastic_logits;
    Kernel primal_kernel(fixture.config, fixture.cells, fixture.trace,
                         fixture.outages, RoutingKind::primal_cvar, primal);
    primal_kernel.sync_weights(
        constant_output_weights(primal.model, QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F}));
    primal_kernel.run_until(fixture.config.duration_s);
    const RunSummary primal_summary = primal_kernel.finalize();
    require_conservation(primal_summary);
    require(primal_summary.transitions == 0,
            "frozen primal_cvar wrote training transitions");

    LearningConfig primal_q_greedy = primal;
    primal_q_greedy.model.policy_mode = PolicyMode::q_greedy;
    Kernel primal_q_kernel(fixture.config, fixture.cells, fixture.trace,
                           fixture.outages, RoutingKind::primal_cvar,
                           primal_q_greedy);
    primal_q_kernel.sync_weights(
        constant_output_weights(primal_q_greedy.model,
                                QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F}));
    primal_q_kernel.run_until(fixture.config.duration_s);
    const RunSummary primal_q_summary = primal_q_kernel.finalize();
    require_conservation(primal_q_summary);
    require(primal_q_summary.transitions == 0,
            "frozen primal_cvar q_greedy wrote training transitions");

    LearningConfig wrong_residual = residual;
    wrong_residual.model.policy_mode = PolicyMode::stochastic_logits;
    expect_throw<std::invalid_argument>([&] {
        Kernel rejected(fixture.config, fixture.cells, fixture.trace,
                        fixture.outages, RoutingKind::residual_bp,
                        wrong_residual);
        (void)rejected;
    }, "residual_bp accepted a non-q_greedy frozen policy mode");

    LearningConfig wrong_primal_training = primal;
    wrong_primal_training.mode = LearningMode::train;
    wrong_primal_training.model.policy_mode = PolicyMode::q_greedy;
    expect_throw<std::invalid_argument>([&] {
        Kernel rejected(fixture.config, fixture.cells, fixture.trace,
                        fixture.outages, RoutingKind::primal_cvar,
                        wrong_primal_training);
        (void)rejected;
    }, "primal_cvar training accepted a q_greedy policy mode");
}

Fixture make_ring_control_fixture();

void test_m3_residual_epsilon_one_uses_physical_legal_and_keeps_replay() {
    Fixture fixture = make_ring_control_fixture();
    fixture.config.control.enabled = false;
    fixture.config.duration_s = 0.6;
    fixture.trace = {
        PacketArrival{0.1, CellId{0}, CellId{1}, 12'000, FlowId{0}}};

    LearningConfig training;
    training.mode = LearningMode::train;
    training.model.observation = ObservationKind::flat_mean;
    training.model.scope = AgentScope::shared;
    training.model.hidden1 = 1;
    training.model.hidden2 = 1;
    training.model.policy_mode = PolicyMode::q_greedy;
    training.batch_size = 1;
    training.train_every = 1;
    training.replay_capacity_per_agent = 16;
    training.epsilon_start = 1.0F;
    training.epsilon_end = 1.0F;
    training.epsilon_decay_s = 1.0;

    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::residual_bp, training);
    kernel.sync_weights(constant_output_weights(
        training.model, QValues{0.0F, 0.0F, 0.0F, 0.0F, 0.0F}));

    std::vector<std::uint8_t> actions;
    while (!kernel.done()) {
        const auto ready = kernel.run_until_train_ready();
        if (ready.empty()) {
            continue;
        }
        const ReplayBatch batch = kernel.sample_replay(SatId{0}, 1);
        actions.insert(actions.end(), batch.actions.begin(), batch.actions.end());
    }
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(!actions.empty() && summary.transitions > 0,
            "epsilon=1 residual training produced no replay");
    for (std::uint8_t action : actions) {
        require(action < 5U, "epsilon=1 residual replay stored an invalid action");
    }
    require(summary.decisions > 0,
            "epsilon=1 residual path incorrectly held a physically legal route");
}

Fixture make_ring_control_fixture() {
    Fixture fixture;
    fixture.cells = {{0.0, 0.0}, {0.0, 180.0}};
    fixture.trace.clear();
    for (std::uint32_t i = 0; i < 32; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.2 + 0.03 * static_cast<Time>(i), CellId{i % 2U},
            CellId{1U - i % 2U}, 12'000, FlowId{i % 2U}});
    }
    fixture.config.orbit.satellites = 6;
    fixture.config.orbit.planes = 1;
    fixture.config.orbit.inclination_deg = 0.0;
    fixture.config.orbit.geometry_loss = false;
    fixture.config.orbit.max_isl_intra_km = 20'000;
    fixture.config.orbit.max_isl_inter_km = 20'000;
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 480'000;
    }
    fixture.config.control.vis_k = 3;
    fixture.config.control.interval_s = 0.02;
    fixture.config.control.ttl_s = 0.5;
    fixture.config.duration_s = 1.5;
    fixture.config.max_hops = 8;
    fixture.config.packet_pool_capacity = 1'200;
    return fixture;
}

struct ProbeRouteState {
    std::vector<SatId> long_visits;
    std::vector<SatId> short_visits;
};

std::optional<Action> probe_reorder_plugin(const RouteView& view,
                                           ActionMask legal, void* opaque) {
    auto& state = *static_cast<ProbeRouteState*>(opaque);
    (view.packet_bits >= 20'000 ? state.long_visits : state.short_visits)
        .push_back(view.sat);
    if (legal[index(Action::deliver)]) {
        return Action::deliver;
    }
    const auto choose = [&](Direction direction) -> std::optional<Action> {
        const Action candidate = action(direction);
        return legal[index(candidate)] ? std::optional<Action>(candidate)
                                       : std::nullopt;
    };
    if (view.packet_bits >= 20'000) {
        if (view.sat.value == 0) {
            if (const auto selected = choose(Direction::south)) {
                return selected;
            }
        } else if (view.sat.value == 4) {
            if (const auto selected = choose(Direction::south)) {
                return selected;
            }
        } else if (view.sat.value == 3) {
            if (const auto selected = choose(Direction::south)) {
                return selected;
            }
        }
    } else if (view.sat.value == 0) {
        if (const auto selected = choose(Direction::north)) {
            return selected;
        }
    }
    for (Direction direction : directions) {
        if (const auto selected = choose(direction)) {
            return selected;
        }
    }
    return std::nullopt;
}

std::vector<Neighbors> probe_ring_topology() {
    std::vector<Neighbors> topology(5);
    topology[0][index(Direction::north)] = SatId{1};
    topology[0][index(Direction::south)] = SatId{4};
    topology[1][index(Direction::north)] = SatId{2};
    topology[1][index(Direction::south)] = SatId{0};
    topology[2][index(Direction::north)] = SatId{3};
    topology[2][index(Direction::south)] = SatId{1};
    topology[3][index(Direction::north)] = SatId{4};
    topology[3][index(Direction::south)] = SatId{2};
    topology[4][index(Direction::north)] = SatId{0};
    topology[4][index(Direction::south)] = SatId{3};
    return topology;
}

EphemerisTable probe_ring_ephemeris() {
    EphemerisTable table;
    table.dt_s = 0.4;
    table.steps = 4;
    table.satellites = 5;
    const std::array positions{
        Vec3{6921.0, 0.0, 0.0}, Vec3{3460.5, 5993.8, 0.0},
        Vec3{-6921.0, 0.0, 0.0}, Vec3{-3460.5, -5993.8, 0.0},
        Vec3{3460.5, -5993.8, 0.0}};
    for (std::size_t step = 0; step < table.steps; ++step) {
        table.ecef_km.insert(table.ecef_km.end(), positions.begin(), positions.end());
    }
    return table;
}

void test_probe_selection_delivery_order_and_summary_neutrality() {
    const Fixture fixture = make_ring_control_fixture();
    Kernel baseline(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                    RoutingKind::shortest_hop);
    baseline.run_until(fixture.config.duration_s);
    const RunSummary baseline_summary = baseline.finalize();
    require(baseline.probe_trace().empty(), "unselected probe trace was not empty");

    Kernel probed(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop);
    const std::array flow_ids{FlowId{0}};
    probed.set_probe_flows(flow_ids);
    expect_throw<std::logic_error>(
        [&] { (void)probed.probe_trace(); },
        "probe trace was available before finalize");
    probed.run_until(fixture.config.duration_s);
    const RunSummary probed_summary = probed.finalize();
    require_conservation(probed_summary);
    require_same_summary(baseline_summary, probed_summary,
                         "enabling probes changed the native summary");

    const std::span<const PacketProbeSample> trace = probed.probe_trace();
    require(trace.size() == 16, "probe selection emitted the wrong row count");
    for (std::size_t index = 0; index < trace.size(); ++index) {
        require(trace[index].flow_id == FlowId{0}, "probe trace changed flow identity");
        require(trace[index].flow_sequence == index,
                "probe emission order changed immutable flow sequence");
        require(trace[index].fate == Fate::delivered,
                "probe delivery sample did not record delivered fate");
        require(trace[index].one_way_delay_s.has_value(),
                "delivered probe sample has no one-way delay");
        require(*trace[index].one_way_delay_s >= 0.0,
                "delivered probe sample has a negative delay");
        if (index != 0) {
            require(trace[index - 1].emit_time_s <= trace[index].emit_time_s,
                    "probe trace is not in stable emission order");
        }
    }
}

void test_probe_validation_and_drop_censorship() {
    Fixture fixture = make_fixture(false);
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                  RoutingKind::shortest_hop);
    const std::vector<FlowId> empty;
    expect_throw<std::invalid_argument>(
        [&] { kernel.set_probe_flows(empty); },
        "empty probe selection was accepted");
    const std::array duplicate{FlowId{0}, FlowId{0}};
    expect_throw<std::invalid_argument>(
        [&] { kernel.set_probe_flows(duplicate); },
        "duplicate probe selection was accepted");
    const std::array unknown{FlowId{99}};
    expect_throw<std::out_of_range>(
        [&] { kernel.set_probe_flows(unknown); },
        "unknown probe flow was accepted");
    Fixture late_only = make_fixture(false);
    late_only.config.control.enabled = false;
    late_only.config.duration_s = 0.05;
    late_only.trace = {
        PacketArrival{0.10, CellId{0}, CellId{1}, 12'000, FlowId{7}}};
    Kernel late_kernel(late_only.config, late_only.cells, late_only.trace,
                       late_only.outages, RoutingKind::shortest_hop);
    const std::array late{FlowId{7}};
    expect_throw<std::out_of_range>(
        [&] { late_kernel.set_probe_flows(late); },
        "probe flow present only after the horizon was accepted");
    const std::array selected{FlowId{0}};
    kernel.set_probe_flows(selected);
    expect_throw<std::logic_error>(
        [&] { kernel.set_probe_flows(selected); },
        "probe selection was configured twice");
    kernel.run_until(fixture.config.duration_s);
    (void)kernel.finalize();
    expect_throw<std::logic_error>(
        [&] { kernel.set_probe_flows(selected); },
        "probe selection was accepted after event processing");

    Fixture drop = make_fixture(false);
    drop.config.control.enabled = false;
    drop.config.duration_s = 0.20;
    drop.config.links[1].buffer_bits = 1;
    drop.trace = {
        PacketArrival{0.01, CellId{0}, CellId{1}, 12'000, FlowId{0}},
        PacketArrival{0.02, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    Kernel dropped(drop.config, drop.cells, drop.trace, drop.outages,
                   RoutingKind::shortest_hop);
    dropped.set_probe_flows(selected);
    dropped.run_until(drop.config.duration_s);
    const RunSummary dropped_summary = dropped.finalize();
    require_conservation(dropped_summary);
    const auto drop_trace = dropped.probe_trace();
    require(drop_trace.size() == 2, "drop probe emitted the wrong row count");
    for (const PacketProbeSample& sample : drop_trace) {
        require(sample.fate == Fate::access_queue_full,
                "drop probe did not retain the terminal drop fate");
        require(!sample.one_way_delay_s.has_value(),
                "dropped probe fabricated a one-way delay");
        require(!sample.reordered, "dropped probe was marked reordered");
    }

    Fixture stop = make_fixture(false);
    stop.config.control.enabled = false;
    stop.config.duration_s = 0.25;
    stop.trace = {
        PacketArrival{0.25, CellId{0}, CellId{1}, 12'000, FlowId{0}},
        PacketArrival{0.25, CellId{0}, CellId{1}, 13'000, FlowId{0}}};
    Kernel stopped(stop.config, stop.cells, stop.trace, stop.outages,
                   RoutingKind::shortest_hop);
    stopped.set_probe_flows(selected);
    stopped.run_until(stop.config.duration_s);
    const RunSummary stopped_summary = stopped.finalize();
    require_conservation(stopped_summary);
    const auto stop_trace = stopped.probe_trace();
    require(stop_trace.size() == 2, "horizon probe emitted the wrong row count");
    for (const PacketProbeSample& sample : stop_trace) {
        require(sample.fate == Fate::in_system_at_stop,
                "horizon probe did not retain in-system fate");
        require(!sample.one_way_delay_s.has_value(),
                "in-system probe fabricated a one-way delay");
    }
}

void test_probe_reordering_uses_immutable_flow_sequence() {
    SimConfig config;
    config.orbit.satellites = 5;
    config.orbit.planes = 1;
    config.orbit.inclination_deg = 0.0;
    config.orbit.min_elevation_deg = 0.0;
    config.orbit.geometry_loss = false;
    config.orbit.max_isl_intra_km = 20'000.0;
    config.orbit.max_isl_inter_km = 20'000.0;
    config.control.enabled = false;
    config.duration_s = 1.0;
    config.max_hops = 8;
    config.packet_pool_capacity = 8;
    config.max_pending_events = 20'000;
    for (LinkConfig& link : config.links) {
        link.constant_bps = 10'000'000;
        link.buffer_bits = 1'200'000;
    }
    const std::array cells{GroundPoint{0.0, 0.0}, GroundPoint{0.0, 180.0}};
    const std::array trace{
        PacketArrival{0.10, CellId{0}, CellId{1}, 20'000, FlowId{0}},
        PacketArrival{0.11, CellId{0}, CellId{1}, 12'000, FlowId{0}}};
    const EphemerisTable ephemeris = probe_ring_ephemeris();
    const Topology topology(probe_ring_topology());
    ProbeRouteState baseline_state;
    ProbeRouteState probe_state;

    Kernel baseline(config, cells, trace, {}, RoutingKind::shortest_hop,
                    LearningConfig{}, probe_reorder_plugin, &baseline_state,
                    ephemeris, topology);
    baseline.run_until(config.duration_s);
    const RunSummary baseline_summary = baseline.finalize();
    Kernel probed(config, cells, trace, {}, RoutingKind::shortest_hop,
                  LearningConfig{}, probe_reorder_plugin, &probe_state,
                  ephemeris, topology);
    const std::array selected{FlowId{0}};
    probed.set_probe_flows(selected);
    probed.run_until(config.duration_s);
    const RunSummary probed_summary = probed.finalize();
    require_conservation(probed_summary);
    require_same_summary(baseline_summary, probed_summary,
                         "out-of-order probes changed the native summary");
    const auto probe = probed.probe_trace();
    require(probe.size() == 2, "out-of-order probe emitted the wrong row count");
    require(probe[0].flow_sequence == 0 && probe[1].flow_sequence == 1,
            "out-of-order probe lost immutable emission sequence");
    require(probe[0].fate == Fate::delivered && probe[1].fate == Fate::delivered,
            "out-of-order fixture failed to deliver both probes");
    require(probe[0].reordered,
            "late delivery of the earlier sequence was not marked reordered");
    require(!probe[1].reordered,
            "first delivered sequence was incorrectly marked reordered");
    require(probe[0].one_way_delay_s.has_value() &&
                probe[1].one_way_delay_s.has_value() &&
                *probe[0].one_way_delay_s > *probe[1].one_way_delay_s,
            "out-of-order fixture did not preserve the real one-way delays");
}

void test_ring_analytic_routing_integration_regression() {
    const Fixture base = make_ring_control_fixture();
    struct Arm {
        RoutingKind kind;
        DecisionGranularity granularity;
        bool control_enabled;
        bool expect_cache;
        bool expect_no_cache;
    };
    const std::array arms{
        Arm{RoutingKind::shortest_hop, DecisionGranularity::packet, true, false, false},
        Arm{RoutingKind::shortest_delay, DecisionGranularity::packet, true, true, false},
        Arm{RoutingKind::backpressure, DecisionGranularity::packet, true, false, false},
        Arm{RoutingKind::flowlet_ecmp, DecisionGranularity::flowlet, true, false, false},
        Arm{RoutingKind::composite_spf, DecisionGranularity::packet, true, true, false},
        Arm{RoutingKind::elb, DecisionGranularity::packet, true, true, false},
        Arm{RoutingKind::dbpr, DecisionGranularity::packet, true, true, false},
        Arm{RoutingKind::brace, DecisionGranularity::packet, true, true, false},
        Arm{RoutingKind::llb, DecisionGranularity::packet, false, false, true},
        Arm{RoutingKind::oracle, DecisionGranularity::packet, false, false, true},
    };
    for (const Arm& arm : arms) {
        Fixture fixture = base;
        fixture.config.granularity = arm.granularity;
        fixture.config.control.enabled = arm.control_enabled;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                      arm.kind);
        kernel.run_until(fixture.config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.emitted_packets == fixture.trace.size() &&
                    summary.ledger.emitted_bits ==
                        static_cast<Bits>(fixture.trace.size()) * 12'000,
                "ring arm emitted the wrong packet/bit total");
        require(summary.ledger.packets[static_cast<std::size_t>(Fate::delivered)] ==
                    fixture.trace.size(),
                "ring arm did not deliver 32/32");
        require(summary.decisions > 0,
                "ring arm made no forwarding decision");
        if (arm.expect_cache) {
            require(summary.control.accepted_cache_updates > 0,
                    "ring arm did not install an advertisement");
            require(summary.control.valid_cache_reads > 0,
                    "ring arm did not consume advertisement metadata");
        }
        if (arm.expect_no_cache) {
            require(summary.control.valid_cache_reads == 0,
                    "cache-free ring arm read control cache state");
        }
    }
}

void test_edge_switch_cost() {
    leo_core::LearningConfig config{};
    config.edge_switch_penalty = 0.02F;
    require(config.edge_switch_cost(0.080, 0.010) == 0.02F, "disabled detour");
    config.edge_switch_detour_weight = 0.06F;
    require(config.edge_switch_cost(0.030, 0.030) == 0.02F, "equal paths");
    require(std::abs(config.edge_switch_cost(0.030, 0.040) - 0.05F) < 1e-6F,
            "shorter path half penalty");
    require(std::abs(config.edge_switch_cost(0.080, 0.030) - 0.08F) < 1e-6F,
            "longer path capped penalty");
    config.edge_switch_detour_norm_s = 0.040;
    require(std::abs(config.edge_switch_cost(0.040, 0.020) - 0.05F) < 1e-6F,
            "custom detour scale");
}

void test_edge_diagnostic_rules() {
    using namespace leo_core;
    const Neighbors peers{SatId{0}, SatId{1}, SatId{2}, SatId{3}};
    const ActionMask legal{false, true, true, false, false};
    RecentHops recent;
    recent.push(SatId{0}, 2);
    require(recent.filter(legal, peers) == ActionMask{false, false, true, false, false},
            "trail did not suppress a revisit");
    recent.push(SatId{1}, 2);
    require(recent.filter(legal, peers) == legal, "trapped packet lost fallback");
    recent.push(SatId{3}, 2);
    require(recent.filter(legal, peers) == ActionMask{false, true, false, false, false},
            "trail did not expire oldest or enabled a masked action");
    require(recent.filter({}, peers) == ActionMask{}, "trail created an illegal port");
    require(queue_slope(50, 0.5, 200) == 0.5F && queue_slope(-500, 0.5, 200) == -1.F &&
            queue_slope(1, 0, 200) == 0.F, "bad causal queue slope");
    const std::array<double, 2> distances{0.05, 0.1};
    require(topology_potential(distances, SatId{0}) == -0.5 &&
            topology_potential(distances, SatId{1}) == -1.0 &&
            topology_potential({}, SatId{0}) == -2.0, "invalid topology potential");
}

void test_flowlet_max_age_and_congestion_break() {
    Fixture base = make_fixture(false);
    base.config.control.enabled = true;
    base.config.control.interval_s = 0.02;
    base.config.control.ttl_s = 0.5;
    base.config.duration_s = 0.6;
    base.config.packet_pool_capacity = 512;
    base.config.routing_params.attempt_isl_admission = true;
    base.config.granularity = DecisionGranularity::flowlet;
    base.config.flowlet_gap_s = 0.020;
    // 1 Mbps ISL with 120 kbit buffer (10 packets); 12 Mbps input (1 ms gap < 20 ms).
    base.config.links[0].constant_bps = 1'000'000;
    base.config.links[0].buffer_bits = 120'000;
    base.config.links[1].constant_bps = 50'000'000;
    base.config.links[2].constant_bps = 50'000'000;
    const Geometry geometry{base.config.orbit};
    base.cells = {geometry.subpoint(SatId{0}, 0.0),
                  geometry.subpoint(SatId{3}, 0.0)};
    base.trace.clear();
    for (std::uint32_t i = 0; i < 200; ++i) {
        base.trace.push_back(PacketArrival{
            0.050 + static_cast<double>(i) * 0.001,
            CellId{0}, CellId{1}, 12'000, FlowId{42}});
    }

    auto run_dbpr = [](const Fixture& fixture) {
        Kernel kernel(fixture.config, fixture.cells, fixture.trace,
                      fixture.outages, RoutingKind::dbpr);
        kernel.run_until(fixture.config.duration_s);
        return kernel.finalize();
    };

    // Classic flowlet sticks on the initial choice because 1 ms < 20 ms gap.
    const RunSummary classic = run_dbpr(base);
    require_conservation(classic);
    require(classic.flowlet_reuses > 0, "classic flowlet never reused cached route");
    require(classic.decisions <= 6, "classic flowlet unexpectedly broke sticking");

    // Max-age periodically expires the flowlet every 50 ms even without gaps.
    Fixture max_age = base;
    max_age.config.flowlet_max_age_s = 0.050;
    const RunSummary aged = run_dbpr(max_age);
    require_conservation(aged);
    require(aged.flowlet_reuses > 0, "max-age flowlet never reused cached route");
    require(aged.decisions > classic.decisions,
            "flowlet_max_age_s did not trigger periodic re-routing");

    // Congestion break respects cooldown and re-routes once queue occupancy >= 0.70.
    Fixture long_cooldown = base;
    long_cooldown.config.flowlet_congestion_break_ratio = 0.70;
    long_cooldown.config.flowlet_break_cooldown_s = 1.0;
    const RunSummary cooled = run_dbpr(long_cooldown);
    require_conservation(cooled);
    require(cooled.decisions == classic.decisions,
            "congestion break bypassed flowlet_break_cooldown_s");

    Fixture cong_break = base;
    cong_break.config.flowlet_congestion_break_ratio = 0.70;
    cong_break.config.flowlet_break_cooldown_s = 0.050;
    const RunSummary broken = run_dbpr(cong_break);
    require_conservation(broken);
    require(broken.decisions > classic.decisions,
            "flowlet_congestion_break_ratio did not re-route under congestion");
    require(broken.ledger.packets[static_cast<std::size_t>(Fate::delivered)] >
                classic.ledger.packets[static_cast<std::size_t>(Fate::delivered)],
            "congestion break did not shift traffic away from congested link");

    // Reject invalid negative or out-of-range flowlet break parameters.
    Fixture bad_age = base;
    bad_age.config.flowlet_max_age_s = -0.01;
    expect_throw<std::invalid_argument>(
        [&] { (void)run_dbpr(bad_age); },
        "negative flowlet_max_age_s was not rejected");
    Fixture bad_ratio = base;
    bad_ratio.config.flowlet_congestion_break_ratio = 1.5;
    expect_throw<std::invalid_argument>(
        [&] { (void)run_dbpr(bad_ratio); },
        "out-of-range flowlet_congestion_break_ratio was not rejected");
}

void test_ddv_control_bits_are_charged() {
    Fixture plain = make_fixture(false);
    const RunSummary base = run_fixture(plain);
    Fixture charged_fixture = make_fixture(false);
    charged_fixture.config.control.enable_ddv = true;
    const RunSummary charged = run_fixture(charged_fixture);
    require(base.control.transmissions > 0 && charged.control.transmissions > 0,
            "control transmissions were not produced");
    const double base_per =
        static_cast<double>(base.control.emitted_control_bits) /
        static_cast<double>(base.control.transmissions);
    const double charged_per =
        static_cast<double>(charged.control.emitted_control_bits) /
        static_cast<double>(charged.control.transmissions);
    const double expected = static_cast<double>(plain.cells.size()) * 16.0;
    require(charged_per - base_per >= 0.75 * expected &&
                charged_per - base_per <= 1.25 * expected,
            "D-DV potential payload was not charged as control bits");

    Fixture bad = make_fixture(false);
    bad.config.tabu_history_len = 7;
    expect_throw<std::invalid_argument>(
        [&] { (void)run_fixture(bad); },
        "out-of-range tabu history length was accepted");
}

void test_outage_aware_delay_cache_tracks_outage_boundaries() {
    Fixture fixture = make_fixture(false);
    fixture.config.control.enabled = true;
    fixture.config.control.interval_s = 0.05;
    fixture.config.control.use_orbital_target_fallback = true;
    fixture.config.duration_s = 0.30;
    fixture.config.granularity = DecisionGranularity::packet;
    fixture.cells[1] = GroundPoint{30.0, 30.0};
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 480'000;
    }
    fixture.trace.clear();
    for (int i = 0; i < 60; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.002 + 0.004 * static_cast<double>(i),
            CellId{0}, CellId{1}, 12'000, FlowId{static_cast<std::uint32_t>(i % 4)}});
    }
    fixture.outages = {
        OutageEvent{OutageKind::isl, 0U, 0.05, 0.15, 0.0},
        OutageEvent{OutageKind::isl, 1U, 0.05, 0.15, 0.0},
    };

    // 1. flat_edge_slots + RewardKind::excess_delay exercises outage_aware_delays cache.
    {
        LearningConfig learning;
        learning.mode = LearningMode::train;
        learning.train_every = 8;
        learning.batch_size = 4;
        learning.replay_capacity_per_agent = 256;
        learning.reward.kind = RewardKind::excess_delay;
        learning.model.observation = ObservationKind::flat_edge_slots;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 8;
        learning.model.hidden2 = 4;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                      RoutingKind::learned, learning);
        kernel.sync_weights(std::vector<float>(weights_per_agent(learning.model), 0.01F));
        std::size_t ready_events = 0;
        while (!kernel.done()) {
            const auto ready = kernel.run_until_train_ready();
            for (SatId agent : ready) {
                ++ready_events;
                const ReplayBatch batch = kernel.sample_replay(agent, 4);
                for (float r : batch.rewards) {
                    require(std::isfinite(r), "cached excess_delay reward must be finite");
                }
            }
        }
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(ready_events > 0, "flat_edge_slots training produced no ready batches");
    }

    // 2. edge_tree + edge_outage_aware_reward exercises cached PBRS & excess delay.
    {
        LearningConfig learning;
        learning.mode = LearningMode::train;
        learning.train_every = 8;
        learning.batch_size = 4;
        learning.replay_capacity_per_agent = 256;
        learning.edge_outage_aware_reward = true;
        learning.edge_clean_reward = true;
        learning.edge_pbrs_weight = 0.25F;
        learning.model.observation = ObservationKind::edge_tree;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 8;
        learning.model.hidden2 = 4;
        learning.model.edge_two_hop = true;
        learning.model.edge_kl_alpha = 0.10F;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace, fixture.outages,
                      RoutingKind::learned, learning);
        kernel.sync_weights(std::vector<float>(weights_per_agent(learning.model), 0.01F));
        std::size_t ready_events = 0;
        while (!kernel.done()) {
            const auto ready = kernel.run_until_train_ready();
            for (SatId agent : ready) {
                ++ready_events;
                const ReplayBatch batch = kernel.sample_replay(agent, 4);
                for (float r : batch.rewards) {
                    require(std::isfinite(r), "cached edge_tree outage_aware reward must be finite");
                }
            }
        }
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(ready_events > 0, "edge_tree outage_aware training produced no ready batches");
    }
}

void test_flat_edge_slots_reads_ddv_potential_when_enabled() {
    auto run_case = [](bool enable_ddv) {
        Fixture fixture = make_fixture(false);
        fixture.config.control.enabled = true;
        fixture.config.control.enable_ddv = enable_ddv;
        fixture.config.control.interval_s = 0.05;
        fixture.config.control.ttl_s = 2.0;
        fixture.config.control.vis_k = 2;
        fixture.config.duration_s = 0.30;
        fixture.config.granularity = DecisionGranularity::packet;
        fixture.cells[1] = GroundPoint{30.0, 30.0};
        for (LinkConfig& link : fixture.config.links) {
            link.constant_bps = 120'000'000;
            link.buffer_bits = 480'000;
        }
        fixture.trace.clear();
        for (int i = 0; i < 60; ++i) {
            fixture.trace.push_back(PacketArrival{
                0.002 + 0.004 * static_cast<double>(i),
                CellId{0}, CellId{1}, 12'000, FlowId{static_cast<std::uint32_t>(i % 4)}});
        }
        LearningConfig learning;
        learning.mode = LearningMode::train;
        learning.train_every = 8;
        learning.batch_size = 4;
        learning.replay_capacity_per_agent = 256;
        learning.reward.kind = RewardKind::excess_delay;
        learning.model.observation = ObservationKind::flat_edge_slots;
        learning.model.scope = AgentScope::shared;
        learning.model.hidden1 = 8;
        learning.model.hidden2 = 4;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace, {},
                      RoutingKind::learned, learning);
        kernel.sync_weights(std::vector<float>(weights_per_agent(learning.model), 0.01F));
        while (!kernel.done()) {
            const auto ready = kernel.run_until_train_ready();
            for (SatId agent : ready) {
                const ReplayBatch batch = kernel.sample_replay(agent, 4);
                for (float v : batch.states) {
                    require(std::isfinite(v), "flat_edge_slots observation must be finite");
                }
                for (float r : batch.rewards) {
                    require(std::isfinite(r), "flat_edge_slots reward must be finite");
                }
            }
        }
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        return summary;
    };

    const RunSummary off = run_case(false);
    require(off.module_activity[3] == 0,
            "flat_edge_slots must not read D-DV edge potentials when enable_ddv is false");
    const RunSummary on = run_case(true);
    require(on.module_activity[3] > 0,
            "flat_edge_slots must read D-DV edge potentials when enable_ddv is true");
}


void test_brace_control_control_bits_and_lag_causality() {
    const Fixture base = make_ring_control_fixture();
    auto run = [&](RoutingKind kind, bool control_enabled, Time extra_lag,
                   bool with_packets) {
        Fixture fixture = base;
        if (!with_packets) {
            fixture.trace.clear();
        }
        fixture.config.control.enabled = control_enabled;
        fixture.config.control.extra_aoi_lag_s = extra_lag;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace,
                      fixture.outages, kind);
        kernel.run_until(fixture.config.duration_s);
        return kernel.finalize();
    };
    const RunSummary shortest =
        run(RoutingKind::shortest_delay, true, 0.0, true);
    const RunSummary brace =
        run(RoutingKind::brace_control, true, 0.0, true);
    require_conservation(shortest);
    require_conservation(brace);
    require(brace.ledger.packets[0] == 32 && shortest.ledger.packets[0] == 32,
            "brace_control did not deliver the light ring trace");
    require(brace.control.emitted_control_bits >
                shortest.control.emitted_control_bits,
            "brace_control did not charge 128-bit periodic occupancy payloads");
    require(shortest.control.emitted_control_bits > 0,
            "control plane baseline emitted no control bits");
    require(brace.control.valid_cache_reads > 0,
            "brace_control did not consume fresh control advertisements");
    require(brace.decisions > 0, "brace_control made no routing decision");
    require(brace.control.max_aoi_s > 0.0,
            "brace_control did not observe control AoI");

    const RunSummary lagged =
        run(RoutingKind::brace_control, true, 5.0, true);
    require_conservation(lagged);
    require(lagged.control.valid_cache_reads == 0,
            "extra AoI lag still exposed neighbor state to brace_control");
    require(lagged.control.received == 0,
            "lagged control advertisements arrived before the horizon");
    require(lagged.decisions > 0 && lagged.ledger.packets[0] == 32,
            "lagged brace_control failed to fall back without cache");
    const RunSummary no_control =
        run(RoutingKind::brace_control, false, 0.0, true);
    require_conservation(no_control);
    require(no_control.control.generated == 0 &&
                no_control.control.valid_cache_reads == 0 &&
                no_control.control.emitted_control_bits == 0,
            "disabled control plane still produced brace control state");
    require(no_control.ledger.packets[0] == 32,
            "brace_control with control disabled failed to route");
}

void test_elb_transition_control_bits_and_lag_causality() {
    const Fixture base = make_ring_control_fixture();
    auto run = [&](RoutingKind kind, bool control_enabled, Time extra_lag) {
        Fixture fixture = base;
        fixture.config.control.enabled = control_enabled;
        fixture.config.control.extra_aoi_lag_s = extra_lag;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace,
                      fixture.outages, kind);
        kernel.run_until(fixture.config.duration_s);
        return kernel.finalize();
    };
    const RunSummary shortest =
        run(RoutingKind::shortest_delay, true, 0.0);
    const RunSummary transition =
        run(RoutingKind::elb_transition_control, true, 0.0);
    require_conservation(shortest);
    require_conservation(transition);
    require(transition.ledger.packets[0] == 32,
            "elb_transition_control did not deliver the light ring");
    require(transition.control.emitted_control_bits > 0,
            "elb_transition_control emitted no control bits");
    require(transition.control.valid_cache_reads > 0,
            "elb_transition_control did not read neighbor advertisements");
    require(transition.control.emitted_control_bits <=
                shortest.control.emitted_control_bits,
            "elb_transition_control added unexpected control payload bits");
    const RunSummary lagged = run(RoutingKind::elb_transition_control, true, 5.0);
    require_conservation(lagged);
    require(lagged.control.valid_cache_reads == 0,
            "lagged elb_transition_control still read neighbor state");
    require(lagged.ledger.packets[0] == 32,
            "lagged elb_transition_control failed to route without cache");
    const RunSummary disabled =
        run(RoutingKind::elb_transition_control, false, 0.0);
    require_conservation(disabled);
    require(disabled.control.emitted_control_bits == 0 &&
                disabled.control.valid_cache_reads == 0,
            "disabled control plane still fed elb_transition_control");
    require(disabled.ledger.packets[0] == 32,
            "elb_transition_control failed to route with control disabled");
}

void test_wave2_control_baselines_ring_and_ddd_contract() {
    const Fixture base = make_ring_control_fixture();
    const std::array kinds{
        RoutingKind::brace_control,
        RoutingKind::elb_periodic_control,
        RoutingKind::elb_transition_control,
        RoutingKind::dtdr_local,
        RoutingKind::shortest_propagation,
        RoutingKind::brace_oracle,
    };
    for (RoutingKind kind : kinds) {
        Fixture fixture = base;
        Kernel kernel(fixture.config, fixture.cells, fixture.trace,
                      fixture.outages, kind);
        kernel.run_until(fixture.config.duration_s);
        const RunSummary summary = kernel.finalize();
        require_conservation(summary);
        require(summary.ledger.packets[0] == 32,
                "Wave-2C baseline failed to deliver the light ring");
        require(summary.decisions > 0,
                "Wave-2C baseline made no forwarding decisions");
    }

    Fixture no_control = base;
    no_control.config.control.enabled = false;
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(no_control.config, no_control.cells, no_control.trace,
                          no_control.outages, RoutingKind::dtdr_local);
        },
        "dtdr_local accepted disabled control plane");

    // dbpr_ddd_control contract: reject brick_3isl, injected external
    // topology, and disabled one-hop control advertisements.
    Fixture brick = base;
    brick.config.orbit.satellites = 8;
    brick.config.orbit.planes = 2;
    brick.config.orbit.inclination_deg = 53.0;
    brick.config.orbit.topology_kind = TopologyKind::brick_3isl;
    brick.config.duration_s = 0.2;
    brick.trace.clear();
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(brick.config, brick.cells, brick.trace,
                          brick.outages, RoutingKind::dbpr_ddd_control);
        },
        "dbpr_ddd_control accepted brick_3isl topology");
    Fixture external = base;
    external.config.duration_s = 0.2;
    external.trace.clear();
    std::vector<Neighbors> adjacency(6);
    for (std::uint32_t sat = 0; sat < 6; ++sat) {
        const std::uint32_t next = (sat + 1U) % 6U;
        adjacency[sat][index(Direction::east)] = SatId{next};
        adjacency[next][index(Direction::west)] = SatId{sat};
    }
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(external.config, external.cells, external.trace,
                          external.outages, RoutingKind::dbpr_ddd_control,
                          LearningConfig{}, nullptr, nullptr, std::nullopt,
                          Topology(std::move(adjacency)));
        },
        "dbpr_ddd_control accepted an injected non-regular topology");
    Fixture disabled = base;
    disabled.config.control.enabled = false;
    disabled.trace.clear();
    expect_throw<std::invalid_argument>(
        [&] {
            Kernel kernel(disabled.config, disabled.cells, disabled.trace,
                          disabled.outages, RoutingKind::dbpr_ddd_control);
        },
        "dbpr_ddd_control accepted disabled control advertisements");

    // Regular 4-ISL grid run: first-hop reports add control bits and fresh
    // one-hop cache entries feed route pressure.
    Fixture grid = base;
    grid.cells = {{0.0, 0.0}, {0.0, 180.0}};
    grid.config.orbit.satellites = 8;
    grid.config.orbit.planes = 2;
    grid.config.orbit.inclination_deg = 53.0;
    grid.config.orbit.topology_kind = TopologyKind::grid_4isl;
    grid.config.control.enabled = true;
    grid.config.control.interval_s = 0.02;
    grid.config.control.ttl_s = 1.0;
    grid.config.control.vis_k = 2;
    grid.config.duration_s = 0.6;
    grid.config.max_hops = 8;
    grid.trace.clear();
    for (std::uint32_t i = 0; i < 16; ++i) {
        grid.trace.push_back(PacketArrival{
            0.08 + 0.01 * static_cast<Time>(i), CellId{0}, CellId{1},
            12'000, FlowId{i % 2U}});
    }
    const auto make_ring_ephemeris = [&]() {
        constexpr double pi = 3.141592653589793238462643383279502884;
        EphemerisTable ephemeris{grid.config.duration_s, 2, 8, {}};
        for (std::uint32_t step = 0; step < ephemeris.steps; ++step) {
            for (std::uint32_t sat = 0; sat < 8; ++sat) {
                const double angle =
                    2.0 * pi * static_cast<double>(sat) / 8.0;
                ephemeris.ecef_km.push_back(Vec3{
                    6921.0 * std::cos(angle),
                    6921.0 * std::sin(angle), 0.0});
            }
        }
        return ephemeris;
    };
    auto run_grid = [&](RoutingKind kind, double ttl_s) {
        Fixture fixture = grid;
        fixture.config.control.ttl_s = ttl_s;
        EphemerisTable ephemeris = make_ring_ephemeris();
        Kernel kernel(fixture.config, fixture.cells, fixture.trace,
                      fixture.outages, kind, LearningConfig{}, nullptr,
                      nullptr, std::move(ephemeris));
        kernel.run_until(fixture.config.duration_s);
        return kernel.finalize();
    };
    const RunSummary shortest = run_grid(RoutingKind::shortest_delay, 1.0);
    const RunSummary ddd = run_grid(RoutingKind::dbpr_ddd_control, 1.0);
    require_conservation(shortest);
    require_conservation(ddd);
    require(ddd.control.generated > 0 &&
                ddd.control.accepted_cache_updates > 0,
            "dbpr_ddd_control did not receive one-hop reports");
    require(ddd.control.valid_cache_reads > 0,
            "dbpr_ddd_control did not consult fresh report cache");
    require(ddd.control.emitted_control_bits >
                shortest.control.emitted_control_bits,
            "dbpr_ddd_control did not charge first-hop DDD report bits");
    require(ddd.ledger.packets[0] > 0,
            "dbpr_ddd_control failed to deliver on a regular grid");
    const RunSummary expired =
        run_grid(RoutingKind::dbpr_ddd_control, 1e-6);
    require_conservation(expired);
    require(expired.control.valid_cache_reads == 0,
            "expired DDD reports were still used");
    require(expired.ledger.packets[0] == 0 &&
                expired.ledger.packets[static_cast<std::size_t>(
                    Fate::in_system_at_stop)] == 16,
            "expired DDD reports still forwarded packets");
}

void test_brace_control_irregular_external_topology_no_hold() {
    Fixture fixture;
    fixture.cells = {{0.0, 0.0}, {0.0, 180.0}};
    fixture.config.orbit.satellites = 4;
    fixture.config.orbit.planes = 1;
    fixture.config.orbit.inclination_deg = 0.0;
    fixture.config.orbit.min_elevation_deg = 0.0;
    fixture.config.orbit.geometry_loss = false;
    fixture.config.orbit.max_isl_intra_km = 20'000.0;
    fixture.config.orbit.max_isl_inter_km = 20'000.0;
    fixture.config.control.enabled = true;
    fixture.config.control.interval_s = 0.02;
    fixture.config.control.ttl_s = 0.5;
    fixture.config.control.vis_k = 2;
    fixture.config.duration_s = 0.8;
    fixture.config.max_hops = 8;
    fixture.config.packet_pool_capacity = 800;
    for (LinkConfig& link : fixture.config.links) {
        link.constant_bps = 120'000'000;
        link.buffer_bits = 480'000;
    }
    fixture.trace.clear();
    for (std::uint32_t i = 0; i < 8; ++i) {
        fixture.trace.push_back(PacketArrival{
            0.05 + 0.05 * static_cast<Time>(i), CellId{0}, CellId{1},
            12'000, FlowId{i % 2U}});
    }
    std::vector<Neighbors> adjacency(4);
    adjacency[0][index(Direction::east)] = SatId{1};
    adjacency[1][index(Direction::west)] = SatId{0};
    adjacency[1][index(Direction::east)] = SatId{2};
    adjacency[2][index(Direction::west)] = SatId{1};
    adjacency[2][index(Direction::east)] = SatId{3};
    adjacency[3][index(Direction::west)] = SatId{2};
    adjacency[1][index(Direction::north)] = SatId{3};
    adjacency[3][index(Direction::south)] = SatId{1};
    EphemerisTable ephemeris{fixture.config.duration_s, 2, 4, {}};
    const std::array<Vec3, 4> positions{
        Vec3{6921.0, 0.0, 0.0},
        Vec3{0.0, 6921.0, 0.0},
        Vec3{0.0, -6921.0, 0.0},
        Vec3{-6921.0, 0.0, 0.0}};
    for (std::uint32_t step = 0; step < ephemeris.steps; ++step) {
        for (const Vec3& position : positions) {
            ephemeris.ecef_km.push_back(position);
        }
    }
    Kernel kernel(fixture.config, fixture.cells, fixture.trace, {},
                  RoutingKind::brace_control, LearningConfig{}, nullptr,
                  nullptr, std::move(ephemeris),
                  Topology(std::move(adjacency)));
    kernel.run_until(fixture.config.duration_s);
    const RunSummary summary = kernel.finalize();
    require_conservation(summary);
    require(summary.ledger.packets[0] == fixture.trace.size(),
            "brace_control held packets on irregular external topology");
    require(summary.decisions > 0,
            "brace_control made no decision on irregular topology");
}


int main() {
    try {
        test_merged_arrivals();
        test_event_queue_order_and_reuse();
        test_control_cache_isolation_and_ttl();
        test_kernel_conservation_determinism_and_frozen();
        test_training_readiness_and_replay();
        test_two_terminal_transitions_yield_two_replay_updates();
        test_queue_metric_excludes_serialization_and_counts_contention();
        test_paused_service_wait_is_not_serialization();
        test_stats_endpoint_rollover_preserves_utilization();
        test_no_legal_next_action_holds_without_transition();
        test_access_reattaches_after_complete_outage();
        test_asynchronous_visible_crossover_switches_without_storm();
        test_hysteresis_threshold_and_dwell_delay();
        test_synchronized_access_ignores_preference_crossing();
        test_dwell_expiry_switch_keeps_uplink_peer_bound();
        test_expired_control_events_do_not_access_the_data_pool();
        test_control_queue_rejections_recycle_generation_slots();
        test_control_tree_capacity_for_external_topology();
        test_shared_gateway_serializes_distinct_downlinks();
        test_control_waves_respect_pending_event_bound();
        test_outage_inside_propagation_is_in_flight_loss();
        test_two_gsl_outages_preserve_start_and_end_boundaries();
        test_same_time_physical_handover_does_not_rebind_uplink();
        test_head_drop_ecn_and_drop_tail_stats();
        test_isl_drop_policies_on_forwarding_attempt();
        test_flowlet_reuse_and_serial_decision_wait();
        test_flowlet_id_changes_only_when_segment_changes();
        test_flowlet_gap_survives_serial_decision_queueing();
        test_decision_done_uses_satellite_bound_not_packet_pool_bound();
        test_accepted_control_update_wakes_held_packet();
        test_repeated_elb_misses_preserve_control_wakeup();
        test_downlink_queue_vacancy_wakes_held_packet();
        test_orbital_target_fallback_routes_without_control_cache();
        test_orbital_anchor_is_reachable_on_the_588_satellite_constellation();
        test_zero_cost_metrics_and_flow_cohorts();
        test_hybrid_table_and_frozen_inference_path();
        test_max_hops_applies_before_flowlet_cache_hit();
        test_threshold_voi_control_and_warmup_ecn_cohort();
        test_two_arrivals_exactly_at_horizon();
        test_unbounded_access_queue_and_horizon();
        test_dead_end_crankback();
        test_random_tiebreak_selects_with_prng();
        test_m3_llb_static_anchor_and_zero_cache_reads();
        test_m3_replay_seed_mask_and_cost_scale();
        test_m3_residual_and_primal_frozen_paths();
        test_m3_residual_epsilon_one_uses_physical_legal_and_keeps_replay();
        test_probe_selection_delivery_order_and_summary_neutrality();
        test_probe_validation_and_drop_censorship();
        test_probe_reordering_uses_immutable_flow_sequence();
        test_ring_analytic_routing_integration_regression();
        test_edge_switch_cost();
        test_edge_diagnostic_rules();
        test_flowlet_max_age_and_congestion_break();
        test_ddv_control_bits_are_charged();
        test_outage_aware_delay_cache_tracks_outage_boundaries();
        test_flat_edge_slots_reads_ddv_potential_when_enabled();
        test_brace_control_control_bits_and_lag_causality();
        test_elb_transition_control_bits_and_lag_causality();
        test_wave2_control_baselines_ring_and_ddd_contract();
        test_brace_control_irregular_external_topology_no_hold();
        std::cout << "kernel_smoke=pass queue_order=deterministic cache=isolated "
                     "control=received frozen=no_learning conservation=exact\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "kernel_smoke=fail: " << error.what() << '\n';
        return 1;
    }
}

#endif
