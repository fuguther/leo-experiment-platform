#include "leo_core/inference.hpp"
#include "leo_core/observations.hpp"
#include "leo_core/replay_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
std::atomic<bool> count_allocations{false};
std::atomic<std::size_t> allocations{0};
} // namespace

void* operator new(std::size_t size) {
    if (count_allocations.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

using namespace leo_core;

#ifdef LEO_TEST_OBSERVATIONS
namespace leo_core {
void worker3_test_install_cache(const CacheEntry* entries, std::size_t count);
} // namespace leo_core
#endif

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Function>
void expect_throw(Function&& function, const char* message) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, message);
}

std::vector<float> mlp_identity_weights(float factor) {
    ModelConfig config;
    config.observation = ObservationKind::flat_mean;
    config.hidden1 = 1;
    config.hidden2 = 1;
    std::vector<float> weights(weights_per_agent(config), 0.0F);
    const std::size_t input_width = observation_width(config.observation);
    weights[0] = 2.0F;
    std::size_t offset = input_width + 1;
    weights[offset] = 3.0F;
    offset += 2;
    weights[offset] = factor;
    return weights;
}

std::vector<float> mlp_constant_output_weights(const QValues& output) {
    ModelConfig config;
    config.observation = ObservationKind::flat_mean;
    config.hidden1 = 1;
    config.hidden2 = 1;
    std::vector<float> weights(weights_per_agent(config), 0.0F);
    const std::size_t output_bias = observation_width(config.observation) +
                                    1 + 1 + 1 + QValues{}.size();
    std::copy(output.begin(), output.end(), weights.begin() + output_bias);
    return weights;
}

void test_mlp_and_weight_contracts() {
    ModelConfig config;
    config.observation = ObservationKind::flat_mean;
    config.hidden1 = 1;
    config.hidden2 = 1;
    require(weights_per_agent(config) == 14 + 1 + 1 + 1 + 5 + 5,
            "MLP weight size differs from contract");

    InferenceEngine engine(config, 1);
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, std::vector<float>(14))); },
                 "uninitialized shared model was accepted");

    std::vector<float> weights = mlp_identity_weights(4.0F);
    engine.sync(weights);
    std::vector<float> input(14, 0.0F);
    input[0] = 0.5F;
    allocations.store(0, std::memory_order_relaxed);
    count_allocations.store(true, std::memory_order_relaxed);
    const QValues q = engine.forward(SatId{0}, input);
    count_allocations.store(false, std::memory_order_relaxed);
    require(allocations.load(std::memory_order_relaxed) == 0,
            "MLP forward allocated after construction");
    require(std::abs(q[0] - 12.0F) < 1e-6F, "MLP dense layout or ReLU is wrong");

    expect_throw([&] { engine.sync(std::span<const float>(weights.data(), weights.size() - 1)); },
                 "malformed weight span was accepted");
    std::vector<float> bad_weights = weights;
    bad_weights[0] = std::numeric_limits<float>::quiet_NaN();
    expect_throw([&] { engine.sync(bad_weights); }, "non-finite weights were accepted");
    const QValues after_bad_weight = engine.forward(SatId{0}, input);
    require(after_bad_weight == q, "failed sync changed the shared model");

    std::vector<float> bad_input = input;
    bad_input[1] = std::numeric_limits<float>::infinity();
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, bad_input)); },
                 "non-finite observation was accepted");
    expect_throw([&] { static_cast<void>(engine.forward(SatId{1}, input)); },
                 "out-of-range satellite was accepted");
    expect_throw([&] { static_cast<void>(engine.forward(
                          SatId{0}, std::span<const float>(input.data(), 13))); },
                 "malformed observation span was accepted");
}

void test_per_satellite_partial_and_atomic_sync() {
    ModelConfig config;
    config.observation = ObservationKind::flat_mean;
    config.scope = AgentScope::per_satellite;
    config.hidden1 = 1;
    config.hidden2 = 1;
    const std::size_t stride = weights_per_agent(config);
    InferenceEngine engine(config, 3);
    std::vector<float> all(3 * stride, 0.0F);
    for (std::size_t sat = 0; sat < 3; ++sat) {
        const std::vector<float> row = mlp_identity_weights(2.0F + static_cast<float>(sat));
        std::copy(row.begin(), row.end(), all.data() + sat * stride);
    }
    engine.sync(all);
    std::vector<float> input(14, 0.0F);
    input[0] = 0.5F;
    const QValues q0 = engine.forward(SatId{0}, input);
    const QValues q1 = engine.forward(SatId{1}, input);
    const QValues q2 = engine.forward(SatId{2}, input);
    require(q0[0] == 6.0F && q1[0] == 9.0F && q2[0] == 12.0F,
            "per-satellite full shard table is misaddressed");

    const std::vector<float> replacement = mlp_identity_weights(9.0F);
    const SatId sat1{1};
    engine.sync(replacement, std::span<const SatId>(&sat1, 1));
    require(engine.forward(SatId{0}, input) == q0,
            "partial sync changed an unrelated satellite");
    require(engine.forward(SatId{1}, input)[0] == 27.0F,
            "partial sync did not update its satellite");
    require(engine.forward(SatId{2}, input) == q2,
            "partial sync changed an unrelated satellite");

    std::vector<float> two_rows(2 * stride, 0.0F);
    std::copy(replacement.begin(), replacement.end(), two_rows.begin());
    std::copy(replacement.begin(), replacement.end(), two_rows.data() + stride);
    two_rows[stride + 1] = std::numeric_limits<float>::quiet_NaN();
    const std::array<SatId, 2> ids{SatId{1}, SatId{2}};
    expect_throw([&] { engine.sync(two_rows, ids); },
                 "atomic partial sync accepted a non-finite later shard");
    require(engine.forward(SatId{1}, input)[0] == 27.0F,
            "failed multi-shard sync partially updated the first shard");
    require(engine.forward(SatId{2}, input)[0] == 12.0F,
            "failed multi-shard sync partially updated the second shard");

    const std::array<SatId, 2> duplicate_ids{SatId{2}, SatId{2}};
    expect_throw([&] { engine.sync(two_rows, duplicate_ids); },
                 "duplicate shard ids were accepted");
    const SatId bad_id{3};
    expect_throw([&] { engine.sync(replacement, std::span<const SatId>(&bad_id, 1)); },
                 "out-of-range shard id was accepted");
}

std::vector<float> random_gat_weights(const ModelConfig& config) {
    std::vector<float> weights(weights_per_agent(config));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<float>(0.025 * std::sin(static_cast<double>(i) * 0.37));
    }
    return weights;
}

void set_valid_node(std::vector<float>& observation, std::size_t node,
                    bool valid) {
    observation[node * graph_features + 7] = valid ? 1.0F : 0.0F;
}

void test_gat_layer_contract_and_stride() {
    ModelConfig config;
    config.observation = ObservationKind::gat;
    config.gat_hidden = 8;
    config.gat_heads = 2;
    config.hidden1 = 8;
    config.hidden2 = 6;
    const std::size_t one = weights_per_agent(config);
    config.gat_layers = 2;
    const std::size_t two = weights_per_agent(config);
    config.gat_layers = 3;
    const std::size_t three = weights_per_agent(config);
    const std::size_t layer_stride = 8 * 8 + 8 + 8 + 8 * 8 + 8;
    require(two - one == layer_stride && three - two == layer_stride,
            "GAT layer groups do not append the declared flat parameters");
    config.gat_layers = 0;
    expect_throw([&] { (void)weights_per_agent(config); },
                 "zero GAT layers was accepted");
    config.gat_layers = 4;
    expect_throw([&] { (void)weights_per_agent(config); },
                 "four GAT layers was accepted");
}

void test_gat_padding_and_sparse_edges() {
    ModelConfig config;
    config.observation = ObservationKind::gat;
    config.gat_hidden = 8;
    config.gat_heads = 2;
    config.hidden1 = 8;
    config.hidden2 = 6;
    const std::size_t expected =
        graph_features * 8 + 8 + 8 * 8 + 8 + 8 + 8 * 8 + 8 +
        (8 * (4 * 8 + 10) + 8) + (6 * 8 + 6) + (5 * 6 + 5);
    require(weights_per_agent(config) == expected,
            "GAT weight size differs from the declared layout");

    const std::vector<float> weights = random_gat_weights(config);
    InferenceEngine engine(config, 1);
    engine.sync(weights);
    std::vector<float> observation(gat_observation_width, 0.0F);
    set_valid_node(observation, 0, true);
    set_valid_node(observation, 1, true);
    observation[0 * graph_features + 15] = 0.2F;
    observation[1 * graph_features + 15] = 0.4F;
    observation[graph_adjacency_offset + 0 * graph_nodes + 1] = 1.0F;
    observation[graph_adjacency_offset + 1 * graph_nodes + 0] = 1.0F;
    observation[graph_readout_offset + 1] = 1.0F;
    observation[graph_tail_offset + 6] = 1.0F;
    allocations.store(0, std::memory_order_relaxed);
    count_allocations.store(true, std::memory_order_relaxed);
    const QValues connected = engine.forward(SatId{0}, observation);
    count_allocations.store(false, std::memory_order_relaxed);
    require(allocations.load(std::memory_order_relaxed) == 0,
            "GAT forward allocated after construction");
    require(std::all_of(connected.begin(), connected.end(),
                        [](float value) { return std::isfinite(value); }),
            "connected GAT produced a non-finite result");

    std::vector<float> padded_variant = observation;
    for (std::size_t node = 2; node < graph_nodes; ++node) {
        padded_variant[node * graph_features] = 0.75F;
        padded_variant[graph_adjacency_offset + node] = 1.0F;
        padded_variant[graph_adjacency_offset + node * graph_nodes] = 1.0F;
    }
    require(engine.forward(SatId{0}, padded_variant) == connected,
            "padded GAT rows or edges contributed to the result");

    std::vector<float> noncontiguous = observation;
    set_valid_node(noncontiguous, 1, false);
    set_valid_node(noncontiguous, 31, true);
    noncontiguous[1 * graph_features + 15] = 0.0F;
    noncontiguous[31 * graph_features + 15] = 0.4F;
    noncontiguous[graph_adjacency_offset + 0 * graph_nodes + 1] = 0.0F;
    noncontiguous[graph_adjacency_offset + 1 * graph_nodes + 0] = 0.0F;
    noncontiguous[graph_adjacency_offset + 0 * graph_nodes + 31] = 1.0F;
    noncontiguous[graph_adjacency_offset + 31 * graph_nodes + 0] = 1.0F;
    noncontiguous[graph_readout_offset + 1] = 0.0F;
    noncontiguous[graph_readout_offset + 31] = 1.0F;
    require(engine.forward(SatId{0}, noncontiguous) == connected,
            "non-contiguous external valid flags were not compacted consistently");

    std::vector<float> ignored_padding_edges = observation;
    ignored_padding_edges[graph_adjacency_offset + 2 * graph_nodes] = 0.5F;
    ignored_padding_edges[graph_adjacency_offset + 2 * graph_nodes + 3] = 0.5F;
    ignored_padding_edges[graph_adjacency_offset + 31 * graph_nodes + 30] = 0.5F;
    require(engine.forward(SatId{0}, ignored_padding_edges) == connected,
            "padding-only off-diagonal adjacency was inspected");

    std::vector<float> unconnected = observation;
    std::fill(unconnected.begin() + static_cast<std::ptrdiff_t>(graph_adjacency_offset),
              unconnected.begin() + static_cast<std::ptrdiff_t>(graph_readout_offset),
              0.0F);
    const QValues isolated = engine.forward(SatId{0}, unconnected);
    require(std::all_of(isolated.begin(), isolated.end(),
                        [](float value) { return std::isfinite(value); }),
            "unconnected valid GAT nodes did not yield a finite result");

    std::vector<float> malformed_adjacency = observation;
    malformed_adjacency[graph_adjacency_offset] = 0.5F;
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, malformed_adjacency)); },
                 "non-binary GAT diagonal was accepted");
    std::vector<float> malformed_padding_diagonal = observation;
    malformed_padding_diagonal[graph_adjacency_offset + 2 * graph_nodes + 2] = 0.5F;
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, malformed_padding_diagonal)); },
                 "non-binary padded GAT diagonal was accepted");
    std::vector<float> malformed_active_edge = observation;
    malformed_active_edge[graph_adjacency_offset + 0 * graph_nodes + 1] = 0.5F;
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, malformed_active_edge)); },
                 "non-binary active GAT adjacency was accepted");
    std::vector<float> malformed_padding_readout = observation;
    malformed_padding_readout[graph_readout_offset + 2 * graph_nodes + 31] = 0.5F;
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, malformed_padding_readout)); },
                 "non-binary padded GAT readout was accepted");
    std::vector<float> malformed_valid = observation;
    malformed_valid[7] = 2.0F;
    expect_throw([&] { static_cast<void>(engine.forward(SatId{0}, malformed_valid)); },
                 "non-binary valid-node flag was accepted");
    expect_throw([&] { InferenceEngine invalid(ModelConfig{
                          ObservationKind::gat, AgentScope::shared, 8, 6, 10, 3}, 1); },
                 "GAT hidden width not divisible by heads was accepted");
}


#ifdef LEO_TEST_OBSERVATIONS
void test_neighbor_observation_direction_coordinates() {
    std::vector<Neighbors> graph(4);
    graph[0][static_cast<std::size_t>(Direction::north)] = SatId{3};
    graph[0][static_cast<std::size_t>(Direction::south)] = SatId{1};
    graph[0][static_cast<std::size_t>(Direction::east)] = SatId{2};
    const Topology topology(graph);
    const LocalCache cache(4, 10);

    std::array<CacheEntry, 4> entries{};
    for (std::size_t id = 0; id < entries.size(); ++id) {
        const std::array<float, 3> load{0.0F, 0.1F, 0.2F};
        const float access = id == 3 ? 0.3F : load[id];
        entries[id] = CacheEntry{
            Advertisement{SatId{static_cast<std::uint32_t>(id)}, 0.0, 10.0,
                          {0, 0, 0, 0}, {1, 1, 1, 1},
                          {10.0 * static_cast<double>(id), 0.0, 0.0},
                          access, {}},
            1.0, 1};
    }
    worker3_test_install_cache(entries.data(), entries.size());

    std::array<LinkState, 4> links{};
    for (LinkState& link : links) {
        link = LinkState{10, 100, 1.0, true};
    }
    const RouteView route{SatId{0}, CellId{0}, 2.0, 100, false,
                          std::nullopt, links, topology, cache};
    const ObservationView view{route, GroundPoint{0.0, 0.0},
                               GroundPoint{10.0, 20.0},
                               Vec3{7000.0, 0.0, 0.0}, 0.5F, 2, 10,
                               1.0, 1, 100};
    ObservationBuilder builder(4);
    std::vector<float> observation(observation_width(ObservationKind::neighbor_1hop));
    allocations.store(0, std::memory_order_relaxed);
    count_allocations.store(true, std::memory_order_relaxed);
    builder.build(ObservationKind::neighbor_1hop, view, observation);
    count_allocations.store(false, std::memory_order_relaxed);
    require(allocations.load(std::memory_order_relaxed) == 0,
            "observation build allocated after construction");
    require(observation[7 + 1] == 0.3F,
            "north neighbor was not placed in the north cache-group coordinate");
    require(observation[11 + 1] == 0.1F,
            "south neighbor was not placed in the south cache-group coordinate");
    require(observation[15 + 1] == 0.2F,
            "east neighbor was not placed in the east cache-group coordinate");
    require(observation[19 + 1] == 0.0F,
            "missing west neighbor did not leave a zero cache-group coordinate");

    std::vector<float> malformed(observation.size() - 1);
    expect_throw([&] {
        builder.build(ObservationKind::neighbor_1hop, view, malformed);
    }, "malformed observation output span was accepted");
    ObservationView invalid = view;
    invalid.total_cells = 0;
    expect_throw([&] {
        builder.build(ObservationKind::neighbor_1hop, invalid, observation);
    }, "zero total-cell count was silently converted to a feature default");
}
#endif

void test_gat_root_and_peer_share_queue_semantics() {
    std::vector<Neighbors> graph(2);
    graph[0][index(Direction::north)] = SatId{1};
    graph[1][index(Direction::south)] = SatId{0};
    const Topology topology(graph);
    LocalCache cache(2, 1);
    const std::array<std::uint64_t, 1> served{0};
    const Advertisement peer{
        SatId{1}, 0.0, 10.0, {75, 0, 10, 0}, {1.0, infinity, 1.0, 1.0},
        {7000.0, 15.0, 0.0}, 0.0F, served, {1.0, infinity, 1.0, 1.0},
        {100, 100, 0, 100}};
    require(cache.receive(peer, 1.0, 1), "peer queue fixture was not cached");
    const std::array<LinkState, 4> links{
        LinkState{25, 100, 1.0, true, 50}, LinkState{0, 100, infinity, false},
        LinkState{10, 0, 1.0, true}, LinkState{0, 100, 1.0, true}};
    const RouteView route{
        .sat = SatId{0}, .dst = CellId{0}, .now = 2.0, .packet_bits = 100,
        .direct_delivery = false, .previous = std::nullopt, .links = links,
        .topology = topology, .cache = cache, .destination_anchor = std::nullopt,
    };
    const ObservationView view{route, {}, {}, {7000.0, 0.0, 0.0}, 0.5F,
                               1, 1, 10.0, 1, 20};
    ObservationBuilder builder(2);
    std::vector<float> result(observation_width(ObservationKind::gat));
    builder.build(ObservationKind::gat, view, result);
    const std::array expected{0.75F, 1.0F, 0.5F, 0.0F};
    require(std::equal(expected.begin(), expected.end(), result.begin()),
            "GAT root queue features use a different congestion measure");
    require(std::equal(expected.begin(), expected.end(),
                       result.begin() + graph_features),
            "GAT peer queue features disagree for the same buffer and link state");
}

void add_transition(ReplayBuffer& replay, std::size_t id) {
    const std::array<float, 2> state{static_cast<float>(id),
                                      static_cast<float>(id) + 0.5F};
    const std::array<float, 2> next{static_cast<float>(id) + 1.0F,
                                     static_cast<float>(id) + 1.5F};
    const ActionMask legal{true, true, false, true, false};
    replay.add(Transition{state, next, static_cast<Action>(id % 5),
                          0.25F, legal, id % 3 == 0,
                          static_cast<float>(id) + 0.25F});
}

void test_replay_wrap_random_and_validation() {
    ReplayBuffer replay(5, 2, 5);
    for (std::size_t i = 0; i < 7; ++i) {
        add_transition(replay, i);
    }
    require(replay.size() == 5, "replay ring retained the wrong count");

    const std::array<std::size_t, 5> ordered{0, 1, 2, 3, 4};
    const ReplayBatch chronological = replay.sample(ordered);
    require(chronological.count == 5 && chronological.width == 2,
            "indexed replay batch metadata is wrong");
    for (std::size_t row = 0; row < chronological.count; ++row) {
        require(chronological.states[row * 2] == static_cast<float>(row + 2),
                "replay is not chronological after wrap");
        require(chronological.actions[row] == (row + 2) % 5,
                "replay action gather is wrong after wrap");
        require(chronological.costs[row] == static_cast<float>(row + 2) + 0.25F,
                "replay cost gather is wrong after wrap");
    }
    const float* stable_view = chronological.states.data();

    const std::array<std::size_t, 2> duplicate{0, 0};
    expect_throw([&] { static_cast<void>(replay.sample(duplicate)); },
                 "duplicate explicit replay indices were accepted");
    const std::array<std::size_t, 6> oversized{0, 1, 2, 3, 4, 0};
    expect_throw([&] { static_cast<void>(replay.sample(oversized)); },
                 "oversized replay batch was accepted");
    const std::array<std::size_t, 1> out_of_range{5};
    expect_throw([&] { static_cast<void>(replay.sample(out_of_range)); },
                 "out-of-range replay index was accepted");

    require(replay.size() == 5, "failed validation changed replay size");
    std::mt19937_64 first_prng(111);
    std::mt19937_64 repeat_prng(111);
    allocations.store(0, std::memory_order_relaxed);
    count_allocations.store(true, std::memory_order_relaxed);
    const ReplayBatch first = replay.sample(3, first_prng);
    count_allocations.store(false, std::memory_order_relaxed);
    require(allocations.load(std::memory_order_relaxed) == 0,
            "random replay sampling allocated in the hot path");
    std::array<float, 3> first_ids{first.states[0], first.states[2],
                                    first.states[4]};
    for (std::size_t row = 0; row < first.count; ++row) {
        require(first.costs[row] == first.states[row * first.width] + 0.25F,
                "random replay sample did not preserve row costs");
    }
    require(first.states.data() == stable_view,
            "replay sample view is not an explicitly reused preallocated view");
    const ReplayBatch repeat = replay.sample(3, repeat_prng);
    require(repeat.states.data() == stable_view,
            "repeat replay sampling did not reuse the documented view");
    std::array<float, 3> repeat_ids{repeat.states[0], repeat.states[2],
                                    repeat.states[4]};
    std::sort(first_ids.begin(), first_ids.end());
    std::sort(repeat_ids.begin(), repeat_ids.end());
    require(repeat_ids == std::array<float, 3>{first_ids[0], first_ids[1], first_ids[2]},
            "equal PRNG seeds did not produce the same replay sample");
    require(repeat_ids[0] != repeat_ids[1] && repeat_ids[1] != repeat_ids[2] &&
                repeat_ids[0] != repeat_ids[2],
            "random replay sampling produced duplicate rows");

    for (std::uint64_t seed = 1; seed <= 32; ++seed) {
        std::mt19937_64 left(seed);
        std::mt19937_64 right(seed);
        const ReplayBatch left_batch = replay.sample(3, left);
        const std::array<float, 3> left_ids{left_batch.states[0],
                                             left_batch.states[2],
                                             left_batch.states[4]};
        const ReplayBatch right_batch = replay.sample(3, right);
        const std::array<float, 3> right_ids{right_batch.states[0],
                                              right_batch.states[2],
                                              right_batch.states[4]};
        require(left_ids == right_ids,
                "replay sampling is not deterministic across repeated runs");
        require(left_ids[0] != left_ids[1] && left_ids[1] != left_ids[2] &&
                    left_ids[0] != left_ids[2],
                "repeated replay sampling produced duplicate rows");
    }

    const std::size_t before = replay.size();
    const std::array<float, 1> state{1.0F};
    const std::array<float, 2> bad_next{1.0F, 2.0F};
    const ActionMask legal{true, false, false, false, false};
    expect_throw([&] { replay.add(Transition{state, bad_next, Action::deliver,
                                             0.0F, legal, false}); },
                 "malformed transition was accepted");
    require(replay.size() == before, "failed replay add changed ring size");

    const std::array<float, 2> good_state{8.0F, 9.0F};
    expect_throw([&] { replay.add(Transition{good_state, good_state, Action::deliver,
                                             std::numeric_limits<float>::quiet_NaN(),
                                             legal, false}); },
                 "non-finite replay reward was accepted");
    require(replay.size() == before, "failed replay add changed ring state");

    expect_throw([&] { replay.add(Transition{good_state, good_state, Action::deliver,
                                             0.0F, legal, false, -0.1F}); },
                 "negative replay cost was accepted");
    require(replay.size() == before, "negative replay cost changed ring state");
    expect_throw([&] { replay.add(Transition{good_state, good_state, Action::deliver,
                                             0.0F, legal, false,
                                             std::numeric_limits<float>::infinity()}); },
                 "non-finite replay cost was accepted");
    require(replay.size() == before, "non-finite replay cost changed ring state");

    const ActionMask empty_legal{};
    expect_throw([&] { replay.add(Transition{good_state, good_state, Action::deliver,
                                             0.0F, empty_legal, false}); },
                 "non-terminal transition with no legal next action was accepted");
    require(replay.size() == before,
            "rejected non-terminal transition changed replay size");
    const ReplayBatch after_empty_mask = replay.sample(ordered);
    for (std::size_t row = 0; row < after_empty_mask.count; ++row) {
        require(after_empty_mask.states[row * 2] == static_cast<float>(row + 2),
                "rejected non-terminal transition mutated the replay ring");
    }

    ReplayBuffer terminal(1, 2, 1);
    terminal.add(Transition{good_state, good_state, Action::deliver, 1.0F,
                            empty_legal, true});
    require(terminal.size() == 1,
            "terminal transition with an empty next mask was rejected");

    expect_throw([&] { ReplayBuffer invalid(0, 1, 1); },
                 "zero-capacity replay buffer was accepted");
}

void test_queue_reward_requires_actual_wait() {
    RewardConfig config;
    config.kind = RewardKind::queue;
    RewardInput input{0.0, 0.0, 0.0, std::nullopt};

    const float zero_wait = reward(config, input);
    require(std::abs(zero_wait) < 1e-6F,
            "zero-wait queue reward differs from w1 + forward_penalty");

    input.wait_s = 0.005;
    const float positive_wait = reward(config, input);
    const float expected =
        config.forward_penalty +
        config.queue_weight * static_cast<float>(
            std::exp(-static_cast<double>(config.queue_beta_per_s) *
                     input.wait_s));
    require(std::abs(positive_wait - expected) < 1e-6F,
            "positive-wait queue reward does not use the actual interval");

    input.wait_s = -0.001;
    expect_throw([&] { static_cast<void>(reward(config, input)); },
                 "negative internal waiting interval was silently clamped");
}

void test_normalized_wait_cost_contract() {
    require(normalized_wait_cost(0.0, 0.02) == 0.0F,
            "zero normalized wait cost is nonzero");
    require(normalized_wait_cost(0.01, 0.02) == 0.5F,
            "normalized wait cost does not use wait_s / norm_s");
    expect_throw([&] { static_cast<void>(normalized_wait_cost(-0.001, 0.02)); },
                 "negative wait was accepted as a normalized cost");
    expect_throw([&] { static_cast<void>(normalized_wait_cost(0.01, 0.0)); },
                 "zero cost normalization was accepted");
    expect_throw([&] { static_cast<void>(normalized_wait_cost(
                           std::numeric_limits<double>::max(), 1.0)); },
                 "unrepresentable normalized wait cost was silently clamped or truncated");
}

void test_stochastic_and_residual_choice() {
    ModelConfig stochastic;
    stochastic.observation = ObservationKind::flat_mean;
    stochastic.hidden1 = 1;
    stochastic.hidden2 = 1;
    stochastic.policy_mode = PolicyMode::stochastic_logits;
    InferenceEngine stochastic_engine(stochastic, 1);
    stochastic_engine.sync(mlp_constant_output_weights(QValues{0.0F, 1.0F, 2.0F, 3.0F, 4.0F}));
    const std::vector<float> input(observation_width(stochastic.observation), 0.0F);
    const ActionMask masked_legal{false, true, true, true, false};
    std::mt19937_64 prng(7301);
    std::array<std::size_t, 5> selected{};
    for (std::size_t sample_index = 0; sample_index < 4'096; ++sample_index) {
        const Action action = stochastic_engine.choose(
            SatId{0}, input, masked_legal, prng);
        require(masked_legal[static_cast<std::size_t>(action)],
                "masked categorical selected an illegal action");
        ++selected[static_cast<std::size_t>(action)];
    }
    require(selected[static_cast<std::size_t>(Action::deliver)] == 0 &&
                selected[static_cast<std::size_t>(Action::west)] == 0,
            "masked categorical assigned probability to an illegal action");
    require(selected[static_cast<std::size_t>(Action::north)] > 0 &&
                selected[static_cast<std::size_t>(Action::south)] > 0 &&
                selected[static_cast<std::size_t>(Action::east)] > 0,
            "masked categorical did not sample the legal support");
    const ResidualPrior rejected_prior{QValues{}, 1.0F};
    expect_throw([&] { static_cast<void>(stochastic_engine.choose(
                           SatId{0}, input, masked_legal, prng, rejected_prior)); },
                 "stochastic_logits silently ignored a residual prior");

    ModelConfig residual = stochastic;
    residual.policy_mode = PolicyMode::q_greedy;
    InferenceEngine residual_engine(residual, 1);
    residual_engine.sync(
        mlp_constant_output_weights(QValues{0.0F, 100.0F, 0.0F, 0.0F, 0.0F}));
    const ActionMask all_legal{true, true, true, true, true};
    const ResidualPrior prior{QValues{10.0F, 0.0F, 10.0F, 10.0F, 10.0F}, 1.0F};
    require(residual_engine.choose(SatId{0}, input, all_legal, prng, prior) ==
                Action::deliver,
            "residual Q contribution was not clamped to [-beta, beta]");
    require(residual_engine.choose(SatId{0}, input, all_legal, prng) ==
                Action::north,
            "q_greedy choice without prior did not preserve legal argmax");
    const ResidualPrior invalid_beta{prior.scores, -1.0F};
    expect_throw([&] { static_cast<void>(residual_engine.choose(
                           SatId{0}, input, all_legal, prng, invalid_beta)); },
                 "negative residual beta was accepted");

    // Shared positive Q baseline (e.g. delivery_reward=+100) must not saturate all legal actions to +beta.
    residual_engine.sync(
        mlp_constant_output_weights(QValues{0.0F, 110.0F, 130.0F, 105.0F, 108.0F}));
    const ActionMask isl_only{false, true, true, true, true};
    const ResidualPrior close_prior{QValues{0.0F, 1.0F, 0.85F, -0.5F, -1.0F}, 0.25F};
    require(residual_engine.choose(SatId{0}, input, isl_only, prng, close_prior) ==
                Action::south,
            "shared positive Q baseline saturated centered residual preference");

    constexpr float max_q = std::numeric_limits<float>::max();
    residual_engine.sync(
        mlp_constant_output_weights(QValues{max_q, -max_q, -max_q, -max_q, -max_q}));
    const ResidualPrior neutral_prior{QValues{}, 1.0F};
    require(residual_engine.choose(SatId{0}, input, all_legal, prng, neutral_prior) ==
                Action::deliver,
            "finite residual Q values overflowed during normalization");
}

void test_edge_sibling_permutation_and_extended_width() {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.scope = AgentScope::shared;
    config.policy_mode = PolicyMode::q_greedy;
    config.hidden1 = 8;
    config.hidden2 = 6;
    config.edge_use_slack_and_slope = true;
    config.edge_sibling_context = true;
    const std::size_t width = model_observation_width(config);
    require(width == edge_extended_observation_width,
            "extended edge observation width was not applied");
    InferenceEngine engine(config, 1);
    std::vector<float> weights(weights_per_agent(config));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 500.0F;
    }
    engine.sync(weights);
    std::vector<float> observation(width, 0.0F);
    const std::array<std::size_t, 3> active{0, 1, 3};
    std::size_t counter = 0;
    for (std::size_t dir : active) {
        auto row = std::span<float>(
            observation.data() + dir * edge_extended_row_width,
            edge_extended_row_width);
        row[0] = 1.0F;
        for (std::size_t i = 1; i < row.size(); ++i) {
            row[i] = static_cast<float>(
                static_cast<int>((counter * 7 + i) % 17) - 8) / 40.0F;
        }
        ++counter;
    }
    const QValues base = engine.forward(SatId{0}, observation);
    const std::array<std::size_t, 4> permutation{3, 0, 2, 1};
    std::vector<float> moved(width, 0.0F);
    for (std::size_t dst = 0; dst < 4; ++dst) {
        std::copy_n(
            observation.begin() + permutation[dst] * edge_extended_row_width,
            edge_extended_row_width,
            moved.begin() + dst * edge_extended_row_width);
    }
    const QValues permuted = engine.forward(SatId{0}, moved);
    for (std::size_t dst = 0; dst < 4; ++dst) {
        const float expected = base[permutation[dst] + 1];
        require(std::abs(permuted[dst + 1] - expected) < 1.0e-5F,
                "sibling edge scorer was not permutation equivariant");
    }
}

void test_best_features() {
    std::vector<Neighbors> graph(4);
    for (std::uint32_t d = 0; d < 3; ++d) {
        graph[0][d] = SatId{d + 1};
        graph[d + 1][d ^ 1U] = SatId{0};
    }
    const Topology topology(graph);
    LocalCache cache(4, 1);
    std::array<LinkState, 4> links{};
    for (auto& link : links) {
        link = LinkState{0, 100, 0.01, true, 0, DropPolicy::drop_tail, 1000, 0.01};
    }
    links[0].waiting_bits = 75;
    links[1].waiting_bits = 25;
    const RouteView route{
        .sat = SatId{0}, .dst = CellId{0}, .now = 2.0, .packet_bits = 1,
        .direct_delivery = false, .previous = std::nullopt, .links = links,
        .topology = topology, .cache = cache, .destination_anchor = std::nullopt,
    };
    ObservationView view{route, {}, {}, {7000.0, 0.0, 0.0}, 0.5F, 1, 1, 10.0, 1, 20};
    view.nominal_isl_rate_bps = 1000;
    view.edge_best = true;
    view.edge_legal = {false, true, true, false, false};
    view.edge_tau_s = {0.05, 0.075, 0.01, 0.0};
    ObservationBuilder builder(4);
    std::vector<float> x(160);
    builder.build(ObservationKind::edge_tree, view, x);
    require(x[16] == 0 && x[17] == 0.5F && x[56] == 0.5F && x[57] == 0 &&
            x[80] == 0, "best features must use only legal minima");
    view.edge_tau_s[1] = 0.2;
    builder.build(ObservationKind::edge_tree, view, x);
    require(x[56] == 2, "relative delay must saturate");
}

void test_phys_ignores_legacy_sibling_flag() {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.hidden1 = 16;
    config.hidden2 = 12;
    config.edge_sibling_mode = "phys";
    const auto count = weights_per_agent(config);
    config.edge_sibling_context = true;
    require(!config.siblings() && weights_per_agent(config) == count,
            "legacy sibling flag changed the phys weight layout");
}

void test_best_and_gate() {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.hidden1 = config.hidden2 = 1;
    config.edge_sibling_mode = "best";
    config.edge_prior_gating = true;
    config.edge_kl_alpha = 1.0F;
    InferenceEngine engine(config, 1);
    std::vector<float> weights(weights_per_agent(config));
    require(weights.size() == 26 && model_observation_width(config) == 160,
            "best parent/gate layout");
    // h = row[1], Q = relu(h - max_other + 5), gate = sigmoid(2 - max).
    weights[1] = weights[20] = weights[22] = 1;
    weights[21] = 5;
    weights[24] = -1;
    weights[25] = 2;
    engine.sync(weights);
    std::vector<float> x(160);
    x[0] = x[40] = x[80] = 1;
    x[1] = 3;
    x[41] = 1;
    x[81] = 99;
    ActionMask mask{false, true, true, false, false};
    float gate{};
    auto q = engine.forward(SatId{0}, x, &gate, &mask);
    require(q[1] == 7 && q[2] == 3 && q[3] == 0 &&
            std::abs(gate - 0.26894142F) < 1e-6F, "masked best/gate");
    std::mt19937_64 rng(1);
    EdgeAudit audit;
    static_cast<void>(engine.choose(SatId{0}, x, mask, rng, std::nullopt, nullptr, &audit));
    require(audit.gate_count == 1 && audit.gate_sum == gate &&
            std::abs(audit.prior_sum + 2 * gate * std::log(2.0)) < 1e-5,
            "gate did not scale prior");
    std::swap(x[1], x[41]);
    q = engine.forward(SatId{0}, x, &gate, &mask);
    require(q[1] == 3 && q[2] == 7, "best permutation");
    mask[2] = false;
    q = engine.forward(SatId{0}, x, &gate, &mask);
    require(q[1] == 5, "singleton must have zero sibling difference");
}

QValues reference_edge_mean_scores(const ModelConfig& config,
                                   const std::vector<float>& weights,
                                   const std::vector<float>& observation) {
    const std::size_t h1 = config.hidden1;
    const std::size_t h2 = config.hidden2;
    const std::size_t parent_count = config.parent_width();
    const std::size_t first_input =
        parent_count + (config.edge_two_hop ? edge_child_hidden : 0U);
    const std::size_t second_input = config.siblings() ? 2U * h1 : h1;
    const std::size_t child_block = edge_child_hidden * (edge_child_features + 1U);
    const float* child_w = weights.data();
    const float* child_b = child_w + edge_child_hidden * edge_child_features;
    const float* mlp = weights.data() + (config.edge_two_hop ? child_block : 0U);
    const float* w1 = mlp;
    const float* b1 = w1 + first_input * h1;
    const float* w2 = b1 + h1;
    const float* b2 = w2 + second_input * h2;
    const float* w3 = b2 + h2;
    const float* b3 = w3 + h2;
    const std::size_t row_width = observation.size() / 4U;
    std::array<std::vector<double>, 4> hidden;
    std::array<bool, 4> valid{};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        const float* row = observation.data() + edge * row_width;
        if (row[0] == 0.0F) {
            continue;
        }
        valid[edge] = true;
        std::vector<double> features(first_input, 0.0);
        for (std::size_t i = 0; i < parent_count; ++i) {
            features[i] = static_cast<double>(row[i]);
        }
        if (config.edge_two_hop) {
            for (std::size_t i = 0; i < edge_children; ++i) {
                const float* child = row + parent_count + i * edge_child_features;
                if (child[0] == 0.0F) {
                    continue;
                }
                for (std::size_t h = 0; h < edge_child_hidden; ++h) {
                    double value = static_cast<double>(child_b[h]);
                    for (std::size_t j = 0; j < edge_child_features; ++j) {
                        value += static_cast<double>(child_w[h * edge_child_features + j]) *
                                 static_cast<double>(child[j]);
                    }
                    features[parent_count + h] =
                        std::max(features[parent_count + h], value);
                }
            }
        }
        hidden[edge].assign(h1, 0.0);
        for (std::size_t out = 0; out < h1; ++out) {
            double sum = static_cast<double>(b1[out]);
            for (std::size_t in = 0; in < first_input; ++in) {
                sum += static_cast<double>(w1[out * first_input + in]) * features[in];
            }
            hidden[edge][out] = std::max(0.0, sum);
        }
    }
    std::vector<double> mean(h1, 0.0);
    std::size_t count = 0;
    for (std::size_t edge = 0; edge < 4; ++edge) {
        if (!valid[edge]) {
            continue;
        }
        ++count;
        for (std::size_t i = 0; i < h1; ++i) {
            mean[i] += hidden[edge][i];
        }
    }
    for (double& value : mean) {
        value /= static_cast<double>(count);
    }
    QValues result{};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        if (!valid[edge]) {
            continue;
        }
        std::vector<double> second(h2, 0.0);
        for (std::size_t out = 0; out < h2; ++out) {
            double sum = static_cast<double>(b2[out]);
            const float* row = w2 + out * second_input;
            for (std::size_t i = 0; i < h1; ++i) {
                sum += static_cast<double>(row[i]) * hidden[edge][i];
            }
            for (std::size_t i = 0; i < h1; ++i) {
                sum += static_cast<double>(row[h1 + i]) * (hidden[edge][i] - mean[i]);
            }
            second[out] = std::max(0.0, sum);
        }
        double value = static_cast<double>(b3[0]);
        for (std::size_t i = 0; i < h2; ++i) {
            value += static_cast<double>(w3[i]) * second[i];
        }
        result[edge + 1] = static_cast<float>(value);
    }
    return result;
}

void test_dense_width_precision() {
    const std::array<std::size_t, 7> widths{1, 7, 15, 22, 37, 64, 128};
    for (const std::size_t width : widths) {
        ModelConfig config;
        config.observation = ObservationKind::flat_mean;
        config.hidden1 = static_cast<std::uint32_t>(width);
        config.hidden2 = static_cast<std::uint32_t>(width);
        std::vector<float> weights(weights_per_agent(config));
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<float>(0.07 * std::sin(static_cast<double>(i + 1) * 0.31));
        }
        InferenceEngine engine(config, 1);
        engine.sync(weights);
        std::vector<float> input(14, 0.0F);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>(0.11 * std::cos(static_cast<double>(i + 1) * 0.23));
        }
        const QValues actual = engine.forward(SatId{0}, input);
        const std::size_t h1 = width;
        const std::size_t h2 = width;
        const float* w1 = weights.data();
        const float* b1 = w1 + h1 * 14;
        const float* w2 = b1 + h1;
        const float* b2 = w2 + h2 * h1;
        const float* w3 = b2 + h2;
        const float* b3 = w3 + 5 * h2;
        std::vector<double> first(h1, 0.0);
        for (std::size_t out = 0; out < h1; ++out) {
            double sum = b1[out];
            for (std::size_t in = 0; in < 14; ++in) {
                sum += static_cast<double>(w1[out * 14 + in]) * input[in];
            }
            first[out] = std::max(0.0, sum);
        }
        std::vector<double> second(h2, 0.0);
        for (std::size_t out = 0; out < h2; ++out) {
            double sum = b2[out];
            for (std::size_t in = 0; in < h1; ++in) {
                sum += static_cast<double>(w2[out * h1 + in]) * first[in];
            }
            second[out] = std::max(0.0, sum);
        }
        QValues expected{};
        for (std::size_t out = 0; out < 5; ++out) {
            double sum = b3[out];
            for (std::size_t in = 0; in < h2; ++in) {
                sum += static_cast<double>(w3[out * h2 + in]) * second[in];
            }
            expected[out] = static_cast<float>(sum);
        }
        for (std::size_t action = 0; action < 5; ++action) {
            require(std::abs(actual[action] - expected[action]) < 1.0e-5F,
                    "dense width precision differs from the reference scalar stack");
        }
    }
}

void test_edge_sibling_mean_reference_and_permutations() {
    for (const bool two_hop : {false, true}) {
        ModelConfig config;
        config.observation = ObservationKind::edge_tree;
        config.scope = AgentScope::shared;
        config.policy_mode = PolicyMode::q_greedy;
        config.hidden1 = 8;
        config.hidden2 = 6;
        config.edge_two_hop = two_hop;
        config.edge_sibling_context = true;
        InferenceEngine engine(config, 1);
        std::vector<float> weights(weights_per_agent(config));
        for (std::size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<float>(
                0.06 * std::sin(static_cast<double>(i + 1) * 0.37) +
                0.02 * std::cos(static_cast<double>(i) * 0.13));
        }
        engine.sync(weights);
        const std::size_t row_width = edge_row_width;
        std::vector<float> observation(4 * row_width, 0.0F);
        const std::array<std::size_t, 3> active{0, 1, 3};
        std::size_t counter = 0;
        for (std::size_t dir : active) {
            float* row = observation.data() + dir * row_width;
            row[0] = 1.0F;
            for (std::size_t i = 1; i < row_width; ++i) {
                row[i] = static_cast<float>(
                    static_cast<int>((counter * 7 + i) % 17) - 8) / 40.0F;
            }
            ++counter;
        }
        const QValues base = engine.forward(SatId{0}, observation);
        const QValues reference =
            reference_edge_mean_scores(config, weights, observation);
        for (std::size_t action = 0; action < 5; ++action) {
            require(std::abs(base[action] - reference[action]) < 1.0e-5F,
                    "sibling mean edge scorer differs from the scalar reference");
        }
        std::array<std::size_t, 4> permutation{0, 1, 2, 3};
        std::size_t permutation_count = 0;
        do {
            std::vector<float> moved(observation.size(), 0.0F);
            for (std::size_t dst = 0; dst < 4; ++dst) {
                std::copy_n(observation.begin() + permutation[dst] * row_width,
                            row_width, moved.begin() + dst * row_width);
            }
            const QValues permuted = engine.forward(SatId{0}, moved);
            for (std::size_t dst = 0; dst < 4; ++dst) {
                require(permuted[dst + 1] == base[permutation[dst] + 1],
                        "sibling mean edge scorer was not bitwise permutation equivariant");
            }
            ++permutation_count;
        } while (std::next_permutation(permutation.begin(), permutation.end()));
        require(permutation_count == 24,
                "edge permutation test did not cover all 24 permutations");
    }
}

void test_gated_mean_permutation_bitwise() {
    ModelConfig config;
    config.observation = ObservationKind::edge_tree;
    config.scope = AgentScope::shared;
    config.policy_mode = PolicyMode::q_greedy;
    config.hidden1 = 1;
    config.hidden2 = 4;
    config.edge_sibling_mode = "mean";
    config.edge_prior_gating = true;
    InferenceEngine engine(config, 1);
    const std::size_t h1 = config.hidden1;
    const std::size_t first_input = config.parent_width();
    const std::size_t second_input = 2U * h1;
    const std::size_t b1_offset = first_input * h1;
    const std::size_t w2_offset = b1_offset + h1;
    const std::size_t b2_offset = w2_offset + config.hidden2 * second_input;
    const std::size_t w3_offset = b2_offset + config.hidden2;
    std::vector<float> weights(weights_per_agent(config), 0.0F);
    weights[1] = 1.0F;
    weights[w2_offset + 1] = -1.0F;
    weights[w3_offset] = 1.0F;
    engine.sync(weights);
    const std::size_t row_width = edge_row_width;
    std::vector<float> observation(4 * row_width, 0.0F);
    const float tiny = std::ldexp(1.0F, -24);
    const std::array<float, 4> hidden_values{1.0F, tiny, tiny, 0.0F};
    for (std::size_t edge = 0; edge < 4; ++edge) {
        observation[edge * row_width] = 1.0F;
        observation[edge * row_width + 1] = hidden_values[edge];
    }
    const QValues base = engine.forward(SatId{0}, observation);
    require(std::abs(base[4] - 0.25F) < 1.0e-6F,
            "gated mean regression setup produced an unexpected score");
    std::array<std::size_t, 4> permutation{0, 1, 2, 3};
    std::size_t permutation_count = 0;
    do {
        std::vector<float> moved(observation.size(), 0.0F);
        for (std::size_t dst = 0; dst < 4; ++dst) {
            std::copy_n(observation.begin() + permutation[dst] * row_width,
                        row_width, moved.begin() + dst * row_width);
        }
        const QValues permuted = engine.forward(SatId{0}, moved);
        for (std::size_t dst = 0; dst < 4; ++dst) {
            require(permuted[dst + 1] == base[permutation[dst] + 1],
                    "gated mean edge scorer was not bitwise permutation equivariant");
        }
        ++permutation_count;
    } while (std::next_permutation(permutation.begin(), permutation.end()));
    require(permutation_count == 24,
            "gated mean permutation test did not cover all 24 permutations");
}

void test_legal_argmax() {
    ActionMask legal{false, true, true, false, false};
    const QValues tie{1.0F, 4.0F, 4.0F, 8.0F, 9.0F};
    require(legal_argmax(tie, legal) == Action::north,
            "legal argmax did not use stable action order");
    legal.fill(false);
    expect_throw([&] { static_cast<void>(legal_argmax(tie, legal)); },
                 "empty legal-action mask was accepted");
    const QValues non_finite{0.0F, std::numeric_limits<float>::infinity(),
                             0.0F, 0.0F, 0.0F};
    legal[1] = true;
    expect_throw([&] { static_cast<void>(legal_argmax(non_finite, legal)); },
                 "non-finite Q value was accepted");
}

} // namespace

int main() {
    test_mlp_and_weight_contracts();
    test_per_satellite_partial_and_atomic_sync();
    test_gat_layer_contract_and_stride();
    test_gat_padding_and_sparse_edges();
    test_gat_root_and_peer_share_queue_semantics();
#ifdef LEO_TEST_OBSERVATIONS
    test_neighbor_observation_direction_coordinates();
#endif
    test_replay_wrap_random_and_validation();
    test_queue_reward_requires_actual_wait();
    test_normalized_wait_cost_contract();
    test_stochastic_and_residual_choice();
    test_edge_sibling_permutation_and_extended_width();
    test_edge_sibling_mean_reference_and_permutations();
    test_gated_mean_permutation_bitwise();
    test_dense_width_precision();
    test_best_features();
    test_phys_ignores_legacy_sibling_flag();
    test_best_and_gate();
    test_legal_argmax();
    std::cout << "worker-3 native inference/replay tests passed\n";
}
