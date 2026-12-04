#include "leo_core/kernel.hpp"

#include <type_traits>

using namespace leo_core;

static_assert(!std::is_convertible_v<SatId, CellId>);
static_assert(!std::is_copy_constructible_v<LocalCache>);
static_assert(sizeof(Event) == 32);
static_assert(index(Action::deliver) == 0 && index(action(Direction::west)) == 4);
static_assert(opposite(opposite(Direction::east)) == Direction::east);
static_assert(observation_width(ObservationKind::flat_mean) == 14);
static_assert(observation_width(ObservationKind::gat) == 1738);

static_assert(SimConfig{}.tie_break == TieBreak::flow_hash);
static_assert(SimConfig{}.granularity == DecisionGranularity::packet);
static_assert(SimConfig{}.proc_delay_s == 0.0);
static_assert(SimConfig{}.warmup_s == 0.0);
static_assert(OrbitConfig{}.topology_kind == TopologyKind::grid_4isl);
static_assert(LinkConfig{}.drop_policy == DropPolicy::drop_tail);
static_assert(ControlConfig{}.trigger == ControlTrigger::periodic);
static_assert(ModelConfig{}.policy_mode == PolicyMode::q_greedy);
static_assert(graph_valid_feature < graph_features);
static_assert(std::is_same_v<decltype(ReplayBatch::costs), std::span<const float>>);
static_assert(std::is_same_v<decltype(LinkState::waiting_control_bits), Bits>);
static_assert(std::is_same_v<decltype(RunSummary::head_drop_bits), Bits>);

int main() {}
