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

int main() {}
