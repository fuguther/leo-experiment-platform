"""Native v2 integration regressions for topology and decision event bounds."""
import pytest

import _leo_core as core


def config_for(satellites):
    config = core.SimConfig()
    config.orbit.satellites = satellites
    config.orbit.planes = 1
    config.orbit.inclination_deg = 0
    config.orbit.geometry_loss = False
    config.orbit.max_isl_intra_km = 20000
    config.orbit.max_isl_inter_km = 20000
    config.duration_s = .2
    config.control.enabled = False
    config.packet_pool_capacity = 1
    return config


def arrival():
    packet = core.PacketArrival()
    packet.emit_time_s = .02
    packet.src_cell = 0
    packet.dst_cell = 1
    packet.flow_id = 3
    packet.bits = 12000
    return packet


def test_topology_and_external_ephemeris_drive_the_same_simulation():
    cfg = config_for(2)
    topology = core.Topology([[1, None, None, None], [None, 0, None, None]])
    table = core.EphemerisTable()
    table.dt_s = .2
    table.steps = 2
    table.satellites = 2
    table.ecef_km = [core.Vec3(6921, 0, 0), core.Vec3(-6921, 0, 0)] * 2
    cells = [core.GroundPoint(0, 0), core.GroundPoint(0, 180)]
    simulation = core.Simulation(
        cfg, cells, [arrival()], [], core.RoutingKind.shortest_delay, core.LearningConfig(),
        ephemeris=table, topology=topology,
    )
    simulation.run_until(cfg.duration_s)
    stats = simulation.finalize_typed()
    assert stats.mean_hops == 1
    assert stats.ledger.packets[0] == sum(stats.ledger.packets) == 1
    assert stats.ledger.bits[0] == sum(stats.ledger.bits) == 12000


@pytest.mark.parametrize("adjacency", [
    [[1, None], [None, 0]],
    [[1, None, None, None], [0, None, None, None]],
    [[-1, None, None, None]],
    [[True, None, None, None]],
    [[2**32, None, None, None]],
])
def test_invalid_link_slot_table_is_rejected(adjacency):
    with pytest.raises((TypeError, ValueError, OverflowError)):
        core.Topology(adjacency)


def test_topology_checks_the_integer_value_even_if_comparison_is_overridden():
    class MisleadingInteger(int):
        def __gt__(self, other):
            return False

    with pytest.raises((TypeError, ValueError, OverflowError)):
        core.Topology([[1, None, None, None],
                       [None, MisleadingInteger(2**32), None, None]])


def test_decision_event_uses_satellite_count_instead_of_packet_capacity():
    cfg = config_for(6)
    cfg.proc_delay_s = .003
    cells = [core.GroundPoint(0, 180), core.GroundPoint(0, 179.9)]
    sim = core.Simulation(cfg, cells, [arrival()], [], core.RoutingKind.shortest_hop)
    sim.run_until(cfg.duration_s)
    stats = sim.finalize_typed()
    assert stats.ledger.packets[0] == 1
    assert stats.mean_proc_wait_s == pytest.approx(.003)
