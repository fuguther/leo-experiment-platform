"""Explicit CPU diagnostic for 02_primal. Never imported by a routing policy.

The source worker runs separately, consumes numeric NPZ tapes, and only
imports sat_net after verifying its checkout. No simulation or training job
is launched. The event probe drives individual callbacks on fixed inputs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PIN = "8085ddc23f122369853d1eb8b293f1b970f10511"
ROOT = Path(os.environ.get("PRIMAL_UPSTREAM_ROOT", "/tmp/leo_ext_repos/02_primal"))
DIAGNOSTIC = dict(diagnostic_only=True, information_model="upstream_native",
                  causal_50ms=False, formal_eligible=False, mask_semantics="masked_fill_-1e-8",
                  queue_semantics="original_event_additions")


class UpstreamCallbacks:
    """Diagnostic bridge from RoutingEnvAsync to a ported learner and its ring."""

    def __init__(self, trainer, replay, *, training=True):
        from .primal_fidelity import UPSTREAM

        if trainer.config.profile != UPSTREAM:
            raise ValueError("live upstream telemetry requires the upstream diagnostic profile")
        self.trainer, self.replay, self.training = trainer, replay, training

    def is_train(self):
        return self.training

    def route(self, obs, info):
        return self.trainer.act(obs, info["action_mask"], eval_mode=not self.training), None

    def on_action_over(self, packet):
        from .primal_fidelity import DELAY_NORM_MS, reward_cost, target_cost

        if not self.training:
            return
        cfg = self.trainer.config
        a = packet.last_action
        if a.delay_norm != DELAY_NORM_MS:
            raise ValueError("unexpected upstream delay normalization")
        reward, cost = reward_cost(
            reached_goal=a.reached_goal, progress_gain=a.progress_gain,
            current_progress=a.current_progress, action_delay_ms=a.action_delay,
            queue_ms=a.queue_delay, size_mbit=packet.size, ttl=packet.ttl,
        )
        budget = target_cost(packet.ttl_max, cfg.discount_cost, cfg.cost_limit_ms)
        self.replay.add(a.state, a.action, a.action_mask, reward, cost, a.done,
                        a.truncated, a.next_state, a.next_action_mask, budget)

    def on_episode_over(self, packet):
        pass  # Packet termination does not reset the shared learner.

    def on_train_signal(self):
        if self.training:
            return self.trainer.on_train_tick(self.replay)


def run_reference(directory):
    """Run a fixed-index replay tape in a fresh interpreter, inheriting CPU isolation."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([env.get("PRIMAL_ORACLE_PYTHON", sys.executable), "-B", __file__,
                    str(ROOT.resolve()), str(directory)], env=env, check=True)


def _defer_unused_dependencies():
    """For the fixed-input worker only. Fail on access to any unavailable API.

    sat_net eagerly imports its graph builder, geodetic projection, reporting
    and image readers even when driving a few callbacks with projected inputs.
    An explicitly provisioned oracle interpreter always uses normal imports.
    """
    if "PRIMAL_ORACLE_PYTHON" in os.environ or os.environ.get("REQUIRE_UPSTREAM_PARITY") == "1":
        return

    class Unavailable:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("external dependency required for this upstream operation")

    bindings = {"rustworkx": {}, "pandas": {}, "PIL": {"Image": Unavailable},
                "astropy": {"units": ModuleType("astropy.units"),
                            "coordinates": ModuleType("astropy.coordinates")},
                "tensorboard": {"SummaryWriter": Unavailable}}
    for package, attributes in bindings.items():
        if importlib.util.find_spec(package) is not None:
            continue
        name = "torch.utils.tensorboard" if package == "tensorboard" else package
        print(f"Fixed-input probe only: {package} unavailable, its APIs cannot be used", file=sys.stderr)
        module = ModuleType(name)
        vars(module).update(attributes)
        sys.modules[name] = module
        if package == "astropy":
            module.coordinates.EarthLocation = Unavailable
            sys.modules["astropy.coordinates"] = module.coordinates
            sys.modules["astropy.units"] = module.units


def _import_source(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain", "--", "sat_net", "configs"):
        raise RuntimeError("expected clean 02_primal@" + PIN)
    _defer_unused_dependencies()
    sys.path.insert(0, str(root))
    from sat_net.nn import (DiscretePolicy, TwinCritic, IQN, ReplayBuffer,
                            calc_heuristic_entropy, quantile_huber_loss, sample_taus, soft_update)
    from sat_net.solver.primal_cvar import PrimalCVaRAgent
    from sat_net.solver.primal_avg import PrimalAvgAgent
    from sat_net.routing_env import RoutingEnvAsync
    from sat_net.util import NamedDict

    for name, mod in sys.modules.items():
        if name.startswith("sat_net.") and not Path(mod.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"unexpected upstream module {name}")
    return SimpleNamespace(avg=PrimalAvgAgent, cvar=PrimalCVaRAgent,
                           env=RoutingEnvAsync, record=NamedDict)


def snapshot(networks, optimizers):
    """All named parameters, buffers, Adam tensors and parameter group options."""
    data = {}
    for name, module in networks.items():
        for key, value in module.state_dict().items():
            data[f"{name}.{key}"] = value.numpy().copy()
    for name, optimizer in optimizers.items():
        state = optimizer.state_dict()
        data[name + ".groups"] = json.dumps(state["param_groups"], sort_keys=True)
        for i, slots in state["state"].items():
            for key, value in slots.items():
                data[f"{name}.{key}.{i}"] = value.numpy().copy()
        if name in ("alpha", "lambda"):
            data[name + ".raw"] = optimizer.param_groups[0]["params"][0].detach().numpy().copy()
    return data


def capture_step(networks, optimizers, update, huber_module, *, layers=False):
    """Observe the real operations; hooks only copy tensors, never replace results."""
    out, handles = {}, []
    backward = torch.Tensor.backward
    clip = torch.nn.utils.clip_grad_norm_
    mse = torch.nn.functional.mse_loss
    huber = huber_module.quantile_huber_loss

    def record(name, value):
        out[name] = value.detach().numpy().copy()

    def observe_loss(tensor, *args, **kwargs):
        record(f"loss.{len(losses)}", tensor)
        losses.append(tensor.item())
        return backward(tensor, *args, **kwargs)

    def observe_clip(params, *args, **kwargs):
        norm = clip(params, *args, **kwargs)
        record(f"norm.{len(losses)}", norm)
        return norm

    def observe_mse(pred, target, *args, **kwargs):
        record(f"target.{len(losses)}", target)
        return mse(pred, target, *args, **kwargs)

    def observe_huber(pred, target, taus, *args, **kwargs):
        record("target.quantiles", target)
        record("huber.predictions", pred)
        record("huber.fractions", taus)
        return huber(pred, target, taus, *args, **kwargs)

    def before_step(opt, args, kwargs):
        name = next(k for k, v in optimizers.items() if v is opt)
        order.append(name)
        for i, param in enumerate(opt.param_groups[0]["params"]):
            record(f"clipped.{name}.{i}", param.grad)

    def trace_forward(stack, name):
        # Upstream calls .forward directly, bypassing top-level forward hooks.
        module = networks[name]
        forward = module.forward

        def observed(*args):
            key = f"{name}.{len(losses)}"
            values = forward(*args)
            if isinstance(values, tuple):
                record("minimum." + key, values[0])
            elif name == "actor":
                record("logits." + key, values)
            else:
                record("taus." + key, args[1])
                record("quantiles." + key, values)
            return values
        stack.enter_context(patch.object(module, "forward", observed))

    def observe_layer(name):
        def hook(module, inputs, output):
            record(f"layer.{name}.{len(losses)}", output)
            if name.endswith(("quantile_net", "value_net")):
                record(f"input.{name}.{len(losses)}", inputs[0])
        return hook

    losses, order = [], []
    for name, opt in optimizers.items():
        handles.append(opt.register_step_pre_hook(before_step))
        for i, param in enumerate(opt.param_groups[0]["params"]):
            key = f"gradient.{name}.{i}"
            handles.append(param.register_hook(lambda grad, k=key: record(k, grad)))
    if layers:
        for name, net in networks.items():
            for path, module in net.named_modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.ReLU, torch.nn.Sequential)):
                    handles.append(module.register_forward_hook(observe_layer(name + "." + path)))
    try:
        with (ExitStack() as stack,
              patch.object(torch.Tensor, "backward", observe_loss),
              patch.object(torch.nn.utils, "clip_grad_norm_", observe_clip),
              patch.object(torch.nn.functional, "mse_loss", observe_mse),
              patch.object(huber_module, "quantile_huber_loss", observe_huber)):
            for name in networks:
                trace_forward(stack, name)
            update()
    finally:
        for handle in handles:
            handle.remove()
    out["order"] = ",".join(order)
    out.update(snapshot(networks, optimizers))
    return out


def _events(source):
    """Exercise actual Node, Link, scheduler, observation and settlement callbacks."""
    from sat_net import Node, Link, DataBlock, TrafficRegion
    from sat_net.event import EventScheduler
    from sat_net.geometric import calculate_orbital_period

    env = source.env.__new__(source.env)
    env.delay_norm, env.default_ttl, env.obs_dim, env.access_data_rate = 100., 64, 94, 1.
    env.traffic_model = {i: TrafficRegion(i, str(i), 0., lon, 1.) for i, lon in enumerate((90., 0.))}
    env.stats = SimpleNamespace(on_packet_finished=lambda packet: None)
    env.delivered_packets, env.dropped_packets = [], []
    results = {}
    for case in ("deliver", "reject", "cancel", "lost", "full", "horizon"):
        env.current_time = 30.
        env.scheduler = EventScheduler()
        nodes = {i: Node(str(i), .01 if case == "full" and i == 1 else 16 + i,
                         i, np.array([6971., i * 100., i * 20.])) for i in range(5)}
        for i, node in nodes.items():
            node._projected_pos = (45. - 5 * i, 0.)
            for j, other in nodes.items():
                if i != j:
                    link = Link(node, other, .01 if j == 3 else 16., j + 1., .05)
                    link.link_free_time = 39. + j
                    node.add_outgoing_link(link)
        directions = {"ISL_" + d: {i: (i + j) % 5 for i in nodes}
                      for j, d in enumerate("NESW", 1)}
        env.network = SimpleNamespace(
            nodes=nodes, satellites=nodes, orbit_radius=6971., orbit_cycle=calculate_orbital_period(600),
            get_nearest_satellite_for_position=lambda pos: (nodes[0], 600.),
            get_link=lambda i, j: nodes[i].outgoing_links[j],
            can_satellite_serve_position=lambda i, pos: i == 1, **directions)
        rows = []
        env.current_solver = SimpleNamespace(route=lambda **kwargs: (0, None),
                                             on_action_over=lambda p: rows.append(p.last_action),
                                             on_episode_over=lambda p: None)
        p = DataBlock(12, None, True, .064, 100., 5., 64, 0, 1)
        env._attach_flowlet_to_access_satellite(p)
        p.current_location, p.path, p.ttl = 0, [4, 0], 10
        nodes[0].receive(p)
        link = nodes[0].outgoing_links[1]
        link.is_connected = case != "reject"
        if case == "deliver":
            results["missing"] = env._get_observation(nodes[0], p)
            p.trajectory = [source.record(dict(action=3, node_id=2)), source.record(dict(action=2, node_id=4))]
            results["obs"] = env._get_observation(nodes[0], p)
            results["mask"] = env._get_action_mask(nodes[0], p)
            p.path = [1, 0]
            results["reverse"] = env._get_action_mask(nodes[0], p)
        env._process_data_block(nodes[0], p)
        if case == "horizon":
            results[case] = [len(rows), int(p.dropped), int(p.last_action is not None)]
            continue
        if case == "cancel":
            env._on_link_disconnected(link)
        elif case != "reject":
            event = env.scheduler.pop_event()
            env.current_time = event.time
            env._handle_transmit_end(event)
            if case == "lost":
                env._on_link_disconnected(link)
            else:
                event = env.scheduler.pop_event()
                env.current_time = event.time
                env._handle_data_fowarded(event)
        row, = rows
        results[case] = [row.queue_delay, p.queue_delay, p.ttl, row.reached_goal,
                         row.action_delay, row.progress_gain, row.current_progress, p.initial_gcd]
        if case == "deliver":
            results["history"] = row.next_state[22:26]
    env.traffic_model[0] = env.traffic_model[1]
    env._attach_flowlet_to_access_satellite(p)
    results["zero"] = p.initial_gcd
    return results


def _replay_probe(agent, source):
    replay = agent.replay_buffer
    rows = []
    for i, (gain, goal, delay, wait) in enumerate(((0., 0, 10, 0), (.2, 0, 10, 0),
                                                  (.1, 1, 20, 5), (0., -1, 10, 20),
                                                  (.05, 0, 15, 20))):
        action = source.record(dict(state=np.full(94, i), action=i % 4, action_mask=[1, 1, 0, 0],
                                    next_state=np.zeros(94), next_action_mask=[0]*4, done=bool(goal),
                                    truncated=False, progress_gain=gain, reached_goal=goal,
                                    action_delay=delay, queue_delay=wait, current_progress=.5, delay_norm=100.))
        index = replay.ptr
        agent.store_experience(source.record(dict(size=.064, ttl=10 if goal == -1 else 64,
                                                  ttl_max=64, last_action=action)))
        rows.append([replay.rewards[index, 0], replay.costs[index, 0], replay.target_costs[index, 0]])
    np.random.seed(9)
    return dict(rows=rows, pointer=replay.ptr, ring=replay.states[:, 0],
                sample=replay.sample(3).states[:, 0].numpy())


def _worker(root, directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = _import_source(root.resolve())
    np.savez(directory / "events.npz", torch_version=str(torch.__version__), **_events(source))
    for variant in ("avg", "cvar"):
        cfg = source.record(json.loads((root / "configs" / f"primal_{variant}.json").read_text()))
        cfg.device = "cpu"
        cfg.buffer_size = 3  # Probe ring wrap before injecting fixed-index training batches.
        torch.default_generator.manual_seed(123)
        agent = getattr(source, variant)(94, 4, cfg)
        nets = dict(actor=agent.actor, reward=agent.Qr, reward_target=agent.Qr_target,
                    cost=agent.Qc, cost_target=agent.Qc_target)
        opts = dict(actor=agent.opt_actor, reward=agent.opt_Qr, cost=agent.opt_Qc,
                    alpha=agent.opt_log_alpha, **{"lambda": agent.opt_log_lambda})
        init = snapshot(nets, opts)
        init["entropy"] = agent.target_entropy
        init.update(_replay_probe(agent, source))
        init["actions"] = [agent.act(np.zeros(94), np.ones(4), eval_mode=True) for _ in range(16)]
        init["rng"] = torch.get_rng_state().numpy()
        np.savez(directory / f"{variant}.npz", **init)
        from sat_net.solver import primal_cvar
        from sat_net.nn import Batch
        for k in range(299998, 300003):
            n = 2048 if variant == "cvar" and k == 300000 else 8
            with np.load(directory / f"batch{n}.npz", allow_pickle=False) as tape:
                batch = Batch(**{key: torch.from_numpy(tape[key]) for key in tape.files})
            agent.batch_size = n
            agent.training_steps = k - 1
            agent.replay_buffer = _FixedBatch(batch)
            result = capture_step(nets, opts, agent.learn, primal_cvar, layers=(k == 299998))
            result.update(rng=torch.get_rng_state().numpy(), step=agent.training_steps)
            np.savez(directory / f"{variant}{k}.npz", **result)


class _FixedBatch:
    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 10_000

    def sample(self, size):
        assert size == len(self.batch.states)
        return self.batch


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]))
