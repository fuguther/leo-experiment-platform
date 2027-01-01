"""Route B release checks against the local native extension and pinned baseline."""
import copy
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import _leo_core as core
from leo_fast import config, experiment_runner as er, models
from leo_fast.runner import create_simulation
from leo_fast.trainer import PyTorchDDQNTrainer, _digest
from leo_fast.tests.test_v2_baselines_scenarios import ring_config


def profile(arm="D", mode="best", width=8):
    raw = ring_config("learned")
    raw.update(warmup_s=0, duration_s=2, seed=5001, granularity="packet")
    raw["control"].update(vis_k=2, enable_ddv=True, rl_use_causal_queue_pred=True,
                          local_telemetry_mode="snapshot", ddv_beta_q=2 if arm == "A" else 4)
    raw["learning"] = dict(
        mode="train", reward={"kind": "delivery_prob"}, replay_capacity_per_agent=65536,
        replay_retention_mode="unbiased_equal_prob", replay_strata=4, replay_retention_prob=1,
        replay_insert_stride=1, batch_size=256, grad_clip_norm=1, epsilon_continuous=False,
        epsilon_start=.02, epsilon_end=.02, edge_recent_hops=8, certified_hop_feasibility_mask=True,
        edge_capacity_price=arm == "D", edge_flow_marks=arm == "D", edge_round_replay=True,
        model=dict(observation="edge_tree", hidden1=width, hidden2=width, edge_two_hop=True,
                   edge_sibling_mode=mode, edge_horizon_features=True,
                   edge_schema="edge_tree_v1" if arm == "A" else "edge_tree_v2",
                   edge_terminal=arm in "CD", edge_distributional_bins=16 if arm in "AB" else 0))
    if arm in "AB":
        raw["learning"].update(sdsrl_utility_kind="deadline_tail", sdsrl_overtaking_gate="prev_utility",
                               sdsrl_overtaking_weight=.15)
    return raw


CELLS = ((0., 0.), (0., 180.))


def collect(raw, weights, episode, n=96, reverse=False):
    raw = copy.deepcopy(raw)
    raw["seed"] = er._derive_episode_seed(raw["seed"], episode)
    trace = [(.2 + i*.9/max(n, 1), 0, 1, 12000 if not reverse else 8000, i % 4) for i in range(n)]
    sim = create_simulation(raw, CELLS, trace)
    sim.set_episode_metadata(episode, episode % 4, episode * 2.)
    sim.sync_weights(weights)
    for call in (sim.run_until_train_ready, sim.take_round_store, lambda: sim.sample_replay(0, 1),
                 lambda: sim.sync_weights(weights)):
        with pytest.raises(RuntimeError):
            call()
    sim.run_until(2.)
    assert sim.done()
    summary = sim.finalize()
    assert summary["training_batches"] == 0
    assert sim.finalize()["ledger"] == summary["ledger"]
    store = sim.take_round_store()
    with pytest.raises(RuntimeError):
        sim.take_round_store()
    if store.terminal:
        assert summary["transitions"] == 0
        assert len(store.ledger) == min(4096, n)
    return store


def test_fresh_balanced_round(monkeypatch):
    raw = profile()
    trainer = PyTorchDDQNTrainer(raw)
    for n in (0,1,3):
        with pytest.raises(ValueError):
            trainer.begin_round(0,n)
    w = trainer.begin_round(0)
    for n in (0,4095,4096,8192):
        store = collect(raw,w,0,n)
        ids = [row[0] for row in store.ledger]
        assert store.emissions == [n] and len(set(ids)) == min(n,4096)
        expected = list(range(min(n,4096)))
        for rank in range(4097, n+1):
            j = fold(store.seed,3,0,rank,0) % rank
            if j < 4096:
                expected[j] = rank-1
        assert ids == sorted(expected)
        if n == 8192:
            assert ids == [row[0] for row in collect(raw,w,0,n,True).ledger]
    stores = [collect(raw,w,i) for i in range(4)]
    assert min(len(s.eligible) for s in stores) >= 64
    old = _digest(trainer._old)
    checksums = set()
    calls = []
    hist = np.zeros(3)
    step = trainer._terminal_step
    def checked(batch):
        assert _digest(trainer._old) == old
        assert len(np.unique(batch["regime"])) == 4
        for r in range(4):
            rows = batch["regime"] == r
            assert rows.sum() == 64 and np.unique(batch["trace"][rows]).size == 64
            assert (batch["episode"][rows] == r).all()
        assert trainer._teacher is None if len(calls) < 256 else not trainer._teacher.training
        if trainer._teacher is not None:
            checksums.add(_digest(trainer._teacher))
            assert not any(p.requires_grad for p in trainer._teacher.parameters())
        hist[:] += np.bincount(batch["h"][batch["H"]==3], minlength=4)[1:]
        calls.append(1)
        return step(batch)
    monkeypatch.setattr(trainer, "_terminal_step", checked)
    report = trainer.fit_round(stores)
    assert report["optimizer_steps"] == len(calls) == trainer.train_counts[0] == 512
    assert report["old_sha256"] == old and checksums == {report["teacher_sha256"]}
    assert not stores and report["unique_packets"] == 384
    assert np.all(abs(hist/hist.sum()-1/3) < .01)
    for arm in "AB":
        raw = profile(arm)
        trainer = PyTorchDDQNTrainer(raw)
        w = trainer.begin_round(0,2)
        stores = [collect(raw,w,i) for i in range(4)]
        for i,store in enumerate(stores):
            assert 64 <= len(store.eligible) <= 16384
            batch = store.gather(store.eligible[:64])
            assert (batch["regime_id"] == i).all() and "next_prev_pmf" in batch
            if arm == "B":
                assert batch["states"].shape == (64,204)
                assert not batch["states"][:,28::51].any()
                np.testing.assert_array_equal(batch["states"][:,::51] != 0, batch["legal"][:,1:])
        assert trainer.fit_round(stores)["optimizer_steps"] == 2
    raw = profile()
    trainer = PyTorchDDQNTrainer(raw)
    w = trainer.begin_round(0,2)
    stores = [collect(raw,w,i) for i in (0,1,2,7)]
    with pytest.raises(ValueError, match="mismatch"):
        trainer.fit_round(stores)
    assert not stores and trainer.train_counts == (0,)


def fold(seed, *fields):
    mask = 2**64-1
    for f in fields:
        x = ((seed ^ f) + 0x9e3779b97f4a7c15) & mask
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & mask
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb & mask
        seed = x ^ (x >> 31)
    return seed


def choice(seed=42, trace=1, flow=3, persistent=True, training=False, price=0.,
           wait=.001, gap=0., tau=(0., 0., 0., 0.), mask=(False, True, True, False, False)):
    logits = np.zeros((5,36), np.float32)
    logits[1,35] = gap
    return core.terminal_choice(logits, mask, [1e6]*4, [wait]*4, tau, [price,0,0,0],
                                1e6, 12000, True, persistent, training, seed, flow, 9, trace, 1)


def test_terminal_parity():
    rng = np.random.default_rng(5)
    for mode, two in itertools.product(("best", "mean", "phys", "none"), (False, True)):
        raw = profile(mode=mode, width=64)
        raw["learning"]["model"]["edge_two_hop"] = two
        trainer = PyTorchDDQNTrainer(raw)
        bound = config.bind_config(raw)
        model = bound.learning_config.model
        engine = core.InferenceEngine(model, 1)
        w = trainer.export_flat_weights()[0]
        stride = 64*two + 64*(30+8*two) + 64*(64*(1+(mode in ("best","mean")))+1) + 36*65
        assert len(w) == stride
        engine.sync(w)
        assert w.tobytes() == engine.weights().tobytes()
        x = rng.normal(size=(4,51)).astype("f")
        x[:,0] = 1
        x[0, 29:50] = 0
        for m in range(1,16):
            legal = [False] + [bool(m & (1 << d)) for d in range(4)]
            y = engine.forward_terminal(0, x.flatten(), legal)
            z = trainer.terminal_logits(x.reshape(1,-1), [legal])[0]
            np.testing.assert_allclose(y, z, atol=1e-5, rtol=1e-5)
            assert not np.any(y[~np.array(legal)]) and not y[:,35].any()
            for row in y:
                assert abs(core.terminal_utility(row) - models.terminal_utility(torch.tensor(row)).item()) <= 1e-12
            marks = choice(mask=legal)
            for a in np.flatnonzero(legal):
                h = fold(42, 1, 3, 9, int(a))
                assert core.edge_fold(42, [1,3,9,a]) == h
                assert abs(marks.marks[a-1] + math.log(-math.log(((h >> 32)+.5)/2**32))) < 1e-12
            assert marks.action == max(np.flatnonzero(legal), key=lambda a: marks.score[a-1])
        for perm in itertools.permutations(range(4)):
            out = engine.forward_terminal(0, x[list(perm)].flatten(), legal)
            np.testing.assert_array_equal(out[1:], y[1:][list(perm)])
        with pytest.raises(ValueError):
            engine.sync(w[:-1])
        bad = w.copy()
        bad[1] = np.nan
        with pytest.raises(ValueError):
            engine.sync(bad)
        with pytest.raises(ValueError):
            engine.forward_terminal(0, np.full(204, np.nan, "f"), legal)
        with pytest.raises(ValueError):
            engine.forward_terminal(0, np.zeros(203, "f"), legal)
        with pytest.raises(ValueError):
            engine.forward_distributional(0, x.flatten(), legal)
        if mode == "best" and two:
            assert stride == 13092
            basis = np.zeros_like(w)
            basis[[0, 56, 64+29, 2432, 2496, 10688, 10752, 13056]] = .5
            trainer.load_flat_weights(basis)
            engine.sync(basis)
            x[:] = 1
            exact = engine.forward_terminal(0, x.flatten(), legal)
            np.testing.assert_array_equal(exact, trainer.terminal_logits(x.reshape(1,-1), [legal])[0])
            assert exact[1,0] == 1
        model.edge_schema = "edge_tree_v1"
        with pytest.raises(ValueError):
            core.InferenceEngine(model, 1)
    assert choice(wait=0).action == 1
    assert choice(wait=0, tau=[1,0,0,0]).action == 2
    for sign in (-1, 1):
        assert choice(wait=0, gap=sign*1e-7).action == (1 if sign > 0 else 2)
    with pytest.raises(ValueError):
        choice(gap=np.nan)


def test_deterministic_50_hop():
    for seed, hops in itertools.product(range(4), (5,50)):
        ages = np.random.default_rng(seed).uniform(0,.175,hops)
        labels = models.terminal_classes(np.full_like(ages,.175), np.ones(hops))
        assert labels.unique().tolist() == [13] and labels.double().var() == 0
        assert sum(np.full(hops, 1/hops)) == pytest.approx(1)
        target = torch.nn.functional.one_hot(labels,34).double()
        assert (target[:,13]-1).square().mean() == 0 and target[:,13].mean() == 1
    for t, idx in ((0.,0), (.175,13), (.430,21), (8.,31)):
        assert models.terminal_classes([t, np.nextafter(t, math.inf), 99., 0.], [1,1,1,2]).tolist() == [
            idx, idx+1,32,33]
    for t in (-1, math.nan, math.inf):
        with pytest.raises(ValueError):
            models.terminal_classes([t], [1])
    for state in (0,3):
        with pytest.raises(ValueError):
            models.terminal_classes([0], [state])


def test_proximal_execution(tmp_path):
    old = torch.tensor([[0.,.2,.4,0.,0.]], dtype=torch.float64)
    g = old*2
    mask = torch.tensor([[False,True,True,False,False]])
    logp = models.proximal_log_target(old,g,mask)
    torch.testing.assert_close(logp, models.proximal_log_target(old,g+9,mask))
    assert (logp[0,2]-logp[0,1]).exp() == pytest.approx(math.exp(.2+.4/.25))
    assert (logp[0,2]-logp[0,1]).exp() > math.exp(.2+.4/.5)
    singleton = mask.clone()
    singleton[:,2] = False
    assert models.policy_kl(models.proximal_log_target(old,g,singleton), old, singleton) == 0
    z = torch.zeros((1,36), requires_grad=True)
    models.terminal_loss(z,[0],[2],[1]).backward()
    assert z.grad[0,34] == .5 and z.grad[0,33] < 0 and z.grad[0,35] == 0
    assert choice(price=4).score[0] == pytest.approx(choice().score[0]-1)
    assert choice(wait=.00099999).sigma == 0 and choice().sigma == .1
    assert len({choice(trace=i).action for i in range(100)}) == 1
    assert len({choice(trace=i,persistent=False).action for i in range(100)}) == 2
    assert len({choice(flow=i).action for i in range(3)}) < 3
    assert {choice(seed=i,wait=0,gap=-.01).action for i in range(100)} == {2}
    probs = {}
    for i in range(1000):
        c = choice(trace=i, training=True)
        probs[c.action] = c.probability
        assert c.probability == (.99 if c.action == c.proposal else .01)
    assert len(probs) == 2 and sum(probs.values()) == 1
    raw = profile()
    trainer = PyTorchDDQNTrainer(raw)
    w = trainer.begin_round(0,2)
    with pytest.raises(RuntimeError):
        trainer.save_checkpoint(tmp_path/"invalid.pt")
    trainer.fit_round([collect(raw,w,i) for i in range(4)])
    path = tmp_path/"round.pt"
    trainer.save_checkpoint(path)
    restored = PyTorchDDQNTrainer(raw)
    restored.load_checkpoint(path)
    frozen = copy.deepcopy(raw)
    frozen["learning"].pop("edge_round_replay")
    frozen["learning"]["mode"] = "frozen"
    frozen_trainer = PyTorchDDQNTrainer(frozen)
    frozen_trainer.load_checkpoint(path)
    np.testing.assert_array_equal(frozen_trainer.export_flat_weights(), trainer.export_flat_weights())
    payload = torch.load(path, weights_only=True)
    assert payload["options"]["v2"]["tau_kl"] == .25
    payload["round"]["index"] += 1
    torch.save(payload,path)
    with pytest.raises(ValueError):
        restored.load_checkpoint(path)
    for t in [trainer, restored]:
        w = t.begin_round(1,2)
        t.fit_round([collect(raw,w,i) for i in range(4,8)])
    np.testing.assert_array_equal(restored.export_flat_weights(), trainer.export_flat_weights())


def legacy_bytes(raw, path, restore):
    import json
    import numpy as np
    from leo_fast import config
    from leo_fast.runner import create_simulation
    from leo_fast.trainer import PyTorchDDQNTrainer
    t = PyTorchDDQNTrainer(raw)
    if restore:
        t.load_checkpoint(path)
    else:
        t.save_checkpoint(path)
    sim = create_simulation(raw, [(0.,0.), (0.,180.)],
                            [(.1+j*.005,0,1,12000,j%5) for j in range(40)])
    cfg_norm = json.loads(json.dumps(config.validate_config(raw)))
    for k in (
        "dbpr_rect_box", "dbpr_progress_bits_per_km",
        "dead_end_crankback_ttl_s", "dead_end_crankback_capacity",
        "dead_end_prior_penalty", "strict_paper_mode",
    ):
        cfg_norm.pop(k, None)
    if isinstance(cfg_norm.get("control"), dict):
        cfg_norm["control"].pop("dtdr_avoid_ttl_s", None)
    if isinstance(cfg_norm.get("learning"), dict):
        cfg_norm["learning"].pop("residual_beta", None)
    if isinstance(cfg_norm.get("routing_params"), dict):
        cfg_norm["routing_params"] = {
            k: v for k, v in cfg_norm["routing_params"].items()
            if k not in ("hybrid_queue_threshold", "hybrid_residual_prior", "skylink_snapshot_feedback")
            and not k.startswith("p04_")
        }
    parts = [json.dumps(cfg_norm, sort_keys=True).encode()]
    while not sim.done():
        weights = t.export_flat_weights()
        parts.append(weights.tobytes())
        sim.sync_weights(weights)
        for agent in sim.run_until_train_ready():
            batch = sim.sample_replay(agent, t.batch_size)
            for key in sorted(batch):
                parts.extend([key.encode(), np.asarray(batch[key]).tobytes()])
            t.train_step_metrics(batch)
    summary = dict(sim.finalize())
    assert summary["transitions"] > 0 and summary["training_batches"] > 0
    for pruned_key in (
        "hybrid_table_decisions",
        "rl_fallback_attempts",
        "rl_fallback_rate",
        "skylink_feedback_penalties",
    ):
        summary.pop(pruned_key, None)
    if isinstance(summary.get("ddv_diag"), dict):
        summary["ddv_diag"] = {
            k: v for k, v in summary["ddv_diag"].items() if not k.startswith("p04_")
        }
    parts.append(json.dumps(summary, sort_keys=True).encode())
    return b"".join(len(data).to_bytes(8,"little")+data for data in parts)


def paired_plan(episodes=20):
    from leo_fast.tests.test_episode_cases_replay import _plan
    plan = _plan(max_episodes=episodes)
    job = plan["jobs"][0]
    cases = [dict(job["episode_cases"][0], name=name) for name in er._ROUND_CASES]
    plan["ood"]["overrides"]["duration_s"] = 12.
    job.update(cohort="edge_tree", episode_cases=cases)
    plan.update(train_seeds=[5001,5002,5003], validation_seeds=[5101], eval_seeds=[5201,5202,5203],
                validation_points=list(range(3,episodes,4)), validation_cases=cases,
                evaluation_cases=cases+[dict(plan["ood"],name="OOD2")], challenge_last=True,
                challenge_only=True)
    plan["training"].update(replay_persistence="reset",batch_size=256,validation_every=4)
    del plan["training"]["max_grad_updates_per_episode"]
    plan["jobs"] = []
    for seed,arm in itertools.product(plan["train_seeds"], "ABCD"):
        overrides = profile(arm)
        del overrides["seed"]
        overrides.update(duration_s=20,warmup_s=2)
        plan["jobs"].append(dict(job,seed=seed,config_overrides=overrides))
    keys = [f"train/{er._derive_episode_seed(seed,i)}/{er._ROUND_CASES[i%4]}"
            for seed in plan["train_seeds"] for i in range(episodes)]
    keys += [f"validation/5101/{c['name']}" for c in cases]
    keys += [f"evaluation/{s}/{c['name']}" for s in plan["eval_seeds"] for c in plan["evaluation_cases"]]
    # Synthetic manifest for validator tests only, never experiment evidence.
    reference = dict.fromkeys(("manifest","checkpoints","traces","outputs","comparison_sha256"), "a"*64)
    plan["metadata"]["route_b"] = dict(historical_p3=dict(reference,comparison="PASS"),
                                        physical_sha256=dict.fromkeys(keys,"b"*64))
    return plan


def baseline_build(root, tmp_path):
    """Rebuild the reference in tmp_path when git history and CMakeCache exist."""
    commit = "817492bb2ccf2ebd139672d20a4fa9a282b85e63"
    cache = Path(core.__file__).parents[1] / "CMakeCache.txt"
    if not (root / ".git").exists() or not cache.exists():
        return None, None
    check = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=root, capture_output=True,
    )
    if check.returncode != 0:
        return None, None
    base = tmp_path / "baseline_src"
    build = tmp_path / "baseline_build"
    extension = build / "python"
    base.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "archive", commit, "cpp_core", "leo_fast"], cwd=root)
    subprocess.run(["tar", "-x", "-C", str(base)], input=archive, check=True)
    settings = {}
    for line in cache.read_text().splitlines():
        if ":" in line and "=" in line:
            settings[line.split(":")[0]] = line.split("=", 1)[1]
    cmake = settings.get("CMAKE_COMMAND")
    if not cmake or not Path(cmake).exists():
        return None, None
    cxx_flags = settings.get("CMAKE_CXX_FLAGS", "")
    if "-ffp-contract=off" not in cxx_flags:
        cxx_flags = (cxx_flags + " -ffp-contract=off").strip()
    flags = [f"-D{k}={settings[k]}" for k in ("CMAKE_BUILD_TYPE", "LEO_NATIVE", "LEO_LTO",
             "CMAKE_CXX_COMPILER", "pybind11_DIR") if k in settings]
    flags.append(f"-DCMAKE_CXX_FLAGS={cxx_flags}")
    subprocess.run([cmake, "-S", str(base / "cpp_core"), "-B", str(build),
                    f"-DPython_EXECUTABLE={sys.executable}", *flags], check=True)
    subprocess.run([cmake, "--build", str(build), "--target", "_leo_core", "-j2"], check=True)
    for name in ("leo_fast/config.py", "leo_fast/trainer.py", "leo_fast/models.py",
                 "cpp_core/src/kernel.cpp", "cpp_core/src/inference.cpp", "cpp_core/bindings/bindings.cpp"):
        assert (base / name).read_bytes() == subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
    return base, extension


def test_legacy_identity_and_pairing(tmp_path):
    import inspect
    root = Path(__file__).resolve().parents[2]
    base, extension = baseline_build(root, tmp_path)
    for scalar in (False, True):
        raw = profile("A")
        l = raw["learning"]
        for k in ("edge_round_replay","edge_flow_marks","edge_capacity_price"):
            del l[k]
        for k in ("edge_schema","edge_terminal"):
            del l["model"][k]
        l.update(batch_size=8, replay_capacity_per_agent=128, train_every=8)
        if scalar:
            l["model"].pop("edge_distributional_bins")
            l.pop("sdsrl_overtaking_gate")
            l.pop("sdsrl_overtaking_weight")
        explicit = copy.deepcopy(raw)
        explicit["learning"].update(edge_round_replay=False, edge_flow_marks=False, edge_capacity_price=False)
        explicit["learning"]["model"].update(edge_schema="edge_tree_v1",edge_terminal=False)
        path = tmp_path/f"old-{scalar}.pt"
        if base is not None and extension is not None:
            code = ("import json,sys,torch; torch.set_num_threads(1)\n"+inspect.getsource(legacy_bytes)
                    +"\nsys.stdout.buffer.write(legacy_bytes(json.loads(sys.argv[1]),sys.argv[2],False))")
            expected = subprocess.check_output([sys.executable,"-B","-c",code,json.dumps(raw),str(path)],
                cwd=base, env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(base,extension)))))
            for cfg in (raw,explicit):
                assert legacy_bytes(cfg,path,True) == expected
                assert legacy_bytes(cfg,tmp_path/"fresh.pt",False) == expected
        else:
            raw_bytes = legacy_bytes(raw, path, False)
            assert legacy_bytes(explicit, path, True) == raw_bytes
            assert legacy_bytes(explicit, tmp_path/"fresh.pt", False) == raw_bytes
    for field in ("edge_capacity_price","edge_round_replay","edge_flow_marks","edge_terminal","edge_schema"):
        bad = profile()
        target = bad["learning"]
        if field in ("edge_terminal","edge_schema"):
            target = target["model"]
        target[field] = 0
        with pytest.raises(config.ConfigError):
            config.validate_config(bad)
    from leo_fast.tests.test_episode_cases_replay import _plan
    minimal = _plan(max_episodes=4)
    old = er.parse_plan(minimal)
    l = minimal["jobs"][0]["config_overrides"]["learning"]
    l.update(edge_capacity_price=False, edge_flow_marks=False, edge_round_replay=False)
    l["model"].update(edge_terminal=False, edge_schema="edge_tree_v1")
    new = er.parse_plan(minimal)
    assert er._recipe_id(old, old.jobs[0], "pinned") == er._recipe_id(new, new.jobs[0], "pinned")
    plan = paired_plan()
    assert er.parse_plan(plan).training.max_grad_updates_per_episode == 512
    eight = paired_plan(32)
    eight["training"]["max_grad_updates_per_episode"] = 1024
    assert er.parse_plan(eight).training.max_grad_updates_per_episode == 1024
    for mutate in (lambda p:p["metadata"]["route_b"].pop("historical_p3"),
                   lambda p:p["metadata"]["route_b"]["physical_sha256"].popitem(),
                   lambda p:p.update(validation_seeds=[5001]),lambda p:p["jobs"].pop(),
                   lambda p:p["validation_cases"].pop(),
                   lambda p:p["validation_cases"][0].update(name="OOD2"),
                   lambda p:p["training"].update(batch_size=255),
                   lambda p:p["training"].update(max_grad_updates_per_episode=3),
                   lambda p:p["training"].update(min_episodes=4)):
        invalid = copy.deepcopy(plan)
        mutate(invalid)
        with pytest.raises(er.PlanError):
            er.parse_plan(invalid)
    material = dict(cells=[],topology=None,ephemeris=None,flow_classes=None,
                    arrivals=[dict(emit_time_s=i+.1) for i in range(20)],
                    outages=[dict(kind="isl",target_id=7,t_start=4,t_end=4.64,rate_scale=0.)])
    seed = er._derive_episode_seed(5001, 2)
    cfg = dict(seed=seed,control={},warmup_s=2,duration_s=20)
    with pytest.raises(er.PlanError,match="B3"):
        er._check_round_material(er.parse_plan(plan),cfg,material,"train",seed,"B3")
    material["outages"][0]["t_end"] = 10
    plan["metadata"]["route_b"]["physical_sha256"][f"train/{seed}/B3"] = er._round_physical_digest(cfg, material)
    er._check_round_material(er.parse_plan(plan),cfg,material,"train",seed,"B3")
    material["outages"][0]["target_id"] += 1
    with pytest.raises(er.PlanError):
        er._check_round_material(er.parse_plan(plan),cfg,material,"train",seed,"B3")


def test_round_runner_barrier(tmp_path):
    """Small six-satellite fixture, including real frozen checkpoint validation."""
    from types import SimpleNamespace
    from leo_fast import runner
    from leo_fast.scenarios import Arrival, Outage

    raw = paired_plan(4)
    raw["training"]["max_grad_updates_per_episode"] = 2
    plan = er.parse_plan(raw)
    spec = plan.jobs[-1]

    def build(name, scale, seed, **kwargs):
        end = 12 if seed in (5101,5201,5202,5203) else 20
        cfg = ring_config("learned")
        cfg.update(duration_s=end, warmup_s=2, seed=seed)
        cfg["control"].update(vis_k=2)
        cfg["orbit"]["epoch_s"] = 1. if end == 12 else 0.
        trace = tuple(Arrival(i/10+.01,0,1,12000,(seed+i)%4) for i in range(end*10))
        return SimpleNamespace(config=cfg, seed=seed, name=name, scale=scale, cells=CELLS,
                               arrivals=trace, outages=(Outage("isl", 0, 4., 10., 0.),),
                               ephemeris=None, topology=None)

    api = SimpleNamespace(build_scenario=build)
    hashes = plan.metadata["route_b"]["physical_sha256"]
    for key in hashes:
        role,seed,name = key.split("/")
        seed = int(seed)
        if role == "train":
            case = spec.episode_cases[er._ROUND_CASES.index(name)]
            _,bundle,cfg = er._round_episode(spec,case,seed,api)
        else:
            case = next(c for c in plan.evaluation_cases if c.name == name)
            job = er._case_job(spec,case.scenario,device="cpu")
            bundle,cfg = er._materialize_bundle(job,seed,api)
            cfg,_ = er._evaluation_config(plan,spec,job,job,cfg,seed)
        hashes[key] = er._round_physical_digest(cfg,er._bundle_material(bundle,cfg))
    er._preflight_round_inputs(plan,api)
    bundle,cfg = er._materialize_bundle(spec,spec.seed,api)
    cfg,_ = er._bind_cohort_execution(spec.kind,spec.cohort,cfg)
    result = er._fit_model(spec=spec,plan=plan,output_dir=tmp_path,recipe_id="fixture",
                           bundle=bundle,config=cfg,runner_api=runner,scenario_api=api)
    assert [e["grad_updates_this_episode"] for e in result["episodes"]] == [0,0,0,2]
    assert [e["episode_seed"] for e in result["episodes"]] == [
        er._derive_episode_seed(5003,i) for i in range(4)]
    assert [e["clock_offset_s"] for e in result["episodes"]] == [0,20,40,60]
    assert len(result["validation_history"]) == 1


def test_single_job_pool_canonical_names(tmp_path):
    """Verify single-job VM pool sub-plans with canonical ledger scenario names end-to-end."""
    from types import SimpleNamespace
    from leo_fast import design, runner
    from leo_fast.scenarios import Arrival, Outage

    plan = paired_plan(4)
    plan["training"]["max_grad_updates_per_episode"] = 2
    canonical = {
        "A2": "A2_load_1p0x",
        "A6": "A6_pacific_hotspot",
        "B3": "B3_regional_damage",
        "N3": "N3_antipodal_short_mix",
        "OOD2": "OOD2_unseen_od",
    }
    def make_single(job_pred):
        single = copy.deepcopy(plan)
        single["train_seeds"] = [5001]
        single["jobs"] = [j for j in single["jobs"] if j["seed"] == 5001 and job_pred(j)][:1]
        assert len(single["jobs"]) == 1
        for c in single["jobs"][0]["episode_cases"]:
            c["name"] = canonical.get(c["name"], c["name"])
        for c in single["validation_cases"]:
            c["name"] = canonical.get(c["name"], c["name"])
        for c in single["evaluation_cases"]:
            c["name"] = canonical.get(c["name"], c["name"])
        single["metadata"]["route_b"] = {"single_job_pool": True}
        return single

    def build(name, scale, seed, **kwargs):
        end = 12 if seed in (5101, 5201, 5202, 5203) else 20
        cfg = ring_config("learned")
        cfg.update(duration_s=end, warmup_s=2, seed=seed)
        cfg["control"].update(vis_k=2)
        cfg["orbit"]["epoch_s"] = 1. if end == 12 else 0.
        trace = tuple(Arrival(i / 10 + .01, 0, 1, 12000, (seed + i) % 4) for i in range(end * 10))
        return SimpleNamespace(config=cfg, seed=seed, name=name, scale=scale, cells=CELLS,
                               arrivals=trace, outages=(Outage("isl", 0, 4., 10., 0.),),
                               ephemeris=None, topology=None)

    api = SimpleNamespace(build_scenario=build)
    # Run end-to-end 1-round fit + validation for both Arm A (v1 SDS-RL) and Arm D (v2 terminal+price+marks)
    for tag, pred in (
        ("armA", lambda j: not j["config_overrides"]["learning"]["model"].get("edge_terminal")
                           and j["config_overrides"]["learning"]["model"].get("edge_schema", "edge_tree_v1") == "edge_tree_v1"),
        ("armD", lambda j: bool(j["config_overrides"]["learning"].get("edge_capacity_price"))),
    ):
        parsed = er.parse_plan(make_single(pred))
        assert len(parsed.jobs) == 1
        design.preflight(parsed)
        spec = parsed.jobs[0]
        bundle, cfg = er._materialize_bundle(spec, spec.seed, api)
        cfg, _ = er._bind_cohort_execution(spec.kind, spec.cohort, cfg)
        res = er._fit_model(spec=spec, plan=parsed, output_dir=tmp_path / tag, recipe_id=f"fixture_{tag}",
                            bundle=bundle, config=cfg, runner_api=runner, scenario_api=api)
        assert [e["grad_updates_this_episode"] for e in res["episodes"]] == [0, 0, 0, 2]
        assert [e["regime_id"] for e in res["episodes"]] == [0, 1, 2, 3]
        assert len(res["validation_history"]) == 1

    # Verify _check_round_material enforces B3 [4,10) outage even under canonical name
    parsed = er.parse_plan(make_single(lambda j: bool(j["config_overrides"]["learning"].get("edge_capacity_price"))))
    seed = er._derive_episode_seed(5001, 2)
    cfg = dict(seed=seed, control={}, warmup_s=2, duration_s=20)
    bad_mat = dict(cells=[], topology=None, ephemeris=None, flow_classes=None,
                   arrivals=[dict(emit_time_s=i + 0.1) for i in range(20)],
                   outages=[dict(kind="isl", target_id=7, t_start=4, t_end=4.64, rate_scale=0.0)])
    with pytest.raises(er.PlanError, match="B3"):
        er._check_round_material(parsed, cfg, bad_mat, "train", seed, "B3_regional_damage")
    bad_mat["outages"][0]["t_end"] = 10
    er._check_round_material(parsed, cfg, bad_mat, "train", seed, "B3_regional_damage")
    # Verify _round_metrics handles canonical challenge_B3_regional_damage
    rows = []
    for role in ("best", "last"):
        for s in (5201, 5202, 5203):
            for name in canonical.values():
                rows.append({
                    "checkpoint_role": role,
                    "phase": f"challenge_{name}",
                    "seed": s,
                    "summary": {
                        "steady_delivery_rate": 0.78,
                        "p99_delay_s": 0.16,
                        "tail1pct_mean_delay_s": 0.35 if "B3" in name else 0.20,
                        "reordering_rate": 0.30,
                    },
                })
    metrics = er._round_metrics(rows)
    assert metrics["best"]["gates"] == [True, True, True, True]
    assert abs(metrics["best"]["b3_w1_s"] - 0.35) < 1e-12
    assert metrics["gap_pass"] is True
