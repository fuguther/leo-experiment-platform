# Four-routing source-to-code map

Status: `IMPLEMENTED / LOCALLY_TESTED / NOT_A_FORMAL_RESULT`.

This file maps the handoff specifications to the platform implementation. It is
not an experimental result and does not grant research eligibility.

| Specification | Platform implementation | Integration path |
|---|---|---|
| C1 PA-MSC-DMD | `CODE/leo_sim/rl/routing_candidates/algorithms/pa_msc_dmd.py` | `PAMSCDMDAgent` in `CODE/leo_sim/rl/agents/four_routing.py`; contract `PA_MSC_DMD_V1` |
| C2 IPA-PMC-Mirror | `CODE/leo_sim/rl/routing_candidates/algorithms/ipa_pmc_mirror.py` | `IPAPMCMirrorAgent`; contract `IPA_PMC_MIRROR_V1` |
| C3 discrete finite perturbation + upgrade | `CODE/leo_sim/rl/routing_candidates/algorithms/pa_msc_pair.py`, `pair_replay.py` | `PAMSCPairAgent`; `discrete` is the source route, `upgrade` enables recursive ETA, current-packet/background-tail terms, local ledger and slow/fast control |
| C4 AETHER-RL | `CODE/leo_sim/rl/routing_candidates/algorithms/aether_rl.py` | `AETHERAgent`; evidence-token actor, gate, team value, DQN update and externality calibration |
| Legal local observation | `CODE/leo_sim/rl/routing_candidates/observation.py`, `features.py` | Native kernel `_local_forward_view`; only local measurements, arrived cache entries, packet metadata, and static topology plans |
| Fixed-arrival local labels | `CODE/leo_sim/rl/routing_candidates/labels.py` | Training-only construction from native candidate-offer and ISL-attempt events after the natural run |
| Online sampling / updates | `CODE/leo_sim/rl/agents/four_routing.py` | Real `choose`, `remember`, PPO/DQN update, checkpoint, resume, and diagnostic counters |
| Native simulator integration | `CODE/leo_sim/kernel.py` | Four-contract observation branch, candidate offers, age-target selection, auxiliary labels, and actual AoI samples |
| Checkpoint and receipt | `CODE/leo_sim/receipt.py`, `four_routing.py` | SHA-bound `online.pt`, `metadata.json`, `resume.pt`, readback verification, torch dependency identity |
| Matrix / scheduler | `CODE/scripts/eight_routing_matrix.py` | 12 training cells, 36 validation cells, 104 test cells, 24-CPU cap, 64 GiB address-space cap, 8-hour budget, per-cell resume |
| Cell evaluator | `CODE/scripts/eight_routing_study.py` | Real kernel simulation, receipt, full packet cohort, AoI, paths, OD, link windows, sampled timeline/decision traces |

## Preserved core mechanisms

- C1 retains physical residual, cascading workload, externality prediction, admission head, and deterministic latent mirror state.
- C2 retains IPA link primitives, overlap attention, predictor stack, IPA-mirror state, and detached IPA supervision path.
- C3 retains FIFO/non-preemptive/control-priority pair replay and the explicit own-cost/externality/airtime/residual actor. The upgrade variant is separately selectable as `upgrade`; `discrete` keeps the original route.
- C4 retains legal evidence tokens, gate distribution, task-team value split, central critic, and heteroscedastic externality loss.

## Deliberate engineering corrections

- Masked logits use a finite sentinel (`-1e9`) rather than `-inf`. This preserves the legal mask while avoiding undefined PPO ratios/gradient operations from all-masked softmax paths. It is an execution correction, not a mechanism change.
- The C3 upgrade policy context (ledger and slow/fast prior) is stored in each transition so PPO recomputes the same behavior distribution it executed.
- `candidate_age_fallback="missing"` clears remote advertisement fields rather than silently substituting local live peer state.
- Checkpoint resume includes actor, critic, optimizers, target actor, replay, cumulative counters, rollout identity, RNG state, mirror/ledger state, and AETHER's training-only central critic.
- Exact decision identity uses a two-word float32 encoding plus `(pid, hop_index)`; label lookup never reconstructs a key from a float32 timestamp.
- Candidate query, committed decision, accepted data attempt and control attempt are separate event semantics. Query/attempt consistency is checked before labels are emitted.
- AETHER team state is a training-only 48-field kernel ledger vector; it is persisted only in `resume.pt`, never in `online.pt`.
- Queue congestion uses native queue transitions integrated into 20 ms time-weighted windows rather than candidate-query samples.

## Known limitations

- The local pair replay labels are fixed-arrival single-link sensitivity labels, not whole-network `do(action)` counterfactuals.
- Three sequential training rounds establish a common fixed budget, not convergence. No convergence claim is permitted.
- Canonical `FORMAL_RUN` remains blocked by the pre-existing T1 migration gap. An exact-release development/diagnostic run must retain that label.

## Local verification record

On 2026-11-30 in the isolated worktree:

```text
PYTHONPATH=. <local-py313> -m pytest CODE/tests CODE/leo_sim/tests CODE/scripts/tests CODE/scripts/remote/tests -q
1556 passed, 18 skipped
```

This is local implementation evidence only. It is not VM execution, GitHub CI,
independent review, formal authorization, convergence evidence, or a scientific
performance result.
