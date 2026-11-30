# Four-routing source-to-code map

Status: `PARTIAL / DIAGNOSTIC-ONLY / NOT_A_FORMAL_RESULT`.

This map must not be read as a source-faithful completion certificate. The
2026-11-30 operator contract (`Four_Routing_Implementation_Contract.md`) exposes
remaining implementation gaps below.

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

## Implemented surfaces and remaining gaps

| Algorithm | Implemented surface | Still blocking source-faithful full implementation |
|---|---|---|
| C1 PA-MSC-DMD | A′/B1/B2/B3 module and online context path exist; feature/mask plumbing exists | mirror state is keyed only by `(sat,dst)` and candidate mask, not `ResourceKey(direction,peer,generation)`; `dt` normalization is not the contract's normalized semantics; no operator-level golden parity test; C1 busy-period labels are not the contract's native busy-period labels; central critic is the generic local critic, not the required centralized pre-decision critic |
| C2 IPA-PMC-Mirror | 16/8/4 actor, IPA heads, PMC, detachable predictions, slow/fast mirror scaffold | `build_ipa_inputs` repurposes raw field indices and is not the contract's 10-field snapshot schema; mirror stores executable logits in the agent path; `_ipa_scan` exists but is not the label producer; label loss uses `n_bp=background_accepts`, `n_tail` proxy and `p_ovf` proxy; no certified `ipa_checked` coverage; no exact `mean_Tr/beta_eff` mirror path; central critic/dual schedules absent |
| C3 PA-MSC-Pair | fixed-arrival pair replay core, signed deltas, predictor/residual actor, masks and upgrade switches | labels pass `certified_contract=True` without native service/accepted/rejected/final-state certification; rejected attempts are not emitted; `remaining_hops <= M` can still invalidate long legal suffixes; background-tail is only a current-packet tail term; slow/fast is a 0.5 probability blend, not the base/executable mirror; ledger records selection, not actual commit; predictor is updated together with policy rather than separately frozen |
| C4 AETHER-RL | evidence-token encoder, gate, Q/e/sigma heads, central-critic scaffold, online-only checkpoint split | token raw layouts are reduced relative to the 32/24/16/20/16 contract; time encoding is 3D rather than the frozen multi-frequency projection; relation bias is not the specified action-conditioned token relation; gate hard mask does not provide the specified straight-through gate gradient; central critic is trained on per-transition states/rewards, not a non-overlapping global team event stream; no `e_target = A_team - A_self`; no paired native calibration or full ablation set |

**Common blockers:** Decision identity still lacks full `(run_id, rollout_id, event_seq, decision_id, pid, hop_index, actorsat)` semantics; PPO normalizes advantages per mini-batch rather than once over the valid rollout; behavior actor/aux predictors/duals are not frozen during the rollout; current old E01–E07 104-cell matrix is not the latest H01–H11 152-cell proposal; training uses one E03 world for three rounds rather than independent training worlds.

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
- C2 and C4 must not be described as full source-faithful algorithms until the gaps above are fixed and independently reviewed.
- The current `four-routing-pilot-20261130-01` was stopped and retained only as a cancellation diagnostic; it is not algorithm-effectiveness evidence.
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
