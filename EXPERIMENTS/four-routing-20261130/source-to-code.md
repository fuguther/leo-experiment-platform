# Four-routing source-to-code map

Status: Native integration under review. The applicable gates are listed below.

This file maps the supplied reports and the 2026-11-30 operator contract to the
platform implementation. It is deliberately not a performance or convergence
claim. The exact field-level map, line spans, call sites, tests, hashes and
known deviations are in [source_to_operator.csv](source_to_operator.csv).

## Implemented paths

| Algorithm / contract | Implemented mechanism | Platform call chain | Acceptance evidence |
|---|---|---|---|
| C1 PA-MSC-DMD | A′, busy-period MSC, candidate coupling, leaky DMD, separate workload/saturation/externality masks, source timing and terminal bootstrap | `PAMscDmdActor` → `PAMSCDMDAgent` → native kernel | `test_four_routing_c1_contract.py` and integration fixtures |
| C2 IPA-PMC-Mirror | Recursive PMC, checked/proxy IPA masks, current-omega PPO reconstruction, native RU update after PPO and checkpoint-bound control scalars | `IPAPMCMirrorActor` → `IPAPMCMirrorAgent` → native kernel | `test_four_routing_c2_contract.py` and native rollout fixture |
| C3 PA-MSC-Pair | Certified fixed-arrival replay, factual end-to-end background tail base, time-decayed ResourceKey control and predictor-only collection before frozen-predictor PPO | `PAMSCPairActor` / `pair_replay.py` → `PAMSCPairAgent` → native kernel | `test_four_routing_c3_contract.py` and matrix warmstart fixture |
| C4 AETHER-RL | Action-conditioned evidence, straight-through Gate, online-selection Double-Q, action-context central TD on native non-overlapping intervals and cohort-scaled `e_target` | `AETHERActor` / `AETHERCentralCritic` → `AETHERAgent` → native kernel | `test_four_routing_c4_contract.py` and paired forced-action fixture |
| Shared base | exact decision identity transport, causal arrived-only observations, resource/query labels, masks, episode-isolated PPO returns, checkpoint identity, 20 ms native queue integrals | `observation.py`, `features.py`, `labels.py`, `training.py`, `agents/four_routing.py`, `kernel.py`, `eight_routing_study.py` | `test_four_routing_common_contract.py`, integration and matrix tests |

The v4 observation/source-faithful default variants are `C1-SF`, `C2-SF`, `PA-MSC-Pair`
and AETHER’s adapted online spec. Explicit corrected variants are `C1-FIX` and
`C2-FIX`; they are selected in configuration and carry distinct checkpoint
identity. C3 upgrade switches are independent (`recursive_eta`,
`background_tail`, optional ledger, `slow_fast`).

## Source assumptions and adaptations

- C1 uses 10 ms discount bins and 400 ms value bootstrap on observed event
  rewards. The dense source team reward stream and the original numeric
  saturation and overflow constants remain open. The current FIX thresholds
  are recorded separately in the label metadata.
- C2 keeps its fluid reverse scan and a separate whole-packet proxy. Checked
  mode requires the fluid certificate and masks native FIFO windows without
  it. RU uses the frozen cohort costs. The failure-rate dual needs a declared
  numerical constraint and application rule.
- C3 uses fixed-arrival single-link sensitivity. The tail upgrade joins the
  local completion shift to the factual native end-to-end terminal time.
  Missing terminal fates and uncertified resource times remain masked.
  The matrix uses E03 seed 12 for predictor collection and E03 seed 11 for
  policy rounds.
- C4's dense training target is critic-estimated. The native forced-action
  harness supports independent calibration in deterministic frozen-policy
  worlds. It verifies the prefix, settlement and checkpoint identity. The
  accepted calibration workflow still needs a preselected VM sample and a
  held-out calibration report.
- AETHER team intervals use the real global decision stream and a separate
  `done_global` flag. Packet-terminal events do not terminate the team stream;
  stop-time pending packets receive an explicit training-only terminal proxy.
- The active diagnostic matrix remains E01–E07 with 104 test cells.

## Known remaining gates

- Canonical `FORMAL_RUN` remains blocked by the existing T1 release-runner
  migration; a development/diagnostic run retains that label explicitly.
- No VM native competition run, training convergence claim, or algorithm
  effectiveness claim is made by this checkout.
- C3 native training coverage beyond the locally verified resource and query
  domain remains to be measured. C4's paired native replay has a deterministic
  fixture result. There is no VM calibration evidence.
- A future high-load matrix must be independently approved and frozen before
  launch; changing it after seeing algorithm outcomes is prohibited.

## Verification entry

Local operator and integration checks are run from the repository root with
the dedicated CPU PyTorch environment, for example:

```bash
PYTHONPATH=. /private/tmp/leo-four-routing-venv313/bin/python \
  -m pytest CODE/leo_sim/tests/test_four_routing_* CODE/scripts/tests/test_eight_routing_matrix.py -q -rs
```

The exact command/output receipt and commit identity are recorded in the draft
PR. Local tests are not VM execution, GitHub CI, independent review, or formal
authorization.
