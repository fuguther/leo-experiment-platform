# Four-routing source-to-code map

Status: `IMPLEMENTED / OPERATOR-ACCEPTANCE LOCAL / NOT A FORMAL-RUN RESULT`.

This file maps the supplied reports and the 2026-11-30 operator contract to the
platform implementation. It is deliberately not a performance or convergence
claim. The exact field-level map, line spans, call sites, tests, hashes and
known deviations are in [source_to_operator.csv](source_to_operator.csv).

## Implemented paths

| Algorithm / contract | Implemented mechanism | Platform call chain | Acceptance evidence |
|---|---|---|---|
| C1 PA-MSC-DMD | A′ physical encoder; B1 busy-period externality and MSC; B2 candidate coupling; B3 leaky DMD; full ResourceKey mirror alignment | `PAMscDmdActor` → `PAMSCDMDAgent` → native kernel | `test_four_routing_c1_contract.py` (10 tests) and `test_four_routing_integration.py` |
| C2 IPA-PMC-Mirror | SF recursive cascade, PMC, independent SFM-IPA reverse scan, `C2-SF`/`C2-FIX` variants, ResourceKey slow/fast mirror, PPO reconstruction with current `omega` | `IPAPMCMirrorActor` → `IPAPMCMirrorAgent` → native kernel | `test_four_routing_c2_contract.py` (16 tests) and integration tests |
| C3 PA-MSC-Pair | 24-field resource tensor, certified fixed-arrival pair replay, signed predictor, recursive ETA, background-tail finite difference, commit-driven ledger, slow/fast base | `PAMSCPairActor` / `pair_replay.py` → `PAMSCPairAgent` → native kernel | `test_four_routing_c3_contract.py` (21 tests) and integration tests |
| C4 AETHER-RL | action-conditioned evidence encoder, hard/straight-through gate, local Q, signed `e`/`σ`, action-context central critic, counterfactual advantage, online/training checkpoint separation | `AETHERActor` / `AETHERCentralCritic` → `AETHERAgent` → native kernel | `test_four_routing_c4_contract.py` (9 tests) and integration tests |
| Shared base | exact decision identity transport, causal arrived-only observations, resource/query labels, masks, episode-isolated PPO returns, checkpoint identity, 20 ms native queue integrals | `observation.py`, `features.py`, `labels.py`, `training.py`, `agents/four_routing.py`, `kernel.py`, `eight_routing_study.py` | `test_four_routing_common_contract.py`, integration and matrix tests |

The v4 observation/source-faithful default variants are `C1-SF`, `C2-SF`, `PA-MSC-Pair`
and AETHER’s adapted online spec. Explicit corrected variants are `C1-FIX` and
`C2-FIX`; they are selected in configuration and carry distinct checkpoint
identity. C3 upgrade switches are independent (`recursive_eta`,
`background_tail`, optional ledger, `slow_fast`).

## Corrections that are intentionally not silent

- C3 labels are fixed-arrival **single-link local sensitivity** labels, not
  whole-network `do(action)` counterfactuals. Every C3 training target is bound
  to one resource and one query time; missing or censored backgrounds are
  masked rather than filled with zero.
- C2’s native SFM-IPA label producer validates terminal evidence and marks
  right-censored windows invalid. The reverse scan remains the report’s fluid
  operator; a whole-packet local window is reported as a source proxy unless
  its empty/full boundary and event ordering certify the applicable domain.
- C4’s central value is a training-only, action-conditioned global critic. Its
  dense `e_target` is critic-estimated unless a separate paired native replay
  calibration is supplied; the code does not relabel C3 single-link labels as
  AETHER counterfactuals.
- AETHER team intervals use the real global decision stream and a separate
  `done_global` flag. Packet-terminal events do not terminate the team stream;
  stop-time pending packets receive an explicit training-only terminal proxy.
- The current matrix remains the frozen E01–E07/104-test contract. It is not
  silently rewritten to the later higher-load proposal.

## Known remaining gates

- Canonical `FORMAL_RUN` remains blocked by the existing T1 release-runner
  migration; a development/diagnostic run retains that label explicitly.
- No VM native competition run, training convergence claim, or algorithm
  effectiveness claim is made by this checkout.
- C4 native paired-replay calibration is an interface; it is not claimed as
  executed in this local checkout.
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
