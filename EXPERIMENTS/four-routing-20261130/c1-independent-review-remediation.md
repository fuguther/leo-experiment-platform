# C1 PA-MSC-DMD independent review remediation

Status: `IMPLEMENTED_LOCAL / INDEPENDENT_REVIEW_REQUIRED`.

- Review baseline: PR #38, `fc2475517c38369f81581acd84e051e596b9c2ac`
- Scope: C1 only. C2–C4 code and experiment contracts are not relabelled by this receipt.
- C1-SF remains the source-faithful default. C1-FIX is selected explicitly and keeps a distinct checkpoint/variant identity.
- No competing-route coordination redesign, module stacking or path enlargement is included.
- No `FORMAL_RUN`, convergence or performance claim is made.

## P0 findings and changes

| ID | Before (failure mode) | After (implemented semantics) | Source | Test | Version / impact |
|---|---|---|---|---|---|
| C1-P0-01 | B2 runtime activity was not measured on native observations. | Every C1 forward records legal off-diagonal pair count, structural shared-ResourceKey pairs, nonzero overlap pairs, nonzero CF candidates, and B2/CF input gradient norm and thresholded participation. | `features.py:_pair_relations`; `pa_msc_dmd.py:PAMscDmdActor.forward`; `four_routing.py:PAMSCDMDAgent._capture_gradient_diagnostics/diagnostics` | native integration `test_real_kernel_sampling_builds_candidate_labels_and_decision_events`; `test_c1_b2_nonzero_cf_has_a_real_gradient_path` | Diagnostic only. It does not change the SF mechanism. |
| C1-P0-02 | `pair_rel[1]` stored `1 - ETA proximity` and the actor inverted it again; it also compared one-hop slot times rather than cumulative access time to the shared resource. | Field 1 now stores normalized cumulative access-time difference to the shared resource; the actor applies `1-field1` exactly once. | `features.py:_pair_relations`; `pa_msc_dmd.py:PAMscDmdActor.forward` | `test_c1_pair_relation_keeps_physical_pressure_and_apparent_load_distinct` | Code correction to both C1-SF and C1-FIX input semantics; no algorithm objective change. |
| C1-P0-03 | `rho_raw` was populated from queue net change, conflating arrival-minus-service with arrival load. | B1 consumes `rho_raw` only from an observed arrival rate or `arrival_attempt_bits_window/arrival_window_s`. Otherwise field 5 is invalid and the prior is unavailable; queue net change is not substituted. Native diagnostics report the valid rate. | `features.py:_c1_slot_features`; `pa_msc_dmd.py` B1 | `test_c1_arrival_prior_and_endpoint_flags_do_not_reuse_queue_net_change`; native integration | Code correction. It can reduce B1 activity when no legitimate arrival measurement exists; this is intentional fail-closed behavior. |
| C1-P0-04 | Endpoint flags added combined waiting occupancy and control queue again. | `wait=data+control` is compared to empty/full endpoints exactly once. | `features.py:_c1_slot_features` | `test_c1_arrival_prior_and_endpoint_flags_do_not_reuse_queue_net_change` | Code correction. |
| C1-P0-05 | Workload head was bounded at 1 while a label containing current residual could exceed 1. | C1-SF keeps its original `[0,1]` output and masks out-of-range supervision with an explicit count. C1-FIX is a separately named variant with a configurable upper bound (matrix default 4.0) and accepts the matching label range. | `pa_msc_dmd.py:PAMSCDMDActorConfig/PAMscDmdActor`; `four_routing.py:PAMSCDMDAgent`; `labels.py` | `test_c1_workload_range_is_explicit_and_fix_variant_extends_bound`; native coverage summary | `C1-SF` unchanged; `C1-FIX` explicit variant. |
| C1-P0-06 | PPO clipped actor plus the unused local critic rather than the central critic actually optimized. | Clipping now covers actor parameters plus `central_critic` parameters when a central critic is used. The same test asserts positive pre-clip norm for the complete optimized actor+central parameter set, positive central-critic norm, and zero local-critic norm. Gradient diagnostics also report B2 and CF-input gradient participation. | `four_routing.py:_train_ppo`; `PAMSCDMDAgent._capture_gradient_diagnostics` | `test_c1_ppo_clips_actor_and_central_critic_not_local_critic` | Code correction; optimizer parameter sets are unchanged. |

## P1 findings and changes

| ID | Before | After | Source | Test | Version / impact |
|---|---|---|---|---|---|
| C1-P1-07 | Standalone online policy defaulted to stochastic execution and train/eval modes were not recorded separately. | Standalone deployment defaults to argmax; training remains epsilon-mixture sampling. Diagnostics record `execution_mode`, and both modes have independent tests. | `pa_msc_dmd.py:PAMSCDMDOnlinePolicy`; `four_routing.py:diagnostics` | `test_c1_random_and_argmax_execution_are_distinct`; integration checkpoint roundtrip | Execution-only correction; no policy definition change. |
| C1-P1-08 | Zero-`dt` repeated events could repeatedly apply the SF per-packet `eta*g` update without an explicit counter. | SF repetition is measured and retained. C1-FIX uses its time-integrated update, which is unchanged when `dt=0`. Neither arm is silently replaced. | `pa_msc_dmd.py:B3`; `four_routing.py` runtime diagnostics | `test_c1_b3_sf_repeats_zero_dt_updates_but_fix_does_not` | `C1-SF` preserved; `C1-FIX` separate. |
| C1-P1-09 | Late boundary used the fixed 40-step bootstrap and missing-boundary/missing-state branches were not uniformly time-discounted; episode stop accounting lacked an explicit test. | Exact 400 ms, late boundary, missing boundary, and episode/global stop are distinct branches. Late/missing fallback uses actual elapsed time and is marked non-exact; every branch has a numeric test. | `four_routing.py:PAMSCDMDAgent._c1_cohort_terminal_returns` | `test_c1_400ms_missing_late_and_episode_stop_return_semantics`; exact 10 ms/400 ms test | Return-semantics code correction; source SF boundary intent retained. |
| C1-P1-10 | Supervision coverage was not grouped by load, AoI, congestion, hop, right censoring or downstream resource scope. | Every label bundle reports load/AoI/congestion/hop coverage for all three heads, right-censor count, reason counts, workload-over-one count and first-hop/downstream supervision ratio. F20 exports these fields. | `labels.py:build_training_labels`; `eight_routing_matrix.py:F20` | native integration and matrix tests | Diagnostic evidence only. |

## Native competing-topology diagnostic

The deterministic native four-node competing fixture was run with the real kernel, 2.0 Mbit/s offered traffic, 50 ms observation-age target, 1.65 load label and 20 C1 training updates. This is diagnostic evidence, not a formal run or a performance result.

Machine-readable output: [c1-native-diagnostic-fixture.json](c1-native-diagnostic-fixture.json).

```text
decisions                              72
legal candidate visits                108
off-diagonal candidate pairs           36
structural overlapping pairs            0
nonzero overlap pairs                   0
nonzero CF candidates                   0
CF nonzero rate                       0.0
B2 gradient element participation      0.0027319448
CF-input gradient participation       0.0
CF-input gradient norm mean           0.0
B3 zero-dt repeated updates             6
```

Labels:

```text
labels built                           76
workload supervision valid             76
saturation supervision valid           76
busy-period externality valid           0
right-censored                          0
workload labels >1                      0
downstream resource unsupervised ratio  0.75
externality invalid reasons:
  priority_changed                     73
  rate_continuity_unverified            3
```

Interpretation: on this native directed-resource fixture, B2 has **zero structural nonzero rate** and **zero CF activation/gradient participation**. The fixture therefore corroborates the reviewer's structural-degeneracy concern; it does not prove that every larger topology behaves identically. C1-SF B1 busy-period supervision is also inactive because control-priority changes invalidate the single-class busy-period assumption. Correct action is to report C1 as incomplete for coordination/statistical validation, not to manufacture path overlap or claim that B2 has been validated.

## Identity and evidence rules

- `C1-SF`: unchanged clamping, per-packet B3 update and all historical behavior remain available.
- `C1-FIX`: only explicit requests select it; checkpoint identity includes the workload bound and actor configuration. It is not silently used by the C1-SF matrix arm.
- Unit and native fixture outputs are diagnostic. They are not VM evidence, algorithm-effectiveness evidence or a convergence receipt.
