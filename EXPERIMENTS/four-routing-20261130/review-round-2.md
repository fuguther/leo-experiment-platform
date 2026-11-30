# Review round 2 blocker fixes

Status: `FIXES_IMPLEMENTED / LOCAL_FULL_SUITE_GREEN / SECOND_INDEPENDENT_REVIEW_PENDING`.

This is not a claim of approval, formal eligibility, convergence, or scientific
performance.

| Blocker | Before | Implemented correction | Regression evidence |
|---|---|---|---|
| C1/C2 mirror history | online `_forward` was called without mirror context | `choose` now derives and passes `_online_policy_context`; exact context is stored in the transition; PPO reconstructs the epsilon-mixture behavior distribution | `test_intc1_c2_online_context_uses_mirror_and_ppo_reconstructs_behaviour` |
| PPO rollout boundary | replay was grouped by packet id across resumed rollouts | every transition carries `rollout_id`; PPO updates only the current rollout; returns are segmented by rollout and `done`, with terminal bootstrap handling | `test_ppo_resume_isolates_rollout_identity` |
| C3 auxiliary broadcast | one label was written into every scenario/resource slot | only the selected first-hop resource at scenario 0 and a decision-time query offset is valid; resource/scenario masks are checked | `test_c3_auxiliary_target_is_resource_and_query_local` |
| C4 central critic | named network existed but was not used in DQN training | native kernel supplies 48-dimensional global team state and team reward; central critic TD is optimized; central advantages update the actor; central state stays in resume only | two AETHER central-critic tests |
| query vs attempt labels | full-buffer candidate queries could enter replay as arrivals | candidate queries, post-query decisions, accepted data attempts and control attempts are separated; chosen query/attempt consistency is mandatory | label semantics tests and native-kernel label test |
| float32 time key | labels were keyed by rounded float32 time | exact two-word decision id plus stable `(pid, hop_index)` key is stored; labels report match rate and supervision participation | stable-id and native-kernel tests |
| histories / physics / normalization | one remote snapshot; absolute-time normalization; reference-scale inputs | arrived multi-time history, current-topology propagation shortest path, platform FeatureConfig, and relative query-time offsets | history, normalization, competing-topology tests |
| AoI/baseline identity | target-age projection was not common and B4/B5/B6 identity was not explicit | age-target cache projection is used by routing/learning queries; baseline registry records B4 neighbor-DDQN, B5 GAT-DDQN, B6 PRIMAL-CVaR outside the eight arms | identity and age-cache tests |
| queue metrics | queue congestion used candidate-query samples | exact native queue transitions are integrated into 20 ms time-weighted directed-link windows | queue-window test and F13/F14/F17 exporters |
| cell reuse | a passed summary could be reused without exact request identity | request identity includes spec, checkpoint, metadata, resume and code identity; mismatch quarantines the prior attempt | cell reuse identity test |

## Local verification

```text
PYTHONPATH=. <py313> -m pytest CODE/tests CODE/leo_sim/tests CODE/scripts/tests CODE/scripts/remote/tests -q
1556 passed, 18 skipped in 281.80s
```

The previous development run `four-routing-20261130-dev-02` was stopped and its
partial output retained under a cancellation note. It must not be cited as
algorithm-effectiveness evidence.
