# Four-color-region vanilla DDQN pilot

Purpose: answer a narrow question before adding any graph, risk, critic or
multi-agent machinery:

> On one fixed four-region workload, does the built-in one-hop, shared-policy
> Double-DQN beat a plain shortest-hop policy strongly enough to justify further
> work?

Every region is assigned a display colour in the run summary. The colour is a
visual label only; the policy receives the platform's ordinary local numeric
observation, not RGB pixels.

Frozen pilot boundary:

- model: `TensorflowDDQN`, contract `neighbor_1hop`, `include_last_hop=true`;
- regions: Pacific, Europe, North America, South America;
- training: common model seed, three environment seeds, sequential exact resume;
- test: three unseen environment seeds, paired SP and DDQN traces;
- report: whole-network and per-source-region PDR, nearest-rank p99 latency,
  mean path hops, and paired deltas;
- status: development/diagnostic evidence only. It is not a convergence,
  formal-run, or paper-level performance claim.

Entrypoint:

```bash
python3 -m CODE.scripts.four_color_ddqn_study --out <new-directory>
```
