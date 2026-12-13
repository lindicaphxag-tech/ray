# PBT entropy schedule synchronization
2026-12-13. AI-assisted exploratory follow-up to Ray #66689, head
32c87e680bf3e6510a7cef315117970123fd5b18. Existing upstream PR unchanged.
Source candidate f566f398d4049f59e3f3051cb4f61998b1187e2a and proposed
native regression d87b9094d87c2871b1a42e33c3d379c2928c46c5.
Scope: old-stack PPO and preserved-config restores only. When LR config
is identical, current TorchPolicyV2.set_state does not call the global
update callback. EntropyCoeffSchedule may retain its constructor value
instead of evaluating its current trial schedule at restored timestep.
The patch refreshes only that schedule after super().set_state. It does
not alter ordinary direct restore semantics, optimizer LR control, or
adaptive KL coefficient state.

Local source-derived harness (separate downloadable archive): real CPU
PyTorch Adam, simplified Policy/serialization/schedule and exploration,
small categorical PPO-style surrogate. No native Ray installation.
480 configurations = 12 seeds x 5 timesteps x 2 LR conditions x 4
entropy-schedule conditions. Exact equality of restored weights and Adam
step/exp_avg/exp_avg_sq before update in both paths. Independent oracle
loads donor state then evaluates receiver schedule at restored timestep.
Current head path: 144 coefficient/gradient/first weight mismatches
(tolerance 1e-12), max gradient abs error 0.0181456052889854, max weight
abs error 0.0011031743767938584. Candidate: 0 mismatches, bitwise gradient
and weight equality across this panel. Synthetic configurations, not a
population failure rate or native PPO learning benchmark.

The native test in this branch reuses the existing donor checkpoint,
checks unchanged LR and the receiver entropy schedule at restored
nonzero timestep, and checks donor weights and optimizer moments.
It has NOT been run, so candidate is not production-approved.
Do not claim reviewer approval or upstream merge. Further work: run
native Ray suite, check downstream mixin MRO and custom policies, verify
scope with maintainer. Old-stack fix is not a claim of current LLM
post-training framework support.
