# RISC reference model

CPU-only reference model for versioned state manifests. It is a research prototype, not a distributed transaction implementation.

## Run tests

From this directory:

```bash
python -m unittest -v
```

Covered invariants:
- canonical, order-independent manifest digests;
- idempotent replay;
- strict parent-manifest lineage;
- monotonic component epochs;
- rejection of content mutation without epoch advancement;
- topology/schema changes require a topology epoch.

## Important limitations

The current ManifestStore is an in-memory single-process reference model. It does not implement CAS in a distributed KV store, atomic publication across Ray actors, network retry semantics, optimizer tensor hashing, checkpoint serialization, or performance benchmarks. Those are the next integration gates; passing these tests is not evidence that Ray/RLlib itself has been modified or validated.


## CI status

The focused GitHub Actions workflow is installed on the fork default branch and this research branch. Check the PR checks for the exact current head before treating the prototype tests as passing.


## Concurrency experiment

The in-memory store now serializes compare-and-apply with an `RLock`. Run:

```bash
python experiments/risc_concurrent_writers.py
```

The fixed-seed experiment executes 100 repetitions with 32 writers racing from the same parent manifest (3,200 attempts): 100 winners and 3,100 stale-lineage rejections. The retained result is `experiments/results/concurrent_writers.json`. This validates only CPython in-process concurrency; distributed CAS and Ray actor integration remain untested.


## Deeper experiments (2026-12-18)

- `experiments/risc_multiprocess_cas.py` — 8 spawned processes x 12 rounds racing on a file-backed manifest store (lock dir + os.replace). CAS: exactly one winner per round (12 applied / 84 stale); no-lock control: all 96 applied (lost updates). Result: `experiments/results/results_multiprocess_cas.json`.
- `experiments/recovery_validation.py` — 5-checkpoint manifest chain (6 components, hash + parent hash). 6 injected corruptions (corrupt_byte, truncate, delete_file, stale_manifest, wrong_parent, epoch_not_bumped) all detected, fallback to the previous good checkpoint. Result: `experiments/results/results_recovery_validation.json`.
- `experiments/crash_injection.py` + `crash_writer.py` — real process-kill during checkpoint writes (25 trials, random kill time). All latest dirs incomplete; naive loader would read a partial checkpoint in 22/25; full manifest verification recovered a valid checkpoint in 21/25; 4/25 had no complete checkpoint yet; 0/25 silently accepted a corrupted state. Result: `experiments/results/results_crash_injection.json`.
- `experiments/ray_actor_cas.py` — Ray 2.61.0 actor holding a ManifestStore; 16 concurrent apply calls from the same parent: 1 APPLIED, 15 STALE_OR_FORKED_LINEAGE; exactly one winner. Result: `experiments/results/results_ray_actor.json`.

Boundaries: single-host file system and local single-node Ray (num_cpus=2); no network partitions, no multi-node distributed CAS, no optimizer-state integrity, no RLlib integration.
