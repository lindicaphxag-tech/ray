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
