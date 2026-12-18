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
