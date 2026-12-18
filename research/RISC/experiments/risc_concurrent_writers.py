#!/usr/bin/env python3
"""Concurrent same-parent writer test for the in-memory RISC reference store."""
from __future__ import annotations
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from risc import Component, Manifest, ManifestStore

def one_trial(writers):
    root=Manifest(0,{"policy":Component(0,"p0","ps"),"optimizer":Component(0,"o0","os")})
    store=ManifestStore(root); barrier=Barrier(writers); candidates=[]
    for i in range(writers):
        components=dict(root.components); components["policy"]=Component(1,f"p{i}","ps","p0")
        candidates.append(Manifest(0,components,root.digest))
    def submit(candidate):
        barrier.wait(); return store.apply(candidate)
    with ThreadPoolExecutor(max_workers=writers) as pool: outcomes=list(pool.map(submit,candidates))
    return outcomes.count("APPLIED"),outcomes.count("STALE_OR_FORKED_LINEAGE")

def main(repetitions=100,writers=32):
    results=[one_trial(writers) for _ in range(repetitions)]
    return {"experiment":"concurrent_same_parent_writers","repetitions":repetitions,
      "writers_per_repetition":writers,"total_attempts":repetitions*writers,
      "all_trials_exactly_one_winner":all(a==1 and s==writers-1 for a,s in results),
      "accepted_total":sum(a for a,_ in results),"stale_rejected_total":sum(s for _,s in results),
      "scope":"CPython in-process concurrency only; not distributed CAS or Ray cluster validation"}

if __name__=="__main__": print(json.dumps(main(),indent=2,sort_keys=True))
