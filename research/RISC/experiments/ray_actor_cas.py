"""RISC deeper experiment: Ray Actor-based CAS (single-threaded actor serializes updates)."""
import json, os, sys
import ray
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risc import Component, Manifest, ManifestStore


@ray.remote
class StoreActor:
    def __init__(self, initial):
        self.store = ManifestStore(initial)

    def apply(self, candidate):
        try:
            return self.store.apply(candidate)
        except Exception as e:
            return 'ERROR:' + repr(e)[:100]

    def current_digest(self):
        return self.store.current.digest


@ray.remote
def make_candidate(parent_digest, i):
    comps = {'policy': Component(epoch=1, content_hash=f'h{i}', schema_hash='v1', parent_hash='c0'),
             'optimizer': Component(epoch=1, content_hash='o1', schema_hash='v1', parent_hash='o0')}
    return Manifest(topology_epoch=0, components=comps, parent_manifest_hash=parent_digest)


def main():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
    comps0 = {'policy': Component(epoch=0, content_hash='c0', schema_hash='v1', parent_hash=None),
              'optimizer': Component(epoch=0, content_hash='o0', schema_hash='v1', parent_hash=None)}
    init = Manifest(topology_epoch=0, components=comps0, parent_manifest_hash=None)
    actor = StoreActor.remote(init)
    base = ray.get(actor.current_digest.remote())
    cands = [make_candidate.remote(base, i) for i in range(16)]
    cands = ray.get(cands)
    outs = ray.get([actor.apply.remote(c) for c in cands])
    applied = outs.count('APPLIED'); stale = outs.count('STALE_OR_FORKED_LINEAGE')
    final = ray.get(actor.current_digest.remote())
    res = {'n_concurrent_apply_calls': len(outs), 'applied': applied, 'stale': stale,
           'other': [o for o in outs if o not in ('APPLIED', 'STALE_OR_FORKED_LINEAGE')],
           'exactly_one_winner': applied == 1, 'final_equals_winner': final in [c.digest for c in cands]}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_ray_actor.json'), 'w'), indent=1)
    ray.shutdown()


if __name__ == '__main__':
    main()