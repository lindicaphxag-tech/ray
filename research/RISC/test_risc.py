import unittest
from risc import Component, Manifest, ManifestStore

def initial():
    return Manifest(0, {"policy":Component(0,"p0","ps"),"optimizer":Component(0,"o0","os"),"normalizer":Component(0,"n0","ns")})
def child(parent, **updates):
    comps=dict(parent.components); comps.update(updates)
    return Manifest(parent.topology_epoch, comps, parent.digest)

class TestManifest(unittest.TestCase):
    def test_canonical_digest_order_independent(self):
        a=initial(); b=Manifest(0,dict(reversed(list(a.components.items()))))
        self.assertEqual(a.digest,b.digest)
    def test_idempotent(self):
        m=initial(); self.assertEqual(ManifestStore(m).apply(m),"IDEMPOTENT")
    def test_apply_monotonic_child(self):
        m=initial(); s=ManifestStore(m)
        nxt=child(m,policy=Component(1,"p1","ps","p0"))
        self.assertEqual(s.apply(nxt),"APPLIED")
        self.assertEqual(s.current.digest,nxt.digest)
    def test_reject_stale_lineage(self):
        m=initial(); s=ManifestStore(m)
        fork=Manifest(0,dict(m.components),"not-current")
        self.assertEqual(s.apply(fork),"STALE_OR_FORKED_LINEAGE")
    def test_reject_epoch_rollback(self):
        m=initial(); s=ManifestStore(m)
        nxt=child(m,policy=Component(1,"p1","ps","p0")); s.apply(nxt)
        stale=Manifest(0,{**nxt.components,"policy":Component(0,"p0","ps")},nxt.digest)
        self.assertEqual(s.apply(stale),"NON_MONOTONIC_COMPONENT_EPOCH:policy")
    def test_reject_content_mutation_without_epoch(self):
        m=initial(); s=ManifestStore(m)
        bad=child(m,policy=Component(0,"p1","ps","p0"))
        self.assertEqual(s.apply(bad),"NON_MONOTONIC_COMPONENT_EPOCH:policy")
    def test_topology_change_requires_epoch(self):
        m=initial(); s=ManifestStore(m)
        bad=Manifest(0,{**m.components,"new_module":Component(0,"x","xs")},m.digest)
        self.assertEqual(s.apply(bad),"TOPOLOGY_EPOCH_REQUIRED")
    def test_schema_change_requires_topology_epoch(self):
        m=initial(); s=ManifestStore(m)
        bad=child(m,policy=Component(1,"p1","new-schema","p0"))
        self.assertEqual(s.apply(bad),"TOPOLOGY_EPOCH_REQUIRED")
    def test_component_add_requires_topology_epoch(self):
        m=initial(); s=ManifestStore(m)
        bad=Manifest(0,{**m.components,"new":Component(0,"x","xs")},m.digest)
        self.assertEqual(s.apply(bad),"TOPOLOGY_EPOCH_REQUIRED")
    def test_component_add_with_epoch_starts_fresh(self):
        m=initial(); s=ManifestStore(m)
        good=Manifest(1,{**m.components,"new":Component(0,"x","xs")},m.digest)
        self.assertEqual(s.apply(good),"APPLIED")
    def test_component_remove_requires_topology_epoch(self):
        m=initial(); s=ManifestStore(m)
        bad=Manifest(0,{"policy":m.components["policy"],"optimizer":m.components["optimizer"]},m.digest)
        self.assertEqual(s.apply(bad),"TOPOLOGY_EPOCH_REQUIRED")
    def test_component_schema_change_with_topology_epoch_resets(self):
        m=initial(); s=ManifestStore(m)
        comps=dict(m.components); comps["policy"]=Component(0,"p-new","new-schema")
        good=Manifest(1,comps,m.digest)
        self.assertEqual(s.apply(good),"APPLIED")

    def test_unchanged_content_cannot_rewrite_parent(self):
        m=initial(); s=ManifestStore(m)
        bad=child(m,policy=Component(0,"p0","ps","forged-parent"))
        self.assertEqual(s.apply(bad),"PARENT_CHANGED_WITHOUT_CONTENT_CHANGE:policy")

    def test_negative_component_epoch_rejected(self):
        m=initial()
        bad=Manifest(0,{**m.components,"policy":Component(-1,"p1","ps","p0")},m.digest)
        with self.assertRaisesRegex(ValueError,"negative component epoch"):
            ManifestStore(m).apply(bad)
    def test_empty_schema_hash_rejected(self):
        m=initial()
        bad=Manifest(0,{**m.components,"policy":Component(1,"p1","","p0")},m.digest)
        with self.assertRaisesRegex(ValueError,"empty schema_hash"):
            ManifestStore(m).apply(bad)

class TestConcurrentWriters(unittest.TestCase):
    def test_same_parent_has_single_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        writers = 16
        root = initial()
        store = ManifestStore(root)
        barrier = Barrier(writers)
        candidates = []
        for i in range(writers):
            components = dict(root.components)
            components["policy"] = Component(1, f"p{i}", "ps", "p0")
            candidates.append(Manifest(root.topology_epoch, components, root.digest))
        def submit(candidate):
            barrier.wait()
            return store.apply(candidate)
        with ThreadPoolExecutor(max_workers=writers) as pool:
            outcomes = list(pool.map(submit, candidates))
        self.assertEqual(outcomes.count("APPLIED"), 1)
        self.assertEqual(outcomes.count("STALE_OR_FORKED_LINEAGE"), writers - 1)

if __name__ == "__main__": unittest.main()
