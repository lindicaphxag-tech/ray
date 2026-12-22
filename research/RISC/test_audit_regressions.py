import json, pickle, random, tempfile, unittest
from pathlib import Path
from risc import Component, Manifest, ManifestStore
from experiments.recovery_validation import write_checkpoint, verify_chain, load_with_fallback, load_manifest

class AuditRegressions(unittest.TestCase):
    def test_snapshot_is_not_mutable_through_original_dict(self):
        source = {"policy":Component(0,"initial","schema")}
        m = Manifest(0, source)
        store = ManifestStore(m)
        digest = store.current.digest
        source["policy"] = Component(0,"tampered","schema")
        self.assertEqual(store.current.digest, digest)
        with self.assertRaises(TypeError):
            store.current.components["policy"] = source["policy"]
        self.assertEqual(pickle.loads(pickle.dumps(m)).digest, digest)
    def test_ancestor_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = None
            for i in range(4): p = write_checkpoint(tmp,i,p,random.Random(0))
            self.assertTrue(verify_chain(tmp,3)[0])
            f = Path(tmp)/"step001"/"policy.bin"
            f.write_bytes(b"corrupted")
            self.assertFalse(verify_chain(tmp,3)[0])
            self.assertEqual(load_with_fallback(tmp,3)[0],0)
    def test_rehashed_epoch_rollback_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = None
            for i in range(3): p = write_checkpoint(tmp,i,p,random.Random(0))
            f = Path(tmp)/"step002"/"manifest.json"
            old = p.components["policy"]
            components = dict(p.components)
            components["policy"] = Component(0,old.content_hash,old.schema_hash,old.parent_hash)
            bad = Manifest(p.topology_epoch,components,p.parent_manifest_hash)
            f.write_text(json.dumps({"canonical":bad.canonical(),"digest":bad.digest}))
            self.assertFalse(verify_chain(tmp,2)[0])
            self.assertEqual(load_with_fallback(tmp,2)[0],1)
    def test_rehashed_missing_component_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = None
            for i in range(2): p = write_checkpoint(tmp,i,p,random.Random(0))
            components = dict(p.components); del components["optimizer"]
            bad=Manifest(p.topology_epoch,components,p.parent_manifest_hash)
            f=Path(tmp)/"step001"/"manifest.json"
            f.write_text(json.dumps({"canonical":bad.canonical(),"digest":bad.digest}))
            self.assertFalse(verify_chain(tmp,1)[0])
