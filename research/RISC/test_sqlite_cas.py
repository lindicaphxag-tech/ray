import sqlite3, tempfile, unittest
from pathlib import Path
from risc import Component, Manifest
from sqlite_cas import SQLiteManifestStore

class SQLiteTests(unittest.TestCase):
    def test_reopen_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.db"; root=Manifest(0, {"p":Component(0,"a","s")})
            store=SQLiteManifestStore(p,root)
            child=Manifest(0,{"p":Component(1,"b","s","a")},root.digest)
            self.assertEqual(store.apply(child),"APPLIED")
            reopened=SQLiteManifestStore(p)
            self.assertEqual(reopened.current.digest,child.digest)
            self.assertEqual(reopened.apply(child),"IDEMPOTENT")
            self.assertEqual(reopened.apply(root),"STALE_OR_FORKED_LINEAGE")
    def test_rehashed_payload_is_not_accepted_without_valid_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.db"; root=Manifest(0, {"p":Component(0,"a","s")})
            store=SQLiteManifestStore(p,root)
            with sqlite3.connect(p) as db: db.execute("UPDATE manifest SET digest='wrong' WHERE id=1")
            with self.assertRaises(ValueError): _=store.current
