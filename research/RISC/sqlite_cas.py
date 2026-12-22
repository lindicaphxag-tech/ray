"""Single-host transactional RISC backend; no distributed consensus claim."""
from __future__ import annotations
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from risc import Component, Manifest, validate_transition

def decode_manifest(payload: str, digest: str) -> Manifest:
    value = json.loads(payload)
    manifest = Manifest(value["topology_epoch"], {
        name: Component(**component) for name, component in value["components"].items()
    }, value["parent_manifest_hash"])
    manifest.validate()
    if manifest.digest != digest or manifest.canonical() != payload:
        raise ValueError("corrupt or noncanonical persisted manifest")
    return manifest

class SQLiteManifestStore:
    """Atomic compare-and-apply using SQLite's single-host write transaction.

    A process death before COMMIT rolls back the publication. The database
    contains manifest metadata, not external checkpoint component bytes.
    """
    def __init__(self, path: str | Path, initial: Manifest | None = None, timeout: float = 10.):
        self.path = str(path)
        self.timeout = timeout
        if initial is not None:
            initial.validate()
            if initial.parent_manifest_hash is not None:
                raise ValueError("initial manifest cannot have a parent")
            with closing(self._connect()) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("BEGIN IMMEDIATE")
                try:
                    db.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL, digest TEXT NOT NULL)")
                    row = db.execute("SELECT payload,digest FROM manifest WHERE id=1").fetchone()
                    if row is None:
                        db.execute("INSERT INTO manifest VALUES (1,?,?)",(initial.canonical(),initial.digest))
                    elif decode_manifest(*row).digest != initial.digest:
                        raise ValueError("database already initialized with different state")
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
        else:
            # Fail early for absent/uninitialized/corrupt stores.
            self.current

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None)
        db.execute("PRAGMA synchronous=FULL")
        return db

    @staticmethod
    def _read(db: sqlite3.Connection) -> Manifest:
        row = db.execute("SELECT payload,digest FROM manifest WHERE id=1").fetchone()
        if row is None:
            raise ValueError("no initialized manifest")
        return decode_manifest(*row)

    @property
    def current(self) -> Manifest:
        with closing(self._connect()) as db:
            return self._read(db)

    def apply(self, candidate: Manifest) -> str:
        candidate.validate()
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                current = self._read(db)
                result = validate_transition(current,candidate)
                if result == "APPLIED":
                    db.execute("UPDATE manifest SET payload=?,digest=? WHERE id=1",
                               (candidate.canonical(),candidate.digest))
                db.commit()
                return result
            except BaseException:
                db.rollback()
                raise
