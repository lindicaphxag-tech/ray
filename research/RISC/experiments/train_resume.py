"""Train a real digits softmax model. Crash the publishing process at a commit boundary."""

import hashlib, json, multiprocessing as mp, sqlite3, sys, tempfile, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risc import Manifest, Component
from sqlite_cas import SQLiteManifestStore


def train(x, y, batches, state, stop):
    w, v, start = state
    for idx in batches[start:stop]:
        logits = x[idx] @ w
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        v = 0.9 * v + (x[idx].T @ (p - y[idx])) / len(idx)
        w = w - 0.08 * v
    return w, v, stop


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(folder, state, parent=None):
    w, v, step = state
    b = np.stack([w, v]).astype("<f8").tobytes() + step.to_bytes(8, "little")
    sha = digest(b)
    (folder / sha).write_bytes(b)
    old = parent.components["train"] if parent else None
    c = Component(
        old.epoch + 1 if old else 0,
        sha,
        "digits-f64-2x65x10-u64",
        old.content_hash if old else None,
    )
    return Manifest(0, {"train": c}, parent.digest if parent else None)


def restore(folder, manifest):
    c = manifest.components["train"]
    b = (folder / c.content_hash).read_bytes()
    if (
        c.schema_hash != "digits-f64-2x65x10-u64"
        or len(b) != 10408
        or digest(b) != c.content_hash
    ):
        raise ValueError("checkpoint integrity failure")
    w, v = np.frombuffer(b[:-8], dtype="<f8").reshape(2, 65, 10)
    return w.copy(), v.copy(), int.from_bytes(b[-8:], "little")


def worker(folder, ready, phase, x, y, batches):
    class InterruptedConnection(sqlite3.Connection):
        def commit(self):
            if phase == "after":
                super().commit()
            ready.set()
            time.sleep(60)
            raise RuntimeError("parent did not terminate worker")

    class InterruptedStore(SQLiteManifestStore):
        def _connect(self):
            db = sqlite3.connect(
                self.path, isolation_level=None, factory=InterruptedConnection
            )
            db.execute("PRAGMA synchronous=FULL")
            return db

    store = InterruptedStore(folder / "train.db")
    old = store.current
    next_state = train(x, y, batches, restore(folder, old), 140)
    store.apply(save(folder, next_state, old))


def run(seed, phase, folder):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    a, b = load_digits(return_X_y=True)
    x = np.column_stack([a / 16.0, np.ones(len(a))])
    tr, te = train_test_split(
        np.arange(len(a)), test_size=0.2, stratify=b, random_state=seed
    )
    y = np.eye(10)[b]
    batches = np.random.default_rng(seed).choice(tr, size=(200, 32))
    zero = (np.zeros((65, 10)), np.zeros((65, 10)), 0)
    ref = train(x, y, batches, zero, 200)
    root = save(folder, train(x, y, batches, zero, 80))
    db = folder / "train.db"
    SQLiteManifestStore(db, root)
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    p = ctx.Process(target=worker, args=(folder, ready, phase, x, y, batches))
    p.start()
    try:
        assert ready.wait(25)
    finally:
        p.kill()
        p.join(10)
    assert p.exitcode and not p.is_alive()
    cur = SQLiteManifestStore(db).current
    w, v, k = restore(folder, cur)
    assert k == (80 if phase == "before" else 140)
    replay = train(x, y, batches, (w, v, k), 200)
    ablated = train(x, y, batches, (w, np.zeros_like(v), k), 200)

    def fingerprint(s):
        return digest(np.stack(s[:2]).tobytes())

    def pred(s):
        return (x[te] @ s[0]).argmax(1)

    assert fingerprint(ref) == fingerprint(replay) != fingerprint(ablated)
    blob = folder / cur.components["train"].content_hash
    raw = bytearray(blob.read_bytes())
    raw[0] ^= 1
    blob.write_bytes(raw)
    try:
        restore(folder, cur)
    except ValueError:
        pass
    else:
        raise AssertionError("corruption undetected")
    return dict(
        seed=seed,
        phase=phase,
        resumed_step=k,
        exit=p.exitcode,
        reference=fingerprint(ref),
        restored=fingerprint(replay),
        without_momentum=fingerprint(ablated),
        fault_rejected=True,
        accuracy=float((pred(ref) == b[te]).mean()),
        disagreed=int((pred(ref) != pred(replay)).sum()),
        disagreed_without_momentum=int((pred(ref) != pred(ablated)).sum()),
    )


if __name__ == "__main__":
    rows = []
    for seed in range(10):
        for phase in ("before", "after"):
            with tempfile.TemporaryDirectory() as tmp:
                rows.append(run(seed, phase, Path(tmp)))
    print(json.dumps(rows, indent=1))
