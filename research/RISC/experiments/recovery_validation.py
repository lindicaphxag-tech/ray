"""RISC deeper experiment: checkpoint integrity, lineage validation, and fallback recovery."""
import hashlib, json, os, shutil, random, tempfile
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risc import Component, Manifest

NAMES = ('policy', 'optimizer', 'normalizer', 'scheduler', 'rng', 'env_state')


def sha(b): return hashlib.sha256(b).hexdigest()


def write_checkpoint(root, step, prev_manifest, rng, nbytes=4096):
    d = os.path.join(root, f'step{step:03d}')
    os.makedirs(d, exist_ok=True)
    comps = {}
    prev_comp = prev_manifest.components if prev_manifest else {}
    for i, name in enumerate(NAMES):
        data = bytes([(step * 31 + i * 7 + b) % 256 for b in range(nbytes)])
        with open(os.path.join(d, name + '.bin'), 'wb') as f: f.write(data)
        old = prev_comp.get(name)
        comps[name] = Component(epoch=step, content_hash=sha(data), schema_hash='v1',
                                parent_hash=(old.content_hash if old else None))
    m = Manifest(topology_epoch=0, components=comps, parent_manifest_hash=(prev_manifest.digest if prev_manifest else None))
    with open(os.path.join(d, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'canonical': m.canonical(), 'digest': m.digest}, f)
    return m


def load_manifest(d):
    raw = json.load(open(os.path.join(d, 'manifest.json'), encoding='utf-8'))
    payload = json.loads(raw['canonical'])
    comps = {k: Component(**v) for k, v in payload['components'].items()}
    m = Manifest(payload['topology_epoch'], comps, payload['parent_manifest_hash'])
    m.validate()
    if m.digest != raw['digest']: raise ValueError('manifest digest mismatch')
    return m


def verify_chain(root, step):
    try:
        d = os.path.join(root, f'step{step:03d}')
        try:
            m = load_manifest(d)
        except Exception as e: return False, f'manifest:{e}'
        if m.topology_epoch != 0: return False, 'topology'
        for name, c in m.components.items():
            p = os.path.join(d, name + '.bin')
            if not os.path.isfile(p): return False, f'missing:{name}'
            data = open(p, 'rb').read()
            if sha(data) != c.content_hash: return False, f'hash_mismatch:{name}'
        if step > 0:
            pm = load_manifest(os.path.join(root, f'step{step-1:03d}'))
            if m.parent_manifest_hash != pm.digest: return False, 'parent_manifest'
            for name, c in m.components.items():
                pc = pm.components.get(name)
                if pc is None or pc.content_hash != c.parent_hash: return False, f'parent_component:{name}'
        elif m.parent_manifest_hash is not None:
            return False, 'unexpected_parent'
        return True, 'ok'
    except Exception as e:
        return False, f'exception:{type(e).__name__}'


def load_with_fallback(root, latest):
    for s in range(latest, -1, -1):
        ok, why = verify_chain(root, s)
        if ok: return s, why
    return None, 'no_valid_checkpoint'


def main():
    rng = random.Random(20261218)
    tmp = tempfile.mkdtemp(prefix='risc_recovery_')
    # build a clean chain of 5 checkpoints
    prev = None
    for s in range(5):
        prev = write_checkpoint(tmp, s, prev, rng)
    faults = ['clean', 'corrupt_byte', 'truncate', 'delete_file', 'stale_manifest', 'wrong_parent', 'epoch_not_bumped']
    out = {}
    for fault in faults:
        d = tempfile.mkdtemp(prefix='risc_case_')
        prev = None
        for s in range(5): prev = write_checkpoint(d, s, prev, rng)
        last = os.path.join(d, 'step004')
        if fault == 'corrupt_byte':
            p = os.path.join(last, 'policy.bin'); b = bytearray(open(p, 'rb').read()); b[17] ^= 1; open(p, 'wb').write(b)
        elif fault == 'truncate':
            p = os.path.join(last, 'optimizer.bin'); b = open(p, 'rb').read(); open(p, 'wb').write(b[:100])
        elif fault == 'delete_file':
            os.remove(os.path.join(last, 'normalizer.bin'))
        elif fault == 'stale_manifest':
            shutil.copy(os.path.join(d, 'step003', 'manifest.json'), os.path.join(last, 'manifest.json'))
        elif fault == 'wrong_parent':
            mp = os.path.join(last, 'manifest.json'); raw = json.load(open(mp)); payload = json.loads(raw['canonical'])
            payload['parent_manifest_hash'] = '0' * 64
            m = Manifest(payload['topology_epoch'], {k: Component(**v) for k, v in payload['components'].items()}, payload['parent_manifest_hash'])
            json.dump({'canonical': m.canonical(), 'digest': m.digest}, open(mp, 'w'))
        elif fault == 'epoch_not_bumped':
            # change content but keep manifest hash list of previous step -> content hash mismatch is caught
            p = os.path.join(last, 'scheduler.bin'); b = open(p, 'rb').read(); open(p, 'wb').write(b[:-1] + bytes([b[-1] ^ 0xFF]))
        ok, why = verify_chain(d, 4)
        fb_step, fb_why = load_with_fallback(d, 4)
        out[fault] = {'full_manifest_detects': (not ok), 'reason': why, 'fallback_step': fb_step}
        shutil.rmtree(d, ignore_errors=True)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_recovery_validation.json'), 'w'), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()