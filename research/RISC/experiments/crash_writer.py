"""Worker that keeps writing RISC-style checkpoints until killed (for crash-injection tests)."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risc import Component, Manifest
import hashlib

NAMES = ('policy', 'optimizer', 'normalizer', 'scheduler', 'rng', 'env_state')


def main(root):
    os.makedirs(root, exist_ok=True)
    step = -1
    prev = None
    while True:
        step += 1
        d = os.path.join(root, f'step{step:03d}')
        os.makedirs(d, exist_ok=True)
        comps = {}
        for i, name in enumerate(NAMES):
            # slow, chunked write -> kill can land mid-file
            chunks = []
            for c in range(8):
                chunks.append(bytes([(step * 31 + i * 7 + c) % 256]) * 8192)
            with open(os.path.join(d, name + '.bin'), 'wb') as f:
                for ch in chunks:
                    f.write(ch); f.flush(); time.sleep(0.002)
                data = b''.join(chunks)
            pc = prev.components.get(name) if prev else None
            comps[name] = Component(epoch=step, content_hash=hashlib.sha256(data).hexdigest(),
                                    schema_hash='v1', parent_hash=(pc.content_hash if pc else None))
        m = Manifest(topology_epoch=0, components=comps, parent_manifest_hash=(prev.digest if prev else None))
        with open(os.path.join(d, 'manifest.json'), 'w', encoding='utf-8') as f:
            json.dump({'canonical': m.canonical(), 'digest': m.digest}, f)
        prev = m


if __name__ == '__main__':
    main(sys.argv[1])