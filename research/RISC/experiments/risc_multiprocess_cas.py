"""RISC deeper experiment: multi-process CAS over a file-backed manifest store."""
import json, os, time, tempfile, random, shutil, sys
from multiprocessing import get_context


def _read_state(store):
    for _ in range(200):
        try:
            with open(os.path.join(store, 'current.json'), encoding='utf-8') as f:
                return json.load(f)
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.001)
    raise RuntimeError('could not read current.json after retries')


def _atomic_write_json(path, obj):
    tmp = path + f'.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f)
    for _ in range(200):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(0.001)
    raise RuntimeError('atomic replace could not complete after retries')


def cas_apply(store, candidate):
    """Lock-file CAS: compare current digest to candidate's expected parent, then swap."""
    lock = os.path.join(store, 'LOCK')
    while True:
        try:
            os.mkdir(lock); break
        except FileExistsError:
            time.sleep(0.0005)
    try:
        cur = _read_state(store)
        if candidate['parent'] != cur['digest']:
            return 'STALE'
        _atomic_write_json(os.path.join(store, 'current.json'),
                           {'digest': candidate['digest'], 'parent': candidate['parent']})
        return 'APPLIED'
    finally:
        os.rmdir(lock)


def naive_apply(store, candidate):
    """No locking: read current, check parent, write (classic lost-update race)."""
    cur = _read_state(store)
    if candidate['parent'] != cur['digest']:
        return 'STALE'
    time.sleep(random.uniform(0, 0.002))
    _atomic_write_json(os.path.join(store, 'current.json'), {'digest': candidate['digest'], 'parent': candidate['parent']})
    return 'APPLIED'


def worker(store, barrier, wid, mode, q):
    try:
        cur = _read_state(store)
        cand = {'parent': cur['digest'], 'digest': f'w{wid}-{random.random():.6f}'}
        barrier.wait()
        r = cas_apply(store, cand) if mode == 'cas' else naive_apply(store, cand)
        q.put(r)
    except Exception as e:
        q.put('ERR:' + repr(e)[:100])


def one_round(ctx, store, nproc, mode):
    with open(os.path.join(store, 'current.json'), 'w') as f: json.dump({'digest': 'root', 'parent': None}, f)
    barrier = ctx.Barrier(nproc); q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(store, barrier, i, mode, q)) for i in range(nproc)]
    for p in ps: p.start()
    outs = [q.get(timeout=30) for _ in range(nproc)]
    for p in ps: p.join(timeout=10)
    errs = [x for x in outs if str(x).startswith('ERR')]
    if errs: print('ERR SAMPLE:', errs[:2], file=sys.stderr)
    return outs.count('APPLIED'), outs.count('STALE'), sum(1 for x in outs if str(x).startswith('ERR'))


def main():
    ctx = get_context('spawn')
    nproc = 8; reps = 12
    out = {}
    for mode in ('cas', 'naive'):
        winners = []; stales = []; errs = []
        d = tempfile.mkdtemp(prefix='risc_cas_')
        for _ in range(reps):
            a, s, e = one_round(ctx, d, nproc, mode)
            winners.append(a); stales.append(s); errs.append(e)
        out[mode] = {'nproc': nproc, 'reps': reps, 'attempts': nproc * reps,
                     'all_rounds_exactly_one_winner': all(w == 1 for w in winners),
                     'accepted_total': sum(winners), 'stale_total': sum(stales), 'errors': sum(errs),
                     'winners_per_round': winners}
        shutil.rmtree(d, ignore_errors=True)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_multiprocess_cas.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()