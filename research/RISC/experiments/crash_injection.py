"""RISC: real process-kill crash injection during checkpoint writes."""
import os, sys, time, json, random, subprocess, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recovery_validation import verify_chain, load_with_fallback, load_manifest

HERE = os.path.dirname(os.path.abspath(__file__))


def analyze(root):
    dirs = sorted([d for d in os.listdir(root) if d.startswith('step')])
    steps = [int(d[4:]) for d in dirs]
    latest = max(steps) if steps else None
    rec = {'latest_step_dir': latest}
    if latest is None:
        rec.update({'status': 'no_checkpoint'})
        return rec
    # naive loader: pretend to load latest dir without verification
    d = os.path.join(root, f'step{latest:03d}')
    files = sorted(os.listdir(d))
    comp_files = [f for f in files if f.endswith('.bin')]
    naive_partial = (len(comp_files) < 6) or ('manifest.json' not in files)
    rec['naive_partial'] = bool(naive_partial)
    rec['files_in_latest'] = len(files)
    ok, why = verify_chain(root, latest)
    rec['latest_valid'] = ok; rec['why'] = why
    fbs, fwhy = load_with_fallback(root, latest)
    rec['fallback_step'] = fbs; rec['fallback_ok'] = (fbs is not None and verify_chain(root, fbs)[0])
    rec['safe'] = rec['fallback_ok']
    rec['fallback_is_latest'] = (fbs == latest)
    return rec


def main(trials=25, seed=20261218):
    rng = random.Random(seed)
    out = []
    for t in range(trials):
        root = tempfile.mkdtemp(prefix='risc_crash_')
        p = subprocess.Popen([sys.executable, os.path.join(HERE, 'crash_writer.py'), root])
        time.sleep(rng.uniform(0.05, 1.2))
        p.kill(); p.wait()
        rec = analyze(root)
        rec['trial'] = t
        out.append(rec)
        shutil.rmtree(root, ignore_errors=True)
    summary = {
        'trials': trials,
        'partial_or_invalid_latest': sum(1 for r in out if not r.get('latest_valid', False)),
        'naive_would_load_partial': sum(1 for r in out if r.get('naive_partial')),
        'verified_fallback_recovered': sum(1 for r in out if r.get('safe')),
        'all_safe': all(r.get('safe') for r in out),
        'fallback_to_prev_step': sum(1 for r in out if r.get('fallback_step') is not None and r.get('fallback_step') != r.get('latest_step_dir')),
        'largest_step_seen': max((r.get('latest_step_dir') or 0) for r in out),
    }
    print(json.dumps(summary, indent=1)); print('DETAIL', json.dumps(out[:5]))
    json.dump({'summary': summary, 'trials': out}, open(os.path.join(HERE, 'results_crash_injection.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()