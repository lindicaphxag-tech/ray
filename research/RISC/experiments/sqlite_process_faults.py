"""Actual spawned OS processes, transactional races and forced process death."""
import argparse, json, multiprocessing as mp, sqlite3, tempfile, time
from pathlib import Path
from risc import Component, Manifest
from sqlite_cas import SQLiteManifestStore

def make_root(): return Manifest(0,{"policy":Component(0,"root","v1")})
def child(root,i):
    old=root.components["policy"]
    return Manifest(0,{"policy":Component(old.epoch+1,f"child-{i}","v1",old.content_hash)},root.digest)

def writer(path, candidate, barrier, queue):
    try:
        store=SQLiteManifestStore(path)
        barrier.wait(timeout=15)
        queue.put((store.apply(candidate),candidate.digest))
    except Exception as exc:
        queue.put(("ERROR:"+repr(exc),candidate.digest))

def killed_writer(path,candidate,ready):
    db=sqlite3.connect(path,isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    db.execute("UPDATE manifest SET payload=?,digest=? WHERE id=1",(candidate.canonical(),candidate.digest))
    ready.set()
    time.sleep(60)

def main(rounds=24,writers=8,kills=12):
    ctx=mp.get_context("spawn")
    results=[]; crash=[]
    with tempfile.TemporaryDirectory() as temp:
        for r in range(rounds):
            path=str(Path(temp)/f"race-{r}.db")
            root=make_root(); store=SQLiteManifestStore(path,root)
            barrier=ctx.Barrier(writers); q=ctx.Queue()
            ps=[ctx.Process(target=writer,args=(path,child(root,i),barrier,q)) for i in range(writers)]
            try:
                for p in ps:p.start()
                outcomes=[q.get(timeout=30) for _ in ps]
                for p in ps:p.join(timeout=5)
                win=[digest for status,digest in outcomes if status=="APPLIED"]
                results.append({"applied":len(win),"stale":sum(s=="STALE_OR_FORKED_LINEAGE" for s,_ in outcomes),
                                "errors":[s for s,_ in outcomes if s not in ("APPLIED","STALE_OR_FORKED_LINEAGE")],
                                "winner_persisted":win==[store.current.digest],"exit_codes":[p.exitcode for p in ps]})
            finally:
                for p in ps:
                    if p.is_alive():p.kill()
                    p.join()
                q.close()
        for r in range(kills):
            path=str(Path(temp)/f"crash-{r}.db");root=make_root();s=SQLiteManifestStore(path,root)
            ready=ctx.Event();p=ctx.Process(target=killed_writer,args=(path,child(root,r),ready));p.start()
            try:
                if not ready.wait(15):raise RuntimeError("writer not staged")
                p.kill();p.join(timeout=5)
                reopened=SQLiteManifestStore(path)
                rollback=reopened.current.digest==root.digest
                nxt=child(root,r+1000)
                result=reopened.apply(nxt)
                crash.append({"rollback":rollback,"subsequent_apply":result,"verified":reopened.current.digest==nxt.digest,"killed_exitcode":p.exitcode})
            finally:
                if p.is_alive():p.kill()
                p.join()
    return {"scope":"single-host OS processes and SQLite WAL; not multi-node consensus",
            "rounds":rounds,"writers":writers,"attempts":rounds*writers,
            "applied":sum(r["applied"] for r in results),"stale":sum(r["stale"] for r in results),
            "all_races_safe":all(r["applied"]==1 and r["stale"]==writers-1 and not r["errors"] and r["winner_persisted"] and all(c==0 for c in r["exit_codes"]) for r in results),
            "crash_trials":kills,"all_crash_safe":all(c["rollback"] and c["subsequent_apply"]=="APPLIED" and c["verified"] for c in crash),
            "race_details":results,"crash_details":crash}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--rounds",type=int,default=24);a.add_argument("--writers",type=int,default=8);a.add_argument("--kills",type=int,default=12);v=a.parse_args()
    out=main(v.rounds,v.writers,v.kills);print(json.dumps(out,indent=2));assert out["all_races_safe"] and out["all_crash_safe"]
