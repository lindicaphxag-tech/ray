"""Reduced reproduction of the local CPU audit. No Ray installation required."""
import torch
from decimal import Decimal,localcontext
from vtrace import vtrace
import numpy as np
import json,time
torch.set_num_threads(1)

def original(target,behavior,d,r,v,b,clip=1.,pgclip=1.):
    rho=(target-behavior).exp();rh=rho.clamp(max=clip) if clip is not None else rho;c=rho.clamp(max=1.)
    vn=torch.cat([v[1:],b.unsqueeze(0)])
    delta=rh*(r+d*vn-v);acc=torch.zeros_like(b);out=[]
    for t in reversed(range(len(d))):
        acc=delta[t]+d[t]*c[t]*acc;out.append(acc)
    vs=torch.stack(out[::-1])+v
    vsn=torch.cat([vs[1:],b.unsqueeze(0)])
    pr=rho.clamp(max=pgclip) if pgclip is not None else rho
    return vs.detach(),(pr*(r+d*vsn-v)).detach()

def oracle(target,behavior,d,r,v,b,clip,pgclip):
    with localcontext() as ctx:
        ctx.prec=80
        D=lambda x: Decimal(float(x));T,B=v.shape;out=np.zeros((T,B));pg=out.copy()
        for j in range(B):
            vals=[D(x) for x in v[:,j]]+[D(b[j])];ds=[D(x) for x in d[:,j]];rs=[D(x) for x in r[:,j]]
            ratios=[(D(x)-D(y)).exp() for x,y in zip(target[:,j],behavior[:,j])]
            cs=[min(Decimal(1),x) for x in ratios];rh=[min(D(clip),x) if clip is not None else x for x in ratios]
            vs=[]
            for s in range(T):
                z=vals[s];weight=Decimal(1)
                for t in range(s,T):
                    z+=weight*rh[t]*(rs[t]+ds[t]*vals[t+1]-vals[t]);weight*=ds[t]*cs[t]
                    if not weight:break
                vs.append(z)
            for t in range(T):
                out[t,j]=float(vs[t]);rr=min(D(pgclip),ratios[t]) if pgclip is not None else ratios[t]
                pg[t,j]=float(rr*(rs[t]+ds[t]*(vs[t+1] if t+1<T else vals[-1])-vals[t]))
        return torch.from_numpy(out).to(v.dtype),torch.from_numpy(pg).to(v.dtype)

def run():
    rng=torch.Generator().manual_seed(20261213);rows=[]
    fns={'original':original,'direct64':lambda *a:vtrace(*a,parallel=False),'scan64':vtrace}
    for scale in [1.,1e3,1e6,1e8,1e10]:
      for mode in ['on_policy','mixed','off_policy']:
       for clip in [1.,2.,None]:
        stats={k:{'target_fail':0,'pg_fail':0} for k in fns};count=0
        for _ in range(20):
            T=int(torch.randint(3,15,(1,),generator=rng));B=3
            v=torch.randn(T,B,generator=rng)*scale;b=torch.randn(B,generator=rng)*scale;r=torch.randn(T,B,generator=rng);d=torch.full((T,B),.99);d[torch.rand(T,B,generator=rng)<.3]=0
            target=torch.zeros_like(v) if mode=='on_policy' else torch.randint(-4,5,(T,B),generator=rng).float()/2
            behavior=torch.zeros_like(v) if mode!='off_policy' else torch.randint(-4,5,(T,B),generator=rng).float()/2
            args=(target,behavior,d,r,v,b,clip,1.);gold=oracle(*args);count+=v.numel()
            for k,fn in fns.items():
                out=fn(*args)
                for name,a,z in zip(['target','pg'],out,gold):
                    stats[k][name+'_fail']+=int((~torch.isclose(a,z,rtol=1e-6,atol=1e-6)).sum())
        rows.append({'scale':scale,'mode':mode,'clip':clip,'values':count,'stats':stats})
    t=torch.zeros(4,1);d=torch.tensor([[.99],[0.],[.99],[0.]])
    r=torch.ones_like(t);b=torch.tensor([0.])
    for bad in [float('nan'),float('inf'),-float('inf')]:
        v=torch.tensor([[.5],[.2],[bad],[.3]])
        assert torch.allclose(vtrace(t,t,d,r,v,b)[0][:2].flatten(),torch.tensor([1.99,1.]))
    result={'configurations':len(rows),'values':sum(x['values'] for x in rows),'totals':{k:{n:sum(x['stats'][k][n] for x in rows) for n in ['target_fail','pg_fail']} for k in fns},'rows':rows}
    print(result['totals']);json.dump(result,open('results.json','w'),indent=2)
if __name__=='__main__':run()
