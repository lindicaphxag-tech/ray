import torch, numpy as np, json,time
from audit import oracle,original
from vtrace import vtrace as scan
from tree_scan import tree,suffix_tree

def main():
    torch.set_num_threads(1); rng=torch.Generator().manual_seed(20261213); counts=0; fail=[0,0]; cases=0
    for scale in [1.,1e3,1e6,1e8,1e10]:
      for mode in ['on_policy','mixed','off_policy']:
       for clip in [1.,2.,None]:
        for _ in range(20):
            T=int(torch.randint(3,15,(1,),generator=rng)); B=3
            v=torch.randn(T,B,generator=rng)*scale;b=torch.randn(B,generator=rng)*scale;r=torch.randn(T,B,generator=rng);d=torch.full((T,B),.99);d[torch.rand(T,B,generator=rng)<.3]=0
            target=torch.zeros_like(v) if mode=='on_policy' else torch.randint(-4,5,(T,B),generator=rng).float()/2
            behavior=torch.zeros_like(v) if mode!='off_policy' else torch.randint(-4,5,(T,B),generator=rng).float()/2
            args=(target,behavior,d,r,v,b,clip,1.);gold=oracle(*args);counts+=v.numel();cases+=1
            for i,(a,z) in enumerate(zip(tree(*args),gold)):fail[i]+=int((~torch.isclose(a,z,rtol=1e-6,atol=1e-6)).sum())
    boundary_cases=0
    for n in range(1,11):
      patterns=torch.arange(2**n); mask=((patterns[None,:] >> torch.arange(n)[:,None])&1).double()
      a=torch.randn(n,2**n,generator=rng,dtype=torch.double);d=mask*.95;b=torch.randn(2**n,generator=rng,dtype=torch.double)
      carry=b; ref=[]
      for t in reversed(range(n)):carry=a[t]+d[t]*carry;ref.append(carry)
      torch.testing.assert_close(suffix_tree(a,d,b),torch.stack(ref[::-1]),rtol=1e-12,atol=1e-12);boundary_cases+=2**n
    nonfinite=0
    for bad in [float('nan'),float('inf'),-float('inf')]:
      v=torch.tensor([[.5],[.2],[bad],[.3]]);t=torch.zeros_like(v);d=torch.tensor([[.99],[0.],[.99],[0.]]);r=torch.ones_like(v);b=torch.zeros(1)
      torch.testing.assert_close(tree(t,t,d,r,v,b)[0][:2].flatten(),torch.tensor([1.99,1.]));nonfinite+=1
    timing=[]
    for T in [8,32,128,512,2048]:
      for B in [1,32,256]:
        v=torch.randn(T,B,generator=rng);b=torch.randn(B,generator=rng);r=torch.randn(T,B,generator=rng);d=torch.full_like(v,.99);t=torch.randn(T,B,generator=rng); args=(t,t,d,r,v,b)
        fns={'original':original,'doubling':scan,'tree':tree};times={k:[] for k in fns}
        for i in range(7):
          for k,fn in fns.items():
            start=time.perf_counter();fn(*args);times[k].append((time.perf_counter()-start)*1e3)
        timing.append({'T':T,'B':B,**{k:float(np.median(v[2:])) for k,v in times.items()}})
    out=dict(torch=torch.__version__,batches=cases,trajectories=cases*3,values=counts,fail=fail,boundary_patterns=boundary_cases,nonfinite=nonfinite,timing=timing)
    print(json.dumps(out,indent=2));json.dump(out,open('tree_results.json','w'),indent=2)
if __name__=='__main__':main()
