"""CPU research prototype; not a production Ray patch."""
import torch

def mul(a,b):
    return torch.where(a==0,0.,a*b)

@torch.no_grad()
def vtrace(target,behavior,d,r,v,b,clip=1.,pgclip=1.,parallel=True):
    dtype=v.dtype
    target,behavior,d,r,v,b=[x.double() for x in (target,behavior,d,r,v,b)]
    rho=(target-behavior).exp()
    rh=rho.clamp(max=clip) if clip is not None else rho
    c=rho.clamp(max=1.)
    vn=torch.cat([v[1:],b.unsqueeze(0)])
    a=mul(1-rh,v)+mul(rh,r)+mul(d,mul(rh-c,vn))
    decay=mul(d,c)
    if parallel:
        stride=1
        while stride<len(d):
            a=torch.cat([a[:-stride]+mul(decay[:-stride],a[stride:]),a[-stride:]],dim=0)
            decay=torch.cat([mul(decay[:-stride],decay[stride:]),decay[-stride:]],dim=0)
            stride*=2
        vs=a+mul(decay,b)
    else:
        carry=b
        out=[]
        for t in reversed(range(len(d))):
            carry=a[t]+mul(decay[t],carry)
            out.append(carry)
        vs=torch.stack(out[::-1])
    vsn=torch.cat([vs[1:],b.unsqueeze(0)])
    pr=rho.clamp(max=pgclip) if pgclip is not None else rho
    return vs.to(dtype),mul(pr,r+mul(d,vsn)-v).to(dtype)
