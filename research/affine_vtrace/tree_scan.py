"""Work-efficient affine suffix evaluation; finite float64 intermediates recommended."""
import torch
from vtrace import mul

def suffix_tree(a, d, bootstrap):
    n = len(a)
    if n == 0:
        return a
    if n == 1:
        return a + mul(d, bootstrap)
    k = n // 2
    ae, de = a[:2*k:2], d[:2*k:2]
    ao, do = a[1:2*k:2], d[1:2*k:2]
    ap, dp = ae + mul(de, ao), mul(de, do)
    if n % 2:
        ap = torch.cat((ap, a[-1:]))
        dp = torch.cat((dp, d[-1:]))
    even = suffix_tree(ap, dp, bootstrap)
    nxt = even[1:] if n % 2 else torch.cat((even[1:], bootstrap.unsqueeze(0)))
    odd = ao + mul(do, nxt)
    out = torch.stack((even[:k], odd), dim=1).flatten(0, 1)
    return torch.cat((out, even[-1:])) if n % 2 else out

@torch.no_grad()
def tree(target,behavior,d,r,v,b,clip=1.,pgclip=1.):
    dtype=v.dtype
    target,behavior,d,r,v,b=[x.double() for x in (target,behavior,d,r,v,b)]
    rho=(target-behavior).exp(); rh=rho.clamp(max=clip) if clip is not None else rho; c=rho.clamp(max=1.)
    vn=torch.cat([v[1:],b.unsqueeze(0)])
    a=mul(1-rh,v)+mul(rh,r)+mul(d,mul(rh-c,vn)); decay=mul(d,c)
    vs=suffix_tree(a,decay,b)
    vsn=torch.cat([vs[1:],b.unsqueeze(0)])
    pr=rho.clamp(max=pgclip) if pgclip is not None else rho
    return vs.to(dtype),mul(pr,r+mul(d,vsn)-v).to(dtype)
