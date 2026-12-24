import os,sys,glob,time,numpy as np,torch
os.environ.setdefault('SET','clean')
from ref import *
import dgm
SETS=['clean','rawbin','kodak','mcm']; KS=[0.,2e-4,1.5e-3]
def items(kind,mx):
    r=[]
    for s in SETS:
        fs=sorted(glob.glob(f'{s}/{kind}_*.npz')); fs=[f for f in fs if int(f[-5])<1][:mx]
        for f in fs: z=np.load(f); r.append((s,z['gt'],torch.tensor(z['g']).float()[None]))
    return r
def nz(c,k,seed): return noisy(c,k,seed) if k>0 else c
def sig2(c,k): return k*c+1e-6
P0=dict(sr=.95,sl=1.,kp=1.,pw=.7,hs=.3,hc=1.5,rho=.5,m=1.,nfl=0.)
def green(c,p,k):
    n2=k*c+1e-7
    bV=(S(c,-2,0)+S(c,2,0)-2*c)**2; bH=(S(c,0,-2)+S(c,0,2)-2*c)**2
    V=S(bV,-1,0)+p['hc']*bV+S(bV,1,0)+p['hs']*(S(bV,0,-1)+S(bV,0,1)); H=S(bH,0,-1)+p['hc']*bH+S(bH,0,1)+p['hs']*(S(bH,-1,0)+S(bH,1,0))
    V=V+p['rho'].abs()*n2*6+1e-10; H=H+p['rho'].abs()*n2*6+1e-10
    vh=torch.sigmoid(p['pw']*torch.log(V/H))
    h=c+.5*(S(c,0,-1)+S(c,0,1)); L=h+.5*(S(h,-1,0)+S(h,1,0))
    E=V+H; w=E/(E+p['kp'].abs()*36*n2)
    def q(dy,dx):
        l2=S(L,2*dy,2*dx); c2=S(c,2*dy,2*dx); t=S(c,dy,dx)
        return t*(1+w*p['sr']*(c-c2)/(c+c2+1e-4)+(1-w)*p['sl']*(L-l2)/(L+l2+1e-5))
    return torch.where(G,c,(vh*.5*(q(0,-1)+q(0,1))+(1-vh)*.5*(q(-1,0)+q(1,0))).clamp(0,1))
def ev(fn,its,tag,ref=None,show=True):
    out=[]
    with torch.no_grad():
        for s,gt,g in its:
            gt=torch.tensor(gt.astype(np.float32))[None]; t=ycc(gt,g); c=mosaic(gt); out.append(torch.stack([score(ycc(fn(nz(c,k,7),g,k),g),t)[0] for k in KS]))
    v=torch.stack(out)
    if show:
        d=v if ref is None else v-ref
        for s in SETS:
            m=[i for i,x in enumerate(its) if x[0]==s]; a=d[m].mean(0); z=v[m].mean(0)
            print('%-14s %-7s'%(tag,s),' | '.join('Y %+6.2f C %+6.2f z %5.2f'%(a[j,0],a[j,1],z[j,2]) for j in range(3)),flush=True)
    return v
def rcdwb(c,g,k):
    g0=g[0]; m=torch.where(R,g0[0],torch.where(B,g0[2],g0[1])); s=g0.max(); return rcd(c*m/s)*s/g0
def train(p,use,T,fn,lr=.03,mx=8):
    its=items('train',mx); opt=torch.optim.Adam([p[n] for n in use],lr=lr); t0=time.time(); i=0; rg=np.random.default_rng(3)
    while time.time()-t0<T:
        s,gt,g=its[rg.integers(len(its))]; y,x=rg.integers(0,128,2)*2; gt=torch.tensor(gt[y:y+256,x:x+256].astype(np.float32))[None]
        gt=torch.nn.functional.pad(gt,(0,0,0,0,0,0)); k=float(10**rg.uniform(-5,-2.7)) if rg.random()<.7 else 0.
        t=ycc(gt,g); o=ycc(fn(nz(mosaic(gt),k,i),g,k),g)
        l=torch.log(((o[0]-t[0])[:,8:-8,8:-8]**2).mean()+1e-7)+.5*torch.log(((o[1]-t[1])[:,8:-8,4:-4]**2+(o[2]-t[2])[:,8:-8,4:-4]**2).mean()+1e-7)
        opt.zero_grad(); l.backward(); opt.step(); i+=1
        if i%150==0:
            for q in opt.param_groups: q['lr']*=.7
    print(i,'it',{n:round(v.item(),3) for n,v in p.items()},flush=True)
