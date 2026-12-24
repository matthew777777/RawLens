import torch, numpy as np, glob, sys, time
import torch.nn.functional as F
torch.manual_seed(0); np.random.seed(0)
dev='cpu'; torch.set_num_threads(4)
def S(a,dy,dx): return torch.roll(a,(-dy,-dx),(-2,-1))   # S(a,dy,dx)[y,x]=a[y+dy,x+dx]
N=int(__import__("os").environ.get("NN","512"))
yy,xx=torch.meshgrid(torch.arange(N),torch.arange(N),indexing='ij')
R=((yy%2==0)&(xx%2==0)); B=((yy%2==1)&(xx%2==1)); G=~(R|B)
def setN(n):
    pass
def load(kind):
    fs=sorted(glob.glob(kind+'_*.npz')); gt=[];g=[]
    for f in fs: z=np.load(f); gt.append(z['gt'].astype(np.float32)); g.append(z['g'])
    return fs,torch.tensor(np.stack(gt)),torch.tensor(np.stack(g)).float()
def mosaic(gt): return torch.where(R,gt[...,0],torch.where(B,gt[...,2],gt[...,1]))
def noisy(c,k=2e-4,seed=1):
    ge=torch.Generator().manual_seed(seed); return (c+torch.randn(c.shape,generator=ge)*torch.sqrt(k*c+1e-6)).clamp(0,1)
def desat(rgb,g):
    n=(g.min(-1,keepdim=True)[0]/g)[:,None,None]; t=((rgb-.7)/.29).clamp(0,1); w=t*t*(3-2*t); b=w.max(-1,keepdim=True)[0]
    return rgb*(1-b)+n*b
def bt(v): v=v.clamp(0,1); return torch.where(v<.018,4.5*v,1.099*v.clamp(min=.018)**.45-.099)
def ycc(rgb,g):
    e=bt(desat(rgb,g)*g[:,None,None]); y=e@torch.tensor([.2126,.7152,.0722]); cb=(e[...,2]-y)/1.8556; cr=(e[...,0]-y)/1.5748
    c=lambda a:.5*(a[...,0::2]+a[...,1::2])      # 4:2:2
    return y,c(cb),c(cr)
bx=8
def score(o,t):
    crop=lambda a,m:a[:,bx:-bx,bx//m:-(bx//m)]
    y=((crop(o[0],1)-crop(t[0],1))**2).mean((1,2)); c=((crop(o[1],2)-crop(t[1],2))**2+(crop(o[2],2)-crop(t[2],2))**2).mean((1,2))
    alt=lambda x:torch.maximum((2*x-S(x,0,1)-S(x,0,-1)).abs(),(2*x-S(x,1,0)-S(x,-1,0)).abs())
    z=((crop(alt(o[0]),1)-crop(alt(t[0]),1))>.03).float().mean((1,2))*100
    return torch.stack([-10*torch.log10(y),-10*torch.log10(c/.25),z],1)
# ---- baseline DualGreen
def eg(c):
    bV=(S(c,-2,0)+S(c,2,0)-2*c)**2; bH=(S(c,0,-2)+S(c,0,2)-2*c)**2
    V=(S(bV,-1,0)+bV+S(bV,1,0)).clamp(min=1e-10); H=(S(bH,0,-1)+bH+S(bH,0,1)).clamp(min=1e-10); vh=V/(V+H)
    h=c+.5*(S(c,0,-1)+S(c,0,1)); L=h+.5*(S(h,-1,0)+S(h,1,0)); e=1e-5
    q=lambda dy,dx:S(c,dy,dx)*2*L/(e+L+S(L,2*dy,2*dx))
    g=(vh*.5*(q(0,-1)+q(0,1))+(1-vh)*.5*(q(-1,0)+q(1,0))).clamp(0,1)
    return torch.where(G,c,g)
def lat(d): d=.5*S(d,0,-1)+d+.5*S(d,0,1); return .5*S(d,-1,0)+d+.5*S(d,1,0)
def ratio(c,g,nf=.002):
    o=[None,g,None]
    for i,M in((0,R),(2,B)): o[i]=(g+nf)*lat(torch.where(M,c+nf,0.))/lat(torch.where(M,g+nf,0.))-nf
    return torch.stack(o,-1).clamp(0,4)
def base(c): return ratio(c,eg(c))

_c={}
def data(kind,step=1):
    if (kind,step) in _c: return _c[kind,step]
    fs=sorted(glob.glob(kind+'_*.npz')); fs=[f for f in fs if int(f[-5])<2]; out=[]
    for f in fs[::step]:
        z=np.load(f); gt=torch.tensor(z['gt'].astype(np.float32))[None]; g=torch.tensor(z['g']).float()[None]; c=mosaic(gt)
        out.append((f,gt,g,ycc(gt,g),c,noisy(c)))
    _c[kind,step]=out; return out
def report(algs,kind='test',step=1,oracle={}):
    D=data(kind,step); ref=None
    for n,f in algs.items():
        t0=time.time()
        v=[]
        with torch.no_grad():
            for d in D:
                h=(lambda c:f(c,d[1])) if n in oracle else f
                v.append(torch.cat([score(ycc(h(c),d[2]),d[3])[0] for c in (d[4],d[5])]))
        v=torch.stack(v)
        if ref is None: ref=v; print('%-12s abs Y %.2f C %.2f z %.2f | noisy Y %.2f C %.2f z %.2f (%.1fs)'%(n,*v.mean(0),time.time()-t0),flush=True); continue
        d=v-ref; print('%-12s Y %+.2f C %+.2f z %.2f | noisy Y %+.2f C %+.2f z %.2f | worst Y %+.2f C %+.2f'%(n,d[:,0].mean(),d[:,1].mean(),v[:,2].mean(),d[:,3].mean(),d[:,4].mean(),v[:,5].mean(),d[:,[0,3]].min(),d[:,[1,4]].min()),flush=True)
