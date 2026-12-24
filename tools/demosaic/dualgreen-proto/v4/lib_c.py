import sys,os,rawpy,numpy as np,torch
os.environ['NN']='1024'
import torch.nn.functional as F
torch.set_num_threads(3)
P_=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[P_]
import proto as NP
import dgm
from dgm import S,eg
name,f=sys.argv[1],sys.argv[2]
with rawpy.imread(f) as r:
    a=r.raw_image_visible.astype(np.float32); pat=r.raw_pattern; bl=np.array(r.black_level_per_channel,np.float32); wh=float(r.white_level); wb=np.array(r.camera_whitebalance[:3],np.float32); wb/=wb[1]; ccm=np.array(r.color_matrix[:,:3],np.float32)
ry,rx=[(y,x) for y in(0,1) for x in(0,1) if pat[y,x]==0][0]
a=a[ry:,rx:]; H,W=a.shape[0]//2*2,a.shape[1]//2*2; a=np.clip((a[:H,:W]-bl[0])/(wh-bl[0]),0,1)
def setm(h,w):
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij'); dgm.R=(y%2==0)&(x%2==0); dgm.B=(y%2==1)&(x%2==1); dgm.G=~(dgm.R|dgm.B)
def geo(c,g,nf=.002):
    o=[None,g,None]; q=torch.log2((c+nf)/(g+nf))
    for i,M in((0,dgm.R),(2,dgm.B)): o[i]=(g+nf)*torch.exp2(dgm.lat(torch.where(M,q,0.)))-nf
    return torch.stack(o,-1).clamp(0,4)
def greenN(c,s=.92,le=.04,lk=.02,pw=1.,hs=.35,hc=3.):
    hv=2*c-S(c,-2,0)-S(c,2,0); hh=2*c-S(c,0,-2)-S(c,0,2); bV,bH=hv*hv,hh*hh
    V=(S(bV,-1,0)+hc*bV+S(bV,1,0)+hs*(S(bV,0,-1)+S(bV,0,1))+1e-9)**pw; Hh=(S(bH,0,-1)+hc*bH+S(bH,0,1)+hs*(S(bH,-1,0)+S(bH,1,0))+1e-9)**pw; vh=V/(V+Hh)
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+lk*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    q=lambda dy,dx:S(c,dy,dx)*(1+s*(L-S(L,2*dy,2*dx))/(L+S(L,2*dy,2*dx)+1e-4))
    return torch.where(dgm.G,c,(vh*.5*(q(0,-1)+q(0,1))+(1-vh)*.5*(q(-1,0)+q(1,0))).clamp(0,1))
def guard(c,ge,rgb):      # 8x8 px blocks as in the shaders
    g4=.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)); rho=(c+.002)/(g4+.002); lap=(rho-.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2))).abs()
    sub=lambda x,dy,dx:x[...,dy::8,dx::8]; lvl=.25*(sub(c,0,0)+sub(c,0,1)+sub(c,1,0)+sub(c,1,1))+.002
    hf=((ge-g4).abs()[...,0::8,0::8]+(ge-g4).abs()[...,1::8,1::8])/lvl; fl=((sub(lap,0,0)+sub(lap,1,1))*hf/(hf+.1)>.08).float()
    bx=lambda x,r:F.avg_pool2d(F.pad(x[:,None],(r,)*4,mode='replicate'),2*r+1,1)[:,0]
    m=lambda M,x:F.avg_pool2d(torch.where(M,x,0.)[:,None],8)[:,0]*4
    k=1/(1+4*bx(fl,3)**2); mr=(bx(m(dgm.R,c),1)+.002)/(bx(m(dgm.R,g4),1)+.002); mb=(bx(m(dgm.B,c),1)+.002)/(bx(m(dgm.B,g4),1)+.002)
    up=lambda x:x.repeat_interleave(8,-1).repeat_interleave(8,-2)
    w=torch.tensor([.2126,.7152,.0722]); t=torch.stack([up(mr),torch.ones_like(c),up(mb)],-1); t=t*((rgb@w)/(t@w))[...,None]; k=up(k)[...,None]
    return k*rgb+(1-k)*t
g=torch.tensor(wb)[None]
def cur(c): e=eg(c); return guard(c,e,geo_ratio(c,e))
def geo_ratio(c,e):
    o=[None,e,None]
    for i,M in((0,dgm.R),(2,dgm.B)): o[i]=(e+.002)*dgm.lat(torch.where(M,c+.002,0.))/dgm.lat(torch.where(M,e+.002,0.))-.002
    return torch.stack(o,-1).clamp(0,4)
def guard3(c,ge,rgb,T=.08,clip=.9,gain=2.,tau=.25,nf=.002):
    g4=.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)); rho=(c+.002)/(g4+.002); lap=(rho-.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2))).abs()
    sub=lambda x,dy,dx:x[...,dy::8,dx::8]; lvl=.25*(sub(c,0,0)+sub(c,0,1)+sub(c,1,0)+sub(c,1,1))+.002
    hf=(sub((ge-g4).abs(),0,0)+sub((ge-g4).abs(),1,1))/lvl; mx=c
    for d in((0,1),(1,0)): mx=torch.stack([S(mx,d[0]*k,d[1]*k) for k in range(-3,5)]).max(0)[0]
    ok=(sub(mx,0,0)<clip).float(); fl=((sub(lap,0,0)+sub(lap,1,1))*hf/(hf+.1)>T).float()*ok
    bx=lambda x,r:F.avg_pool2d(F.pad(x[:,None],(r,)*4,mode='replicate'),2*r+1,1)[:,0]
    five=lambda z,dy,dx:sum(sub(S(z,a,b),dy,dx) for a,b in((0,0),(-2,0),(2,0),(0,-2),(0,2)))*ok
    k=1/(1+(gain*bx(fl,3))**2); mr=(bx(five(c,0,0),1)+.01)/(bx(five(g4,0,0),1)+.01); mb=(bx(five(c,1,1),1)+.01)/(bx(five(g4,1,1),1)+.01)
    k=torch.where(bx(ok,1)>0,k,1.); up=lambda x:x.repeat_interleave(8,-1).repeat_interleave(8,-2); K=1-up(k)
    o=[None,rgb[...,1],None]
    for i,m in((0,mr),(2,mb)):
        l=torch.log2((rgb[...,i]+nf)/(rgb[...,1]+nf)); d=l-torch.log2(up(m)); d=d*(1-K/(1+(d/tau)**2)); o[i]=(rgb[...,1]+nf)*torch.exp2(d)*up(m)-nf
    return torch.stack(o,-1)

def fgreen(c,s=.8,le=.04,lk=.02,gw=.1):
    hv=2*c-S(c,-2,0)-S(c,2,0); hh=2*c-S(c,0,-2)-S(c,0,2); bV,bH=hv*hv,hh*hh
    V=S(bV,-1,0)+3*bV+S(bV,1,0)+.35*(S(bV,0,-1)+S(bV,0,1))+1e-9; H=S(bH,0,-1)+3*bH+S(bH,0,1)+.35*(S(bH,-1,0)+S(bH,1,0))+1e-9
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+lk*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    def pair(ay,ax):
        A,B=S(c,-ay,-ax),S(c,ay,ax); La,Lb=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax); ra,rb=(L-La)/(L+La+1e-4),(L-Lb)/(L+Lb+1e-4); da,db=ra.abs()+gw,rb.abs()+gw
        return (db*A*(1+s*ra)+da*B*(1+s*rb))/(da+db)
    vh=V/(V+H); return torch.where(dgm.G,c,(vh*pair(0,1)+(1-vh)*pair(1,0)).clamp(0,1))
def fcol(c,g,nf=.002):
    lg=torch.log2(g+nf); q=torch.log2(c+nf)-lg
    def avg(ds):
        n=0;d=0
        for a in ds: w=1/((lg-S(lg,*a)).abs()+.1); n=n+w*S(q,*a); d=d+w
        return n/d
    Hh=avg([(0,-1),(0,1)]); Vv=avg([(-1,0),(1,0)]); X=avg([(-1,-1),(-1,1),(1,-1),(1,1)]); row=(torch.arange(c.shape[1])%2==0)[:,None].expand(*c.shape[1:]); o=[None,g,None]
    for i,M,O in((0,dgm.R,dgm.B),(2,dgm.B,dgm.R)): o[i]=(g+nf)*torch.exp2(torch.where(M,q,torch.where(O,X,torch.where(row if i==0 else ~row,Hh,Vv))))-nf
    return torch.stack(o,-1).clamp(0,4)
def new(c): e=fgreen(c); return guard3(c,e,fcol(c,e),T=.04,gain=4.,tau=.25)
def rcd(c):
    m=torch.where(dgm.R,g[0,0],torch.where(dgm.B,g[0,2],g[0,1])); s=g.max(); return torch.tensor(np.asarray(NP.rcd((c*m/s)[0].numpy()),np.float32))[None]*s/g[0]
sys.path.insert(0,P_+'/ratio')
import model as MM
def mhc(c): return torch.tensor(np.asarray(MM.mhc(c[0].numpy()),np.float32))[None]
ev=.35/max(np.percentile(a,60),1e-3)*.25; ev=float(np.clip(ev,1,6))

C=torch.tensor(ccm)
def look(o): o=dgm.desat(o,g)*g[:,None,None]; o=((o@C.T)*ev).clamp(0); o=o*(1+o/9)/(1+o); o=o.clamp(0,1); return torch.where(o<=.0031308,12.92*o,1.055*o.clamp(min=1e-6)**(1/2.4)-.055)
def region(x,y,n=160,pad=48):   # aligned to the 8 px block grid of the full render
    y0,x0=y-pad,x-pad; c=torch.tensor(a[y0:y+n+pad,x0:x+n+pad].copy())[None]; setm(*c.shape[1:]); return c,lambda o:look(o)[0,pad:pad+n,pad:pad+n]
def chroma(o): m=o.mean(-1,keepdim=True); return (o-m).norm(dim=-1)
import numpy as _n
def med3(o):
    p=torch.nn.functional.pad(o.permute(2,0,1)[None],(1,1,1,1),mode='replicate')[0]; return torch.stack([p[:,1+dy:p.shape[1]-1+dy,1+dx:p.shape[2]-1+dx] for dy in(-1,0,1) for dx in(-1,0,1)]).median(0)[0].permute(1,2,0)
def dots(o): d=o-med3(o); d=d-d.mean(-1,keepdim=True); return float((d.norm(dim=-1)>.12).float().mean()*100)   # % isolated coloured pixels
def lowc(o):  # mean chroma after 5x5 average: real colour, not specks
    p=torch.nn.functional.avg_pool2d(o.permute(2,0,1)[None],5)[0].permute(1,2,0); return float(chroma(p).mean())
def fine(o): return float(chroma(o).mean())
def dotsT(o,t): d=o-med3(o); d=d-d.mean(-1,keepdim=True); return float((d.norm(dim=-1)>t).float().mean()*100)
def contrast(o): # spatial variation of colour at 3x3 scale
    p=torch.nn.functional.avg_pool2d(o.permute(2,0,1)[None],3)[0].permute(1,2,0); q=p-p.mean(-1,keepdim=True); return float(q.reshape(-1,3).std(0).norm())
def gstat(c,ge):
    g4=.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)); rho=torch.log2((c+.002)/(g4+.002)); lap=(rho-.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2))).abs()
    sub=lambda x,dy,dx:x[...,dy::8,dx::8]; lvl=.25*(sub(c,0,0)+sub(c,0,1)+sub(c,1,0)+sub(c,1,1))+.002
    hf=(sub((ge-g4).abs(),0,0)+sub((ge-g4).abs(),1,1))/lvl; d=sub(lap,0,0)+sub(lap,1,1); return hf,d
def clampc(c,g,rgb,m,nf=.002):   # R/B inside the range of the same-colour samples around, +- m stops
    o=[None,rgb[...,1],None]; lc=torch.log2(c+nf); row=(torch.arange(c.shape[1])%2==0)[:,None].expand(*c.shape[1:])
    def rng(ds): t=torch.stack([S(lc,*a) for a in ds]); return t.min(0)[0],t.max(0)[0]
    h=rng([(0,-1),(0,1)]); v=rng([(-1,0),(1,0)]); x=rng([(-1,-1),(-1,1),(1,-1),(1,1)])
    for i,M,O in((0,dgm.R,dgm.B),(2,dgm.B,dgm.R)):
        r=row if i==0 else ~row; lo,hi=[torch.where(M,lc,torch.where(O,x[k],torch.where(r,h[k],v[k]))) for k in(0,1)]
        l=torch.log2(rgb[...,i]+nf); o[i]=torch.exp2(torch.minimum(torch.maximum(l,lo-m),hi+m))-nf
    return torch.stack(o,-1)
def gclamp(c,e,m):   # green at R/B inside its 4 green neighbours +- m (relative)
    t=torch.stack([S(c,-1,0),S(c,1,0),S(c,0,-1),S(c,0,1)]); lo,hi=t.min(0)[0],t.max(0)[0]; return torch.where(dgm.G,c,torch.minimum(torch.maximum(e,lo*(1-m)),hi*(1+m)))
