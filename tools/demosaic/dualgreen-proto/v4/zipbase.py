import sys; sys.argv=['x']
from sweep2 import *
sys.path[:0]=[P_+'/ratio',P_]
import model as MM
def mhc(c): return torch.tensor(np.asarray(MM.mhc(c[0].numpy()),np.float32))[None]
def nw(s=.92,le=.04,pw=1.,hs=.35,hc=3.): return lambda c:geo(c,green3(c,s,le,le/2,pw,hs,hc,0.))
A0={'MHC':mhc,'current':base,'RCD':None,'new s.92':nw(),'new s.8':nw(.8),'new s.7':nw(.7),'new s.8 le.08':nw(.8,.08),'new s.8 hs.6':nw(.8,hs=.6)}
# synthetic: slanted soft edges (grey and coloured), true zipper = excess alternation along the edge
yy,xx=np.mgrid[0:512,0:512].astype(np.float32); cols=[((.05,.06,.05),(.35,.6,.4)),((.3,.1,.05),(.1,.35,.1)),((.05,.1,.3),(.3,.35,.1)),((.02,.03,.02),(.5,1.,.6))]
syn=[]
for (a,b) in cols:
    im=np.zeros((512,512,3),np.float32)
    for i in range(4):
        for j in range(4):
            t=np.deg2rad([2,5,10,17,25,33,40,45,50,57,65,73,80,85,88,90][i*4+j]); Y=slice(i*128,i*128+128); X=slice(j*128,j*128+128)
            d=((xx[Y,X]-j*128-64)*np.cos(t)+(yy[Y,X]-i*128-64)*np.sin(t)); w=np.clip(d/1.4+.5,0,1); d2=np.abs(((d+200)%24)-12)-6; w=np.clip(d2/1.2+.5,0,1); im[Y,X]=np.array(a)*(1-w[...,None])+np.array(b)*w[...,None]
    syn.append(torch.tensor(im)[None])
g=torch.tensor([[2.,1.,1.6]])

def show4(n,f,photos=True):
    with torch.no_grad(): e=torch.cat([score(ycc(f(mosaic(t)),g),ycc(t,g)) for t in syn]).mean(0)
    if not photos: print('%-22s Y %.2f C %.2f z %.2f'%(n,*e),flush=True); return
    v=ev(lambda c,g,k:f(c),its,'',show=False); m=torch.stack([v[[i for i,x in enumerate(its) if x[0]==s]].mean(0) for s in SETS]).mean(0)
    print('%-22s edges Y %.2f C %.2f z %.2f | clean Y %.2f C %.2f z %.2f | light Y %.2f C %.2f z %.2f | heavy Y %.2f C %.2f'%(n,*e,*m[0],*m[1],m[2,0],m[2,1]),flush=True)
def wgeo(c,g,eps=.02,p=1,nf=.002):
    # colour from the nearest same-colour sites, weighted by green similarity (relative)
    q=torch.log2((c+nf)/(g+nf)); lg=torch.log2(g+nf); out=[None,g,None]
    def wt(dy,dx): return 1/(eps+(lg-S(lg,dy,dx)).abs())**p
    def avg(ds):
        n=0;d=0
        for a in ds: w=wt(*a); n=n+w*S(q,*a); d=d+w
        return n/d
    H=avg([(0,-1),(0,1)]); V=avg([(-1,0),(1,0)]); X=avg([(-1,-1),(-1,1),(1,-1),(1,1)])
    Rrow=(yy_%2==0)
    for i,M,O in((0,R,B),(2,B,R)):
        gh=G&(Rrow if i==0 else ~Rrow); r=torch.where(M,q,torch.where(O,X,torch.where(gh,H,V))); out[i]=(g+nf)*torch.exp2(r)-nf
    return torch.stack(out,-1).clamp(0,4)
yy_=torch.arange(512)[:,None].expand(512,512)
gN=lambda c,s=.92,le=.04:green3(c,s,le,le/2,1.,.35,3.,0.)
