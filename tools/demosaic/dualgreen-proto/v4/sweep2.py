import co; from co import *
its=items('test',3); full=items('test',4); idx=[i for i,x in enumerate(full) if any(np.array_equal(x[1],y[1]) for y in its)]; ref=torch.tensor(np.load('ref_rcd.npy'))[idx]
def green3(c,s,le,lk,pw,hs,hc,rho,nb=0.):
    hv=2*c-S(c,-2,0)-S(c,2,0); hh=2*c-S(c,0,-2)-S(c,0,2); bV,bH=hv*hv,hh*hh
    V=S(bV,-1,0)+hc*bV+S(bV,1,0)+hs*(S(bV,0,-1)+S(bV,0,1)); H=S(bH,0,-1)+hc*bH+S(bH,0,1)+hs*(S(bH,-1,0)+S(bH,1,0))
    e=rho*c+1e-7; vh=(V+e)**pw; hh_=(H+e)**pw; vh=vh/(vh+hh_)
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+lk*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    q=lambda dy,dx:S(c,dy,dx)*(1+s*(L-S(L,2*dy,2*dx))/(L+S(L,2*dy,2*dx)+1e-4))
    return torch.where(G,c,(vh*.5*(q(0,-1)+q(0,1))+(1-vh)*.5*(q(-1,0)+q(1,0))).clamp(0,1))
def show(n,f):
    v=ev(f,its,'',show=False); d=v-ref; m=torch.stack([d[[i for i,x in enumerate(its) if x[0]==s]].mean(0) for s in SETS])
    print('%-26s'%n,' | '.join('Y %+.2f C %+.2f minY %+.2f z %+.1f'%(m[:,j,0].mean(),m[:,j,1].mean(),m[:,j,0].min(),m[:,j,2].mean()) for j in range(3)),flush=True)
if __name__=='__main__':
    B=dict(s=.92,le=.04,lk=.02,pw=.7,hs=.35,hc=3.,rho=0.)
    for ch in [{},dict(rho=1e-3),dict(rho=4e-3),dict(rho=1.5e-2),dict(rho=4e-3,pw=1.),dict(hs=0.,hc=1.,pw=1.),dict(hs=0.,hc=2.,pw=1.),dict(s=.8),dict(s=1.),dict(lk=0.)]:
        show(str(ch),lambda c,g,k:geo(c,green3(c,**{**B,**ch})))
