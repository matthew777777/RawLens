def gE(c,G,six='c',ref='cell',wt='gw',gw=.3,s=.8,le=.04,hs=.35,k6=1.,eps=1e-5,mixw=.5,pw=1.):
    s5v=2*c-S(c,-2,0)-S(c,2,0); s5h=2*c-S(c,0,-2)-S(c,0,2)
    f=lambda g_:(g_(-3)-g_(-1)-g_(1)+g_(3)-3*(g_(-2)+g_(2))+6*g_(0)); s6v=f(lambda i:S(c,i,0)); s6h=f(lambda i:S(c,0,i))
    if six=='all': bV,bH,cV,cH=s6v**2,s6h**2,s6v**2,s6h**2
    else: bV,bH,cV,cH=s5v**2,s5h**2,k6*s6v**2,k6*s6h**2
    V=S(bV,-1,0)+S(bV,1,0)+hs*(S(bV,0,-1)+S(bV,0,1))+cV+1e-9; H=S(bH,0,-1)+S(bH,0,1)+hs*(S(bH,-1,0)+S(bH,1,0))+cH+1e-9
    if pw!=1: V,H=V**pw,H**pw
    vh=V/(V+H); di=((-1,-1),(-1,1),(1,-1),(1,1)); ev_=(torch.arange(c.shape[1])%2==0)[:,None].expand(*c.shape[1:])
    if ref=='cell': vh=mixw*torch.where(ev_,S(vh,1,1),S(vh,-1,-1))+(1-mixw)*vh
    if ref=='rcd': nb=.25*sum(S(vh,*d) for d in di); vh=torch.where((.5-vh).abs()<(.5-nb).abs(),nb,vh)
    if ref=='cellmax': nb=torch.where(ev_,S(vh,1,1),S(vh,-1,-1)); vh=torch.where((.5-vh).abs()<(.5-nb).abs(),nb,vh)
    if ref in('rcdc','rcds'): # confidence weighted mean of site + 4 diagonal neighbours
        w=lambda v:(v-.5).abs()**2+1e-3; n=w(vh)*vh; d=w(vh)
        for q in di: v=S(vh,*q); a=w(v)*(.5 if ref=='rcds' else 1); n=n+a*v; d=d+a
        vh=n/d
    if ref=='ra': nb=.25*sum(S(vh,*d) for d in di); vh=torch.where((.5-vh).abs()<(.5-nb).abs(),nb,.5*(vh+nb))
    if ref=='nb': vh=.25*sum(S(vh,*d) for d in di)
    if ref=='avg5': vh=.5*vh+.125*sum(S(vh,*d) for d in di)
    if ref=='sum5': V=V+.5*sum(S(V,*d) for d in di); H=H+.5*sum(S(H,*d) for d in di); vh=V/(V+H)
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+le/2*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    def pair(ay,ax):
        t=lambda k:S(c,k*ay,k*ax); A,B=t(-1),t(1); La,Lb=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax); ra,rb=(L-La)/(L+La+1e-4),(L-Lb)/(L+Lb+1e-4)
        if wt=='gw': da,db=ra.abs()+gw,rb.abs()+gw
        elif wt=='rcd':  da=eps+(A-B).abs()+(c-t(-2)).abs()+(A-t(-3)).abs()+(t(-2)-t(-4)).abs(); db=eps+(A-B).abs()+(c-t(2)).abs()+(B-t(3)).abs()+(t(2)-t(4)).abs()
        elif wt=='g3':  da=eps+(A-B).abs()+(c-t(-2)).abs()+(A-t(-3)).abs(); db=eps+(A-B).abs()+(c-t(2)).abs()+(B-t(3)).abs()   # without the +-4 tap
        elif wt=='g3n': n=gw*(c+.25*(A+B)+.002); da=n+(c-t(-2)).abs()+(A-t(-3)).abs(); db=n+(c-t(2)).abs()+(B-t(3)).abs()
        return (db*A*(1+s*ra)+da*B*(1+s*rb))/(da+db)
    return torch.where(G,c,(vh*pair(0,1)+(1-vh)*pair(1,0)).clamp(0,1))
R=dict(six='all',ref='rcd',wt='rcd',s=1.,le=.5,hs=0.)
KE={'now':{},'rcdlike':R,'rcd-six':{**R,'six':'c','hs':.35},'rcd-ref':{**R,'ref':'cell'},'rcd-wt':{**R,'wt':'gw'},'rcd-le':{**R,'le':.04},
 'now+six':dict(six='all'),'now+ref':dict(ref='rcd'),'now+avg5':dict(ref='avg5'),'now+wt':dict(wt='rcd'),'now+g3':dict(wt='g3'),'now+six ref wt':dict(six='all',ref='rcd',wt='rcd'),'now+six ref':dict(six='all',ref='rcd'),'six sum5':dict(six='all',ref='sum5'),'six sum5 wt':dict(six='all',ref='sum5',wt='rcd'),'six avg5 g3':dict(six='all',ref='avg5',wt='g3')}

g3=dict(wt='g3')
KE.update({'g3':g3,'g3 ref':dict(g3,ref='rcd'),'g3 cmax':dict(g3,ref='cellmax'),'g3 conf':dict(g3,ref='rcdc'),'g3 avg5':dict(g3,ref='avg5'),'g3 ref s.6':dict(g3,ref='rcd',s=.6),'g3 ref s1':dict(g3,ref='rcd',s=1.),'g3 ref le.08':dict(g3,ref='rcd',le=.08),'g3 ref le.15':dict(g3,ref='rcd',le=.15),'g3 pw.7':dict(g3,pw=.7),'g3 ref pw.7':dict(g3,ref='rcd',pw=.7),'g3 s.6':dict(g3,s=.6),'g3 ref k3':dict(g3,ref='rcd',k6=3.),'g3 ref hs1':dict(g3,ref='rcd',hs=1.)})

KE={k:v for k,v in KE.items() if k in('g3 ref','g3 avg5')}
KE.update({'ra':dict(g3,ref='ra'),'nb':dict(g3,ref='nb'),'ra k3':dict(g3,ref='ra',k6=3.),'ra k3 s.7':dict(g3,ref='ra',k6=3.,s=.7),'ra k3 pw.7':dict(g3,ref='ra',k6=3.,pw=.7),'ra k2 s.7 pw.8':dict(g3,ref='ra',k6=2.,s=.7,pw=.8),'ra k3 s.6':dict(g3,ref='ra',k6=3.,s=.6),'nb s.7':dict(g3,ref='nb',s=.7),'ra s.7 e.02':dict(g3,ref='ra',k6=3.,s=.7,eps=.02)})
KE.update({'A':dict(g3,ref='ra',k6=2.,s=.6,pw=.7),'B':dict(g3,ref='ra',k6=3.,s=.6,pw=.7,le=.07),'C':dict(g3,ref='ra',k6=2.,s=.5,pw=.7),'D':dict(g3,ref='ra',k6=3.,s=.7,pw=.7,le=.08),'F':dict(g3,ref='ra',k6=2.,s=.7,pw=.8)})
KE.update({'P1':dict(g3,ref='ra',k6=4.,s=.6,pw=.8,hs=.2),'P2':dict(g3,ref='ra',k6=6.,s=.6,pw=.7,hs=.0),'P3':dict(g3,ref='ra',k6=3.,s=.6,pw=.7,hs=.0),'P4':dict(g3,ref='ra',k6=8.,s=.6,pw=.7,hs=.2),'P5':dict(g3,ref='rcd',k6=6.,s=.6,pw=.6,hs=0.)})
def gF(c,G,s=.6,gw=0,le=.04,k6=3.,pw=.7,npw=1.,nw=0.,inner=0,eps=1e-5,own6=1):
    # like P3, but the 4 diagonal neighbours' direction comes from single 5-tap differences (all inside the cell window)
    s5v=2*c-S(c,-2,0)-S(c,2,0); s5h=2*c-S(c,0,-2)-S(c,0,2); f=lambda g_:(g_(-3)-g_(-1)-g_(1)+g_(3)-3*(g_(-2)+g_(2))+6*g_(0)); s6v=f(lambda i:S(c,i,0)); s6h=f(lambda i:S(c,0,i))
    V=(S(s5v**2,-1,0)+S(s5v**2,1,0)+k6*s6v**2+1e-9)**pw; H=(S(s5h**2,0,-1)+S(s5h**2,0,1)+k6*s6h**2+1e-9)**pw; vh=V/(V+H); di=((-1,-1),(-1,1),(1,-1),(1,1))
    a=(s5v**2+1e-9)**npw; b=(s5h**2+1e-9)**npw
    if inner==2: a,b=sum(S(a,*d) for d in di),sum(S(b,*d) for d in di); nb=a/(a+b)
    else: r=a/(a+b); nb=.25*sum(S(r,*d) for d in di)
    vh=torch.where((.5-vh).abs()<(.5-nb).abs(),nb,.5*(vh+nb))
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+le/2*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    def pair(ay,ax):
        t=lambda k:S(c,k*ay,k*ax); A,B=t(-1),t(1); La,Lb=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax); ra,rb=(L-La)/(L+La+1e-4),(L-Lb)/(L+Lb+1e-4)
        da=eps+(A-B).abs()+(c-t(-2)).abs()+(A-t(-3)).abs(); db=eps+(A-B).abs()+(c-t(2)).abs()+(B-t(3)).abs(); return (db*A*(1+s*ra)+da*B*(1+s*rb))/(da+db)
    return torch.where(G,c,(vh*pair(0,1)+(1-vh)*pair(1,0)).clamp(0,1))
KF={'f1':{},'f.7':dict(npw=.7),'f.5':dict(npw=.5),'fsum':dict(inner=2),'fsum.5':dict(inner=2,npw=.5),'f.5p.5':dict(npw=.5,pw=.5)}
def gH(c,G,wc=1.,wi=1.,npw=.7,s6=0.,k6=3.,pw=.7,s=.6,eps=1e-5,le=.04,rule='ra',boost=1.,hk=3.,vk=3.):
    s5v=2*c-S(c,-2,0)-S(c,2,0); s5h=2*c-S(c,0,-2)-S(c,0,2); f=lambda g_:(g_(-3)-g_(-1)-g_(1)+g_(3)-3*(g_(-2)+g_(2))+6*g_(0)); s6v=f(lambda i:S(c,i,0)); s6h=f(lambda i:S(c,0,i))
    bV,bH=s5v**2,s5h**2; V0=S(bV,-1,0)+S(bV,1,0)+k6*s6v**2+1e-9; H0=S(bH,0,-1)+S(bH,0,1)+k6*s6h**2+1e-9; V=V0**pw; H=H0**pw; vh=V/(V+H); di=((-1,-1),(-1,1),(1,-1),(1,1)); nb=0
    # 4-tap one-sided high-pass at the neighbour, toward the site: x0 - 3x1 + 3x2 - x3 (all inside the window)
    for dy,dx in di:
        a=wc*S(bV,dy,dx)+wi*S(bV,0,dx)+1e-9; b=wc*S(bH,dy,dx)+wi*S(bH,dy,0)+1e-9
        if s6:
            v4=S(c,dy,dx)-S(c,2*dy,dx)-(S(c,0,dx)-S(c,-dy,dx)); h4=S(c,dy,dx)-S(c,dy,2*dx)-(S(c,dy,0)-S(c,dy,-dx)); u=S(c,dy,dx)*2-S(c,2*dy,dx)-S(c,0,dx); w=S(c,dy,dx)*2-S(c,dy,2*dx)-S(c,dy,0)
            a=a+s6*(S(s5v,dy,dx)*vk-S(s5v,0,dx))**2; b=b+s6*(S(s5h,dy,dx)*hk-S(s5h,dy,0))**2
        a,b=a**npw,b**npw; nb=nb+.25*a/(a+b)
    vh=torch.where((.5-vh).abs()<(.5-nb).abs()*boost,nb,.5*(vh+nb))
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+le/2*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    def pair(ay,ax):
        t=lambda k:S(c,k*ay,k*ax); A,B=t(-1),t(1); La,Lb=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax); ra,rb=(L-La)/(L+La+1e-4),(L-Lb)/(L+Lb+1e-4)
        da=eps+(A-B).abs()+(c-t(-2)).abs()+(A-t(-3)).abs(); db=eps+(A-B).abs()+(c-t(2)).abs()+(B-t(3)).abs(); return (db*A*(1+s*ra)+da*B*(1+s*rb))/(da+db)
    return torch.where(G,c,(vh*pair(0,1)+(1-vh)*pair(1,0)).clamp(0,1))
KH={'i1':{},'i2':dict(wi=2.),'i0c1':dict(wi=0.),'i1c0':dict(wc=0.),'six1':dict(s6=1.),'six1c0':dict(s6=1.,wc=0.,wi=0.),'six1b':dict(s6=1.,boost=1.3)}
KH={'six1':dict(s6=1.),'q5':dict(s6=1.,npw=.5,pw=.5),'q5n':dict(s6=1.,npw=.5),'q1n':dict(s6=1.,npw=1.),'s2q5':dict(s6=2.,npw=.5,pw=.5),'s.5q5':dict(s6=.5,npw=.5,pw=.5),'wc0q5':dict(s6=1.,wc=0.,npw=.5,pw=.5)}

KH={'y7':dict(s6=1.),'y1':dict(s6=1.,npw=1.),'y1p5':dict(s6=1.,npw=1.,pw=.5),'y1w0':dict(s6=1.,wc=0.,wi=0.,npw=1.)}

KH={'y1':dict(s6=1.,npw=1.)}
for k in(1.,1.5,2.,): KH['k%g'%k]=dict(s6=1.,npw=1.,hk=k,vk=k)
KH['k1.5s3']=dict(s6=3.,npw=1.,hk=1.5,vk=1.5); KH['k1s3']=dict(s6=3.,npw=1.,hk=1.,vk=1.); KH['k2s3']=dict(s6=3.,npw=1.,hk=2.,vk=2.); KH['k2s3w0']=dict(s6=3.,npw=1.,hk=2.,vk=2.,wi=0.)
