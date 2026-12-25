# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Highlight recovery candidates. CFA in: RGGB phase, 1 = clip. Cell images: (H,W,3) white-balanced, clip level of channel c = wb[c]."""
import numpy as np, cv2
CL=.987
def cells(n): return np.stack([n[::2,::2],(n[::2,1::2]+n[1::2,::2])/2,n[1::2,1::2]],-1)
def cellmask(n):
    m=n>=CL; return np.stack([m[::2,::2],m[::2,1::2]|m[1::2,::2],m[1::2,1::2]],-1)
def rs(x,wh,i):                       # cv2.resize handles 4 channels at most
    if x.ndim==2: return cv2.resize(x,wh,interpolation=i)
    return np.dstack([cv2.resize(x[...,j:j+4],wh,interpolation=i) for j in range(0,x.shape[2],4)])
def G(x,s):
    if s>4:                           # wide blur: same result at reduced size
        h,w=x.shape[:2]; f=2 if s<=8 else 4 if s<=20 else 8; q=rs(x,(-(-w//f),-(-h//f)),cv2.INTER_AREA)
        return rs(cv2.GaussianBlur(q,(0,0),s/f,borderType=cv2.BORDER_REFLECT),(w,h),cv2.INTER_LINEAR)
    return cv2.GaussianBlur(x,(0,0),s,borderType=cv2.BORDER_REFLECT)
def smooth(x,a,b):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)

def none(n,wb): return cells(n)*wb
def fade(n,wb):                       # app today, MFSRv2 RGB: MfsrMerge.shadePixel, gains 1
    c=cells(n); m=smooth(c.max(-1)/.98,.85,1.)[...,None]; w=c*wb
    lum=np.minimum(w@np.float32([.25,.5,.25]),wb.min())[...,None]
    return w+m*(lum-w)
def opposed(n,wb):                    # app today, Bayer: OpposedHighlights.kt on the full mosaic
    h,w=n.shape; col=np.zeros((h,w),np.uint8); col[::2,1::2]=1; col[1::2,::2]=1; col[1::2,1::2]=2
    k=np.ones((3,3),np.float32); mean=[]
    for c in range(3):
        M=(col==c).astype(np.float32)
        s=cv2.filter2D(np.maximum(n,0)*M,-1,k,borderType=cv2.BORDER_CONSTANT); q=cv2.filter2D(M,-1,k,borderType=cv2.BORDER_CONSTANT)
        mean.append(np.cbrt(wb[c]*s/np.maximum(q,1)))
    out=n.copy(); clip=n>=CL
    for c in range(3):
        a,b=[i for i in range(3) if i!=c]; ref=(.5*(mean[a]+mean[b]))**3/wb[c]
        site=col==c; hm,wm=h//3,w//3
        mk=(clip&site)[:hm*3,:wm*3].reshape(hm,3,wm,3).any((1,3)).astype(np.uint8)
        el=np.ones((7,7),np.uint8); el[[0,0,6,6],[0,6,0,6]]=0
        d=np.zeros((h,w),bool); d[:hm*3,:wm*3]=np.repeat(np.repeat(cv2.dilate(mk,el),3,0),3,1)>0
        r=d&site&~clip&(n>.2*CL); ch=float((n-ref)[r].mean()) if r.sum()>100 else 0.
        t=clip&site; out[t]=np.maximum(n,ref+ch)[t]
    return cells(out)*wb

def lkr(n,wb,B=8,mind=4.):            # LK-R HighlightRecover (look_cpu.cpp), on cells
    v=cells(n)/CL; H,W,_=v.shape; lo=.85; w=v*wb; mx=v.max(-1)
    rim=(mx>=lo)&(mx<1); gl=np.ones(3) if rim.sum()<64 else w[rim].mean(0); gl=gl/gl[1]
    dw=np.clip((mx-.5)/.25,0,1)**2*(1-smooth(cv2.dilate(mx,np.ones((3,3),np.uint8)),lo,1.))
    bh,bw=-(-H//B),-(-W//B)
    def blk(x): return np.pad(x,((0,bh*B-H),(0,bw*B-W))).reshape(bh,B,bw,B).sum((1,3)).astype(np.float32)
    def up(x):
        yy,xx=np.mgrid[0:H,0:W].astype(np.float32); return cv2.remap(x,(xx+.5)/B-.5,(yy+.5)/B-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    ra={}
    for a,b in((0,1),(1,2),(0,2)):
        q=dw*(v[...,a]<lo)*(v[...,b]<lo); N,D,c=(up(blk(x)) for x in(q*w[...,a],q*w[...,b],q)); al=c/(c+mind); g=gl[a]/gl[b]
        r=al*N/np.maximum(D,1e-9)+(1-al)*g; r=np.where(D>1e-9,r,g); ra[a,b]=r; ra[b,a]=1/np.maximum(r,1e-6)
    m=smooth(v,lo,1.); imp=w.max(-1); out=w.copy()
    for c in range(3):
        a,b=(c+1)%3,(c+2)%3; wa,wk=1-m[...,a],1-m[...,b]; s=wa+wk
        e=(wa*ra[c,a]*w[...,a]+wk*ra[c,b]*w[...,b])/np.maximum(s,1e-6); s=np.minimum(s,1)
        out[...,c]+=m[...,c]*np.maximum(s*e+(1-s)*imp-w[...,c],0)
    wh=m.min(-1)[...,None]; lum=out@np.float32([.25,.5,.25]); lev=np.maximum(lum,out.max(-1))[...,None]
    return (out+wh*(lev-out))*CL

def fill(x,valid,sweeps=20):
    """Harmonic fill of the invalid cells (pull-push start, then relaxation per level). x (H,W,C)."""
    x=x.reshape(*x.shape[:2],-1).astype(np.float32); C=x.shape[2]
    P=[(x*valid[...,None],valid.astype(np.float32))]
    while min(P[-1][1].shape)>4 and P[-1][1].min()<1:
        a,w=P[-1]; h,k=w.shape; sz=((k+1)//2,(h+1)//2); wp=cv2.resize(w,sz,interpolation=cv2.INTER_AREA)
        ap=rs(a*w[...,None],sz,cv2.INTER_AREA).reshape(*wp.shape,C)/np.maximum(wp,1e-6)[...,None]
        P.append((ap,(wp>0).astype(np.float32)))
    a,w=P[-1]; cur=np.where(w[...,None]>0,a,(a*w[...,None]).sum((0,1))/max(w.sum(),1e-6)).astype(np.float32)
    ker=np.float32([[1,2,1],[2,0,2],[1,2,1]])/12
    for a,w in P[-2::-1]:
        cur=rs(cur,w.shape[::-1],cv2.INTER_LINEAR).reshape(*w.shape,C); on=w[...,None]>0
        cur=np.where(on,a,cur).astype(np.float32)
        for _ in range(sweeps if w.size<8e5 else 4): cur=np.where(on,a,np.dstack([cv2.filter2D(cur[...,j:j+4],-1,ker,borderType=cv2.BORDER_REPLICATE) for j in range(0,C,4)]))
    return cur

def line_fit(w,ok,wb,sig,ridge):
    """Per channel pair (c from k): slope a and offset b in a Gaussian window over cells where both are unclipped, bright cells first.
    Slope shrinks to the plain ratio where the window has little contrast."""
    top=(w/wb).max(-1); br=np.clip((top-.25)/.5,.02,1)**2; res={}
    for c,k in((0,1),(1,2),(0,2)):
        q=(br*ok[...,c]*ok[...,k]).astype(np.float32); x,y=w[...,k],w[...,c]
        S=G(np.dstack([q,q*x,q*y,q*x*x]),sig); T=G(np.dstack([q*x*y,q*y*y]),sig); s=np.maximum(S[...,0],1e-8)
        mx,my=S[...,1]/s,S[...,2]/s; vx=np.maximum(S[...,3]/s-mx*mx,0); vy=np.maximum(T[...,1]/s-my*my,0); cv=T[...,0]/s-mx*my
        for (i,j,m1,m2,v1,v2) in((c,k,mx,my,vx,vy),(k,c,my,mx,vy,vx)):       # i predicted from j
            r=m2/np.maximum(m1,1e-6); l=(ridge*m1)**2+1e-8; a=np.clip((cv+l*r)/(v1+l),.3*r,3*r); b=m2-a*m1
            e=np.maximum(v2-2*a*cv+a*a*v1,0)+(.01*m2)**2+1e-8                 # leftover variance = trust
            res[i,j]=(a,b,e,S[...,0])
    return res
def predict(w,ok,res,wb,top_fill):
    out=w.copy(); any_=ok.any(-1)
    for c in range(3):
        N=D=0.
        for k in range(3):
            if k==c: continue
            a,b,e=res[c,k]; p=ok[...,k]/e; N=N+p*(a*w[...,k]+b); D=D+p
        t=~ok[...,c]&any_; out[...,c][t]=np.maximum(N/np.maximum(D,1e-12),w[...,c])[t]
    return top_fill(out,any_)
def flat_top(w):
    def f(out,any_):
        if any_.all(): return out
        L=out.sum(-1,keepdims=True); near=any_&(cv2.dilate((~any_).astype(np.uint8),np.ones((5,5),np.uint8))>0)
        z=fill(np.dstack([out/np.maximum(L,1e-6),L]),near if near.any() else any_); r=z[...,:3]*z[...,3:]
        return np.where(any_[...,None],out,np.maximum(r,w))
    return f
def dome_top(w):
    def f(out,any_):
        if any_.all(): return out
        L=out.sum(-1); near=any_&(cv2.dilate((~any_).astype(np.uint8),np.ones((5,5),np.uint8))>0)
        far=any_&(cv2.dilate((~any_).astype(np.uint8),np.ones((13,13),np.uint8))>0)&~near
        Lf=G(np.where(far,L,0).astype(np.float32),4)/np.maximum(G(far.astype(np.float32),4),1e-6); has=G(far.astype(np.float32),4)>1e-3
        sl=np.where(has,np.clip((L-Lf)/4.,0,.05*L),0)                        # rise per cell towards the clipped core
        z=fill(np.dstack([out/np.maximum(L,1e-6)[...,None],L,sl]),near if near.any() else any_)
        d=cv2.distanceTransform((~any_).astype(np.uint8),cv2.DIST_L2,5)
        lev=z[...,3]+np.minimum(z[...,4]*8*(1-np.exp(-d/8)),.5*z[...,3])
        return np.where(any_[...,None],out,np.maximum(z[...,:3]*lev[...,None],w))
    return f
def local(n,wb,ridge=.15):            # simple local fit: three fixed windows, widest one that has support wins last
    w=cells(n)*wb; ok=~cellmask(n); acc=None
    for s in(48,16,5):
        r=line_fit(w,ok,wb,s,ridge)
        if acc is None: acc={k:v[:3] for k,v in r.items()}
        else:
            for k,(a,b,e,q) in r.items():
                t=q/(q+.05); acc[k]=tuple(t*x+(1-t)*y for x,y in zip((a,b,e),acc[k]))
    return predict(w,ok,acc,wb,flat_top(w))
def spread(n,wb,sig=5,ridge=.15):     # harmonic: fit in one window at the rim, spread the line inward by diffusion, dome on top
    w=cells(n)*wb; ok=~cellmask(n); r=line_fit(w,ok,wb,sig,ridge); acc={}
    for c,k in((0,1),(1,2),(0,2)):
        good=ok[...,c]&ok[...,k]
        if not good.any(): z=np.dstack([r[c,k][i] for i in range(3)]+[r[k,c][i] for i in range(3)])
        else:
            v=np.dstack([r[c,k][0],r[c,k][1],np.log(r[c,k][2]),r[k,c][0],r[k,c][1],np.log(r[k,c][2])]).astype(np.float32); g=good.astype(np.float32)
            h_,w_=g.shape; sz=(-(-w_//4),-(-h_//4)); gq=rs(g,sz,cv2.INTER_AREA)
            z=rs(fill(rs(v*g[...,None],sz,cv2.INTER_AREA)/np.maximum(gq,1e-6)[...,None],gq>0),(w_,h_),cv2.INTER_LINEAR)
        acc[c,k]=(z[...,0],z[...,1],np.exp(z[...,2])); acc[k,c]=(z[...,3],z[...,4],np.exp(z[...,5]))
    return predict(w,ok,acc,wb,dome_top(w))
METHODS=dict(none=none,fade=fade,opposed=opposed,lkr=lkr,local=local,spread=spread)

def mix(n,wb,local_w=1.,shrink=.02,top='max',two=True):
    """Log-ratio method. One channel clipped: geometric mean of the two survivors times a colour offset; two clipped: survivor times
    its offset. Offsets come from bright cells close to the highlight and spread inward; they shrink to the whole-image rim value where
    there are few donors. Everything clipped: at least the brightest level any channel implies."""
    v=cells(n); w=np.maximum(v*wb,1e-4); clip=cellmask(n); ok=~clip; H,W,_=w.shape; l=np.log(w)
    mx=v.max(-1); br=np.clip((mx-.4)/.35,0,1)**2
    near=1-cv2.dilate(clip.any(-1).astype(np.uint8),np.ones((3,3),np.uint8))
    q=(br*near).astype(np.float32); sz=(-(-W//4),-(-H//4)); Q=rs(q,sz,cv2.INTER_AREA)
    o=np.dstack([l[...,1]-.5*(l[...,0]+l[...,2]),l[...,0]-l[...,2]]).astype(np.float32)      # green-magenta and warm-cool
    A=rs(o*q[...,None],sz,cv2.INTER_AREA)
    zone=cv2.dilate(clip.any(-1).astype(np.uint8),np.ones((25,25),np.uint8))*q; gl=(o*zone[...,None]).sum((0,1))/max(zone.sum(),1e-6)
    N=0.;D=0.                                                                                 # wide to narrow windows
    est=np.broadcast_to(gl.astype(np.float32),A.shape).copy()
    for s in(24,8,3):
        D=G(Q,s); t=(D/(D+shrink))[...,None]*local_w; est=t*(G(A,s)/np.maximum(D,1e-6)[...,None])+(1-t)*est
    e=rs(est.astype(np.float32),(W,H),cv2.INTER_LINEAR); gm,wc=e[...,0],e[...,1]
    R,Gr,B=(l[...,i].copy() for i in range(3)); cr,cg,cb=(clip[...,i] for i in range(3))
    # red / blue first: from each other and, where alive, from green
    def rb(x,cx,y,cy,sg):                                    # x from y (warm-cool) and from green (gm + half warm-cool)
        a=y+sg*wc; b=Gr-gm+.5*sg*wc
        est_=np.where(~cy&~cg,.5*(a+b) if two else b,np.where(~cy,a,b)); live=~cy|~cg
        return np.where(cx&live,np.maximum(est_,x),x)
    R2=rb(R,cr,B,cb,1.); B2=rb(B,cb,R,cr,-1.); alive=ok.any(-1)
    G2=np.where(cg&alive,np.maximum(.5*(R2+B2)+gm,Gr),Gr); out=np.exp(np.dstack([R2,G2,B2])).astype(np.float32)
    if alive.all(): return out
    lev=w.max(-1); core=~alive
    rim=alive&(cv2.dilate(core.astype(np.uint8),np.ones((7,7),np.uint8))>0)
    if rim.any():
        z=fill(out.max(-1)[...,None],rim,10)[...,0]; lev=np.maximum(lev,z)
    out[core]=np.maximum(lev[...,None],w)[core]
    return out
from functools import partial
METHODS.update(ratio_l=partial(local,ridge=9.),ratio_s=partial(spread,ridge=9.),mixG=partial(mix,local_w=0.),mix=mix,mix_s=partial(mix,shrink=.1),mix_1=partial(mix,two=False))
