from bench import *
def box(a,r):
    k=2*r+1; o=a.copy()*0
    for dy in range(-r,r+1):
        for dx in range(-r,r+1): o+=S(a,dy,dx)
    return o/(k*k)
def feats(c):
    h,w=c.shape; R,B,G=P.masks(h,w); ga=A.app_green(c)
    d=c-ga
    # chroma-lattice laplacian of colour differences (R and B sites, step 2)
    lap=np.abs(d-0.25*(S(d,-2,0)+S(d,2,0)+S(d,0,-2)+S(d,0,2)))
    lap=np.where(G,0,lap)
    # per pixel: max over the 2x2 cell R and B (cell = even-aligned)
    cellR=lap[0::2,0::2]; cellB=lap[1::2,1::2]
    gh=np.abs(c[0::2,1::2]-c[1::2,0::2])            # Gr - Gb
    lvl=0.25*(c[0::2,0::2]+c[0::2,1::2]+c[1::2,0::2]+c[1::2,1::2])
    return ga,cellR,cellB,gh,lvl
def up(a): return np.repeat(np.repeat(a,2,0),2,1)
def apply(rgb,k,mode='grey',r=2):
    Y=(0.25*rgb[...,0]+0.5*rgb[...,1]+0.25*rgb[...,2])[...,None]
    ch=rgb-Y
    if mode=='grey': tgt=0
    else: tgt=np.stack([box(ch[...,i],r) for i in range(3)],-1)
    return np.clip(Y+k[...,None]*ch+(1-k[...,None])*tgt,0,1)
def guard(c,T=0.5,var='lap',mode='grey',sm=0):
    ga,cR,cB,gh,lvl=feats(c)
    if var=='lap': u=(cR+cB)/(lvl+0.01)
    elif var=='gh': u=gh/(lvl+0.01)
    elif var=='both': u=np.sqrt((cR+cB)*gh)/(lvl+0.01)
    if sm: u=np.maximum(u,np.maximum.reduce([np.roll(u,s,ax) for s in (-1,1) for ax in (0,1)]))
    k=1/(1+(u/T)**2)
    rgb=G4.x2(c)
    return apply(rgb,up(k),mode)
def rfeats(c, nf=0.002):
    h,w=c.shape; R,B,G=P.masks(h,w); ga=A.app_green(c)
    rho=(c+nf)/(ga+nf)                        # colour ratio at R/B sites (nf = noise floor)
    lap=np.abs(rho-0.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2)))
    return ga,lap[0::2,0::2],lap[1::2,1::2]
def rguard(c,T=0.1,mode='grey',nf=0.002,comb='sum'):
    ga,lR,lB=rfeats(c,nf)
    u=(lR+lB) if comb=='sum' else np.maximum(lR,lB)
    k=1/(1+(u/T)**2)
    return apply(G4.x2(c),up(k),mode)
def boxc(a,r):  # box over cell grid, edge-replicated
    p=np.pad(a,r,mode='edge'); cs=p.cumsum(0).cumsum(1); cs=np.pad(cs,((1,0),(1,0)))
    n=2*r+1; H,W=a.shape
    return (cs[n:n+H,n:n+W]-cs[0:H,n:n+W]-cs[n:n+H,0:W]+cs[0:H,0:W])/(n*n)
def lguard(c,T=0.05,r=3,nf=0.002,w='plain'):
    ga,lR,lB=rfeats(c,nf); u=lR+lB; k=up(1/(1+(u/T)**2))
    rhoR=((c+nf)/(ga+nf))[0::2,0::2]; rhoB=((c+nf)/(ga+nf))[1::2,1::2]
    if w=='plain':
        mR=boxc(rhoR,r); mB=boxc(rhoB,r)
    else:  # weight by confidence (unflagged cells count more)
        kc=1/(1+(u/T)**2)+1e-3; mR=boxc(rhoR*kc,r)/boxc(kc,r); mB=boxc(rhoB*kc,r)/boxc(kc,r)
    rgb=G4.x2(c)
    Y=0.25*rgb[...,0]+0.5*rgb[...,1]+0.25*rgb[...,2]
    t=np.stack([up(mR),np.ones_like(Y),up(mB)],-1)
    t=t*(Y/(0.25*t[...,0]+0.5+0.25*t[...,2]))[...,None]
    return np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
LW=np.array([0.2126,0.7152,0.0722],np.float32)
def mguard(c,T=0.05,r=3,nf=0.002,conf=True,ret_k=False):
    ga,lR,lB=rfeats(c,nf); u=lR+lB; kc=1/(1+(u/T)**2)
    cR=c[0::2,0::2]; gR=ga[0::2,0::2]; cB=c[1::2,1::2]; gB=ga[1::2,1::2]
    wgt=kc+1e-3 if conf else np.ones_like(kc)
    mR=(boxc(cR*wgt,r)+nf)/(boxc(gR*wgt,r)+nf); mB=(boxc(cB*wgt,r)+nf)/(boxc(gB*wgt,r)+nf)
    rgb=G4.x2(c); k=up(kc)
    Y=rgb@LW
    t=np.stack([up(mR),np.ones_like(Y),up(mB)],-1)
    t=t*(Y/(t@LW))[...,None]
    out=np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
    return (out,k) if ret_k else out
def hfeat(c,ga,kind):
    lvl=0.25*(c[0::2,0::2]+c[0::2,1::2]+c[1::2,0::2]+c[1::2,1::2])+0.002
    if kind=='grgb': return np.abs(c[0::2,1::2]-c[1::2,0::2])/lvl
    if kind=='ghp':   # green high-pass at R/B sites: ga vs mean of its 4 green neighbours (period-2 content)
        hp=np.abs(ga-0.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)))
        return (hp[0::2,0::2]+hp[1::2,1::2])/lvl
def hguard(c,T=0.06,r=2,H=0.05,kind='grgb',nf=0.002,ret_k=False):
    ga,lR,lB=rfeats(c,nf); hf=hfeat(c,ga,kind)
    u=(lR+lB)*hf/(hf+H); kc=1/(1+(u/T)**2)
    cR=c[0::2,0::2]; gR=ga[0::2,0::2]; cB=c[1::2,1::2]; gB=ga[1::2,1::2]
    mR=(boxc(cR,r)+nf)/(boxc(gR,r)+nf); mB=(boxc(cB,r)+nf)/(boxc(gB,r)+nf)
    rgb=G4.x2(c); k=up(kc); Y=rgb@LW
    t=np.stack([up(mR),np.ones_like(Y),up(mB)],-1); t=t*(Y/(t@LW))[...,None]
    out=np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
    return (out,k) if ret_k else out
def aguard(c,T=0.03,r=3,H=0.1,ra=2,kind='ghp',nf=0.002,ret_k=False,stat='mean'):
    ga,lR,lB=rfeats(c,nf); hf=hfeat(c,ga,kind)
    u=(lR+lB)*hf/(hf+H)
    if stat=='mean': ua=boxc(u,ra)
    else:  # fraction of cells above T: texture density
        ua=boxc((u>T).astype(np.float32),ra)*T*2
    kc=1/(1+(ua/T)**2)
    cR=c[0::2,0::2]; gR=ga[0::2,0::2]; cB=c[1::2,1::2]; gB=ga[1::2,1::2]
    mR=(boxc(cR,r)+nf)/(boxc(gR,r)+nf); mB=(boxc(cB,r)+nf)/(boxc(gB,r)+nf)
    rgb=G4.x2(c); k=up(kc); Y=rgb@LW
    t=np.stack([up(mR),np.ones_like(Y),up(mB)],-1); t=t*(Y/(t@LW))[...,None]
    out=np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
    return (out,k) if ret_k else out
def sguard(c,T=0.08,r=3,ra=5,H=0.1,nf=0.002,ret_k=False,green='avg4'):
    """GPU-friendly: detector from CFA only (4-neighbour green), target sums from CFA + same green."""
    h,w=c.shape
    g4=0.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1))
    gg=g4 if green=='avg4' else A.app_green(c)
    rho=(c+nf)/(gg+nf)
    lap=np.abs(rho-0.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2)))
    lvl=0.25*(c[0::2,0::2]+c[0::2,1::2]+c[1::2,0::2]+c[1::2,1::2])+0.002
    hp=np.abs(A.app_green(c)-g4) if green!='avg4' else np.abs(G4.eg(c)-g4)
    hf=(hp[0::2,0::2]+hp[1::2,1::2])/lvl
    u=(lap[0::2,0::2]+lap[1::2,1::2])*hf/(hf+H)
    kc=1/(1+(boxc((u>T).astype(np.float32),ra)*2)**2)
    cR=c[0::2,0::2]; gR=gg[0::2,0::2]; cB=c[1::2,1::2]; gB=gg[1::2,1::2]
    mR=(boxc(cR,r)+nf)/(boxc(gR,r)+nf); mB=(boxc(cB,r)+nf)/(boxc(gB,r)+nf)
    rgb=G4.x2(c); k=up(kc); Y=rgb@LW
    t=np.stack([up(mR),np.ones_like(Y),up(mB)],-1); t=t*(Y/(t@LW))[...,None]
    out=np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
    return (out,k) if ret_k else out
def up4(a): return np.repeat(np.repeat(a,4,0),4,1)
def guard_block(c, rgb, ge, T=0.06, rb=3, rc=1, H=0.1, nf=0.002):
    """Shipped GPU guard (vf_dg_moire): 4x4 px blocks, detect at top-left cell, g4 sums."""
    h,w=c.shape; h4,w4=h//4*4,w//4*4
    g4=0.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1))
    rho=(c+nf)/(g4+nf)
    lap=np.abs(rho-0.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2)))
    hp=np.abs(ge-g4)
    lvl=0.25*(c[0::2,0::2]+c[0::2,1::2]+c[1::2,0::2]+c[1::2,1::2])+0.002
    hf=(hp[0::2,0::2]+hp[1::2,1::2])/lvl
    u=(lap[0::2,0::2]+lap[1::2,1::2])*hf/(hf+H)
    fb=(u>T).astype(np.float32)[:h4//2,:w4//2][0::2,0::2]
    kb=1/(1+(2*boxc(fb,rb))**2)
    bs=lambda a: a[:h4//2,:w4//2].reshape(h4//4,2,w4//4,2).sum((1,3))
    cR=bs(c[0::2,0::2]); gR=bs(g4[0::2,0::2]); cB=bs(c[1::2,1::2]); gB=bs(g4[1::2,1::2])
    mR=(boxc(cR,rc)+4*nf)/(boxc(gR,rc)+4*nf); mB=(boxc(cB,rc)+4*nf)/(boxc(gB,rc)+4*nf)
    k=np.ones((h,w),np.float32); k[:h4,:w4]=up4(kb)
    MR=np.ones((h,w),np.float32); MR[:h4,:w4]=up4(mR); MB=np.ones((h,w),np.float32); MB[:h4,:w4]=up4(mB)
    Y=rgb@LW; t=np.stack([MR,np.ones_like(Y),MB],-1); t=t*(Y/(t@LW))[...,None]
    return np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
def guard_blockN(c, rgb, ge, B=8, T=0.06, rb=2, rc=1, H=0.1, nf=0.002, det='tl'):
    """Blocks of B px (B/2 cells). det='tl': top-left cell only; 'diag': cells on the block diagonal."""
    h,w=c.shape; n=B//2; hb,wb=h//B*B,w//B*B
    g4=0.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1))
    rho=(c+nf)/(g4+nf)
    lap=np.abs(rho-0.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2)))
    hp=np.abs(ge-g4)
    lvl=0.25*(c[0::2,0::2]+c[0::2,1::2]+c[1::2,0::2]+c[1::2,1::2])+0.002
    hf=(hp[0::2,0::2]+hp[1::2,1::2])/lvl
    u=(lap[0::2,0::2]+lap[1::2,1::2])*hf/(hf+H)
    fl=(u>T).astype(np.float32)[:hb//2,:wb//2]
    if det=='tl': fb=fl[0::n,0::n]
    else: fb=np.mean([fl[i::n,i::n] for i in range(n)],0)
    kb=1/(1+(2*boxc(fb,rb))**2)
    bs=lambda a: a[:hb//2,:wb//2].reshape(hb//B,n,wb//B,n).sum((1,3))
    cR=bs(c[0::2,0::2]); gR=bs(g4[0::2,0::2]); cB=bs(c[1::2,1::2]); gB=bs(g4[1::2,1::2])
    mR=(boxc(cR,rc)+n*n*nf)/(boxc(gR,rc)+n*n*nf); mB=(boxc(cB,rc)+n*n*nf)/(boxc(gB,rc)+n*n*nf)
    up=lambda a: np.repeat(np.repeat(a,B,0),B,1)
    k=np.ones((h,w),np.float32); k[:hb,:wb]=up(kb)
    MR=np.ones((h,w),np.float32); MR[:hb,:wb]=up(mR); MB=np.ones((h,w),np.float32); MB[:hb,:wb]=up(mB)
    Y=rgb@LW; t=np.stack([MR,np.ones_like(Y),MB],-1); t=t*(Y/(t@LW))[...,None]
    return np.clip(k[...,None]*rgb+(1-k[...,None])*t,0,1)
