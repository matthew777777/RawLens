import numpy as np, sys
import proto as P
S=P.S; EPS=P.EPS

def app_green(c):
    h,w=c.shape; R,B,G=P.masks(h,w)
    n,so,we,e=S(c,-1,0),S(c,1,0),S(c,0,-1),S(c,0,1)
    n2,s2,w2,e2=S(c,-2,0),S(c,2,0),S(c,0,-2),S(c,0,2)
    ch=2*c-w2-e2; cv=2*c-n2-s2
    gh=0.5*(we+e)+0.25*ch; gv=0.5*(n+so)+0.25*cv
    dh=abs(we-e)+0.5*abs(ch); dv=abs(n-so)+0.5*abs(cv)
    hh=dh*dh+1e-8; vv=dv*dv+1e-8
    return np.where(G,c,np.maximum(0,(gh*vv+gv*hh)/(hh+vv)))

def e_green(c):
    out=P.rcd(c,{'short_grad':1,'no_nbhd':1,'short_hp':1,'short_chroma':1})
    return out[...,1]

def app_chroma(c,g):
    """vf_mhcyuv mhcRgb with a given green plane."""
    h,w=c.shape; R,B,G=P.masks(h,w)
    y,x=np.mgrid[0:h,0:w]
    # G sites
    n,so,we,e=S(c,-1,0),S(c,1,0),S(c,0,-1),S(c,0,1)
    w2,e2,n2,s2=S(c,0,-2),S(c,0,2),S(c,-2,0),S(c,2,0)
    gw,ge,gn,gs=S(g,0,-1),S(g,0,1),S(g,-1,0),S(g,1,0)
    ww=0.001+abs(g-ge)+abs(c-e2); wE=0.001+abs(g-gw)+abs(c-w2)
    wn=0.001+abs(g-gs)+abs(c-s2); ws=0.001+abs(g-gn)+abs(c-n2)
    ew=g+(ww*(we-gw)+wE*(e-ge))/(ww+wE); ns=g+(wn*(n-gn)+ws*(so-gs))/(wn+ws)
    redEW=(y%2==0)  # RGGB: G on even rows has R left/right
    rG=np.where(redEW,ew,ns); bG=np.where(redEW,ns,ew)
    # R/B sites
    nw,ne,sw,se=S(c,-1,-1),S(c,-1,1),S(c,1,-1),S(c,1,1)
    gnw,gne,gsw,gse=S(g,-1,-1),S(g,-1,1),S(g,1,-1),S(g,1,1)
    wnw=1/(0.001+abs(g-gnw)+abs(nw-se)); wse=1/(0.001+abs(g-gse)+abs(nw-se))
    wne=1/(0.001+abs(g-gne)+abs(ne-sw)); wsw=1/(0.001+abs(g-gsw)+abs(ne-sw))
    opp=g+(wnw*(nw-gnw)+wne*(ne-gne)+wsw*(sw-gsw)+wse*(se-gse))/(wnw+wne+wsw+wse)
    r=np.where(R,c,np.where(B,opp,rG)); b=np.where(B,c,np.where(R,opp,bG))
    return np.clip(np.stack([r,g,b],-1),0,1)

M={'app now (coherent green + chroma)':lambda c:app_chroma(c,app_green(c)),
   'E green + app chroma':lambda c:app_chroma(c,e_green(c)),
   'E full':lambda c:P.rcd(c,{'short_grad':1,'no_nbhd':1,'short_hp':1,'short_chroma':1}),
   'RCD':P.rcd}
imgs=[('REDMI14','IMG_20261204_101655_613.dng.pgm',1024,16383),('REDMI10','IMG_20261202_161541_114.dng.pgm',64,1023),('OnePlus','IMG_20261204_153505_038.dng.pgm',95.5,None)]
rng=np.random.default_rng(1)
if __name__=="__main__":
  for name,p,bl,wh in imgs:
     if wh is None: wh=float(P.load_pgm(p)[0].max())
     gt=P.make_gt(p,bl,wh); cfa=P.mosaic(gt)
     nz=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0004*cfa+1e-6),0,1)
     for m,f in M.items():
         print(f'{name:8s} {m:36s} clean {P.cpsnr(f(cfa),gt):6.2f} dB {P.zipper(f(cfa),gt):5.2f}%z  noisy {P.cpsnr(f(nz),gt):6.2f} dB {P.zipper(f(nz),gt):5.2f}%z',flush=True)
