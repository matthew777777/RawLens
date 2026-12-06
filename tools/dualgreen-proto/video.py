"""Video-specific scoring: what the encoder keeps (Y full res, CbCr 4:2:0)."""
import numpy as np, proto as P, app_path as A
S=P.S; EPS=P.EPS

def bt709(v):
    v=np.clip(v,0,1); return np.where(v<0.018,4.5*v,1.099*v**0.45-0.099)
def ycc(rgb):
    e=bt709(rgb); y=e@np.array([0.2126,0.7152,0.0722],np.float32)
    cb=(e[...,2]-y)/1.8556; cr=(e[...,0]-y)/1.5748
    h,w=y.shape; h-=h%2; w-=w%2
    c=lambda a:0.25*(a[0:h:2,0:w:2]+a[1:h:2,0:w:2]+a[0:h:2,1:w:2]+a[1:h:2,1:w:2])
    return y,c(cb),c(cr)
def score(out,gt,b=8):
    yo,cbo,cro=ycc(out); yg,cbg,crg=ycc(gt)
    yp=10*np.log10(1/np.mean((yo[b:-b,b:-b]-yg[b:-b,b:-b])**2))
    b2=b//2
    cp=10*np.log10(0.25/np.mean(((cbo-cbg)[b2:-b2,b2:-b2])**2+((cro-crg)[b2:-b2,b2:-b2])**2))
    # zipper / maze in luma
    def alt(x): return np.maximum(abs(2*x[1:-1,1:-1]-x[1:-1,:-2]-x[1:-1,2:]),abs(2*x[1:-1,1:-1]-x[:-2,1:-1]-x[2:,1:-1]))
    z=float(np.mean((alt(yo[b:-b,b:-b])-alt(yg[b:-b,b:-b]))>0.03))*100
    return yp,cp,z

# ---------- green candidates ----------
def ha_green(c):
    """Hamilton-Adams: pick the direction with smaller gradient (hard switch)."""
    h,w=c.shape; R,B,G=P.masks(h,w)
    gh=0.5*(S(c,0,-1)+S(c,0,1))+0.25*(2*c-S(c,0,-2)-S(c,0,2))
    gv=0.5*(S(c,-1,0)+S(c,1,0))+0.25*(2*c-S(c,-2,0)-S(c,2,0))
    dh=abs(S(c,0,-1)-S(c,0,1))+abs(2*c-S(c,0,-2)-S(c,0,2))
    dv=abs(S(c,-1,0)-S(c,1,0))+abs(2*c-S(c,-2,0)-S(c,2,0))
    g=np.where(dh<dv,gh,np.where(dv<dh,gv,0.5*(gh+gv)))
    return np.where(G,c,np.clip(g,0,1))

def menon_green(c,soft=False):
    """Menon/DDFAPD-style: H and V HA estimates; decision from colour-difference
    gradients summed over a 5x5 window (robust, video-stable)."""
    h,w=c.shape; R,B,G=P.masks(h,w)
    gh=0.5*(S(c,0,-1)+S(c,0,1))+0.25*(2*c-S(c,0,-2)-S(c,0,2))
    gv=0.5*(S(c,-1,0)+S(c,1,0))+0.25*(2*c-S(c,-2,0)-S(c,2,0))
    Gh=np.where(G,c,gh); Gv=np.where(G,c,gv)
    # colour difference planes (G - C), C = raw at R/B; at G sites use HA-interp C
    ch=0.5*(S(c,0,-1)+S(c,0,1))+0.25*(2*c-S(c,0,-2)-S(c,0,2))  # C along H at G sites
    cv=0.5*(S(c,-1,0)+S(c,1,0))+0.25*(2*c-S(c,-2,0)-S(c,2,0))
    dH=np.where(G,c-ch,Gh-c); dV=np.where(G,c-cv,Gv-c)
    Dh=abs(dH-S(dH,0,2)); Dv=abs(dV-S(dV,2,0))
    k=np.ones((5,5),np.float32)
    Ch=P.conv(Dh,k); Cv=P.conv(Dv,k)
    if soft:
        a=Cv**2+1e-10; b=Ch**2+1e-10   # weight of H est = Cv^2/(Ch^2+Cv^2)
        g=(gh*a+gv*b)/(a+b)
    else:
        g=np.where(Ch<Cv,gh,gv)
    return np.where(G,c,np.clip(g,0,1))

def e_green(c): return A.e_green(c)

# ---------- chroma candidates (given green) ----------
def cd_bilinear(c,g):
    """C-G at same-colour sites, bilinear to every pixel. Video chroma is 4:2:0."""
    h,w=c.shape; R,B,G=P.masks(h,w)
    out=[None,g,None]
    for i,M in ((0,R),(2,B)):
        d=np.where(M,c-g,0.0)
        # spread with [1 2 1]/2 separable over the 2-spaced lattice
        k=np.array([0.5,1,0.5],np.float32)
        dd=d.copy()
        dd=0.5*S(dd,0,-1)+dd+0.5*S(dd,0,1)
        dd=0.5*S(dd,-1,0)+dd+0.5*S(dd,1,0)
        out[i]=g+dd
    return np.clip(np.stack(out,-1),0,1)

def cd_weighted(c,g):
    """Gradient-weighted colour differences (green-guided), one level only:
    raw same-colour sites, no nested interpolated values."""
    h,w=c.shape; R,B,G=P.masks(h,w)
    out=[None,g,None]
    for i,M in ((0,R),(2,B)):
        d=np.where(M,c-g,0.0); m=M.astype(np.float32)
        acc=np.zeros_like(c); wsum=np.zeros_like(c)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                wgt=1.0/(0.002+abs(g-S(g,dy,dx)))*(1.0 if dy==0 or dx==0 else 0.7)
                if dy==0 and dx==0: wgt=wgt*4
                acc+=wgt*S(d,dy,dx); wsum+=wgt*S(m,dy,dx)
        out[i]=np.where(M,c,g+acc/np.maximum(wsum,1e-9))
    return np.clip(np.stack(out,-1),0,1)

Eopt={'short_grad':1,'no_nbhd':1,'short_hp':1,'short_chroma':1}
M={
 'app now':            lambda c:A.app_chroma(c,A.app_green(c)),
 'E full (3 pass)':    lambda c:P.rcd(c,Eopt),
 'RCD':                P.rcd,
 'HA + cd_bilinear':   lambda c:cd_bilinear(c,ha_green(c)),
 'Menon + cd_bilinear':lambda c:cd_bilinear(c,menon_green(c)),
 'MenonSoft + cd_bil': lambda c:cd_bilinear(c,menon_green(c,True)),
 'MenonSoft + cd_wgt': lambda c:cd_weighted(c,menon_green(c,True)),
 'MenonSoft + app chroma': lambda c:A.app_chroma(c,menon_green(c,True)),
 'Egreen + cd_bilinear':lambda c:cd_bilinear(c,e_green(c)),
 'Egreen + cd_wgt':    lambda c:cd_weighted(c,e_green(c)),
 'app green + cd_wgt': lambda c:cd_weighted(c,A.app_green(c)),
}
if __name__=='__main__':
    rng=np.random.default_rng(1); res={}
    for name,p,bl,wh in A.imgs:
        if wh is None: wh=float(P.load_pgm(p)[0].max())
        gt=P.make_gt(p,bl,wh); cfa=P.mosaic(gt)
        nz=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0004*cfa+1e-6),0,1)
        for m,f in M.items():
            res.setdefault(m,[]).append(score(f(cfa),gt)+score(f(nz),gt))
        print(name,'done',flush=True)
    print(f"{'method':24s} | clean: Y dB  C dB  Yzip% | noisy: Y dB  C dB  Yzip%   (mean of 3 images)")
    for m,v in res.items():
        a=np.mean(v,0)
        print(f'{m:24s} | {a[0]:6.2f} {a[1]:6.2f} {a[2]:5.2f} | {a[3]:6.2f} {a[4]:6.2f} {a[5]:5.2f}')
