import numpy as np, proto as P, app_path as A, video as V
S=P.S; EPS=P.EPS
def eg(c, lp='box', stat='3', hp='5'):
    h,w=c.shape; R,B,G=P.masks(h,w)
    bV=(S(c,-2,0)+S(c,2,0)-2*c)**2; bH=(S(c,0,-2)+S(c,0,2)-2*c)**2
    if stat=='3': Vs=S(bV,-1,0)+bV+S(bV,1,0); Hs=S(bH,0,-1)+bH+S(bH,0,1)
    elif stat=='5': Vs=S(bV,-2,0)+S(bV,-1,0)+bV+S(bV,1,0)+S(bV,2,0); Hs=S(bH,0,-2)+S(bH,0,-1)+bH+S(bH,0,1)+S(bH,0,2)
    elif stat=='x':  # cross-sum: V stat also over horizontal neighbours (2D window 3x3)
        Vs=sum(S(bV,i,j) for i in (-1,0,1) for j in (-1,0,1)); Hs=sum(S(bH,i,j) for i in (-1,0,1) for j in (-1,0,1))
    Vs=np.maximum(Vs,1e-10); Hs=np.maximum(Hs,1e-10); VH=Vs/(Vs+Hs)
    if lp=='box': L=c+0.5*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1))+0.25*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    elif lp=='cross': L=c+0.5*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1))
    elif lp=='raw': L=c
    elif lp=='diag': L=c+0.25*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    Ne=S(c,-1,0)*2*L/(EPS+L+S(L,-2,0)); Se=S(c,1,0)*2*L/(EPS+L+S(L,2,0))
    We=S(c,0,-1)*2*L/(EPS+L+S(L,0,-2)); Ee=S(c,0,1)*2*L/(EPS+L+S(L,0,2))
    g=np.clip(VH*0.5*(We+Ee)+(1-VH)*0.5*(Ne+Se),0,1)
    return np.where(G,c,g)
def x2(c,**k):
    ga=A.app_green(c); ge=eg(c,**k)
    return np.clip(A.app_chroma(c,ga)+(ge-ga)[...,None],0,1)
M={'app now':lambda c:A.app_chroma(c,A.app_green(c)),
   'X2 box/stat3':lambda c:x2(c),
   'X2 cross lpf':lambda c:x2(c,lp='cross'),
   'X2 diag lpf':lambda c:x2(c,lp='diag'),
   'X2 raw ratio':lambda c:x2(c,lp='raw'),
   'X2 stat1':lambda c:x2(c,stat='1') if False else x2(c),
   'X2 stat5':lambda c:x2(c,stat='5'),
   'X2 stat3x3':lambda c:x2(c,stat='x')}
del M['X2 stat1']
if __name__=='__main__':
    rng=np.random.default_rng(1); res={}
    for name,p,bl,wh in A.imgs:
        if wh is None: wh=float(P.load_pgm(p)[0].max())
        gt=P.make_gt(p,bl,wh); cfa=P.mosaic(gt)
        nz=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0004*cfa+1e-6),0,1)
        for m,f in M.items(): res.setdefault(m,[]).append(V.score(f(cfa),gt)+V.score(f(nz),gt))
    print(f"{'method':18s} | clean Y   C   Yzip | noisy Y   C   Yzip")
    for m,v in res.items():
        a=np.mean(v,0); print(f'{m:18s} | {a[0]:6.2f} {a[1]:6.2f} {a[2]:5.2f} | {a[3]:6.2f} {a[4]:6.2f} {a[5]:5.2f}')
