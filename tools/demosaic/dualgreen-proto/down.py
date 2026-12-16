"""1440p (1.5x) / 1080p (2x): app scaledRgb vs + Eg delta (EG_DELTA bit1)."""
import numpy as np, proto as P, app_path as A, video as V, green4 as G4
def area_down(img, r):
    h,w=img.shape[:2]; oh,ow=int(h/r),int(w/r)
    def axis(n,on):
        M=np.zeros((on,n),np.float32)
        for i in range(on):
            lo,hi=i*r,(i+1)*r
            for k in range(int(np.floor(lo)),int(np.ceil(hi))):
                if k<n: M[i,k]=max(0,min(hi,k+1)-max(lo,k))/r
        return M
    My,Mx=axis(h,oh),axis(w,ow)
    return np.stack([My@img[...,k]@Mx.T for k in range(img.shape[2])],-1)
def scaled(c,g,delta,r):
    h,w=c.shape; gg=g+(delta if delta is not None else 0)
    oh,ow=int(h/r),int(w/r); iy,ix=np.mgrid[0:oh,0:ow]
    lo_y,lo_x=iy*r,ix*r; sy,sx=np.floor(lo_y).astype(int),np.floor(lo_x).astype(int)
    w0y=(np.minimum(sy+1,lo_y+r)-lo_y)/r; w0x=(np.minimum(sx+1,lo_x+r)-lo_x)/r
    cl=lambda a,n: np.clip(a,0,n-1); Gt=lambda yy,xx: gg[cl(yy,h),cl(xx,w)]
    gval=(Gt(sy,sx)*w0x+Gt(sy,sx+1)*(1-w0x))*w0y+(Gt(sy+1,sx)*w0x+Gt(sy+1,sx+1)*(1-w0x))*(1-w0y)
    cy,cx=lo_y+0.5*r-0.5,lo_x+0.5*r-0.5; res=[None,gval,None]
    for ch,ph in ((0,0),(2,1)):
        qy,qx=(cy-ph)*0.5,(cx-ph)*0.5; fy,fx=np.floor(qy),np.floor(qx); ty,tx=qy-fy,qx-fx
        by,bx=(fy*2+ph).astype(int),(fx*2+ph).astype(int)
        D=lambda yy,xx: c[cl(yy,h),cl(xx,w)]-g[cl(yy,h),cl(xx,w)]
        res[ch]=gval+(D(by,bx)*(1-tx)+D(by,bx+2)*tx)*(1-ty)+(D(by+2,bx)*(1-tx)+D(by+2,bx+2)*tx)*ty
    return np.clip(np.stack(res,-1),0,1)
rng=np.random.default_rng(1); res={}
for name,p,bl,wh in A.imgs:
    if wh is None: wh=float(P.load_pgm(p)[0].max())
    gt=P.make_gt(p,bl,wh); h,w=gt.shape[:2]; gt=gt[:h-h%6,:w-w%6]; cfa=P.mosaic(gt)
    for noisy in (0,1):
        cf=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0004*cfa+1e-6),0,1) if noisy else cfa
        ga=A.app_green(cf).astype(np.float16).astype(np.float32); ge=G4.eg(cf)
        for r in (1.5,2.0):
            ref=area_down(gt,r)
            for lab,d in (('app',None),('Eg bit1',ge-ga)):
                res.setdefault((r,noisy,lab),[]).append(V.score(scaled(cf,ga,d,r),ref,b=4))
for k,v in sorted(res.items()):
    a=np.mean(v,0); print(f'{"1440p" if k[0]==1.5 else "1080p"} {"noisy" if k[1] else "clean"} {k[2]:8s} Y {a[0]:6.2f}  C {a[1]:6.2f}  Yzip {a[2]:5.2f}%')
