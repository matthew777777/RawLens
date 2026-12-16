import sys, numpy as np; sys.path.insert(0,'.'); import os; P0=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); sys.path.insert(1,P0)
import model as M, proto as P, bench_hl as B, video as V, app_path as A, green4 as G4
src=open(os.path.join(P0,'down.py')).read(); src=src[:src.index('rng=')]
exec(src)
NF=0.002
def scaled2(c,g,r,mode):
    h,w=c.shape; oh,ow=int(h/r),int(w/r); iy,ix=np.mgrid[0:oh,0:ow]
    lo_y,lo_x=iy*r,ix*r; sy,sx=np.floor(lo_y).astype(int),np.floor(lo_x).astype(int)
    w0y=(np.minimum(sy+1,lo_y+r)-lo_y)/r; w0x=(np.minimum(sx+1,lo_x+r)-lo_x)/r
    cl=lambda a,n: np.clip(a,0,n-1); Gt=lambda yy,xx: g[cl(yy,h),cl(xx,w)]
    gval=(Gt(sy,sx)*w0x+Gt(sy,sx+1)*(1-w0x))*w0y+(Gt(sy+1,sx)*w0x+Gt(sy+1,sx+1)*(1-w0x))*(1-w0y)
    cy,cx=lo_y+0.5*r-0.5,lo_x+0.5*r-0.5; res=[None,gval,None]
    for ch,ph in ((0,0),(2,1)):
        qy,qx=(cy-ph)*0.5,(cx-ph)*0.5; fy,fx=np.floor(qy),np.floor(qx); ty,tx=qy-fy,qx-fx
        by,bx=(fy*2+ph).astype(int),(fx*2+ph).astype(int)
        bil=lambda F:(F(by,bx)*(1-tx)+F(by,bx+2)*tx)*(1-ty)+(F(by+2,bx)*(1-tx)+F(by+2,bx+2)*tx)*ty
        Cc=lambda yy,xx: c[cl(yy,h),cl(xx,w)]; Gg=lambda yy,xx: g[cl(yy,h),cl(xx,w)]
        if mode=='diff': res[ch]=gval+bil(lambda y,x:Cc(y,x)-Gg(y,x))
        else: res[ch]=(gval+NF)*(bil(Cc)+NF)/(bil(Gg)+NF)-NF
    return np.clip(np.stack(res,-1),0,4)
rng=np.random.default_rng(1); res={}
for f in B.FILES:
    c,gn=M.load(f); base=B.gt_of(c)
    for expo in (99.9,97):
        gt=np.clip(base/np.percentile(base.max(-1),expo),0,1); h,w=gt.shape[:2]; gt=gt[:h-h%6,:w-w%6]
        cfa=P.mosaic(gt); cf=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0002*cfa+1e-6),0,1)
        ga=A.app_green(cf).astype(np.float16).astype(np.float32); ge=G4.eg(cf).astype(np.float16).astype(np.float32)
        for r in (1.5,2.0):
            ref=np.clip(M.desat(area_down(gt,r),gn)*gn,0,1)
            for lab,g,mode in (('mhc',ga,'diff'),('dg',ge,'diff'),('dg_ratio',ge,'ratio')):
                o=np.clip(M.desat(scaled2(cf,g,r,mode),gn)*gn,0,1)
                res.setdefault((r,expo,lab),[]).append(V.score(o,ref,b=4))
for k,v in sorted(res.items()):
    a=np.mean(v,0); print(f'{"1440p" if k[0]==1.5 else "1080p"} expo{k[1]} {k[2]:9s} Y {a[0]:6.2f}  C {a[1]:6.2f}  Yzip {a[2]:5.2f}%')
