import sys, numpy as np; sys.path.insert(0,'.'); import model as M, proto as P, bench_hl as B, video as V
def run(algs, expo):
    rng=np.random.default_rng(1); res={}
    for f in B.FILES:
        c,g=M.load(f); base=B.gt_of(c); p=np.percentile(base.max(-1),expo)
        gt=np.clip(base/p,0,1); cfa=P.mosaic(gt)
        nz=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0002*cfa+1e-6),0,1)
        tg=np.clip(M.desat(gt,g)*g,0,1)
        for a,fn in algs.items():
            sc=[]
            for x in (cfa,nz):
                o=np.clip(M.desat(fn(x),g)*g,0,1); sc+=list(V.score(o,tg))
            res.setdefault(a,[]).append(sc)
    print('expo pct',expo,'| clean Y  C  zip | noisy Y  C  zip  (mean 5 RAWs)')
    for a,v in res.items(): m=np.mean(v,0); print('%-10s'%a,' '.join('%6.2f'%x for x in m))
