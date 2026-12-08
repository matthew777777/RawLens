import sys, numpy as np; sys.path.insert(0,'.'); import model as M, proto as P
from scipy.ndimage import maximum_filter
import os; D=os.path.expanduser('~/Downloads/')
FILES=[D+'IMG_20261204_101655_613.dng', D+'IMG_20261205_142920_495.dng', D+'RAWR_20261101_161329_650.dng',
       D+'My/IMG_20260921_194618_520/IMG_20260921_194618_520_F00.dng', D+'IMG_20261206_183345_427.dng']
def gt_of(c):
    h,w=c.shape; h-=h%2; w-=w%2; c=c[:h,:w]
    o=np.stack([c[0::2,0::2],0.5*(c[0::2,1::2]+c[1::2,0::2]),c[1::2,1::2]],-1); return o[:o.shape[0]//8*8,:o.shape[1]//8*8]
def disp(rgb,g):
    lin=np.clip(rgb*g,0,1); return np.where(lin<=0.0031308,12.92*lin,1.055*np.power(lin,1/2.4)-0.055)
_cache={}
def scenes():
    for f in FILES:
        if f not in _cache:
            c,g=M.load(f); base=gt_of(c)
            # exposure so that ~3% of pixels clip in the brightest channel
            p=np.percentile(base.max(-1),97); _cache[f]=(base,g,p)
        base,g,p=_cache[f]
        for k in (1.0/p,):
            gt=np.clip(base*k,0,1); yield f.split('/')[-1][:24], gt, g
def run(algs, noise=True, crop=None):
    rng=np.random.default_rng(1); res={}
    for name,gt,g in scenes():
        if crop: gt=gt[:crop,:crop]
        cfa=P.mosaic(gt)
        if noise: cfa=np.clip(cfa+rng.normal(size=cfa.shape).astype(np.float32)*np.sqrt(0.0002*cfa+1e-6),0,1)
        tgt=disp(M.desat(gt,g),g)
        near=maximum_filter((gt.max(-1)>0.7),size=7); near[:8]=0;near[-8:]=0;near[:,:8]=0;near[:,-8:]=0
        for a,fn in algs.items():
            o=disp(M.desat(fn(cfa),g),g); e=(o-tgt)**2
            res.setdefault(a,[]).append((10*np.log10(1/e[near].mean()), 100*(np.abs(o-tgt)[near].max(-1)>0.1).mean()))
    print('%-14s'%'alg', '  '.join('%-24s'%n for n,_,_ in scenes()))
    for a,v in res.items(): print('%-14s'%a, '  '.join('%6.2f dB %5.2f%%bad      '%x for x in v))
if __name__=='__main__':
    run({'mhc':M.mhc,'dg':M.dg})
