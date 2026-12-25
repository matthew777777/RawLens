# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import sys,os,glob,json,time,hashlib,numpy as np,cv2
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[S,os.path.join(S,'../../merge/mfsrv2/python')]
D=os.path.expanduser('~/Downloads/'); M=D+'My/'; H=D+'hdrplus_subset/'
SC=[M+'Bursts-2026-12-15/HDR1/IMG_20261215_160610_141_F00.dng',M+'Bursts-2026-12-15/HDR3/IMG_20261215_160549_481_F00.dng',M+'Bursts-2026-12-15/new/IMG_20261215_160624_362/IMG_20261215_160624_362_F08.dng',
M+'Bursts/IMG_20260917_141353_404/IMG_20260917_141353_404_F08.dng',M+'Bursts/IMG_20260919_184641_979/IMG_20260919_184641_979_F08.dng',M+'Bursts/IMG_20260921_194618_520/IMG_20260921_194618_520_F04.dng',
M+'Bursts/IMG_20261010_115802_466/IMG_20261010_115802_466_F06.dng',M+'Bursts/IMG_20261112_125318_179/IMG_20261112_125318_179_BURST_000008.dng',M+'Bursts/IMG_20261112_153213_172/IMG_20261112_153213_172_F08.dng',
M+'Bursts/Sea/RAW_1788588006434.dng',M+'Photography/IMG_20260919_151022_831.dng',M+'Photography/IMG_20261022_174307_710.dng',M+'Photography/IMG_20261022_175030_547_HDRPLUS.dng',M+'Photography/IMG_20261022_181211_476_HDRPLUS.dng',
M+'Photography/IMG_20261023_142841_555_HDRPLUS.dng',M+'Photography/IMG_20261024_130824_497_HDRPLUS.dng',M+'Photography/IMG_20261030_160459_078_HDRPLUS.dng',M+'Photography/IMG_20261030_173213_132_HDRPLUS.dng',
H+'0006_20160721_163256_525/in/payload_N003.dng',H+'0006_20160721_193344_227/payload_N003.dng',H+'0006_20160722_095223_970/payload_N003.dng',H+'0006_20160723_152642_719/payload_N003.dng',H+'0009_20160702_154921_383/payload_N003.dng',
H+'0030_20151214_101221_477/payload_N004.dng',H+'0272_20160521_145117_858/payload_N000.dng',H+'0543_20150918_185854_904/payload_N004.dng',H+'33TJ_20150612_201525_012/20171106_bursts_33TJ_20150612_201525_012_payload_N005.dng',
H+'5a9e_20150328_160520_398/payload_N005.dng',H+'IMG_20210228_133623/IMG_20210228_133623_11.dng']
if os.environ.get('FRESH')=='1':          # final test, raws never used for tuning or training
    T=os.path.expanduser('~/Documents/Photography/Tests/'); mid=lambda p:(lambda q:q[len(q)//2])(sorted(glob.glob(os.path.expanduser(p))))
    SC=[H+'0039_20141007_135645_851/payload_N004.dng',H+'Samsung/im_01.dng',mid('~/Documents/IMG_20260928_185731_891/*.dng'),mid(M+'Bursts/IMG_20261110_161912_300/*.dng'),mid('~/RawLens-prior/gd2/in_IMG_20261011_155201_466/*.dng'),
    mid('~/Downloads/IMG_20261213_033211_burst/*.dng'),mid('~/Downloads/IMG_20261218_211557_BURST/*.dng')]+[T+n for n in('_CTW2287.NEF','_DSC0005.NEF','_DSC0062.NEF','_DSC5510 (2).ARW','180311_105823_DSC07741.ARW','2026-06-25_07-37-50.nef','20260725-0913-03803.ARW','47683.ORF','DSC_2431.NEF')]
def load(f):
    p=f'{S}/out/'+hashlib.md5(f.encode()).hexdigest()[:10]+'.npz'
    if not os.path.exists(p):
        from mfsrv2 import rawio
        r=rawio.read_raw(f); n,*_=r.normalized(); wb=rawio.read_colour(f)['wb']; h,w=n.shape
        np.savez(p,n=n[:h&~1,:w&~1].astype(np.float32),wb=(wb/wb[1]).astype(np.float32))
    z=np.load(p); return z['n'],z['wb']
def score(p,t,cnt,use):
    b=lambda x:cv2.blur(x,(3,3)); P,T=np.maximum(b(p.astype(np.float32)),1e-4),np.maximum(b(t),1e-4); r={}
    lp,lt=np.log2(P),np.log2(T); W=np.float32([.25,.5,.25]); yp,yt=np.log2(P@W),np.log2(T@W)
    ce=np.sqrt((((lp-yp[...,None])-(lt-yt[...,None]))**2).mean(-1)); le=yp-yt
    ge=np.hypot(cv2.Sobel(yp-yt,-1,1,0),cv2.Sobel(yp-yt,-1,0,1))/8
    for name,m in(('1',cnt==1),('2',cnt==2),('3',cnt==3),('all',cnt>0)):
        m=m&use
        if m.sum()<400: continue
        r[name]=dict(n=int(m.sum()),rmse=float(np.sqrt(((p-t)[m]**2).mean())),bias=float(le[m].mean()),level=float(np.abs(le[m]).mean()),colour=float(ce[m].mean()),colour95=float(np.percentile(ce[m],95)),grad=float(ge[m].mean()))
    return r
SPLIT={'dev':0,'test':1}.get(os.environ.get('SPLIT'))
CROP=os.environ.get('FULL')!='1'
def job(a):
    i,ev,names,save=a; cv2.setNumThreads(2); import methods as X, m2, net
    n,wb=load(SC[i]); c=X.cells(n); L=np.percentile(c.max(-1),99.9)/2**ev
    x=np.minimum(n/L,1.).astype(np.float32); t=(c/L*wb).astype(np.float32); cm=X.cellmask(x); cnt=cm.sum(-1)
    if CROP:
        q=1024; a_=cv2.boxFilter((cnt>0).astype(np.float32),-1,(q,q),normalize=False,borderType=cv2.BORDER_CONSTANT); hh,ww=cnt.shape
        a_=a_[q//2:hh-q//2+1,q//2:ww-q//2+1]; y0,x0=np.unravel_index(a_.argmax(),a_.shape); y0=min(y0,hh-q); x0=min(x0,ww-q)
        sl=(slice(y0,y0+q),slice(x0,x0+q)); c,t,cnt=c[sl],t[sl],cnt[sl]; x=np.ascontiguousarray(x[2*y0:2*(y0+q),2*x0:2*(x0+q)])
    bad=cv2.dilate((c.max(-1)>.95).astype(np.uint8),np.ones((7,7),np.uint8))>0; use=~bad
    res=[]
    for m in names:
        s=time.time(); p=X.METHODS[m](x,wb).astype(np.float32); dt=time.time()-s
        assert np.isfinite(p).all(),(m,i,ev)
        # where nothing is clipped only 'fade' and 'lkr' may change pixels
        res.append(dict(scene=i,ev=ev,method=m,sec=dt,**{'s':score(p,t,cnt,use)}))
        if save: np.save(f'{S}/out/p_{i}_{ev}_{m}.npy',p[::1].astype(np.float16))
    return res
if __name__=='__main__':
    import methods as X, m2, net
    names=sys.argv[1].split(',') if len(sys.argv)>1 and sys.argv[1]!='all' else list(X.METHODS); evs=[.5,1.5]
    t0=time.time(); part=[int(v) for v in sys.argv[2].split('/')] if len(sys.argv)>2 else [0,1]; jobs=[(i,e,names,False) for i in range(len(SC)) for e in evs if SPLIT is None or i%2==SPLIT][part[0]::part[1]]
    R=[]
    with Pool(4) as p:
        for z in p.imap_unordered(job,jobs): R+=z; print(len(R)//len(names),'/',len(jobs),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(R,open(f'{S}/out/res.json','w')); print('wall',round(time.time()-t0),'s')
    for split,sel in(('dev',0),('test',1)):
        for k in('1','2','3','all'):
            q=[r for r in R if r['scene']%2==sel and k in r['s']]
            if not q: continue
            print(f'\n{split}: clipped channels {k}, {len(q)//len(names)} cases  (mean over cases)')
            for m in names:
                z=[r['s'][k] for r in q if r['method']==m]; print(f'  {m:8s}'+' '.join(f"{f} {np.mean([v[f] for v in z]):.3f}" for f in('rmse','bias','level','colour','colour95','grad')))
    print({m:round(np.mean([r['sec'] for r in R if r['method']==m]),2) for m in names})
