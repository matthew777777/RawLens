from guard import *
import itertools
rng=np.random.default_rng(1)
gz=zone(512); cz=zone(512,(0.9,0.45,0.15)); cz2=zone(512,(0.2,0.5,0.9))
pc=pixel_cfa()[1000-32:1250+32,3000-32:3250+32]
imgs=[]
for name,p,bl,wh in A.imgs:
    if wh is None: wh=float(P.load_pgm(os.path.join(D,p))[0].max())
    imgs.append(P.make_gt(os.path.join(D,p),bl,wh))
mos=[P.mosaic(g) for g in imgs]; mosn=[noisy(m,rng) for m in mos]
def panel(rgb):   # moire = colour VARIATION on the bottom grey panel (crop rows 160..245)
    y,cb,cr=V.ycc(rgb); s=slice((24+160)//2,(24+245)//2); x=slice(12,12+125)
    return (cb[s,x].std()+cr[s,x].std())
def evalf(name,f):
    fz=chroma420(f(P.mosaic(gz)))[8:-8,8:-8].mean()
    cs=[V.score(f(P.mosaic(z)),z)[1] for z in (cz,cz2)]
    sat=np.mean([chroma420(f(P.mosaic(z)))[8:-8,8:-8].mean()/chroma420(z)[8:-8,8:-8].mean() for z in (cz,cz2)])
    cl=np.mean([V.score(f(m),g)[1] for m,g in zip(mos,imgs)]); cn=np.mean([V.score(f(m),g)[1] for m,g in zip(mosn,imgs)])
    yl=np.mean([V.score(f(m),g)[0] for m,g in zip(mos,imgs)])
    print(f'{name:28s} greyZP {fz*1000:5.2f} colZP C {np.mean(cs):5.2f} sat {sat:5.3f} | panel moire {panel(f(pc))*1000:5.2f} | imgs C {cl:5.2f}/{cn:5.2f} Y {yl:5.2f}',flush=True)
evalf('MHC',lambda c:A.app_chroma(c,A.app_green(c)))
evalf('DualGreen',G4.x2)
evalf('RCD',lambda c:np.clip(P.rcd(c),0,1))
for T,nf,mode in itertools.product([0.05,0.1,0.2],[0.002,0.01],['grey','lp']):
    evalf(f'ratio T{T} nf{nf} {mode}',lambda c:rguard(c,T,mode,nf))
