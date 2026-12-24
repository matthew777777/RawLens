from zipbase import *
_R=R; exec(open('ge2.py').read()); R=_R; exec(open('gm.py').read()); import os
def quad(gt):
    Y=torch.arange(gt.shape[1])[:,None]//2%2; X=torch.arange(gt.shape[2])[None]//2%2; qr=((Y==0)&(X==0)).float(); qb_=((Y==1)&(X==1)).float(); qg=1-qr-qb_
    a=torch.arange(-3,4).float(); k=torch.exp(-(a**2)/(2*.8**2)); k=(k[:,None]*k[None])[None,None]; cv=lambda x:F.conv2d(F.pad(x[:,None],(3,)*4,mode='reflect'),k)[:,0]
    o=[torch.where(m[None]>0,gt[...,i],cv(gt[...,i]*m)/cv(m[None].expand(gt.shape[0],-1,-1))) for i,m in((0,qr),(1,qg),(2,qb_))]
    return torch.where(R,o[0],torch.where(B,o[2],o[1])).clamp(0,1)
BASE=KE[os.environ.get('BASE','ra k2 s.7 pw.8')]
def mk(n):
    def f(c,g):
        e=gE(c,G,**BASE); r=wgeo(c,e,.1); k=dict(GM[n] or {}); y=k.pop('Y',0); return r if GM[n] is None else guardM(c,e,r,wb=g if y else None,**k)
    return f
def oldg(c,g): return base(c,g,0) if base.__code__.co_argcount>1 else base(c)
V={'RCD':lambda c,g:rcdwb(c,g,0),'MHC':lambda c,g:mhc(c)}
for n in GM: V['new '+n]=mk(n)
def guard3(c,ge,rgb,T=.08,clip=.9,gain=2.,tau=.25,nf=.002):
    g4=.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)); rho=(c+.002)/(g4+.002); lap=(rho-.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2))).abs()
    sub=lambda x,dy,dx:x[...,dy::8,dx::8]; lvl=.25*(sub(c,0,0)+sub(c,0,1)+sub(c,1,0)+sub(c,1,1))+.002
    hf=(sub((ge-g4).abs(),0,0)+sub((ge-g4).abs(),1,1))/lvl; mx=c
    for d in((0,1),(1,0)): mx=torch.stack([S(mx,d[0]*k,d[1]*k) for k in range(-3,5)]).max(0)[0]
    ok=(sub(mx,0,0)<clip).float(); fl=((sub(lap,0,0)+sub(lap,1,1))*hf/(hf+.1)>T).float()*ok
    bx=lambda x,r:F.avg_pool2d(F.pad(x[:,None],(r,)*4,mode='replicate'),2*r+1,1)[:,0]
    five=lambda z,dy,dx:sum(sub(S(z,a,b),dy,dx) for a,b in((0,0),(-2,0),(2,0),(0,-2),(0,2)))*ok
    k=1/(1+(gain*bx(fl,3))**2); mr=(bx(five(c,0,0),1)+.01)/(bx(five(g4,0,0),1)+.01); mb=(bx(five(c,1,1),1)+.01)/(bx(five(g4,1,1),1)+.01)
    k=torch.where(bx(ok,1)>0,k,1.); up=lambda x:x.repeat_interleave(8,-1).repeat_interleave(8,-2); K=1-up(k)
    o=[None,rgb[...,1],None]
    for i,m in((0,mr),(2,mb)):
        l=torch.log2((rgb[...,i]+nf)/(rgb[...,1]+nf)); d=l-torch.log2(up(m)); d=d*(1-K/(1+(d/tau)**2)); o[i]=(rgb[...,1]+nf)*torch.exp2(d)*up(m)-nf
    return torch.stack(o,-1)
def guard(c,ge,rgb):      # 8x8 px blocks as in the shaders
    g4=.25*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)); rho=(c+.002)/(g4+.002); lap=(rho-.25*(S(rho,-2,0)+S(rho,2,0)+S(rho,0,-2)+S(rho,0,2))).abs()
    sub=lambda x,dy,dx:x[...,dy::8,dx::8]; lvl=.25*(sub(c,0,0)+sub(c,0,1)+sub(c,1,0)+sub(c,1,1))+.002
    hf=((ge-g4).abs()[...,0::8,0::8]+(ge-g4).abs()[...,1::8,1::8])/lvl; fl=((sub(lap,0,0)+sub(lap,1,1))*hf/(hf+.1)>.08).float()
    bx=lambda x,r:F.avg_pool2d(F.pad(x[:,None],(r,)*4,mode='replicate'),2*r+1,1)[:,0]
    m=lambda M,x:F.avg_pool2d(torch.where(M,x,0.)[:,None],8)[:,0]*4
    k=1/(1+4*bx(fl,3)**2); mr=(bx(m(dgm.R,c),1)+.002)/(bx(m(dgm.R,g4),1)+.002); mb=(bx(m(dgm.B,c),1)+.002)/(bx(m(dgm.B,g4),1)+.002)
    up=lambda x:x.repeat_interleave(8,-1).repeat_interleave(8,-2)
    w=torch.tensor([.2126,.7152,.0722]); t=torch.stack([up(mr),torch.ones_like(c),up(mb)],-1); t=t*((rgb@w)/(t@w))[...,None]; k=up(k)[...,None]
    return k*rgb+(1-k)*t
def geo_ratio(c,e):
    o=[None,e,None]
    for i,M in((0,dgm.R),(2,dgm.B)): o[i]=(e+.002)*dgm.lat(torch.where(M,c+.002,0.))/dgm.lat(torch.where(M,e+.002,0.))-.002
    return torch.stack(o,-1).clamp(0,4)
def _bc(f):
    return f
V['today']=lambda c,g:guard(c,dgm.eg(c),geo_ratio(c,dgm.eg(c)))
def _g3(c,g): e=gE(c,G,**BASE); return guard3(c,e,wgeo(c,e,.1),T=.04,gain=4.,tau=.25)
V['area guard']=_g3
def st(o,t):
    s=score(o,t)[0]; e=torch.maximum((o[1]-t[1]).abs(),(o[2]-t[2]).abs())[:,8:-8,8:-8]; tc=torch.cat([t[1].flatten(),t[2].flatten()]); oc=torch.cat([o[1].flatten(),o[2].flatten()]); return torch.stack([s[0],s[1],(e>.05).float().mean()*100,(e>.1).float().mean()*100,(tc*oc).sum()/(tc*tc).sum(),s[2]])
its_=[x for i,x in enumerate(its) if i%2==0]
print('%-12s %s'%('','QUAD: Y C bad%.05 bad%.1 sat zip | BAYER same')); 
for n in os.environ['VN'].split(','):
    a=[];b=[]
    with torch.no_grad():
        for s,gt,g in its_:
            gt=torch.tensor(gt.astype(np.float32))[None]; t=ycc(gt,g); a.append(st(ycc(V[n](quad(gt),g),g),t)); b.append(st(ycc(V[n](mosaic(gt),g),g),t))
    q=lambda v:'%.2f %.2f %5.2f %5.2f %.3f %.2f'%tuple(torch.stack(v).mean(0).tolist()); print('%-12s %s | %s'%(n,q(a),q(b)),flush=True)
