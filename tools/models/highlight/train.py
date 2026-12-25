# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import sys,os,time,random,numpy as np,cv2,torch,torch.nn.functional as F
from net import *
torch.set_num_threads(2); name=sys.argv[1]; mins=float(sys.argv[2]); init=sys.argv[3] if len(sys.argv)>3 else None
L=[l.strip() for l in open(os.path.expanduser('~/RawLens-prior/data/oi10k_clean.txt'))]; h=lambda p:int(os.path.basename(p)[:8],16)%20
TR=[p for p in L if h(p)>0]; VA=[p for p in L if h(p)==0]
BH,BW=320,448
CCM=np.float32([[1.7,-.55,-.15],[-.2,1.55,-.35],[.02,-.5,1.48]])
class DEC:
    """one thread pool that only decodes and crops (uint8)"""
    def __init__(s,l,bs,tr,seed=0):
        from concurrent.futures import ThreadPoolExecutor
        cv2.setNumThreads(1); s.l,s.bs,s.tr,s.R=l,bs,tr,random.Random(seed); s.p=ThreadPoolExecutor(3); s.q=[]
        if tr: s.q=[s.sub() for _ in range(3)]
    def one(s,i,seed):
        R=random.Random(seed)
        for _ in range(8):
            x=cv2.imread(s.l[i%len(s.l)],cv2.IMREAD_REDUCED_COLOR_2); i=R.randrange(len(s.l))
            if x is None: continue
            x=x[...,::-1]; hh,ww=x.shape[:2]
            if hh>ww: x=np.rot90(x); hh,ww=ww,hh
            f=max(BH/hh,BW/ww); f=max(f,min(1,f*R.uniform(1.,1.3))); x=cv2.resize(x,(max(BW,int(ww*f+.5)),max(BH,int(hh*f+.5))),interpolation=cv2.INTER_AREA)
            y0=R.randint(0,x.shape[0]-BH); x0=R.randint(0,x.shape[1]-BW); x=x[y0:y0+BH,x0:x0+BW]
            if (x.max(-1)>=250).mean()<.03: break
        if R.random()<.5: x=x[:,::-1]
        if R.random()<.5: x=x[::-1]
        return x
    def sub(s): return [s.p.submit(s.one,s.R.randrange(len(s.l)),s.R.getrandbits(40)) for _ in range(s.bs)]
    def get(s): f=s.q.pop(0); s.q.append(s.sub()); return torch.from_numpy(np.stack([z.result() for z in f]))
def synth(x,dev):
    """uint8 photos -> linear sensor values with 1 = clip (truth goes on above 1)"""
    x=x.to(dev).permute(0,3,1,2).float(); N=x.shape[0]; U=lambda a,b,*s:torch.rand(N,*(s or (1,1,1)),device=dev)*(b-a)+a; G=lambda s,*z:torch.randn(N,*z,device=dev)*s
    bad=F.max_pool2d((x.amax(1,keepdim=True)>=250).float(),5,1,2); z=x/255; z=torch.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4)
    k=U(0,1); z=(1-k)*z+k*(.5-torch.sin(torch.asin(1-2*z.clamp(0,1))/3)); z=z.clamp(min=1e-6)**U(.95,1.15)
    I=torch.eye(3,device=dev); C=I+U(.4,1.1,1,1)*(torch.from_numpy(CCM).to(dev)-I)+G(.08,3,3); C=C/C.sum(2,keepdim=True); M=torch.linalg.inv(C.cpu()).to(dev)
    grey=z.mean(1,keepdim=True); z=(grey+(z-grey)*torch.where(U(0,1)<.25,U(1.,1.6),torch.ones_like(k))).clamp(min=1e-6)      # strong colours too
    z=torch.einsum('nij,njhw->nihw',M,z).clamp(min=1e-4)
    cast=torch.cat([G(.12,1,1,1),torch.zeros(N,1,1,1,device=dev),G(.12,1,1,1)],1); z=z*2**cast
    yy=torch.arange(BH,device=dev).view(1,1,-1,1); xx=torch.arange(BW,device=dev).view(1,1,1,-1); r=U(30,180)
    z=z*(1+(U(0,1)<.35).float()*U(.3,2.5)*torch.exp(-((yy-U(0,BH))**2+(xx-U(0,BW))**2)/(2*r*r)))
    day=(U(0,1)<.85).float(); wb=torch.cat([day*U(1.3,2.6)+(1-day)*U(1,1.4),torch.ones(N,1,1,1,device=dev),day*U(1.25,2.6)+(1-day)*U(2,3.4)],1)
    raw=z/wb; top=raw.amax(1).flatten(1)[:,::7].sort(1).values; q=(U(.985,.9995)[:,0,0,0]*(top.shape[1]-1)).long(); lim=top.gather(1,q[:,None])[:,0].view(-1,1,1,1)/2**U(.1,2.2); raw=raw/lim.clamp(min=1e-4)
    a=10**U(-5,-2.7); raw=raw+torch.randn_like(raw)*torch.sqrt(a*raw.clamp(0,1)+a*a)
    return raw.clamp(min=1e-3),torch.log(wb),1-bad
class REAL:
    """the tuning raws (even benchmark scenes), true sensor values, small copies in memory"""
    def __init__(s,ids,seed):
        import bench,methods as X; s.R=random.Random(seed); s.d=[]
        for i in ids:
            n,wb=bench.load(bench.SC[i]); c=X.cells(n); f=1000/max(c.shape); bad=(c.max(-1)>.95).astype(np.float32)
            wh=(int(c.shape[1]*f),int(c.shape[0]*f)); s.d.append((cv2.resize(c.astype(np.float32),wh,interpolation=cv2.INTER_AREA),cv2.resize(bad,wh,interpolation=cv2.INTER_AREA)>0,wb))
    def get(s,N,dev):
        T,L,O=[],[],[]; R=s.R; U=R.uniform
        for _ in range(N):
            c,bad,wb=R.choice(s.d)
            if c.shape[0]>c.shape[1]: c,bad=np.rot90(c),np.rot90(bad)
            hh,ww=c.shape[:2]; f=max(BH/hh,BW/ww); f=f*U(1.,1.02) if f>=1 else U(f,1.); h,w=min(hh,int(BH/f)),min(ww,int(BW/f)); y,x=R.randint(0,hh-h),R.randint(0,ww-w)
            z=cv2.resize(np.ascontiguousarray(c[y:y+h,x:x+w]),(BW,BH),interpolation=cv2.INTER_AREA); b=cv2.resize(np.ascontiguousarray(bad[y:y+h,x:x+w]).astype(np.float32),(BW,BH))>0; b=cv2.dilate(b.astype(np.uint8),np.ones((5,5),np.uint8))
            if R.random()<.5: z,b=z[:,::-1],b[:,::-1]
            if R.random()<.5: z,b=z[::-1],b[::-1]
            j=np.float32([2**R.gauss(0,.1),1,2**R.gauss(0,.1)]); g=np.float32([2**R.gauss(0,.15),1,2**R.gauss(0,.15)]); z=z*g; wb=wb*j/g        # other sensors clip in another order
            z=z/max(np.percentile(z.max(-1),U(98.5,99.95))/2**U(.1,2.2),1e-4); a=10**U(-5,-2.7); z=z+np.random.default_rng(R.getrandbits(32)).standard_normal(z.shape)*np.sqrt(a*np.clip(z,0,1)+a*a)
            T.append(np.maximum(z,1e-3).astype(np.float32).transpose(2,0,1)); L.append(np.log(wb).astype(np.float32).reshape(3,1,1)); O.append(1-b.astype(np.float32)[None])
        return tuple(torch.from_numpy(np.stack(q)).to(dev) for q in(T,L,O))
def loss(net,t,lw,ok,parts=False):
    v=t.clamp(max=1.); B=random.choice((2,2,3,4)) if net.training else 2; f=net(feats(v,lw,B)); o=apply(v,lw,f,B); T=torch.log(t.clamp(min=EPS))+lw
    m=soft(v); w=m.amax(1,keepdim=True)*ok; n=m.sum(1,keepdim=True); w=w*(1+.5*(n<1.5).float()); W_=w.sum((1,2,3))+120
    bl=lambda x:F.avg_pool2d(x,3,1,1)
    P,Q=bl(o),bl(T); lp,lt=P.mean(1,keepdim=True),Q.mean(1,keepdim=True); cp,ct=P-lp,Q-lt
    ce=torch.sqrt(((cp-ct)**2).sum(1,keepdim=True)+1e-5); le=(lp-lt).abs()
    ov=F.relu(torch.sqrt((cp**2).sum(1,keepdim=True)+1e-5)-torch.sqrt((ct**2).sum(1,keepdim=True)+1e-5))                      # more colour than the truth: worse than less
    dx=lambda x:x[...,1:]-x[...,:-1]; dy=lambda x:x[...,1:,:]-x[...,:-1,:]; E=P-Q
    g=(dx(E).abs().mean(1,keepdim=True)*w[...,1:]).sum((1,2,3))+(dy(E).abs().mean(1,keepdim=True)*w[...,1:,:]).sum((1,2,3))
    s=lambda x:((x*w).sum((1,2,3))/W_).mean()
    if parts: return s(ce),s(le),s(ov)
    return 1.5*s(ce)+s(le)+.15*s(ov)+2*(g/W_).mean()
def busy():
    """an app build runs, or the Mac is short of memory (it crashed from that on 2026-12-25)"""
    import subprocess,re
    if subprocess.run(['pgrep','-f','org.gradle.appname=gradl[e]w'],capture_output=True).returncode==0: return 'build running'
    m=float(re.search(r'used = ([\d.]+)M',subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True).stdout)[1])
    return f'swap {m:.0f} MB' if m>7000 else ''
if __name__=='__main__':
    dev='mps'; torch.manual_seed(1); ch=(24,32,48,64,96,96); net=HlNet(ch).to(dev); ema=HlNet(ch).to(dev); step=0
    if init: net.load_state_dict(torch.load(f'nets/{init}.pt')['ema'])
    ema.load_state_dict(net.state_dict()); print('params',sum(p.numel() for p in net.parameters()),'train',len(TR),'val',len(VA),flush=True)
    real=REAL(range(0,29,2),3); dl=DEC(TR,6,1); vd=DEC(VA,8,0,5); torch.manual_seed(7); vl=[tuple(t.cpu() for t in synth(torch.from_numpy(np.stack([vd.one(j*8+q,j*8+q) for q in range(8)])),dev)) for j in range(12)]
    step=int(sys.argv[4]) if len(sys.argv)>4 else 0                     # go on after a stop: same learning rate as before
    opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4); t0=time.time(); el=0; last=t0; run_=[]
    if os.path.exists(f'nets/{name}.state'): q=torch.load(f'nets/{name}.state',map_location=dev); net.load_state_dict(q['net']); ema.load_state_dict(q['ema']); opt.load_state_dict(q['opt']); step=q['step']; print('back at step',step,flush=True)
    def val():
        ema.eval()
        with torch.no_grad(): r=np.mean([[float(q) for q in loss(ema,*(x.to(dev) for x in b),parts=True)] for b in vl],0)
        torch.save(dict(ema={k:v.cpu() for k,v in ema.state_dict().items()},ch=ch,step=step),f'nets/{name}.pt'); return r
    while el<1:
        for b in (tuple(torch.cat(q) for q in zip(synth(dl.get(),dev),real.get(4,dev))) for _ in range(10**9)):
            el=step/(mins*110)                                    # planned length in steps, so a pause costs no training
            if step%20==0 and (why:=busy()):                       # leave and free all memory, run.sh starts again from here
                val(); torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),step=step),f'nets/{name}.state'); print('left at step',step,why,time.strftime('%T'),flush=True); os._exit(75)
            if el>=1: break
            for g in opt.param_groups: g['lr']=(1.5e-3 if init else 2e-3)*min(1,(step+1)/200)*(.5+.5*np.cos(np.pi*el))+1e-5
            net.train(); l=loss(net,*(x.to(dev) for x in b)); opt.zero_grad(); l.backward(); gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if torch.isfinite(gn): opt.step()
            step+=1; d=min(.998,step/(step+20))
            with torch.no_grad():
                for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,1-d)
            if step%20==0: run_.append(float(l.detach()))
            if time.time()-last>60: last=time.time(); print(f'{el*mins:.1f} min step {step} loss {np.mean(run_[-50:] or [0]):.4f} val colour/level/over',val().round(4),flush=True)
    print('done',step,val().round(4))
