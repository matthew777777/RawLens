# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import sys,os,time,random,numpy as np,cv2,torch,torch.nn.functional as F
from net import *
torch.set_num_threads(2); name=sys.argv[1]; mins=float(sys.argv[2]); init=sys.argv[3] if len(sys.argv)>3 else None
HERE=os.path.dirname(os.path.abspath(__file__)); h=lambda p:int(os.path.basename(p)[:8],16)%20
L=[os.path.expanduser(f'~/RawLens-prior/data/oi10k/{l.strip()}.jpg') for l in open(os.path.join(HERE,'data-manifest.txt')) if l[0]!='#']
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
        paper=R.random()<.35                       # photos that already hold white areas: skipped before, so white was never learned
        for _ in range(8):
            x=cv2.imread(s.l[i%len(s.l)],cv2.IMREAD_REDUCED_COLOR_2); i=R.randrange(len(s.l))
            if x is None: continue
            x=x[...,::-1]; hh,ww=x.shape[:2]
            if hh>ww: x=np.rot90(x); hh,ww=ww,hh
            f=max(BH/hh,BW/ww); f=max(f,min(1,f*R.uniform(1.,1.3))); x=cv2.resize(x,(max(BW,int(ww*f+.5)),max(BH,int(hh*f+.5))),interpolation=cv2.INTER_AREA)
            y0=R.randint(0,x.shape[0]-BH); x0=R.randint(0,x.shape[1]-BW); x=x[y0:y0+BH,x0:x0+BW]
            w=(x.max(-1)>=250).mean()
            if w<.03 and not paper or paper and .05<w<.7: break
        if R.random()<.5: x=x[:,::-1]
        if R.random()<.5: x=x[::-1]
        return x
    def sub(s): return [s.p.submit(s.one,s.R.randrange(len(s.l)),s.R.getrandbits(40)) for _ in range(s.bs)]
    def get(s): f=s.q.pop(0); s.q.append(s.sub()); return torch.from_numpy(np.stack([z.result() for z in f]))
def synth(x,dev):
    """uint8 photos -> linear sensor values with 1 = clip (truth goes on above 1)"""
    x=x.to(dev).permute(0,3,1,2).float(); N=x.shape[0]; U=lambda a,b,*s:torch.rand(N,*(s or (1,1,1)),device=dev)*(b-a)+a; G=lambda s,*z:torch.randn(N,*z,device=dev)*s
    bad=F.max_pool2d((x.amax(1,keepdim=True)>=250).float(),5,1,2); white=(-F.max_pool2d(-(x.amin(1,keepdim=True)>=248).float(),3,1,1)); z=x/255; z=torch.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4)
    k=U(0,1); z=(1-k)*z+k*(.5-torch.sin(torch.asin(1-2*z.clamp(0,1))/3)); z=z.clamp(min=1e-6)**U(.95,1.15)
    I=torch.eye(3,device=dev); C=I+U(.4,1.1,1,1)*(torch.from_numpy(CCM).to(dev)-I)+G(.08,3,3); C=C/C.sum(2,keepdim=True); M=torch.linalg.inv(C.cpu()).to(dev)
    grey=z.mean(1,keepdim=True); z=(grey+(z-grey)*torch.where(U(0,1)<.25,U(1.,1.6),torch.ones_like(k))).clamp(min=1e-6)      # strong colours too
    ys_=torch.arange(BH,device=dev).view(1,1,-1,1).float(); xs_=torch.arange(BW,device=dev).view(1,1,1,-1).float()
    # white things beside strong colours: one object of the photo loses its colour, or a white sheet lies on it
    def pt(): i=torch.randint(0,BH*BW,(N,),device=dev); return i//BW,i%BW
    def tint(): c=G(.45,3,1,1)*(U(0,1)<.5).float(); return torch.exp(c-c.mean(1,keepdim=True)+G(.03,3,1,1))
    # sky with a low sun: colour and light change smoothly from the sun outwards, the photo stays below a rough skyline
    X0,Y0=xs_.sub(U(0,BW)),ys_.sub(U(.3*BH,.95*BH)); el=U(1.,2.5); rr=torch.sqrt((X0/el)**2+Y0**2+25.); sun=torch.exp(-rr/U(25,160)); warm_=torch.cat([U(.2,1.1),U(-.1,.25),U(-1.3,-.1)],1); cool=torch.cat([U(-.6,.1),U(-.1,.1),U(-.05,.5)],1); mixc=torch.exp(-rr/U(40,250))
    sky_=torch.exp(U(1.,4.)*sun+mixc*warm_+(1-mixc)*cool)*(1+.25*F.interpolate(torch.randn(N,1,5,7,device=dev),size=(BH,BW),mode='bicubic',align_corners=False)*(U(0,1)<.5).float())
    pale=(U(0,1)<.4).float(); sky_=torch.exp(torch.log(sky_.clamp(min=1e-4))*(1-pale*U(.55,.9)))
    line=U(.45*BH,1.05*BH)+F.interpolate(torch.randn(N,1,1,24,device=dev),size=(1,BW),mode='bicubic',align_corners=False)*U(2,30); hs=(U(0,1)<.22).float(); Ms=torch.sigmoid((line-ys_)/1.5)*hs; lum_=z.mean(1,keepdim=True)
    z=z*(1-Ms)+Ms*(sky_.clamp(min=1e-3)*U(.15,.6)); bad=bad*(Ms<.02).float(); white=white*(Ms<.02).float()
    lz=torch.log(z); ch=lz-lz.mean(1,keepdim=True)
    for p_ in(.3,.12):
        yy_,xx_=pt(); c0=ch[torch.arange(N,device=dev),:,yy_,xx_][:,:,None,None]; d=((ch-c0)**2).sum(1,keepdim=True); M_=F.avg_pool2d((d<U(.03,.3)).float(),5,1,2)*(U(0,1)<p_).float()*(1-hs)
        gz=z.mean(1,keepdim=True); z=z*(1-M_)+M_*gz*U(1.,3.)*tint(); bad=bad*(1-(M_>0).float()); white=white*(1-(M_>0).float())
    a_=U(0,3.1416); Y=torch.arange(BH,device=dev).view(1,1,-1,1)-U(0,BH); X_=torch.arange(BW,device=dev).view(1,1,1,-1)-U(0,BW); u_=(X_*torch.cos(a_)+Y*torch.sin(a_))/U(20,330); v_=(Y*torch.cos(a_)-X_*torch.sin(a_))/U(20,330)
    e_=U(1,5); M_=torch.sigmoid((1-(u_.abs()**(2*e_)+v_.abs()**(2*e_)))*12)*(U(0,1)<.35).float()*(1-hs); top_=z.mean(1).flatten(1)[:,::7].quantile(.98,1).view(-1,1,1,1).clamp(min=.05)
    z=z*(1-M_)+M_*top_*U(.4,3.)*tint()*(1+.3*U(-1,1)*u_.clamp(-1,1))*(.9+.2*(gz/top_).clamp(0,1)); bad=bad*(M_<.02).float(); white=white*(M_<.02).float()
    a_=G(.25,1,1,1); Y=ys_-U(.2*BH,.8*BH); X_=xs_-U(.2*BW,.8*BW); u_=(X_*torch.cos(a_)+Y*torch.sin(a_))/U(110,420); v_=(Y*torch.cos(a_)-X_*torch.sin(a_))/U(90,320); M_=torch.sigmoid((1-(u_.abs()**8+v_.abs()**8))*12)*(U(0,1)<.14).float()*(1-hs)
    warm=(U(0,1)<.6).float(); c=warm*torch.cat([U(-.05,.05),U(-.25,0.),U(-1.5,0.)],1)+(1-warm)*G(.35,3,1,1); ink=torch.sigmoid((z.mean(1,keepdim=True)/top_-U(.04,.35))*U(15,60)); lit=torch.exp(U(-.3,.3)*u_.clamp(-1.5,1.5)+U(-.3,.3)*v_.clamp(-1.5,1.5))
    z=z*(1-M_)+M_*torch.exp(c)*top_*U(.7,3.)*lit*(ink+(1-ink)*U(.03,.3)); bad=bad*(M_<.02).float(); white=white*(M_<.02).float()
    z=torch.einsum('nij,njhw->nihw',M,z).clamp(min=1e-4)
    cast=torch.cat([G(.12,1,1,1),torch.zeros(N,1,1,1,device=dev),G(.12,1,1,1)],1); z=z*2**cast
    yy=torch.arange(BH,device=dev).view(1,1,-1,1); xx=torch.arange(BW,device=dev).view(1,1,1,-1); r=U(30,180)
    z=z*(1+(U(0,1)<.35).float()*U(.3,2.5)*torch.exp(-((yy-U(0,BH))**2+(xx-U(0,BW))**2)/(2*r*r)))
    day=(U(0,1)<.85).float(); wb=torch.cat([day*U(1.3,2.6)+(1-day)*U(1,1.4),torch.ones(N,1,1,1,device=dev),day*U(1.25,2.6)+(1-day)*U(2,3.4)],1)
    raw=z/wb; top=raw.amax(1).flatten(1)[:,::7].sort(1).values; q=(U(.985,.9995)[:,0,0,0]*(top.shape[1]-1)).long(); lim=top.gather(1,q[:,None])[:,0].view(-1,1,1,1)/2**U(.1,2.2); raw=raw/lim.clamp(min=1e-4)
    a=10**U(-5,-2.7); raw=raw+torch.randn_like(raw)*torch.sqrt(a*raw.clamp(0,1)+a*a)
    return raw.clamp(min=1e-3),torch.log(wb),(1-bad)+2*white*bad          # 1: truth known, 2: only known to be white
class REAL:
    """the tuning raws (even benchmark scenes), true sensor values, small copies in memory"""
    def __init__(s,ids,seed):
        import bench,methods as X; s.R=random.Random(seed); s.d=[]
        f_='out/real_small.npz'                    # small copies only: the disk is nearly full
        if os.path.exists(f_): q=np.load(f_); s.d=[(q[f'c{i}'].astype(np.float32),q[f'b{i}'],q[f'w{i}']) for i in ids]; return
        for i in ids:
            n,wb=bench.load(bench.SC[i]); os.remove(bench.cache(bench.SC[i])); c=X.cells(n); f=1000/max(c.shape); bad=(c.max(-1)>.95).astype(np.float32)
            wh=(int(c.shape[1]*f),int(c.shape[0]*f)); s.d.append((cv2.resize(c.astype(np.float32),wh,interpolation=cv2.INTER_AREA),cv2.resize(bad,wh,interpolation=cv2.INTER_AREA)>0,wb))
        np.savez(f_,**{f'{k}{i}':v for i,z in zip(ids,s.d) for k,v in zip('cbw',(z[0].astype(np.float16),z[1],z[2]))})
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
    v=t.clamp(max=1.); B=random.choice((2,2,3,4)) if net.training else 2; xc=feats(v,lw,B); f=calm(net(xc),xc[0]); o=apply(v,lw,f,B); T=torch.log(t.clamp(min=EPS))+lw
    m=soft(v); only=(ok>1.5).float(); w=m.amax(1,keepdim=True)*(ok>.5).float(); n=m.sum(1,keepdim=True); w=w*(1+.5*(n<1.5).float()); W_=w.sum((1,2,3))+120
    bl=lambda x:F.avg_pool2d(x,3,1,1)
    P,Q=bl(o),bl(T); lp,lt=P.mean(1,keepdim=True),Q.mean(1,keepdim=True); cp,ct=P-lp,Q-lt
    ce=torch.sqrt(((cp-ct)**2).sum(1,keepdim=True)+1e-5); le=((lp-lt).abs()+.35*F.relu(lt-lp)*(n>2.5).float())*(1-only)
    ov=F.relu(torch.sqrt((cp**2).sum(1,keepdim=True)+1e-5)-torch.sqrt((ct**2).sum(1,keepdim=True)+1e-5))                      # more colour than the truth: worse than less
    dx=lambda x:x[...,1:]-x[...,:-1]; dy=lambda x:x[...,1:,:]-x[...,:-1,:]; E=P-Q
    g=(dx(E).abs().mean(1,keepdim=True)*w[...,1:]).sum((1,2,3))+(dy(E).abs().mean(1,keepdim=True)*w[...,1:,:]).sum((1,2,3))
    pt=0
    for k in(6,12,24):
        Wk=F.avg_pool2d(w,k)+1e-6; Ek=F.avg_pool2d(E*w,k)/Wk; ok_=(Wk>.3).float()
        for q_,m_ in((dx(Ek),ok_[...,1:]*ok_[...,:-1]),(dy(Ek),ok_[...,1:,:]*ok_[...,:-1,:])): a_=q_.abs().mean(1,keepdim=True); pt=pt+((a_+4*a_*a_)*m_).sum()/(m_.sum()+20)
    s=lambda x:((x*w).sum((1,2,3))/W_).mean()
    if parts: return s(ce),s(le),s(ov)
    return 1.5*s(ce)+s(le)+.15*s(ov)+2*(g/W_).mean()+.6*pt
def busy():
    """an app build runs, or the Mac is short of memory (it crashed from that on 2026-12-25)"""
    import subprocess,re
    if subprocess.run(['pgrep','-f','org.gradle.appname=gradl[e]w'],capture_output=True).returncode==0: return 'build running'
    free=int(re.search(r'(\d+)%',subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True).stdout)[1])
    m=float(re.search(r'used = ([\d.]+)M',subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True).stdout)[1])
    return f'swap {m:.0f} MB, free {free} %' if m>int(os.environ.get('SWAP','7000')) or free<12 or __import__('shutil').disk_usage('/System/Volumes/Data').free<2.5e9 else ''
if __name__=='__main__':
    dev='mps'; torch.manual_seed(1); ch=(24,32,48,64,96,96); net=HlNet(ch).to(dev); ema=HlNet(ch).to(dev); step=0
    if init: net.load_state_dict(torch.load(f'nets/{init}.pt')['ema'])
    ema.load_state_dict(net.state_dict()); print('params',sum(p.numel() for p in net.parameters()),'train',len(TR),'val',len(VA),flush=True)
    real=REAL(range(0,29,2),3); dl=DEC(TR,6,1); vd=DEC(VA,8,0,5); torch.manual_seed(7); vl=[tuple(t.cpu() for t in synth(torch.from_numpy(np.stack([vd.one(j*8+q,j*8+q) for q in range(8)])),dev)) for j in range(12)]
    step=int(sys.argv[4]) if len(sys.argv)>4 else 0                     # go on after a stop: same learning rate as before
    opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4); t0=time.time(); el=0; last=t0; run_=[]
    if os.path.exists(f'nets/{name}.state'): q=torch.load(f'nets/{name}.state',map_location=dev,weights_only=False); net.load_state_dict(q['net']); ema.load_state_dict(q['ema']); opt.load_state_dict(q['opt']); step=q['step']; print('back at step',step,flush=True)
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
            net.train(); opt.zero_grad(); l=0                      # two halves: half the memory
            for h_ in(slice(0,None,2),slice(1,None,2)): q_=loss(net,*(x[h_] for x in b))/2; q_.backward(); l=l+q_.detach()
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if torch.isfinite(gn): opt.step()
            if step%50==0: torch.mps.empty_cache()
            step+=1; d=min(.998,step/(step+20))
            with torch.no_grad():
                for p,q in zip(ema.parameters(),net.parameters()): p.lerp_(q,1-d)
            if step%20==0: run_.append(float(l.detach()))
            if time.time()-last>60: last=time.time(); print(f'{el*mins:.1f} min step {step} loss {np.mean(run_[-50:] or [0]):.4f} val colour/level/over',val().round(4),flush=True)
    print('done',step,val().round(4))
