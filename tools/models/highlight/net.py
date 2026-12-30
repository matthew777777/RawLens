# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""HlNet: a small U-Net on block statistics predicts, for the clipped pixels of every block, their colour (log R-G, log B-G), one slope and the
level of the fully clipped core. The per-pixel rule below does the rest from the channels that survived."""
import os,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
LO,HI,EPS=.93,.985,1e-3          # what the network calls clipped
LEV=6; NV=LEV+3; OUT=2*NV+4      # votes for each of two colours: 6 distances, the whole image, white, the plain rule
def soft(v): t=((v-LO)/(HI-LO)).clamp(0,1); return t*t*(3-2*t)
def pool(x,b): return F.avg_pool2d(x,b,ceil_mode=True,count_include_pad=False)
def soft2(v,lo,hi): t=((v-lo)/(hi-lo)).clamp(0,1); return t*t*(3-2*t)
def gb(x,s):
    s=float(s); r=max(1,int(np.ceil(2.5*s))); r=min(r,min(x.shape[2:])-1); k=torch.exp(-.5*(torch.arange(-r,r+1,device=x.device).float()/s)**2); k=k/k.sum(); c=x.shape[1]; y=F.pad(x,(r,r,r,r),mode='replicate')
    return F.conv2d(F.conv2d(y,k.view(1,1,1,-1).expand(c,1,1,-1),groups=c),k.view(1,1,-1,1).expand(c,1,-1,1),groups=c)
def soften(x):
    """1 2 1, twice: a coarse level enlarged as it is would end its vote at a block edge and paint a patch"""
    for _ in range(2): p=F.pad(x,(1,1,1,1),mode='replicate'); p=(p[...,:-2]+2*p[...,1:-1]+p[...,2:])/4; x=(p[:,:,:-2]+2*p[:,:,1:-1]+p[:,:,2:])/4
    return x
def plain(v,lwb,b,sig=(48,24,8,3),shr=.02):
    """The plain rule: mean colour of the bright neighbours, from wide to narrow windows, and how much they disagree. The network sees it and votes on it."""
    m=soft2(v,.98,.988); l=torch.log(v.clamp(min=EPS))+lwb; hot=(m.amax(1,keepdim=True)>0).float(); near=F.max_pool2d(hot,3,1,1); br=((v.amax(1,keepdim=True)-.35)/.6).clamp(0,1)**8+1e-7
    q1=(1-near)*br; q2=(1-F.max_pool2d((torch.maximum(m[:,:1],m[:,2:])>0).float(),3,1,1))*br; gm=l[:,1:2]-.5*(l[:,:1]+l[:,2:]); wc=l[:,:1]-l[:,2:]
    S=torch.cat([pool(q,b) for q in(q1,q1*gm,q1*(gm*gm+.25*wc*wc),q2,q2*wc,q1*wc)],1); M=S.mean((2,3),keepdim=True); ix=((1,0),(4,3),(2,0),(5,0)); r=[M[:,i:i+1]/(M[:,j:j+1]+1e-3) for i,j in ix]
    for s in sig:
        s=min(s,min(S.shape[2:])/3); B=gb(S,s)
        for k,(i,j) in enumerate(ix): q=B[:,j:j+1]; t=q/(q+shr); r[k]=t*B[:,i:i+1]/(q+1e-8)+(1-t)*r[k]
    return torch.cat([r[0],r[1],(r[2]-r[0]**2-.25*r[3]**2).clamp(min=0).add(1e-6).sqrt()],1)
def feats(v,lwb,b):
    """v (N,3,H,W) sensor values, 1 = clip; lwb (N,3,1,1) log white-balance gains; b block size. Returns 17 statistics + the plain rule, donors, plain rule."""
    m=soft(v); l=torch.log(v.clamp(min=EPS))+lwb; a=m.amax(1,keepdim=True); hot=(a>0).float()
    near=F.max_pool2d(hot,3,1,1); top=v.amax(1,keepdim=True); q=(1-near)*top*top+1e-6            # donors: bright, not beside a clipped pixel
    c=torch.cat([l[:,:1]-l[:,1:2],l[:,2:]-l[:,1:2],l.mean(1,keepdim=True)],1)
    Q=pool(q,b); don=pool(c*q,b)/Q; h=pool(hot,b); hq=hot+1e-6; clp=pool(l*hq,b)/pool(hq,b); al=pool(m,b)
    lw=lwb[:,[0,2]].expand(-1,-1,*Q.shape[2:]); x=torch.cat([don[:,:2],don[:,2:]*.5,Q.sqrt(),h,clp*.5,al,pool(l,b)*.5,F.max_pool2d(top,b,ceil_mode=True),lw],1)     # 3+1+1+3+3+3+1+2 = 17
    # donors: green against red + blue where all three are measured; red against blue also where only green is lost
    br=((top-.35)/.4).clamp(0,1)**2+1e-7; q1=(1-near)*br; mrb=torch.maximum(m[:,:1],m[:,2:]); q2=(1-F.max_pool2d((mrb>0).float(),3,1,1))*br
    gm=l[:,1:2]-.5*(l[:,:1]+l[:,2:]); wc=l[:,:1]-l[:,2:]
    S=torch.cat([pool(q1,b),pool(q1*gm,b),pool(q2,b),pool(q2*wc,b)],1); C=[]; H_,W_=S.shape[2:]; P=S
    for j in range(LEV):                                                                         # pyramid of block sums
        C.append(P if j==0 else F.interpolate(soften(P),size=(H_,W_),mode='bilinear',align_corners=False))
        P=F.avg_pool2d(P,2,ceil_mode=True,count_include_pad=False)
    C.append(S.mean((2,3),keepdim=True).expand_as(S)); C=torch.stack(C,1)                        # N, LEV+1, 4, h, w
    p=plain(v,lwb,b); return torch.cat([x,p],1),C,p
def colour(o,C,p):
    """network output + donors -> log R-G, log B-G, slope, dome per block. Every distance has a vote, no donors no vote; one vote is white, one the plain rule."""
    r=[]; n=LEV+1
    for k in(0,1):
        q,s=C[:,:,2*k],C[:,:,2*k+1]; w=torch.exp(o[:,k*NV:(k+1)*NV].clamp(-8,8)); w1=w[:,:n]*q/(q+3e-3); wp=w[:,n+1:n+2]
        r.append(((w1*(s/(q+1e-8))).sum(1,keepdim=True)+wp*p[:,k:k+1])/(w1.sum(1,keepdim=True)+wp+.1*w[:,n:n+1]))
    z=o[:,2*NV:]; gm=r[0]+.3*torch.tanh(z[:,:1]); wc=r[1]+.5*torch.tanh(z[:,1:2]); return torch.cat([.5*wc-gm,-.5*wc-gm,z[:,2:3],F.softplus(z[:,3:]-3)],1)
class DS(nn.Module):
    def __init__(s,i,o,st=1): super().__init__(); s.a=nn.Conv2d(i,i,3,st,1,groups=i); s.b=nn.Conv2d(i,o,1); s.r=i==o and st==1
    def forward(s,x): y=F.relu(s.b(s.a(x))); return x+y if s.r else y
class HlNet(nn.Module):
    def __init__(s,ch=(24,32,48,64,96,96)):
        super().__init__(); s.inp=nn.Conv2d(20,ch[0],3,1,1); s.e=nn.ModuleList(); s.d=nn.ModuleList(); s.u=nn.ModuleList()
        for i,o in zip(ch,ch[1:]): s.e.append(nn.Sequential(DS(i,o,2),DS(o,o),DS(o,o)))
        for i,o in zip(ch[:0:-1],ch[-2::-1]): s.u.append(nn.Conv2d(i,o,1)); s.d.append(nn.Sequential(DS(o,o),DS(o,o)))
        s.out=nn.Conv2d(ch[0],OUT,3,1,1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s,xc):
        x,C,p=xc; x=F.relu(s.inp(x)); sk=[]
        for e in s.e: sk.append(x); x=e(x)
        for u,d in zip(s.u,s.d): k=sk.pop(); x=F.interpolate(u(x),size=k.shape[2:],mode='bilinear',align_corners=False)+k; x=d(x)
        return colour(s.out(x),C,p)
def calm(f,x,dil=(1,2,4,8),sg=.12,su=.1):
    """Where nothing was measured the answer may waver from block to block, which shows as spots of another colour. Colours spread between blocks whose
    clipped pixels hold the same values, never between things the sensor tells apart. f: network answer, x: its inputs."""
    G=torch.cat([x[:,5:8]*2/sg,x[:,8:11]/su],1); h=x[:,4:5]; c=f[:,:2]; H,W=f.shape[2:]; k1=(1.,4.,6.,4.,1.)
    for d in dil:
        if min(H,W)<=2*d: break
        num=den=0; Gp,cp,hp=[F.pad(z,(2*d,)*4,mode='replicate') for z in(G,c,h)]
        for i in range(5):
            for j in range(5):
                s=lambda z:z[:,:,i*d:i*d+H,j*d:j*d+W]; w=k1[i]*k1[j]*torch.exp(-.5*((s(Gp)-G)**2).sum(1,keepdim=True))*(s(hp)+1e-4); num=num+w*s(cp); den=den+w
        c=num/den
    return torch.cat([c,f[:,2:]],1)
def up(f,b,H,W):
    h,w=f.shape[2:]; g=F.interpolate(f,size=(h*b,w*b),mode='bilinear',align_corners=False); return g[:,:,:H,:W]
def apply(v,lwb,f,b,lo=LO,hi=HI):
    """log white-balanced result. f: network output per block."""
    H,W=v.shape[2:]; f=up(f,b,H,W); m=soft2(v,lo,hi); s=1-m; l=torch.log(v.clamp(min=EPS))+lwb
    D=torch.cat([f[:,:1],torch.zeros_like(f[:,:1]),f[:,1:2]],1); r=l-D                                # what each channel says about the level
    r0,g0,b0=r[:,:1],r[:,1:2],r[:,2:]; sr,sg,sb=s[:,:1],s[:,1:2],s[:,2:]
    e=1e-4; core=(lwb-D).amax(1,keepdim=True)+f[:,3:]                                 # nothing alive: lowest level that clips all three, plus a dome
    al=1-(1-sr)*(1-sg)*(1-sb)
    def lev(a,sa,b_,sb_): return (sa*a+sb_*b_)/(sa+sb_+e)
    eg=lev(r0,sr,b0,sb)+f[:,2:3]*(sr*sb)*(r0-b0); er=lev(g0,sg,b0,sb); eb=lev(r0,sr,g0,sg)
    out=[]
    for i,(z,a1,a2) in enumerate(((er,sg,sb),(eg,sr,sb),(eb,sr,sg))):
        t=1-(1-a1)*(1-a2); est=D[:,i:i+1]+t*z+(1-t)*core                                             # t -> 0 as the others clip too
        out.append(l[:,i:i+1]+m[:,i:i+1]*F.relu(est-l[:,i:i+1]))
    return torch.cat(out,1)
def shrink(e,n):
    """an area of blocks, made smaller by one block again and again, square and cross in turn"""
    for i in range(n):
        if i%2==0: e=-F.max_pool2d(-e,3,1,1)
        else: e=torch.minimum(-F.max_pool2d(-e,(3,1),1,(1,0)),-F.max_pool2d(-e,(1,3),1,(0,1)))
        yield i,e
def climb(x,D,E,deep,off=20.):
    """The light goes on growing inside a fully clipped area as it did in the clipped sky just outside it, then levels off. If it stopped
    at the edge, the eye would see a ring there. x: network inputs, D: log colour, E: the area, deep: distance from its edge in blocks."""
    al,ml=x[:,8:11],x[:,11:14]*2; s=(1-al)**8+1e-6; L=(s*(ml-D)).sum(1,keepdim=True)/s.sum(1,keepdim=True)
    out=sum(e for _,e in shrink(1-E,10)); w=(s.amax(1,keepdim=True)>.5).float()*(al.amax(1,keepdim=True)>.5).float()*(out<10).float()*(1-E)
    q=gb(torch.cat([w,w*L,w*out,w*L*out,w*out*out],1),6.); n=q[:,:1]+1e-6; a,d=q[:,1:2]/n,q[:,2:3]/n
    k=(-(q[:,3:4]/n-a*d)/(q[:,4:5]/n-d*d+1)).clamp(0,.04); c=q[:,:1]*w; r=0
    for z in(24,8):
        z=min(z,min(E.shape[2:])/3); Q=gb(torch.cat([c,c*k],1),z); t=Q[:,:1]/(Q[:,:1]+.002); r=t*Q[:,1:2]/(Q[:,:1]+1e-8)+(1-t)*r
    return gb(r*off*(1-torch.exp(-deep/off)),1.)*E
def recover(v,lwb,net,dome=.5):
    """What the app does (cpp/highlight/highlight_net.cpp). v (1,3,H,W) sensor RGB, 1 = clip; returns log white-balanced RGB.
    The dome rises slowly from the edge, or a noisy sky at the clipping point breaks up into dots of two brightnesses."""
    b=max(1,-(-max(v.shape[2:])//256)); x=feats(v,lwb,b); f=calm(net(x),x[0])
    E=((pool(soft2(v,.97,.987).amin(1,keepdim=True),b)-.95)/.05).clamp(0,1); up=deep=0
    for i,e in shrink(E,60):
        deep=deep+e
        if 1<=i<=12: up=up+e/12
    D=torch.cat([f[:,:1],0*f[:,:1],f[:,1:2]],1)
    return apply(v,lwb,torch.cat([f[:,:3],dome*f[:,3:]*up+climb(x[0],D,E,deep)],1),b,.97,.987)
