# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""HlNet: a small U-Net on block statistics predicts, for the clipped pixels of every block, their colour (log R-G, log B-G), one slope and the
level of the fully clipped core. The per-pixel rule below does the rest from the channels that survived."""
import os,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
LO,HI,EPS=.93,.985,1e-3          # what the network calls clipped
def soft(v): t=((v-LO)/(HI-LO)).clamp(0,1); return t*t*(3-2*t)
def pool(x,b): return F.avg_pool2d(x,b,ceil_mode=True,count_include_pad=False)
def feats(v,lwb,b):
    """v (N,3,H,W) sensor values, 1 = clip; lwb (N,3,1,1) log white-balance gains; b block size."""
    m=soft(v); l=torch.log(v.clamp(min=EPS))+lwb; a=m.amax(1,keepdim=True); hot=(a>0).float()
    near=F.max_pool2d(hot,3,1,1); top=v.amax(1,keepdim=True); q=(1-near)*top*top+1e-6            # donors: bright, not beside a clipped pixel
    c=torch.cat([l[:,:1]-l[:,1:2],l[:,2:]-l[:,1:2],l.mean(1,keepdim=True)],1)
    Q=pool(q,b); don=pool(c*q,b)/Q; h=pool(hot,b); hq=hot+1e-6; clp=pool(l*hq,b)/pool(hq,b); al=pool(m,b)
    lw=lwb[:,[0,2]].expand(-1,-1,*Q.shape[2:]); x=torch.cat([don[:,:2],don[:,2:]*.5,Q.sqrt(),h,clp*.5,al,pool(l,b)*.5,F.max_pool2d(top,b,ceil_mode=True),lw],1)     # 3+1+1+3+3+3+1+2 = 17
    # donors: green against red + blue where all three are measured; red against blue also where only green is lost
    br=((top-.35)/.4).clamp(0,1)**2+1e-7; q1=(1-near)*br; mrb=torch.maximum(m[:,:1],m[:,2:]); q2=(1-F.max_pool2d((mrb>0).float(),3,1,1))*br
    gm=l[:,1:2]-.5*(l[:,:1]+l[:,2:]); wc=l[:,:1]-l[:,2:]
    S=torch.cat([pool(q1,b),pool(q1*gm,b),pool(q2,b),pool(q2*wc,b)],1); C=[]; H_,W_=S.shape[2:]; P=S
    for j in range(LEV):                                                                         # pyramid of block sums, smooth after going up
        C.append(P if j==0 else F.interpolate(P,size=(H_,W_),mode='bilinear',align_corners=False))
        P=F.avg_pool2d(P,2,ceil_mode=True,count_include_pad=False)
    C.append(S.mean((2,3),keepdim=True).expand_as(S)); C=torch.stack(C,1)                        # N, LEV+1, 4, h, w
    k=F.avg_pool2d(pool(m.amin(1,keepdim=True),b),13,1,6,count_include_pad=False)                 # 0 at the edge of a fully clipped area, 1 well inside
    return x,C,((k-.5)*2).clamp(0,1)
LEV=6; NC=LEV+1; OUT=2*(NC+1)+4
def colour(o,C,K):
    """network output + donors -> log R-G, log B-G, slope, dome per block. Every distance has a vote, no donors no vote; one vote is neutral."""
    r=[]
    for k in(0,1):
        q,v=C[:,:,2*k],C[:,:,2*k+1]; w=torch.exp(o[:,k*(NC+1):(k+1)*(NC+1)].clamp(-8,8)); w1=w[:,:NC]*q/(q+3e-3); r.append((w1*(v/(q+1e-8))).sum(1,keepdim=True)/(w1.sum(1,keepdim=True)+.1*w[:,NC:]))
    z=o[:,2*(NC+1):]; gm=r[0]+.3*torch.tanh(z[:,:1]); wc=r[1]+.5*torch.tanh(z[:,1:2])
    return torch.cat([.5*wc-gm,-.5*wc-gm,z[:,2:3],K*F.softplus(z[:,3:]-3)],1)
class DS(nn.Module):
    def __init__(s,i,o,st=1): super().__init__(); s.a=nn.Conv2d(i,i,3,st,1,groups=i); s.b=nn.Conv2d(i,o,1); s.r=i==o and st==1
    def forward(s,x): y=F.relu(s.b(s.a(x))); return x+y if s.r else y
class HlNet(nn.Module):
    def __init__(s,ch=(24,32,48,64,64,64)):
        super().__init__(); s.inp=nn.Conv2d(17,ch[0],3,1,1); s.e=nn.ModuleList(); s.d=nn.ModuleList(); s.u=nn.ModuleList()
        for i,o in zip(ch,ch[1:]): s.e.append(nn.Sequential(DS(i,o,2),DS(o,o),DS(o,o)))
        for i,o in zip(ch[:0:-1],ch[-2::-1]): s.u.append(nn.Conv2d(i,o,1)); s.d.append(nn.Sequential(DS(o,o),DS(o,o)))
        s.out=nn.Conv2d(ch[0],OUT,3,1,1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s,xc):
        x,C,K=xc; x=F.relu(s.inp(x)); sk=[]
        for e in s.e: sk.append(x); x=e(x)
        for u,d in zip(s.u,s.d): k=sk.pop(); x=F.interpolate(u(x),size=k.shape[2:],mode='bilinear',align_corners=False)+k; x=d(x)
        return colour(s.out(x),C,K)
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
# ---- the plain answer: mean colour of the bright neighbours, from wide to narrow windows
def soft2(v,lo,hi): t=((v-lo)/(hi-lo)).clamp(0,1); return t*t*(3-2*t)
def donors2(v,lwb,b,lo,hi):
    m=soft2(v,lo,hi); l=torch.log(v.clamp(min=EPS))+lwb; hot=(m.amax(1,keepdim=True)>0).float(); near=F.max_pool2d(hot,3,1,1); br=((v.amax(1,keepdim=True)-.35)/.6).clamp(0,1)**8+1e-7
    q1=(1-near)*br; q2=(1-F.max_pool2d((torch.maximum(m[:,:1],m[:,2:])>0).float(),3,1,1))*br; gm=l[:,1:2]-.5*(l[:,:1]+l[:,2:]); wc=l[:,:1]-l[:,2:]
    return torch.cat([pool(q1,b),pool(q1*gm,b),pool(q2,b),pool(q2*wc,b)],1)
def gb(x,s):
    r=max(1,int(np.ceil(2.5*s))); r=min(r,min(x.shape[2:])-1); k=torch.exp(-.5*(torch.arange(-r,r+1).float()/s)**2); k=k/k.sum(); c=x.shape[1]; y=F.pad(x,(r,r,r,r),mode='replicate')
    return F.conv2d(F.conv2d(y,k.view(1,1,1,-1).expand(c,1,1,-1),groups=c),k.view(1,1,-1,1).expand(c,1,-1,1),groups=c)
def rule2(v,lwb,b,K,lo=.96,hi=.987,shr=.02,sig=(24,8,3),core=1.):
    S=donors2(v,lwb,b,lo,hi); r=[S[:,1:2].mean((2,3),keepdim=True)/(S[:,:1].mean((2,3),keepdim=True)+1e-3),S[:,3:4].mean((2,3),keepdim=True)/(S[:,2:3].mean((2,3),keepdim=True)+1e-3)]
    for s in sig:
        s=min(s,min(S.shape[2:])/3); B=gb(S,s)
        for k in(0,1): q=B[:,2*k:2*k+1]; t=q/(q+shr); r[k]=t*B[:,2*k+1:2*k+2]/(q+1e-8)+(1-t)*r[k]
    n=1-core*K; gm,wc=r[0]*n,r[1]*n; return torch.cat([.5*wc-gm,-.5*wc-gm,0*gm,0*gm],1)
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
def recover(v,lwb,net):
    """What the app does (cpp/highlight/highlight_net.cpp). v (1,3,H,W) sensor RGB, 1 = clip; returns log white-balanced RGB.
    The dome rises slowly from the edge, or a noisy sky at the clipping point breaks up into dots of two brightnesses. The plain rule's
    colour fades slowly to neutral, or a coloured sky shows a grey patch."""
    b=max(1,-(-max(v.shape[2:])//256)); x=feats(v,lwb,b); n=net(x)
    E=((pool(soft2(v,.97,.987).amin(1,keepdim=True),b)-.95)/.05).clamp(0,1); up=far=deep=0
    for i,e in shrink(E,60):
        deep=deep+e
        if 1<=i<=12: up=up+e/12
        if 1<=i<=48: far=far+e/48
    f=.5*n+.5*gb(1-far,2.)*rule2(v,lwb,b,x[2],.98,.988,.02,(48,24,8,3),core=0.); D=torch.cat([f[:,:1],0*f[:,:1],f[:,1:2]],1)
    return apply(v,lwb,torch.cat([f[:,:3],f[:,3:]*up+climb(x[0],D,E,deep)],1),b,.97,.987)
