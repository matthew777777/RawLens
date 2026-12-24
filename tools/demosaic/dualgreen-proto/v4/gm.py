def outc(l,k,ga=None):   # l: per-site log ratio of one colour on its own cell grid; order-statistic range of the 3x3 cells
    P=torch.nn.functional.pad(l[:,None],(1,)*4,mode='replicate')[:,0]; h,w=l.shape[-2:]
    t=torch.stack([P[...,1+a:1+a+h,1+b:1+b+w] for a in(-1,0,1) for b in(-1,0,1)]).sort(0)[0]; return t[k-1],t[9-k],t[4]
def guardM(c,g,rgb,wb=None,k=3,tol=0.,hf=0.,soft=0.,R_=None,B_=None,nf=.002):
    lg=torch.log2(g+nf); q=torch.log2(c+nf)-lg; o=[None,rgb[...,1],None]; up=lambda x:x.repeat_interleave(2,-1).repeat_interleave(2,-2)
    if hf: # busy brightness in the 6x6 px window: only there the guard acts
        cg=[lg[...,0::2,0::2],lg[...,1::2,1::2]]; m=[outc(t,1) for t in cg]; sp=torch.maximum(m[0][1],m[1][1])-torch.minimum(m[0][0],m[1][0]); K=up((sp/hf).clamp(0,1)**2)
    else: K=1.
    for i,s in((0,q[...,0::2,0::2]),(2,q[...,1::2,1::2])):
        lo,hi,md=outc(s,k); lo,hi=up(lo)-tol,up(hi)+tol; l=torch.log2(rgb[...,i]+nf)-lg; t=torch.minimum(torch.maximum(l,lo),hi); t=t+soft*(l-t); o[i]=(g+nf)*torch.exp2(l+K*(t-l))-nf
    o=torch.stack(o,-1)
    if wb is not None: # brightness (Rec.709, white balanced) stays what it was
        w=torch.tensor([.2126,.7152,.0722])*wb.reshape(-1)[:3]; o=o*((rgb@w+nf)/(o@w+nf))[...,None]
    return o
GM={'none':None,'k2':dict(k=2),'k3':dict(k=3),'k4':dict(k=4),'med':dict(k=5),'k3 hf1':dict(k=3,hf=1.),'k4 hf1':dict(k=4,hf=1.),'med hf1':dict(k=5,hf=1.),'med hf2':dict(k=5,hf=2.),'k4 hf2':dict(k=4,hf=2.)}

for n in('k3','k4','med','k3 hf1','k4 hf1','med hf1','k4 hf2'): GM[n+' Y']=dict(GM[n],Y=1)
