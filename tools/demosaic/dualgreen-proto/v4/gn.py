def dirc(l,k):  # smallest departure from any of the 4 lines through the cell: a speck disagrees with all, an edge agrees along itself
    P=torch.nn.functional.pad(l[:,None],(1,)*4,mode='replicate')[:,0]; h,w=l.shape[-2:]; q=lambda a,b:P[...,1+a:1+a+h,1+b:1+b+w]; return q
def guardN(c,g,rgb,mode='line',k=4,tol=0.,sim=.0,nf=.002):
    lg=torch.log2(g+nf); q=torch.log2(c+nf)-lg; o=[None,rgb[...,1],None]; up=lambda x:x.repeat_interleave(2,-1).repeat_interleave(2,-2)
    for i,s in((0,(slice(0,None,2),)*2),(2,(slice(1,None,2),)*2)):
        z=q[(...,)+s]; zg=lg[(...,)+s]; l=torch.log2(rgb[...,i]+nf)-lg; Q=dirc(z,0); ds=((0,1),(1,0),(1,1),(1,-1))
        if mode=='rank': lo,hi,_=outc(z,k); lo,hi=up(lo)-tol,up(hi)+tol
        if mode=='line': # range spanned by the median along each of the 4 lines
            m=torch.stack([torch.stack([Q(-a,-b),z,Q(a,b)]).median(0)[0] for a,b in ds]); lo,hi=up(m.min(0)[0])-tol,up(m.max(0)[0])+tol
        if mode=='pair': # range spanned by the 4 opposite-pair means
            m=torch.stack([.5*(Q(-a,-b)+Q(a,b)) for a,b in ds]); lo,hi=up(m.min(0)[0])-tol,up(m.max(0)[0])+tol
        if mode=='sim': # per pixel: colour of the 9 cells weighted by likeness of green, then allow +-tol
            Pg=dirc(zg,0); n=0;d=0
            for a in(-1,0,1):
                for b in(-1,0,1): w=1/((lg-up(Pg(a,b))).abs()+sim)**k; n=n+w*up(Q(a,b)); d=d+w
            m=n/d; lo,hi=m-tol,m+tol
        o[i]=(g+nf)*torch.exp2(torch.minimum(torch.maximum(l,lo),hi))-nf
    return torch.stack(o,-1)
GN={'k3':dict(mode='rank',k=3),'k2':dict(mode='rank',k=2),'k3t.15':dict(mode='rank',k=3,tol=.15),'k4t.3':dict(mode='rank',k=4,tol=.3),'line':{},'pair':dict(mode='pair'),'sim2':dict(mode='sim',k=2,sim=.1),'sim1':dict(mode='sim',k=1,sim=.1),'sim2t.1':dict(mode='sim',k=2,sim=.1,tol=.1),'sim1t.2':dict(mode='sim',k=1,sim=.1,tol=.2)}
GN['sim1t.1']=dict(mode='sim',k=1,sim=.1,tol=.1)
