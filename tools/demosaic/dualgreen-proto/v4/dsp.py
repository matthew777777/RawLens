# same test in python: which part of the downscale matters
import sys,os; src=open('dsq.py').read(); exec(src[:src.index("for n in('dsB','dsQ'):")])
dgm.R=R; dgm.B=B; dgm.G=~(R|B); f=open('fin.py').read(); exec(f[f.index("def fcol(c,g,nf"):f.index("def new(c)")]); _r,_b=R,B; exec(open('ge2.py').read()); exec(open('gm.py').read()); exec(open('gn.py').read()); R,B=_r,_b
def ds(o): return o.reshape(1,512,2,1024,2,3).mean((2,4))
for n,c in(('dsB',mos(T)),('dsQ',quad(T))):
    e=gH(c,dgm.G,**KH['y1']); r=fcol(c,e); q=guardN(c,e,r,**GN['k3']); e0=dgm.eg(c)
    def box(e,k):   # colour = light-weighted mean ratio over kxk same-colour sites
        o=[None,None,None]; g2=ds(e[...,None].expand(-1,-1,-1,3))[...,0]; o[1]=g2
        for i,s in((0,0),(2,1)):
            cc=c[:,s::2,s::2]; gg_=e[:,s::2,s::2]; w=torch.tensor({2:[1.,1.],3:[1.,2.,1.],4:[1.,3.,3.,1.],1:[1.]}[k]); w=(w[:,None]*w[None])[None,None]; p=k//2
            sm=lambda z:F.conv2d(F.pad(z[:,None],(p-(1-s if k%2==0 else 0),p-(s if k%2==0 else 0))*2,mode='replicate'),w)[:,0]
            o[i]=(g2+.002)*(sm(cc)+.002*w.sum())/(sm(gg_)+.002*w.sum())-.002
        return torch.stack(o,-1)
    for t_,v in(('full new, then shrink',ds(r)),('full new+guard, shrink',ds(q)),('own site only',box(e,1)),('3x3 light mean',box(e,3)),('3x3 light mean, old green',box(e0,3))):
        o=dgm.ycc(v.clamp(0,4),gg); s=dgm.score(o,t)[0]; z=torch.maximum((o[1]-t[1]).abs(),(o[2]-t[2]).abs()); print(n,'%-26s'%t_,'Y %.2f C %.2f zip %.2f bad %.2f'%(*s,(z>.05).float().mean()*100))
