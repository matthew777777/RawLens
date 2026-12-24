src=open('dsp.py').read(); exec(src[:src.index("for n,c in(('dsB'")])
def shift(z,dy,dx):
    p=F.pad(z[:,None],(2,2,2,2),mode='replicate')[:,0]; return p[:,2+dy:2+dy+z.shape[1],2+dx:2+dx+z.shape[2]]
def run(e,c,taps,guard):
    g2=ds(e[...,None].expand(-1,-1,-1,3))[...,0]; o=[None,g2,None]
    for i,s in((0,0),(2,1)):
        cc=c[:,s::2,s::2]+.002; gg_=e[:,s::2,s::2]+.002; sg=1 if s==0 else -1   # neighbour on the pixel-centre side
        n=d=0; L=[]
        for (dy,dx,w) in taps:
            a=shift(cc,dy*sg,dx*sg); b=shift(gg_,dy*sg,dx*sg); n=n+w*a; d=d+w*b; L.append(a/b)
        r=n/d
        if guard:
            S=torch.stack(L).sort(0)[0]; k=guard; r=torch.minimum(torch.maximum(r,S[k]),S[-1-k])
        o[i]=(g2+.002)*r-.002
    return torch.stack(o,-1)
def bil(f): return [(0,0,(1-f)**2),(0,1,f*(1-f)),(1,0,f*(1-f)),(1,1,f*f)]
q5=[(0,0,2),(0,1,1),(1,0,1),(0,-1,1),(-1,0,1)]; x5=[(0,0,2),(1,1,1),(-1,-1,1),(1,-1,1),(-1,1,1)]
b9=[(y,x,(2-abs(y))*(2-abs(x))) for y in(-1,0,1) for x in(-1,0,1)]
tri=[(0,0,2),(0,1,1),(1,0,1)]
for n,c in(('dsB',mos(T)),('dsQ',quad(T))):
    e=gH(c,dgm.G,**KH['y1'])
    for nm,tp,gd in(('bilinear .25 (now)',bil(.25),0),('bilinear .25 + mid2 (now)',bil(.25),1),('flat 2x2',bil(.5),0),('flat 2x2 mid2',bil(.5),1),('f .37',bil(.37),0),('f .37 mid2',bil(.37),1),('plus5',q5,0),('plus5 k1',q5,1),('x5',x5,0),('x5 k1',x5,1),('3x3',b9,0),('3x3 k2',b9,2)):
        o=dgm.ycc(run(e,c,tp,gd).clamp(0,4),gg); s=dgm.score(o,t)[0]; z=torch.maximum((o[1]-t[1]).abs(),(o[2]-t[2]).abs()); print(n,'%-26s'%nm,'Y %.2f C %.2f zip %.2f bad %.2f'%(*s,(z>.05).float().mean()*100))
