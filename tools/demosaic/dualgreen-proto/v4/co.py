import json
from ad import *
C0=dict(a0=.4,a1=.5,b=.15,pw=.75,hs=.3,hc=2.,eps=-4.,le=0.,lk=0.,bs=0.)
def green2(c,p,k=None):
    hv=2*c-S(c,-2,0)-S(c,2,0); hh=2*c-S(c,0,-2)-S(c,0,2); bV,bH=hv*hv,hh*hh
    V=S(bV,-1,0)+p['hc']*bV+S(bV,1,0)+p['hs']*(S(bV,0,-1)+S(bV,0,1))+1e-10; H=S(bH,0,-1)+p['hc']*bH+S(bH,0,1)+p['hs']*(S(bH,-1,0)+S(bH,1,0))+1e-10
    vh=torch.sigmoid(p['pw']*torch.log(V/H))
    if 'le' in USE: L=c+p['le']*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+p['lk']*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    else: L=c
    def est(ay,ax,hp):
        a,b=S(c,-ay,-ax),S(c,ay,ax); m=.5*(a+b)                      # along the direction
        g2=.5*(S(hp,ax,ay)+S(hp,-ax,-ay)); gl=.5*(S(c,ax,ay)+S(c,-ax,-ay))   # real green, neighbouring lines
        Lm,Lp=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax)
        ar=hp/(c+.25*(2*c-hp)+.002); gr=g2/(gl+.25*(2*gl-g2)+.002)       # relative second differences
        C=2*ar*gr/(ar*ar+gr*gr+torch.exp(p['eps'])**2)
        s=p['a0']+p['a1']*C
        qa=a*(1+s*(L-Lm)/(L+Lm+1e-4)); qb=b*(1+s*(L-Lp)/(L+Lp+1e-4))
        return .5*(qa+qb)+p['b']*g2*(m/(gl+.002)).clamp(0,2) if p['b'] is not None else .5*(qa+qb)
    return torch.where(G,c,(vh*est(0,1,hh)+(1-vh)*est(1,0,hv)).clamp(0,1))
if __name__=='__main__':
    name,T=sys.argv[1],float(sys.argv[3]); USE=sys.argv[2].split(','); init=json.loads(sys.argv[4]) if len(sys.argv)>4 else {}
    P={**C0,**init}
    if os.environ.get('NN')=='256':
        p={n:torch.tensor(float(v),requires_grad=n in USE) for n,v in P.items()}
        train(p,USE,T,lambda c,g,k:geo(c,green2(c,p))); json.dump({n:v.item() for n,v in p.items()},open(name+'.json','w'))
    else:
        p={n:torch.tensor(v) for n,v in json.load(open(name+'.json')).items()}
        ev(lambda c,g,k:geo(c,green2(c,p)),items('test',4),name+'-RCD',torch.tensor(np.load('ref_rcd.npy')))
