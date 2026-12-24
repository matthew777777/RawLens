import re
s=open('rend.py').read(); gc=open('gcrop.py').read(); g3='def guard3('+gc.split('def guard3(')[1].split('def V(')[0]
new=g3+'''
def fgreen(c,s=.8,le=.04,lk=.02,gw=.1):
    hv=2*c-S(c,-2,0)-S(c,2,0); hh=2*c-S(c,0,-2)-S(c,0,2); bV,bH=hv*hv,hh*hh
    V=S(bV,-1,0)+3*bV+S(bV,1,0)+.35*(S(bV,0,-1)+S(bV,0,1))+1e-9; H=S(bH,0,-1)+3*bH+S(bH,0,1)+.35*(S(bH,-1,0)+S(bH,1,0))+1e-9
    L=c+le*(S(c,0,-1)+S(c,0,1)+S(c,-1,0)+S(c,1,0))+lk*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    def pair(ay,ax):
        A,B=S(c,-ay,-ax),S(c,ay,ax); La,Lb=S(L,-2*ay,-2*ax),S(L,2*ay,2*ax); ra,rb=(L-La)/(L+La+1e-4),(L-Lb)/(L+Lb+1e-4); da,db=ra.abs()+gw,rb.abs()+gw
        return (db*A*(1+s*ra)+da*B*(1+s*rb))/(da+db)
    vh=V/(V+H); return torch.where(dgm.G,c,(vh*pair(0,1)+(1-vh)*pair(1,0)).clamp(0,1))
def fcol(c,g,nf=.002):
    lg=torch.log2(g+nf); q=torch.log2(c+nf)-lg
    def avg(ds):
        n=0;d=0
        for a in ds: w=1/((lg-S(lg,*a)).abs()+.1); n=n+w*S(q,*a); d=d+w
        return n/d
    Hh=avg([(0,-1),(0,1)]); Vv=avg([(-1,0),(1,0)]); X=avg([(-1,-1),(-1,1),(1,-1),(1,1)]); row=(torch.arange(c.shape[1])%2==0)[:,None].expand(*c.shape[1:]); o=[None,g,None]
    for i,M,O in((0,dgm.R,dgm.B),(2,dgm.B,dgm.R)): o[i]=(g+nf)*torch.exp2(torch.where(M,q,torch.where(O,X,torch.where(row if i==0 else ~row,Hh,Vv))))-nf
    return torch.stack(o,-1).clamp(0,4)
def new(c): e=fgreen(c); return guard3(c,e,fcol(c,e),T=.04,gain=4.,tau=.25)
'''
s=re.sub(r'def new\(c\):.*\n',lambda m:new,s); s=s.replace("from PIL import Image\nD=","from PIL import Image\nif __name__!='__main__': raise SystemExit\nD=")
open('rend_f.py','w').write(s)
