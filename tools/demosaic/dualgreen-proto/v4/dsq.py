import sys,os; src=open('qb.py').read()
os.environ['VN']=''; exec(src[:src.index("BASE=KE")])
sel=[x for i,x in enumerate(its)][:8]; gt=np.zeros((1024,2048,3),np.float32)
for n,(s,t,g_) in enumerate(sel): gt[n//4*512:n//4*512+512,n%4*512:n%4*512+512]=np.asarray(t[:512,:512],np.float32)
T=torch.tensor(gt)[None]; y,x=torch.meshgrid(torch.arange(1024),torch.arange(2048),indexing='ij'); R=(y%2==0)&(x%2==0); B=(y%2==1)&(x%2==1); mos=lambda t:torch.where(R,t[...,0],torch.where(B,t[...,2],t[...,1]))
if sys.argv[-1:]==['make'] or os.environ.get('MAKE'):
    for n,c in(('dsB',mos(T)),('dsQ',quad(T))): (c[0].clamp(0,1).numpy()*65535+.5).astype('<u2').tofile(f'../dg2/{n}.raw')
    raise SystemExit
gg=torch.tensor([[2.,1.,1.7]]); W,H=1024,512; Td=T.reshape(1,512,2,1024,2,3).mean((2,4)); t=dgm.ycc(Td,gg)
for n in('dsB','dsQ'):
    for v in os.environ.get('VS','old,new,off').split(','):
        L=(np.fromfile(f'../dg2/ds_{n}_{v}','<u2')>>6).astype(np.float32); Y=torch.tensor((L[:W*H].reshape(H,W)-64)/876)[None]; uv=torch.tensor((L[W*H:2*W*H].reshape(H,W)-512)/896); o=(Y,uv[:,0::2][None],uv[:,1::2][None])
        s=dgm.score(o,t)[0]; e=torch.maximum((o[1]-t[1]).abs(),(o[2]-t[2]).abs()); print(n,v,'Y %.2f C %.2f zip %.2f bad colour%% %.2f'%(*s,(e>.05).float().mean()*100))
