src=open('dsq.py').read(); exec(src[:src.index("if sys.argv[-1:]")]); W0,H0=2040,1020; T3=T[:,:H0,:W0]
if os.environ.get('MAKE'):
    for n,c in(('d3B',mos(T)),('d3Q',quad(T))): (c[0,:H0,:W0].clamp(0,1).numpy()*65535+.5).astype('<u2').tofile(f'../dg2/{n}.raw')
    raise SystemExit
gg=torch.tensor([[2.,1.,1.7]]); W,H=1360,680
Td=F.avg_pool2d(F.interpolate(T3.permute(0,3,1,2),scale_factor=2,mode='nearest'),3).permute(0,2,3,1); t=dgm.ycc(Td,gg)
for n in('d3B','d3Q'):
    for v in os.environ['VS'].split(','):
        L=(np.fromfile(f'../dg2/ds_{n}_{v}','<u2')>>6).astype(np.float32); Y=torch.tensor((L[:W*H].reshape(H,W)-64)/876)[None]; uv=torch.tensor((L[W*H:2*W*H].reshape(H,W)-512)/896); o=(Y,uv[:,0::2][None],uv[:,1::2][None])
        s=dgm.score(o,t)[0]; e=torch.maximum((o[1]-t[1]).abs(),(o[2]-t[2]).abs()); print(n,v,'Y %.2f C %.2f zip %.2f bad colour%% %.2f'%(*s,(e>.05).float().mean()*100))
