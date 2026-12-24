import os; VN=os.environ['VN']; os.environ['VN']=''
src=open('qb.py').read(); exec(src[:src.index("its_=[x")]); exec(open('gn.py').read()); BASE=KE['A']
its_=[x for i,x in enumerate(its) if i%2==0]
print('edges Y C zip | QUAD C bad%.05 bad%.1 | BAYER Y C zip sat')
for n in VN.split(','):
    def f(c,g): e=gE(c,G,**BASE); r=wgeo(c,e,.1); return r if n=='none' else guardN(c,e,r,**GN[n])
    F_=(lambda c,g:rcdwb(c,g,0)) if n=='RCD' else f; gg=torch.tensor([[2.,1.,1.6]])
    with torch.no_grad():
        e=torch.cat([score(ycc(F_(mosaic(t),gg),gg),ycc(t,gg)) for t in syn]).mean(0); a=[];b=[]
        for s,gt,g in its_: gt=torch.tensor(gt.astype(np.float32))[None]; t=ycc(gt,g); a.append(st(ycc(F_(quad(gt),g),g),t)); b.append(st(ycc(F_(mosaic(gt),g),g),t))
    a=torch.stack(a).mean(0);b=torch.stack(b).mean(0); print('%-8s %.2f %.2f %.2f | %.2f %5.2f %.2f | %.2f %.2f %.2f %.3f'%(n,*e,a[1],a[2],a[3],b[0],b[1],b[5],b[4]),flush=True)
