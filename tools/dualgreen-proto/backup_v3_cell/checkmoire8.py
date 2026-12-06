# GPU vf_dg_moire planes (8x8 px blocks) vs numpy, from mhcyuv_parity DG_DUMP files.
import sys, glob, struct, numpy as np
NF,H,T=0.002,0.1,0.08
def half(w):
    w=np.asarray(w,np.uint32); return np.stack([(w&0xffff).astype(np.uint16).view(np.float16),(w>>16).astype(np.uint16).view(np.float16)],-1).astype(np.float32)
def box(a,r):
    p=np.pad(a,r,mode='edge'); n=2*r+1; H_,W_=a.shape
    return sum(p[i:i+H_,j:j+W_] for i in range(n) for j in range(n))
res=[]
for fn in sorted(glob.glob(sys.argv[1]+'/case*.bin')):
    b=open(fn,'rb').read(); cw,ch,ox,oy,pitch,sh,cm,gw=struct.unpack('8i',b[:32]); par=b[32:224]
    if cw<96 or ch<96: continue
    chans=struct.unpack('4i',par[16:32]); bias=np.array(struct.unpack('4f',par[32:48])); inv=np.array(struct.unpack('4f',par[48:64]))
    owh=struct.unpack('2i',par[72:80]); down=owh!=(cw,ch)
    codes=np.frombuffer(b[224:224+2*pitch*sh],np.uint16).reshape(sh,pitch).astype(np.float32)
    words=np.frombuffer(b[224+2*pitch*sh:],np.uint32)
    yy,xx=np.mgrid[0:ch,0:cw]; py,px=yy+oy,xx+ox; q=((py&1)<<1)|(px&1)
    c=np.clip(codes[oy:oy+ch,ox:ox+cw]*inv[q]+bias[q],0,1)
    qw=(cw+1)//2; qh=(ch+1)//2; bw=(cw+7)//8; bh=(ch+7)//8
    gpl=half(words[:qw*ch].reshape(ch,qw)).reshape(ch,2*qw)[:,:cw]
    base=qw*ch+(2*qw*qh if down else 0)
    P=np.pad(c,3,mode='reflect'); Tp=lambda dx,dy: P[3+dy:3+dy+ch,3+dx:3+dx+cw]
    g4=0.25*((Tp(0,-1)+Tp(0,1))+(Tp(-1,0)+Tp(1,0)))
    rho=(c+NF)/(g4+NF); Pr=np.pad(rho,2,mode='reflect'); R=lambda dx,dy: Pr[2+dy:2+dy+ch,2+dx:2+dx+cw]
    lap=np.abs(rho-0.25*((R(0,-2)+R(0,2))+(R(-2,0)+R(2,0))))
    isR=q==chans[0]; isB=q==chans[3]; isG=~(isR|isB)
    cy,cx=(yy//2)*2,(xx//2)*2
    intr=(cx>=4)&(cx+5<cw)&(cy>=3)&(cy+4<ch)&(ox%2==0)&(pitch%2==0)
    isR=isR&intr; isB=isB&intr
    hp=np.abs(gpl-g4)
    Hb,Wb=ch//8,cw//8
    tl=lambda a,m: np.where(m,a,0)[:8*Hb,:8*Wb].reshape(Hb,8,Wb,8)[:,0:2,:,0:2].sum((1,3))
    lvl=tl(c,np.ones_like(isG))/4+0.002; hf=tl(hp,isR|isB)/lvl; u=tl(lap,isR|isB)*hf/(hf+H); flag=(u>T)&intr[:8*Hb:8,:8*Wb:8]
    bs=lambda a,m: np.where(m,a,0)[:8*Hb,:8*Wb].reshape(Hb,8,Wb,8).sum((1,3))
    inp=half(words[base:base+2*bw*bh].reshape(bh,bw,2))
    sl=(slice(0,Hb),slice(0,Wb)); I=inp[:Hb,:Wb]
    near=np.abs(u-T)<0.02*T
    mis=((I[...,0,1]<0)!=flag)&~near
    err=max(np.abs(I[...,0,0]-bs(c,isR))[sl].max(),np.abs(np.abs(I[...,0,1])-bs(g4,isR))[sl].max(),np.abs(I[...,1,0]-bs(c,isB))[sl].max(),np.abs(I[...,1,1]-bs(g4,isB))[sl].max())
    F=(inp[...,0,1]<0).astype(np.float32); gi=[inp[...,0,0],np.abs(inp[...,0,1]),inp[...,1,0],inp[...,1,1]]
    k=1/(1+4*(box(F,3)/49)**2); nC=9*16*NF
    mR=(box(gi[0],1)+nC)/(box(gi[1],1)+nC); mB=(box(gi[2],1)+nC)/(box(gi[3],1)+nC)
    out=half(words[base+2*bw*bh:base+4*bw*bh].reshape(bh,bw,2))
    res.append((fn[-11:],cw,ch,ox,oy,int(flag[sl].sum()),int(mis[sl].sum()),float(err),float(np.abs(out[...,1,0]-k).max()),float(max(np.abs(out[...,0,0]-mR).max()/mR.max(),np.abs(out[...,0,1]-mB).max()/mB.max()))))
print('cases',len(res),'flagged',sum(r[5] for r in res),'flag mismatches',sum(r[6] for r in res),'max sum err',max(r[7] for r in res),'k err',max(r[8] for r in res),'ratio rel err',max(r[9] for r in res))
for r in res:
    if r[6] or r[7]>0.02 or r[8]>2e-3 or r[9]>2e-3: print('BAD',r)
