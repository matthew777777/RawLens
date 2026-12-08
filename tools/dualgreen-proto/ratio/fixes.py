import sys, numpy as np; sys.path.insert(0,'.'); import model as M, proto as P, green4 as G4
S=P.S
GAINS=[None]
def lat(d):  # [.5 1 .5]^2 spread on the 2-lattice
    d=0.5*S(d,0,-1)+d+0.5*S(d,0,1); return 0.5*S(d,-1,0)+d+0.5*S(d,1,0)
def cd_wb(c, g, gains):
    h,w=c.shape; R,B,G=P.masks(h,w); out=[None,g,None]
    for i,Mk,k in ((0,R,gains[0]),(2,B,gains[2])):
        d=lat(np.where(Mk,k*c-g,0.0)); out[i]=(g+d)/k
    return np.clip(np.stack(out,-1),0,4)
def dg_wb(c): return cd_wb(c,G4.eg(c),GAINS[0])
def cd_ratio(c,g,nf=0.002):
    h,w=c.shape; R,B,G=P.masks(h,w); out=[None,g,None]
    for i,Mk in ((0,R),(2,B)):
        num=lat(np.where(Mk,c+nf,0.0)); den=lat(np.where(Mk,g+nf,0.0))
        out[i]=(g+nf)*num/den-nf
    return np.clip(np.stack(out,-1),0,4)
def dg_ratio(c): return cd_ratio(c,G4.eg(c))
