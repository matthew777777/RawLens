import sys, os, numpy as np, tifffile
D='/private/tmp/claude-501/s/776500811030/scratchpad/dm'; sys.path.insert(0,D)
import proto as P, app_path as A, video as V, green4 as G4
S=P.S

def zone(n=512, color=None, ss=4):
    # luma zone plate up to 0.5 cyc/px at the corners, box-integrated (pixel aperture)
    y,x=(np.mgrid[0:n*ss,0:n*ss]+0.5)/ss - n/2
    r2=x*x+y*y; k=np.pi*0.5/(n/2*np.sqrt(2))      # phase = k r^2 -> freq = k r/pi
    l=0.12+0.6*(0.5+0.5*np.cos(k*r2))
    l=l.reshape(n,ss,n,ss).mean((1,3)).astype(np.float32)
    col=np.array(color if color else (1,1,1),np.float32)
    return np.clip(l[...,None]*col,0,1)

def pixel_cfa():
    raw=tifffile.TiffFile('/Users/monikamalinowska/Downloads/hdrplus_subset/IMG_20210228_133623/IMG_20210228_133623_01.dng').pages[0].asarray().astype(np.float32)
    c=np.clip((raw-63.9)/(1023-63.9),0,None)[8:8+3008,8:8+4016]
    g=1/np.array([0.4521484375,1,0.625]); c[0::2,0::2]*=g[0]; c[1::2,1::2]*=g[2]
    return np.clip(c,0,1)

def chroma420(rgb):
    y,cb,cr=V.ycc(rgb); return np.hypot(cb,cr)

def noisy(c,rng): return np.clip(c+rng.normal(size=c.shape).astype(np.float32)*np.sqrt(0.0004*c+1e-6),0,1)
