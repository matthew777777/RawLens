import sys, numpy as np; sys.path.insert(0,'.'); import model as M
from PIL import Image
f, tag, y, x, n, z, ev = sys.argv[1], sys.argv[2], int(sys.argv[3])&~1, int(sys.argv[4])&~1, int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
algs = sys.argv[8].split(',') if len(sys.argv)>8 else ['mhc','dg']
c, gains = M.load(f)
cc = c[y-8:y+n+8, x-8:x+n+8]
row=[M.show(M.desat(getattr(M,a)(cc),gains),gains,ev)[8:-8,8:-8] for a in algs]
im=np.concatenate([np.pad(r,((0,0),(0,3),(0,0)),constant_values=128) for r in row],1)
Image.fromarray(im).resize((im.shape[1]*z,im.shape[0]*z),Image.NEAREST).save(tag+'.png'); print(tag)
