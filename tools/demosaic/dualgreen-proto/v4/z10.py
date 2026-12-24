from zipbase import *
_R=R; exec(open('ge2.py').read()); R=_R; exec(open('gm.py').read()); import os
for n in os.environ['KN'].split(','):
    b,gd=n.split('+') if '+' in n else (n,'')
    def f(c): e=gE(c,G,**KE[b]); r=wgeo(c,e,.1); return guardM(c,e,r,k=4) if gd else r
    show4(n,f)
