exec(open('run2.py').read().split("evalf('MHC'")[0])
for T in (0.06,0.08,0.1):
    evalf(f'ref  r3 ra5 T{T}',lambda c:aguard(c,T,3,0.1,5,stat='dens'))
    evalf(f'cfa-only r3 ra5 T{T}',lambda c:sguard(c,T,3,5))
