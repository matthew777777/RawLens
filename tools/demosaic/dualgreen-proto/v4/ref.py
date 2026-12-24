# adds RCD (numpy prototype) and MHC as torch-callable references
from dgm import *
import dgm, os
P_=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[P_+'/ratio',P_]
import proto as NP
def rcd(c): return torch.tensor(np.stack([np.asarray(NP.rcd(x.numpy()),np.float32) for x in c]))
_g=glob.glob
SET=os.environ.get('SET','clean')
class _G:
    @staticmethod
    def glob(p): return _g(p if '/' in p else SET+'/'+p)
dgm.glob=_G
def geo(c,g,nf=.002):
    o=[None,g,None]; q=torch.log2((c+nf)/(g+nf))
    for i,M in((0,R),(2,B)): o[i]=(g+nf)*torch.exp2(lat(torch.where(M,q,0.)))-nf
    return torch.stack(o,-1).clamp(0,4)
if __name__=='__main__': report({'RCD':rcd,'dualgreen now':base,'dg log-ratio':lambda c:geo(c,eg(c))},sys.argv[1])
