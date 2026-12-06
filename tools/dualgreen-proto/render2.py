import sys, json, numpy as np, tifffile
from PIL import Image
sys.path.insert(0, '/private/tmp/claude-501/s/776500811030/scratchpad/dm')
import app_path as A, green4 as G4, proto as P
sys.path.insert(0,'/private/tmp/claude-501/s/776500811030/scratchpad/moire'); import guard as GD
dng, cfg, outbase = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
raw = tifffile.TiffFile(dng).pages[0].asarray().astype(np.float32)
bl = np.array(cfg['black'], np.float32).reshape(2, 2)
y0, x0 = cfg['crop'][:2]; ch, cw = cfg['crop'][3], cfg['crop'][2]
blk = np.tile(bl, (raw.shape[0]//2, raw.shape[1]//2))
c = np.clip((raw - blk) / (cfg['white'] - bl.mean()), 0, None)[y0:y0+ch, x0:x0+cw]   # crop origin even -> phase kept
assert x0 % 2 == 0  # y0 odd = GBRG->RGGB shift
g = 1.0 / np.array(cfg['neutral'], np.float32)
wb = c.copy(); wb[0::2,0::2] *= g[0]; wb[1::2,1::2] *= g[2]; wb = np.clip(wb, 0, 1)   # RGGB
FM = np.array(cfg['fm']).reshape(3, 3)
M = np.array([[3.1338561,-1.6168667,-0.4906146],[-0.9787684,1.9161415,0.0334540],[0.0719453,-0.2289914,1.4052427]]) @ FM
def finish(rgb):
    lin = np.clip(rgb @ M.T, 0, None)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    lin = lin * (0.18 / max(np.median(y), 1e-4)) ** 0.5
    t = np.clip(lin / (1 + lin / 4.0) * 1.25, 0, 1)
    s = np.where(t <= 0.0031308, 12.92*t, 1.055*np.power(t, 1/2.4) - 0.055)
    return np.rot90((np.clip(s, 0, 1)*255 + 0.5).astype(np.uint8), k=cfg.get('rot', 0))
algs = {'mhc': lambda: A.app_chroma(wb, A.app_green(wb)), 'dualgreen': lambda: G4.x2(wb), 'rcd': lambda: np.clip(P.rcd(wb), 0, 1), 'dualgreen_guard': lambda: GD.sguard(wb,0.08,3,5)}
for name in sys.argv[4].split(','):
    Image.fromarray(finish(algs[name]())).save(f'{outbase}_{name}.png'); print('saved', f'{outbase}_{name}.png', flush=True)
