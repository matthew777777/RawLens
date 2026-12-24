import subprocess,os,tempfile
_RD=os.environ['RAWR_RUN_DIR']   # built rawr recording shader and its runner
def rawrv(c,spv="quad.spv",tile="32"):   # rawr's own recording shader (1:1), unmodified; c in [0,1], RGGB
    outs=[]
    for k in range(c.shape[0]):
        h,w=c.shape[1:]; assert h%2==0 and w%2==0
        with tempfile.TemporaryDirectory(dir=_RD) as t:
            (c[k].clamp(0,1).numpy()*65535+.5).astype('<u2').tofile(t+'/i')
            r=subprocess.run([_RD+'runner',_RD+spv,t+'/i',t+'/o',*map(str,(w,h,w,h,65535,0,0,0,0,0,1,1,1,1,1))],capture_output=True,text=True,env={**os.environ,'VIDEO_TILE':tile}); assert r.returncode==0,r.stderr
            outs.append(torch.tensor(np.fromfile(t+'/o','<f2').reshape(h,w,4)[...,:3].astype(np.float32)))
    return torch.stack(outs)
def rawrm(c): return rawrv(c,"mhc.spv","16")   # rawr's modified MHC (video_mhc.glsl)
