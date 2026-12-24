import sys; exec(open('lib_c.py').read()); exec(open('ge2.py').read()); exec(open('gm.py').read()); exec(open('gn.py').read())
exec(open('rawrv.py').read())
from PIL import Image,ImageDraw,ImageFont
nw=lambda c:fcol(c,gH(c,dgm.G,**KH['y1'])); ng=lambda c:(lambda e:guardN(c,e,fcol(c,e),**GN['k3']))(gH(c,dgm.G,**KH['y1']))
K=(('OLD DualGreen (app today)',cur),('RAWR modified MHC',rawrm),('NEW DualGreen',nw),('NEW + NEW guard',ng),('plain MHC',mhc),('RCD',rcd)); ft=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',26); W=640
for q,p in enumerate(sys.argv[3:]):
    c,f=region(*map(int,p.split(','))); s=Image.new('RGB',(6*W+50,W+36),(30,30,30)); d=ImageDraw.Draw(s)
    for i,(t,v) in enumerate(K): s.paste(Image.fromarray((f(v(c)).numpy()*255+.5).astype(np.uint8)).resize((W,W),Image.NEAREST),(i*(W+10),36)); d.text((i*(W+10)+6,4),t,fill=(255,255,255),font=ft)
    s.save(os.path.expanduser(f'~/Downloads/DualGreen-vs-RCD/{name}_crop{q+1}_vs_rawr.png'))
