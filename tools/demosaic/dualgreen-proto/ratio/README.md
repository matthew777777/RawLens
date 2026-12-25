# DualGreen ratio colour (2026-12-08)

DualGreen used to draw coloured fringes around bright highlights. These scripts led to the fix.

Tester report: DualGreen "ruins highlights". Cause: v3 colour = bilinear colour
DIFFERENCES in the app's pre-WB domain; differences jump across every bright
edge (clipped G next to unclipped R/B) and spreading them paints fringes/dots.
Fix: local colour RATIOS on the DualGreen plane, R = (g+nf)*sum(R+nf)/sum(g+nf)
(nf 0.002), same taps; downscale site planes hold packHalf2x16(cfa, ge).

Bench = real RAWs binned 2x2 in the pre-WB domain (GT), clipped per channel,
re-mosaiced, + desatWhite as the app. Run with a python that has numpy, scipy,
rawpy (e.g. mfsr-refs/venv) from this folder; DNG paths are in bench_hl.py.

- bench_hl.py   error within 3 px of highlights (raw > 0.7)
- bench_full.py whole-frame video metric (Y, CbCr 4:2:0, luma zipper)
- bench_down.py 1440p / 1080p downscale takes
- zoom.py       side-by-side crops (mhc, dg, dgr)

Results (ratio + guard vs MHC, mean 5 RAWs): highlight zone +1.5..2 dB
(old DG -0.4..-2.6 dB); whole frame Y +0.5/+0.75, CbCr +1.8/+1.5 dB,
zipper 7.0 -> 2.5 % / 12.0 -> 4.4 % (clean/noisy); 1440p/1080p Y +0.6..1,
CbCr +0.7..1 dB. Mali-G615 malioc: 1:1 LS 27 -> 27, A 10.05 -> 10.30.
