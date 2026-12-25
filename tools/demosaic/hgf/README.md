# HGF: homogeneous gated filters for Bayer demosaicing

A small neural network that turns the red, green and blue pattern of a sensor into a full-colour picture. The app uses its
successor, HGF-U, by default for single photos. HGF-U also handles Quad Bayer sensors; its scripts end in `_u`. The numbers
below are for the first version, HGF.

Licence: Apache-2.0. Written without AMaZE, PhotonCamera or Mimizan code; AMaZE is only run as an
external program for comparison.

**Idea.** Take the square root of the mosaic and pass it through a small network with no additive constants. Such a
network is positively homogeneous, so at each pixel it is a linear filter chosen by local content, and scaling the
exposure scales the output exactly. Measured samples are copied, never estimated. One invocation handles one 2x2 cell.

**Size.** 24 channels, 8 blocks (3x3 in groups of four channels, 1x1 mix, two-sided gate), 12,864 weights,
3,216 MAC/pixel, 10 compute passes. Training uses 4x wider factors that fold into the same filters (`collapse()`).

**Results, dB over AMaZE** (`weights/hgf24x8_r2.pt`; AMaZE fed gamma-coded data, its best case)

| set | linear | sRGB | luma | chroma | hard tiles | sRGB wins |
|---|---|---|---|---|---|---|
| oi10k held out, 150 | +1.63 | +1.43 | +2.01 | +1.25 | +1.45 | 150 |
| Kodak, 24 | +2.00 | +1.96 | +3.19 | +1.56 | +1.89 | 24 |
| McMaster, 18 | +1.72 | +1.40 | +1.33 | +1.24 | +1.24 | 18 |
| Kodak, noise k=0.001 | +1.02 | +0.59 | +0.21 | +1.88 | +1.00 | 23 |

Mali-G615 MC2: 283 ms for 12.5 MP (22.5 ms/MP); phone and PyTorch output score the same. AMaZE at about 36 ms/MP
comes from an older 50 MP app profile, not a side-by-side run.

**Known limits.** Faint blue/yellow tint on a real perforated panel; stage 2 (synthetic gratings) did not remove it.
Tested on one Mali phone; Adreno untested. Compared with TCA3: never measured.

**Use**

    python make_tiles.py TILES.npy
    python train.py --tiles TILES.npy --out r1.pt --width 24 --depth 8 --kind g4 --expand 4 --prelu --steps 24000 --noise .2
    python train.py --tiles TILES.npy --out r2.pt --init r1.pt --width 24 --depth 8 --kind g4 --expand 4 --prelu --steps 36000 --lr 1.2e-3 --noise .2 --pattern .12 --hard .5
    python evaluate.py weights/hgf24x8_r2.pt --amaze AMAZE_EXE
    python gpu/gen.py OUT --ckpt weights/hgf24x8_r2.pt     # Vulkan passes; gpu/run.cpp runs them, gpu/parity.py checks

Training images: Open Images (CC BY 2.0 as listed), IDs split by SHA-1 of the file name.

## HGF-U: Bayer, Quad and Nona with joint denoising (`unified.py`)

Clean-room take on the idea in Tedla et al., "Examining Joint Demosaicing and Denoising for Single-, Quad-, and Nona-Bayer
Patterns" (ICCP 2025): one set of weights for every colour layout, layout given as input. No code or weights from that
work (CC BY-NC-SA). HGF body; the cell input is 12 colour-masked sqrt samples plus sqrt(noise std), so the network stays
exposure-equivariant; all values are estimated (measured ones denoised). Any even-period layout and phase.
About 4,000 MAC/pixel. Mali-G615, 12.5 MP: Bayer 25 ms/MP, Quad 32, Nona 33 (HGF 22).

    python train_u.py --tiles tiles.npy:.5 real_tiles.npy:.5 --out u1.pt --prelu --steps 24000
    python eval_u.py u1.pt --sets oi kodak mcm
    python gpu/gen_u.py OUT --ckpt u1.pt; python gpu/parity_u.py u1.pt OUT IMAGE --runner RUN   # run.cpp ... BLOCK OFFSET NOISE_A NOISE_B
