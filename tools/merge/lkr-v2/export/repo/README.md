# Lucas-Kanade burst super-resolution (LK-R v2)

Takes a burst of RAW photos from a handheld camera and merges them into one cleaner, more detailed image, at the original size (1x) or
twice the width and height (2x). The small hand shake between the frames is what makes the extra detail possible.

![Rocks: one frame and the 2x merge of 16](assets/rocks_2x.png)

*Handheld phone burst, a 200 x 200 pixel part of the sensor. Left: one frame, demosaiced and enlarged 2x (bicubic). Right: `./run.sh --scale 2`
on all 16 frames, which includes the final contrast step. Same colours and brightness for both; shown at twice the 2x size.*

This is an independent implementation of

- *Lucas-Kanade Reloaded: End-to-End Super-Resolution from Raw Image Bursts*, Lecouat, Ponce, Mairal, ICCV 2021 ([arXiv:2104.06191](https://arxiv.org/abs/2104.06191))
- *High Dynamic Range and Super-Resolution from Raw Image Bursts*, Lecouat, Eboli, Ponce, Mairal, SIGGRAPH 2022 ([arXiv:2207.14671](https://arxiv.org/abs/2207.14671))

with our own changes. The papers use a trained network in every step of the solve. Here a small network only makes the start image; the
rest is measured from the burst: which frames to trust, how much noise there is, what is real detail.

| | Fast version | Python version |
|---|---|---|
| Command | `./run.sh` | `python python/burst.py` |
| Written in | C++ and Vulkan compute | NumPy and PyTorch |
| Use it for | real photos | reading the method, small parts of a photo |

The fast version is the merge of the RawLens camera app: bit for bit when built with the same `glslc`, with invisible differences otherwise. The Python version runs the same solve but leaves some parts out
(listed at the top of `burst.py`), so its pictures are close, not equal.

## Quick start

You need CMake, a C++17 compiler, `glslc` and the Vulkan headers, loader and a driver. On a Mac the [Vulkan SDK](https://vulkan.lunarg.com)
has all of the Vulkan parts.

Put the DNG files of **one** burst in a folder, then:

```bash
./run.sh --in /path/to/burst --out output             # 1x
./run.sh --in /path/to/burst --out output --scale 2   # 2x
```

The result is `merged_1x.dng` or `merged_2x.dng`: linear RGB, for any RAW editor. The first run builds the program.

| Option | Meaning |
|---|---|
| `--scale 1\|2` | output size, default 1 |
| `--frames N` | use only the first N frames |
| `--ref N` | reference frame, counted from 0 in name order; default: the sharpest |
| `--crop W H X Y` | merge only this part, in sensor pixels |
| `--name NAME` | output file name |

16 frames of 12.5 MP on an 8 GB Apple M1 take about 8 s at 1x and 17 s at 2x, reading and writing files included, and about 1.1 GB of
memory. If the exposures in a burst differ, it is merged as an exposure bracket (HDR).

## Python version

```bash
python -m pip install -r python/requirements.txt
python python/burst.py --synthetic -s 2 -o out                              # no photos needed
python python/burst.py /path/to/burst -s 2 --crop 1200,800,192,192 -o out   # x,y,width,height
python python/preview.py output/merged_2x.dng merged_2x.png                 # a picture of a DNG
```

## How it works

1. **Noise** is measured from the burst itself; noise values stored in the files are ignored.
2. **Alignment**: every frame is matched to the reference frame, coarse to fine, down to a fraction of a pixel.
3. **Start image**: the learned demosaic of the reference frame, averaged with the aligned frames.
4. **Solve**: the camera model (move, blur over the pixel, keep one colour) predicts every RAW sample from the image; the image is
   corrected until prediction and samples agree. The motion is refined in between.
5. **Frame check**: samples that disagree with the solve or the reference by more than the noise allows lose their weight, so moving
   people and leaves leave no ghosts. Where hardly a frame is left, the reference frame takes over.
6. **Finish**: checker pattern and noise removal per detail size, then a little contrast for detail that is above the noise.

## Files

| Path | What |
|---|---|
| `python/burst.py` | the merge in Python, start here |
| `python/ops_v2.py` | the camera model, its transpose and derivatives, Lucas-Kanade |
| `python/steps_v2.py` | frame check, noise removal, contrast and other steps as plain NumPy |
| `python/hqs_v2.py` | the solve as the papers write it, any prior can be plugged in |
| `vulkan/host/v2_pipeline.cpp` | the order of the steps in the fast version |
| `vulkan/host/nodes/`, `vulkan/shaders/` | one step per file, and its shaders |
| `vulkan/host/finish/` | last clean-up on the CPU; `nodes/post_chain` does the same on the GPU, this is what it falls back to |
| `vulkan/lite/` | the front end: noise, alignment, tiles, blending |
| `models/` | the demosaic network and step sizes |

## Tests

```bash
python python/tests/run.py        # camera model, derivatives, noise, merge; no GPU needed
cmake --build vulkan/build && python python/steps_parity.py   # single steps: Python against the shaders and C++; after ./run.sh
```

## Known limits

- One burst per folder, all frames the same size, Bayer sensors only.
- Tested on Apple Silicon Macs. The half-float code needs an ARM processor, so x86 PCs are not supported yet.
- The other command line switches (`lkrv2_run` without arguments, `LKRV2_*` in `vulkan/host/v2_config.h`) are for research.
- Comments in the code name test photos and notes that are not in this repo. Training code is not included.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
