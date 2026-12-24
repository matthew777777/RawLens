# MFSRv2

Multi-frame super-resolution from a burst of RAW frames, after Wronski et al. 2019 and its IPOL 2023 reference implementation, with our own
changes (listed in `python/DEVIATIONS.md`). A burst of Bayer DNGs goes in, one linear RGB DNG comes out. Licence: Apache-2.0.

## Run it

From the repo root:

```bash
tools/merge/mfsrv2/run.sh --in "/path/to/burst" --out "$PWD/output/my-burst"
```

2x (twice the width and height):

```bash
tools/merge/mfsrv2/run.sh --in "/path/to/burst" --out "$PWD/output/my-burst" --scale 2
```

This builds what changed, merges all DNG files in the folder and writes `merged_1x.dng` (or `merged_2x.dng`) and a JPEG preview.
Files of the same name are replaced. Quote paths that contain spaces.

| Option | Meaning |
|---|---|
| `--scale 1\|2` | output size, default 1 |
| `--ref N` | reference frame, counted from 0 in name order, default 0 |
| `--limit N` | use only N frames, the reference included; default all |
| `--name NAME` | output file name, default `merged_1x` / `merged_2x` |
| `--no-preview` | write the DNG only |

A quick trial: add `--limit 4`.

## What to expect

16 frames of 12.5 MP on an 8 GB Apple M1 that was also busy with other work:

| | 1x | 2x |
|---|---|---|
| Output | 4080 x 3058, 75 MB | 8160 x 6116, 300 MB |
| Time | about 40 s | about 45 s |
| Peak memory of the process | 0.7 GB | 1.4 GB |

Each step prints a line with the time. 2x also needs about 1.5 GB of free disk space while it runs; temporary files sit in a hidden
`.mfsrv2-*` folder in the output folder and are removed at the end, also after an error.

## Set up (once)

macOS with Homebrew:

```bash
brew install cmake ninja glslang vulkan-headers vulkan-loader molten-vk python
```

A Vulkan driver is required. KosmicKrisp (Vulkan SDK) is used when it is installed at
`/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json`; otherwise the Vulkan loader picks the driver. `VK_DRIVER_FILES` overrides both.

The Python packages (`python/requirements.txt`) are installed into `tools/merge/mfsrv2/.venv` on the first run, unless the repo already has
a `.venv-mfsrv2` with them. `MFSRV2_PYTHON=/path/to/python` picks another one.

## When something goes wrong

- **`Missing cmake`, `ninja` or `glslangValidator`**: see Set up.
- **`Build failed`**: the last lines of the build log are printed below the message.
- **`merge failed`**: the merge's own output follows. Check the driver first (`vulkaninfo --summary`).
- **`a merge needs at least 2 frames`**: the folder has no `.dng` files directly inside it; subfolders are not searched.
- **`size differs from the first frame`**: the folder holds more than one burst.
- **Very slow**: the Mac is probably swapping; close other heavy programs.

## Where things are

| Path | What |
|---|---|
| `run.sh` | the command above |
| `python/native/burst.py`, `finish.py` | folder in, DNG out; highlights, lens shading and file writing, in strips |
| `python/native/render_full.py` | renders all test bursts of `gate-set/manifest.json` |
| `python/mfsrv2/` | reference implementation in Python (slow, for checking) |
| `src/main/cpp/`, `shaders/` | native merge on Vulkan, used by `run.sh` |
| `host/`, `android/` | desktop and Android builds |
| `python/tests/` | tests: `python python/tests/run.py [part of a file name]`, with the Python that `run.sh` uses |
| `python/DEVIATIONS.md` | every difference from the papers and why |
