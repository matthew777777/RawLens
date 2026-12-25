# Training of the MFSRv2 kernel and deblur network

Trains the small networks that MFSRv2 can use to shape its merge and to sharpen the result.

    python train/pkn.py run --work DIR --stills DIR [DIR ...] --bursts DIR [DIR ...]    # all stages, resumable
    python train/pkn.py status --work DIR

Stages: `noise` (our noise fit on every real burst) · `stills` (index, sharpness screen, tiles of large photos) · `parity` (torch merge = Python reference) ·
`train` (per scale: fixed polynomial, deblur only, kernels only, both) · `eval` (full pipeline on held-out scenes) · `real` (held-out frame of every real burst) · `report`.
`manifest.json` in DIR lists the sources and image names behind the weights. Nothing here reads noise metadata from files.
