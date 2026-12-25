# Speed and quality tests

Measurements and investigations, mostly about the LK-R merge in November 2026. The app has used a newer version, [LK-R v2](../../tools/merge/lkr-v2/README.md), since December, so treat the numbers as history. The findings about what causes artefacts are still useful.

In these notes, "maze" and "zipper" are the false dotted or zigzag patterns a merge can leave in fine detail. "Guide" is the reference photo used to decide which frames to trust.

## Speed

| Note | What it is about |
|---|---|
| [LK-R, 12 November](lkr-2026-11-12.md) | Where the time goes, from a real phone log |
| [Fixed-quality tests](lkr-fixed-quality-2026-11-13.md) | Two speedups that don't change the picture |
| [Changes for phones](lkr-mobile-integration-2026-11-17/README.md) | What went into the app |
| [Time per step](lkr-full-lapis-stage-profile-2026-11-22/README.md) | Every stage on a Redmi Note 15 Pro 5G |
| [Neural processor test](lkr-full-npu-synthetic-2026-11-22/README.md) | Whether the phone's NPU would help |
| [Merging while the viewfinder runs](lkr-viewfinder-contention.md) | Why the preview stutters |
| [Viewfinder and GPU](raw-mobile-gpu-audit-2026-11-14.md) | A review of the shaders |

## Detail against ghosts

A merge has to leave out things that moved without throwing away fine detail that didn't.

| Note | What it is about |
|---|---|
| [Research](lkr-rejection-research-2026-11-13.md), [test of the idea](lkr-rejection-validation-2026-11-13.md) | Why still detail was rejected; the guide helps in part |
| [Dots in leaves](lkr-guide-foliage-2026-11-13.md), [repair attempts](lkr-guide-on-experiments-2026-11-13.md), [a filter](lkr-guide-notch-feasibility-2026-11-13.md), [guide on or off](lkr-guide-fast-ab-2026-11-13.md), [plan](lkr-foliage-research-plan-2026-11-13.md) | The guide causes a checkerboard in moving leaves; no repair worked fully |
| [Car at 2×](lkrl-car-2x-fallback-2026-11-15.md) | Too much was rejected |
| [Alignment](lkrl-alignment-accuracy/README.md), [second version](lkrl-alignment-accuracy/motion-v2-2026-11-25.md) | How exactly frames are lined up |
| [Full LK-R, Lite and a learned version](lkr-matched-quality-2026-11-22/README.md) | Compared on the same frames |

## False patterns and soft walls

| Note | What it is about |
|---|---|
| [Leaves and walls](lkrl-foliage-wall-2026-11-15.md), [dark walls](lkrl-wall-geometry-2026-11-15.md) | Two corrections |
| [Walls compared with MFSR](lkrl-wall-vs-srpipeline-2026-11-16.md) | Not solved at the time |
| [Maze patterns](lkrl-maze-investigation.md), [what remained](lkrl-residual-maze-2026-11-16.md), [an unstable update step](lkrl-update-stability-2026-11-16.md) | One cause found, but not all of them |

## Phone logs

- [Motorola, Encoded Video preview](motorola-encoded-preview-2026-11-13.md)
- [vivo, merging](vivo-logcat-merge-2026-11-13.md)
