# HDR+ merge shaders

> See [current repository state](../../../../../../docs/CURRENT_STATE.md) for app integration and build requirements.

`hp_*`: RawLens's port of Burst Photo (https://github.com/martin-marek/hdr-plus-swift, GPL-3.0, commit
`69cb0572bb6712e160c448260125cb6099bdfd87`). Each source names the upstream kernels it covers. Parity numbers:
`app/src/main/cpp/hdrplus/PARITY.md`. The app loads only these `.spv` files.

Rebuild all of them with `./build.sh` (needs `$VULKAN_SDK`, or glslang and SPIRV-Tools on `PATH`).

`_gate` = motion gate after rawr (GPL-3.0-only), `hp_fuse` / `_fuse` = Fast by measured noise, `_ev` = exposure-bracket variant, `_h` = r16f pyramid levels where the device supports them.

The earlier port taken from rawr (`hdrp_*` / `hdrq_*`) was removed on 2026-12-23; provenance in `UPSTREAM.md`.
