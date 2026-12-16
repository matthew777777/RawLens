# Licensing compliance audit: phase 1 findings (2026-12-02)

Status (phase 2, same day): fixes applied, uncommitted. See "Phase 2 changes" at the end.

## Inventory
- 1841 tracked source files (not counting libjxl): 1250 have SPDX headers, 23 have a copyright line only, 568 have no header.
- SPDX counts: GPL-3.0-or-later 1000, Apache-2.0 237 (tools/merge/lkr-lite, tools/merge/sr-pipeline, third_party/craw, tools/models/raw-denoise/pmrid), MIT 10 (TinyDNG), GPL-3.0-only 2 (rawr), GPL-2.0-or-later 1 (MagicLanternRawExposure.kt).
- Git authors: only matthew777777 (two identities) plus "TBH Recovery" (18 commits; check who that is before relicensing own code).
- Upstream licences checked through the GitHub API: PhotonCamera, rawr, darktable, RawTherapee, hdr-plus-swift, VidUltra and OpenDRT are GPL-3.0. RapidRAW is AGPL-3.0. Magic Lantern is GPL-2.0. ACES, Filament, Khronos ToneMapping, google/bgu, PMRID and Depth-Anything-V2 are Apache-2.0. BakingLab, MiDaS, TinyDNG and brotli are MIT. colour-demosaicing and libjxl are BSD-3-Clause. Halide (MIT), libjpeg-turbo (IJG + BSD-3 + zlib), JTransforms (BSD-2), libarchive (BSD-2) and highway (Apache-2.0 / BSD-3) are not machine-detected and need manual confirmation. The jamyl Handheld-MFSR repo returned 404 (renamed or private), so its MIT claim needs confirming.

## Critical issues
1. **Apache-2.0 files containing GPL-3.0-only rawr ports**: tools/merge/sr-pipeline shaders `rexture_fit.comp` ("port of rawr's rx_fit.comp"), `merge_app.comp` / `merge_app_ref.comp` (rawr Rexture / frame normalisation), probably `noise_even.comp`, and `tools/merge/lkr-lite/src/main/cpp/lkrl_solver.cpp` (rawr rx_even grain evening). These must become GPL-3.0-only with rawr attribution, or be clean-room rewritten.
2. **MIT and BSD notices missing in Apache files**: sr-pipeline `align.comp`, `gat.comp`, `ica.comp`, `kernels.comp`, `merge_splat.comp` and `robustness.comp` are "1:1 ports" of Lafenetre's Handheld-MFSR (MIT). `demosaic.comp` is a line-by-line port of colour-demosaicing `menon2007.py` (BSD-3). The upstream copyright and licence text must be kept. NOTICE.md also wrongly says "no upstream code is copied".
3. **Unverified Apache labels in lkr-lite**: `lkrl_api.h` (highlight reconstruction based on darktable / OpposedHighlightsVulkan) and `lkrl_mhc.h` (port of the app's GPL MhcReference) need checking. Relabelling own GPL code as Apache is only fine if every contributor agrees.
4. **The combined work is effectively GPL-3.0-only (plus AGPL-3.0 §13)** because of rawr (GPL-3.0-only) and RapidRAW (AGPL). The About text says "GPL version 3 or later", which is inaccurate for the combined app.
5. **The RapidRAW AGPL port moved**: `rapidraw_cleanup.*` is gone, but `CameraToneBalance.kt` (header lacks attribution) ports RapidRAW 1.7 `highlight_shift`, and `agx_srgb8.glsl:191` cites RapidRAW. The AGPL obligation still applies. Either fix NOTICE.md and the headers, or rewrite the code to drop the AGPL requirement.

## Shipped files with no header (derived code)
- `assets/shaders/amaze/*.glsl` (17 files), `utils/import_amaze.glsl`, `rcd/rcd_final.glsl` and `merged/develop.glsl`: PhotonCamera / RawTherapee AMaZE (Emil Martinec), GPL-3.0(-or-later).
- `assets/spirv/hlrecon.vk.glsl` (RawTherapee hilite_recon), `rtcs.vk.glsl` (RT capture sharpening) and `opposed.vk.glsl` (darktable).
- Vendored rawr files, left unmodified: `assets/spirv/hdrplus/*` (28 files), `cpp/hdrplus/RawMergeHdrPlusGpu.h` (no LICENSE beside it), and `cpp/capture_sharpening/**` (`vk_common` has no LICENSE). Annotate them with REUSE.toml rather than editing the files.
- Own files with no header: `DigitalGain.kt` (rawr-style, so check provenance), `DualRawSaver.kt`, `cpp/tinydng_jni.cpp`, `cpp/CMakeLists.txt`, and about 520 tests and tools.

## NOTICE.md is stale or incomplete
- Points to removed code: FlowNet / NCNN (`cpp/flownet`), `shaders/rawsr/kernel_covariance.glsl`, `RawSrKernelCovariance`, the `androidTest/assets/rawsr/sea` fixture, and `rapidraw_cleanup.*`.
- Missing entirely, though shipped in the APK: libjpeg-turbo (fetched at build time; the IJG licence requires an acknowledgement in the docs), libjxl's highway, brotli and skcms, JTransforms (sr-pipeline), AndroidX, Material, Media3, Kotlin stdlib and LiteRT (Apache-2.0), miniz (TinyDNG), the libarchive headers in `cpp/deps` (no user found, so they may be removable), OpenDRT (GPL-3.0, Jed Smith), the darktable sigmoid, the ACES 2 reference (`aces2-NOTICE` exists but has no NOTICE.md section), the PMRID model, the Lafenetre MFSR ports, colour-demosaicing, and hdr-plus-swift as the origin of the app's own HDR+ host.

## In-app licence viewer (`SettingsAboutTab.kt:79`)
- It hard-codes 8 of the 9 assets, so `film-slr-shutter-NOTICE.txt` never appears.
- No MIT, BSD-2, BSD-3, IJG, zlib or GPL-3.0-only notices are bundled for Halide (runtime embedded in the `.a` files), TinyDNG, miniz, libjxl and its deps, libjpeg-turbo, JTransforms, BakingLab (has a file), CRAW (Apache NOTICE files that §4(d) requires to be reproduced), or rawr.
- Plan: one `licenses/index.json` listing every component with its licence text and NOTICE, a per-component list view, and a build check that fails if a dependency has no entry.

## Binaries and models
- Halide `.a` files (5 filters × 4 ABIs): sources in `tools/gpu/halide`. OK, but the MIT runtime notice is needed in the app.
- `device-profiles/lapis-*-hook.bin`: reproducible from `tools/device/lapis-profile/metadata-hook.S` and `build_hook.py`. OK (add headers).
- `assets/models/pmrid.bin`: architecture from MegEngine PMRID (Apache-2.0). Document the training script, dataset and dataset licence as the preferred form for modification.
- `tools/merge/lkr-lite/src/main/resources/prior/*.bin`, `tools/models/portrait-models/*.tflite` and `python/rawnind-train` checkpoints: confirm they are not packaged. Depth-Anything-V2 Base and Large are CC-BY-NC-4.0, so check which variant `depth_anything_v2_fp16` is.

## Corresponding source
- The libjxl submodule is pinned. OK.
- libjpeg-turbo is fetched by URL at build time: mirror the tarball, or link it from the release.
- `references/upstream` is git-ignored but not needed to build. Check that every release tag builds from the public repo, and attach the source and notices to each GitHub release.

## Next steps (in order)
1. Re-license the rawr-derived sr-pipeline and lkr-lite files (issue 1), and add the MIT/BSD notices (issue 2).
2. Add a REUSE.toml for vendored, binary and generated files, and add SPDX headers to the files above.
3. Rewrite NOTICE.md and add `THIRD_PARTY_LICENSES/`.
4. Build the index-driven licence viewer and the build check.
5. Fix the About text (combined work: GPL-3.0-only plus AGPL §13).
6. Check corresponding source per release.


## Phase 2 changes (2026-12-02)
- sr-pipeline: `rexture_fit.comp` and `merge_app.comp` are now GPL-3.0-only (rawr). The MFSR ports carry `Apache-2.0 AND MIT` (Lafenetre) and the Menon ports `AND BSD-3-Clause` (Colour Developers). `RtCaptureSharpen.kt` is GPL-3.0-or-later. New `tools/merge/sr-pipeline/NOTICE` and `tools/merge/lkr-lite/NOTICE`.
- `CameraToneBalance.kt` is AGPL-3.0-only with RapidRAW credit.
- 426 headerless files got SPDX headers (Apache in sr-pipeline, lkr-lite and raw-denoise; GPL-3.0-or-later elsewhere; upstream holders on the AMaZE, RCD, hlrecon, rtcs, opposed, Quad, OpenDRT and sigmoid files). Shaders keep `#version` on line 1.
- `REUSE.toml` covers vendored, binary, generated and data files. `LICENSES/` holds the SPDX texts. A rough local coverage check finds 0 uncovered files; `reuse lint` has not been run.
- `NOTICE.md` rewritten: licensing model first; stale FlowNet, kernel_covariance, Sea and rapidraw_cleanup entries removed; libjpeg-turbo, libjxl deps, Java deps, LiteRT, OpenDRT, MFSR/Menon ports, models and the shutter sound added; libjxl corrected to v0.13.0.
- In-app viewer reads `assets/licenses/index.json` (36 components, texts bundled). `checkThirdPartyLicenses` runs before release builds and was tested both passing and failing.
- About text corrected (combined work GPL-3.0, AGPL terms for the RapidRAW part, source link).
- Corresponding source: libjpeg-turbo 3.2.0 tarball mirrored in `third_party/libjpeg-turbo/` (CMake prefers it), libjxl CMake fallback aligned to v0.13.0, `tools/release/make_source_release.sh`, `docs/release-source.md`.

## Still open (maintainer decisions)
- Releases 1.0 to 2.4.64: tags were rewritten by filter-repo, so they no longer match the published APKs (see `docs/release-source.md`).
- No release has a full source archive attached yet.
- "TBH Recovery" authorship (18 commits).
- Tracked `__pycache__/*.pyc` (4 files) and the unused libarchive headers could be removed.
- `pmrid.bin` training data is private: decide whether the scripts count as the preferred form for modification, or publish the crops.
