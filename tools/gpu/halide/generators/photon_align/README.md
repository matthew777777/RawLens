# PhotonCamera Halide burst aligner (vendored)

Unmodified copy of eszdman/PhotonCamera `396bb79` (GPL-3.0-or-later): the
`alignburst_*` / `alignflow_*` generators behind MFSR's CPU tile aligner
(`tools/gpu/halide/burst_alignment_probe.cpp`). AOT archives for the app are made
by `tools/gpu/halide/build_aot.sh photon_align`; the CLI builds a host copy with
`tools/gpu/halide/build_host_aligner.sh`.
