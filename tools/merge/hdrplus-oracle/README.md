# HDR+ oracle: Burst Photo itself, headless (macOS)

Builds hdr-plus-swift's own Swift + Metal code at the pinned commit; only the DNG reader is replaced. Upstream is
fetched, not vendored.

```
tools/merge/hdrplus-oracle/build.sh build/hdrplus-oracle
hdrplus_burst app/src/main/assets x --export-oracle in/ frame*.dng        # raw frames + metadata
hdrplus_burst app/src/main/assets x --oracle-in in/ --out-f32 ours.f32 [--hq] [--brackets]
python3 tools/merge/hdrplus-oracle/compare.py in/ oracle.f32 ours.f32     # difference in raw codes
```

`main.swift` lists the oracle's own arguments. Run it with `HDRP_ORACLE_METAL=build/hdrplus-oracle/oracle.metal`.
Results: `app/src/main/cpp/hdrplus/PARITY.md`.
