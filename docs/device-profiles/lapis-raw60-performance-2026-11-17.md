# RAW60 recording on lapis, 2026-11-17

> Repository context: [current source state](../CURRENT_STATE.md). This note records its original scope; it does not describe current app behavior.

Goal: a real 60 fps RAW recording at 4080x2304 (9.4 MP, RAW10, nominal 60.007 fps) on the
MT6878 phone, without changing the CRAW encoder or format. **Not reached.**

## App changes measured

- Four encoder workers above 30 fps on phones with eight or more cores; up to three otherwise.
- Monitoring offers are capped near 30 fps; recorded frames are not dropped by the cap.
- The bounded payload pool is allocated before high-rate requests start.
- A worker is retired after three slow incidents in a row instead of one delay over 250 ms.
  The old rule parked two of four workers for the rest of a take.
- One PerformanceHint session per encoder worker (API 31+).

## Results

Eight-second takes without sound; the scene varied, so they do not rank the codecs.

| Codec | Workers | Recorded fps | Frames | Drops |
|---|---:|---:|---:|---:|
| Live (3) | 3 | 53.9 | 408 | 15 |
| Live (3) | 4 | 57.9 | 433 | 1 |
| Live (3) | 5 | 55.6 | 416 | 4 |
| Balanced (1) | 3 / 4 / 5 | 27.3 / 29.8 / 29.7 | | |

Long takes with sound, four workers:

| Build | Recorded fps | Encode ms | Write ms | Committed / acquired |
|---|---:|---:|---:|---:|
| Before the worker fix | 32.0, repeat 23.6 | | | |
| Worker, pool and monitor changes | 21.2 | 140.9 | 30.5 | 625 / 1148 |
| Plus performance hints (30 s) | 48.9 | 34.2 | 25.1 | 1448 / 1501 |

The selected or container frame rate is not the recorded rate; only capture timestamps count.
Denoising before the encoder (`RawDct`) might reduce write size, but was not measured here.
