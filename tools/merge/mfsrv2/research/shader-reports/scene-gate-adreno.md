# Adreno reports of the D92 scene-gate shaders (sg_in / sg_body / sg_out baked with the shipped weights as specialisation constants)

AOC 7.0.26, compiler E17.52.23.00; parity version (FP32 buffers, not tuned).

## a650

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| sg_apply | 499 | 291 | 1 | 1 | 19 | 0 | 37 |
| sg_body | 2237 | 1468 | 0 | 3 | 11 | 0 | 62 |
| sg_h | 462 | 243 | 21 | 9 | 13 | 0 | 50 |
| sg_in | 429 | 240 | 0 | 3 | 5 | 0 | 100 |
| sg_out | 283 | 88 | 0 | 1 | 4 | 0 | 100 |
| sg_pool | 367 | 120 | 0 | 4 | 18 | 0 | 37 |
| sg_v | 954 | 406 | 0 | 7 | 14 | 0 | 50 |

## a750

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| sg_apply | 753 | 285 | 2 | 6 | 16 | 0 | 75 |
| sg_body | 2205 | 1549 | 0 | 17 | 9 | 0 | 100 |
| sg_h | 421 | 240 | 19 | 9 | 13 | 0 | 87 |
| sg_in | 463 | 241 | 0 | 6 | 5 | 0 | 100 |
| sg_out | 317 | 89 | 0 | 4 | 4 | 0 | 100 |
| sg_pool | 418 | 119 | 0 | 7 | 17 | 0 | 62 |
| sg_v | 759 | 403 | 3 | 7 | 13 | 0 | 87 |

## a840

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| sg_apply | 693 | 284 | 2 | 6 | 18 | 0 | 21 |
| sg_body | 2175 | 1549 | 0 | 17 | 9 | 0 | 43 |
| sg_h | 426 | 237 | 19 | 9 | 13 | 0 | 21 |
| sg_in | 453 | 241 | 0 | 6 | 5 | 0 | 78 |
| sg_out | 253 | 89 | 0 | 4 | 4 | 0 | 100 |
| sg_pool | 373 | 119 | 0 | 7 | 17 | 0 | 21 |
| sg_v | 715 | 402 | 3 | 7 | 13 | 0 | 28 |

No compiler failure, no scratch memory.
