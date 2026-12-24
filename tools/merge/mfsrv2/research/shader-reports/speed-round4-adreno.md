# Adreno reports of the M2 node shaders

AOC 7.0.26, compiler E17.52.23.00; parity version (FP32 buffers, not tuned).

## a650

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| cd_aby | 167 | 54 | 0 | 1 | 7 | 0 | 100 |
| cd_box | 166 | 66 | 0 | 2 | 8 | 0 | 100 |
| cd_down | 120 | 46 | 0 | 2 | 10 | 0 | 75 |
| cd_final | 441 | 185 | 1 | 3 | 9 | 0 | 87 |
| cd_finaly | 390 | 122 | 1 | 3 | 7 | 0 | 100 |
| cd_statsx | 132 | 36 | 0 | 2 | 6 | 0 | 100 |
| fm_edgeh | 268 | 109 | 17 | 4 | 7 | 0 | 100 |
| fm_edgev | 421 | 171 | 0 | 1 | 5 | 0 | 100 |
| fm_edgew | 137 | 48 | 0 | 1 | 3 | 0 | 100 |
| fm_fine2 | 2009 | 811 | 37 | 8 | 19 | 0 | 12 |
| fm_rfinal | 1427 | 788 | 2 | 3 | 31 | 0 | 25 |
| fm_rfinal_open | 1902 | 963 | 2 | 3 | 26 | 0 | 25 |
| fm_robust | 2577 | 1371 | 2 | 2 | 20 | 0 | 37 |

## a750

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| cd_aby | 137 | 50 | 0 | 1 | 5 | 0 | 100 |
| cd_box | 129 | 57 | 0 | 2 | 6 | 0 | 100 |
| cd_down | 118 | 44 | 0 | 2 | 9 | 0 | 100 |
| cd_final | 348 | 139 | 1 | 3 | 7 | 0 | 100 |
| cd_finaly | 313 | 106 | 1 | 3 | 5 | 0 | 100 |
| cd_statsx | 93 | 33 | 0 | 2 | 4 | 0 | 100 |
| fm_edgeh | 270 | 106 | 17 | 4 | 6 | 0 | 100 |
| fm_edgev | 497 | 161 | 1 | 3 | 5 | 0 | 100 |
| fm_edgew | 167 | 42 | 0 | 3 | 2 | 0 | 100 |
| fm_fine2 | 2073 | 826 | 41 | 12 | 16 | 0 | 12 |
| fm_rfinal | 1284 | 777 | 2 | 3 | 30 | 0 | 37 |
| fm_rfinal_open | 1741 | 964 | 2 | 3 | 26 | 0 | 37 |
| fm_robust | 2736 | 1374 | 2 | 4 | 19 | 0 | 62 |

## a840

| Shader | instructions | ALU 32 | memory reads | memory writes | registers | scratch | occupancy % |
|---|---|---|---|---|---|---|---|
| cd_aby | 133 | 50 | 0 | 1 | 5 | 0 | 78 |
| cd_box | 120 | 57 | 0 | 2 | 6 | 0 | 65 |
| cd_down | 105 | 44 | 0 | 2 | 9 | 0 | 43 |
| cd_final | 333 | 139 | 1 | 3 | 7 | 0 | 56 |
| cd_finaly | 300 | 106 | 1 | 3 | 5 | 0 | 78 |
| cd_statsx | 89 | 33 | 0 | 2 | 4 | 0 | 100 |
| fm_edgeh | 258 | 106 | 17 | 4 | 6 | 0 | 40 |
| fm_edgev | 477 | 161 | 1 | 3 | 5 | 0 | 78 |
| fm_edgew | 162 | 42 | 0 | 3 | 2 | 0 | 100 |
| fm_fine2 | 1899 | 806 | 40 | 12 | 15 | 0 | 3 |
| fm_rfinal | 1249 | 769 | 2 | 3 | 30 | 0 | 12 |
| fm_rfinal_open | 1632 | 944 | 2 | 3 | 26 | 0 | 12 |
| fm_robust | 2500 | 1374 | 2 | 4 | 19 | 0 | 18 |

No compiler failure, no scratch memory.

