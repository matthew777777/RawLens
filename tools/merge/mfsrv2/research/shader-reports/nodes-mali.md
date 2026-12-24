# Mali reports of the M2.3 node shaders

Mali Offline Compiler v2026.5.0 (Build 922df8); total cycles per thread (loops counted once, so al_* per-tile shaders read too low); parity version (FP32 buffers, not tuned).

## Mali-G615

| Shader | Work registers | Stack / spill (bytes) | Arithmetic | Load/store | Texture | Bound by |
|---|---|---|---|---|---|---|
| accumulate | 32 | 0 / 0 | 5.02 | 19.00 | 0.00 | load_store |
| add_rc | 7 | 0 / 0 | 0.16 | 3.00 | 0.00 | load_store |
| al_blur | 15 | 0 / 0 | 0.94 | 5.00 | 0.00 | load_store |
| al_down | 12 | 0 / 0 | 0.64 | 4.00 | 0.00 | load_store |
| al_ica | 64 | 0 / 0 | 5.41 | 125.00 | 0.00 | load_store |
| al_map | 19 | 0 / 0 | 0.75 | 8.00 | 0.00 | load_store |
| al_match | 61 | 0 / 0 | 8.77 | 112.00 | 0.00 | load_store |
| al_residual | 64 | 0 / 0 | 6.28 | 73.00 | 0.00 | load_store |
| al_tiles | 32 | 0 / 0 | 3.40 | 105.00 | 0.00 | load_store |
| cross_tile | 14 | 0 / 0 | 0.30 | 4.00 | 0.00 | load_store |
| dbg_read | 8 | 0 / 0 | 0.12 | 1.00 | 0.12 | load_store |
| erode | 20 | 0 / 0 | 1.09 | 7.00 | 0.00 | load_store |
| fa_blur | 12 | 0 / 0 | 0.30 | 3.00 | 0.38 | load_store |
| fa_down | 12 | 0 / 0 | 0.39 | 3.00 | 0.25 | load_store |
| fa_grad | 12 | 0 / 0 | 0.38 | 2.00 | 0.50 | load_store |
| fa_grey | 32 | 0 / 0 | 4.56 | 24.00 | 0.88 | load_store |
| fa_ica | 64 | 0 / 0 | 5.25 | 107.00 | 0.75 | load_store |
| fa_map | 9 | 0 / 0 | 0.30 | 3.00 | 0.12 | load_store |
| fa_match | 64 | 4 / 4 | 17.72 | 197.00 | 1.25 | load_store |
| fa_residual | 64 | 0 / 0 | 4.89 | 40.00 | 1.12 | load_store |
| fa_tiles | 32 | 0 / 0 | 3.35 | 99.00 | 0.88 | load_store |
| fm_accum | 64 | 48 / 4 | 7.19 | 12.40 | 1.50 | load_store |
| fm_final | 64 | 0 / 0 | 4.95 | 6.00 | 0.88 | load_store |
| fm_front | 17 | 0 / 0 | 0.88 | 6.00 | 0.00 | load_store |
| fm_mean | 23 | 0 / 0 | 0.31 | 2.00 | 0.50 | load_store |
| fm_omega | 20 | 0 / 0 | 1.04 | 2.00 | 0.50 | load_store |
| fm_refstats | 64 | 0 / 0 | 1.30 | 4.00 | 1.12 | load_store |
| fm_refterms | 32 | 0 / 0 | 1.51 | 15.00 | 1.00 | load_store |
| fm_rfinal | 64 | 64 / 64 | 8.20 | 5.62 | 1.88 | arith_total |
| fm_robust | 64 | 0 / 0 | 11.88 | 5.00 | 7.00 | arith_total |
| gat_quad | 21 | 0 / 0 | 0.88 | 5.00 | 0.00 | load_store |
| grey_fir | 13 | 0 / 0 | 2.09 | 8.00 | 0.00 | load_store |
| guide | 10 | 0 / 0 | 0.38 | 5.00 | 0.00 | load_store |
| normalize | 12 | 0 / 0 | 0.34 | 2.00 | 0.00 | load_store |
| omega | 30 | 0 / 0 | 1.47 | 10.00 | 0.00 | load_store |
| reference | 64 | 0 / 0 | 3.66 | 15.00 | 0.00 | load_store |
| robust | 64 | 0 / 0 | 4.89 | 42.00 | 0.00 | load_store |
| stats | 57 | 0 / 0 | 1.21 | 12.00 | 0.00 | load_store |
| vf_load | 17 | 0 / 0 | 0.78 | 3.00 | 0.00 | load_store |

## Mali-G720

| Shader | Work registers | Stack / spill (bytes) | Arithmetic | Load/store | Texture | Bound by |
|---|---|---|---|---|---|---|
| accumulate | 32 | 0 / 0 | 4.87 | 19.00 | 0.00 | load_store |
| add_rc | 7 | 0 / 0 | 0.16 | 3.00 | 0.00 | load_store |
| al_blur | 15 | 0 / 0 | 0.94 | 5.00 | 0.00 | load_store |
| al_down | 12 | 0 / 0 | 0.64 | 4.00 | 0.00 | load_store |
| al_ica | 64 | 0 / 0 | 5.41 | 125.00 | 0.00 | load_store |
| al_map | 19 | 0 / 0 | 0.75 | 8.00 | 0.00 | load_store |
| al_match | 61 | 0 / 0 | 8.77 | 112.00 | 0.00 | load_store |
| al_residual | 64 | 0 / 0 | 6.28 | 73.00 | 0.00 | load_store |
| al_tiles | 32 | 0 / 0 | 3.40 | 105.00 | 0.00 | load_store |
| cross_tile | 14 | 0 / 0 | 0.30 | 4.00 | 0.00 | load_store |
| dbg_read | 8 | 0 / 0 | 0.12 | 1.00 | 0.12 | load_store |
| erode | 20 | 0 / 0 | 1.09 | 7.00 | 0.00 | load_store |
| fa_blur | 12 | 0 / 0 | 0.30 | 3.00 | 0.38 | load_store |
| fa_down | 12 | 0 / 0 | 0.39 | 3.00 | 0.25 | load_store |
| fa_grad | 12 | 0 / 0 | 0.38 | 2.00 | 0.50 | load_store |
| fa_grey | 32 | 0 / 0 | 4.53 | 24.00 | 0.88 | load_store |
| fa_ica | 64 | 0 / 0 | 5.25 | 107.00 | 0.75 | load_store |
| fa_map | 9 | 0 / 0 | 0.30 | 3.00 | 0.12 | load_store |
| fa_match | 64 | 4 / 4 | 17.72 | 197.00 | 1.25 | load_store |
| fa_residual | 64 | 0 / 0 | 4.89 | 40.00 | 1.12 | load_store |
| fa_tiles | 32 | 0 / 0 | 3.35 | 99.00 | 0.88 | load_store |
| fm_accum | 64 | 48 / 4 | 7.12 | 12.40 | 1.50 | load_store |
| fm_final | 64 | 0 / 0 | 4.93 | 6.00 | 0.88 | load_store |
| fm_front | 16 | 0 / 0 | 0.88 | 6.00 | 0.00 | load_store |
| fm_mean | 23 | 0 / 0 | 0.31 | 2.00 | 0.50 | load_store |
| fm_omega | 20 | 0 / 0 | 1.04 | 2.00 | 0.50 | load_store |
| fm_refstats | 64 | 0 / 0 | 1.30 | 4.00 | 1.12 | load_store |
| fm_refterms | 32 | 0 / 0 | 1.51 | 15.00 | 1.00 | load_store |
| fm_rfinal | 64 | 184 / 184 | 8.14 | 8.94 | 1.88 | load_store |
| fm_robust | 64 | 0 / 0 | 11.79 | 5.00 | 7.00 | arith_total |
| gat_quad | 16 | 0 / 0 | 0.88 | 5.00 | 0.00 | load_store |
| grey_fir | 13 | 0 / 0 | 2.09 | 8.00 | 0.00 | load_store |
| guide | 10 | 0 / 0 | 0.38 | 5.00 | 0.00 | load_store |
| normalize | 12 | 0 / 0 | 0.34 | 2.00 | 0.00 | load_store |
| omega | 30 | 0 / 0 | 1.47 | 10.00 | 0.00 | load_store |
| reference | 32 | 0 / 0 | 3.66 | 15.00 | 0.00 | load_store |
| robust | 64 | 0 / 0 | 4.87 | 42.00 | 0.00 | load_store |
| stats | 57 | 0 / 0 | 1.21 | 12.00 | 0.00 | load_store |
| vf_load | 17 | 0 / 0 | 0.78 | 3.00 | 0.00 | load_store |

## Immortalis-G925

| Shader | Work registers | Stack / spill (bytes) | Arithmetic | Load/store | Texture | Bound by |
|---|---|---|---|---|---|---|
| accumulate | 32 | 0 / 0 | 3.97 | 19.00 | 0.00 | load_store |
| add_rc | 7 | 0 / 0 | 0.09 | 3.00 | 0.00 | load_store |
| al_blur | 15 | 0 / 0 | 0.49 | 5.00 | 0.00 | load_store |
| al_down | 12 | 0 / 0 | 0.34 | 4.00 | 0.00 | load_store |
| al_ica | 64 | 0 / 0 | 5.41 | 125.00 | 0.00 | load_store |
| al_map | 19 | 0 / 0 | 0.43 | 8.00 | 0.00 | load_store |
| al_match | 61 | 0 / 0 | 6.66 | 112.00 | 0.00 | load_store |
| al_residual | 64 | 0 / 0 | 5.02 | 73.00 | 0.00 | load_store |
| al_tiles | 32 | 0 / 0 | 3.40 | 105.00 | 0.00 | load_store |
| cross_tile | 14 | 0 / 0 | 0.27 | 4.00 | 0.00 | load_store |
| dbg_read | 8 | 0 / 0 | 0.06 | 1.00 | 0.12 | load_store |
| erode | 20 | 0 / 0 | 0.55 | 7.00 | 0.00 | load_store |
| fa_blur | 12 | 0 / 0 | 0.25 | 3.00 | 0.38 | load_store |
| fa_down | 12 | 0 / 0 | 0.26 | 3.00 | 0.25 | load_store |
| fa_grad | 12 | 0 / 0 | 0.25 | 2.00 | 0.50 | load_store |
| fa_grey | 32 | 0 / 0 | 2.83 | 24.00 | 0.88 | load_store |
| fa_ica | 64 | 0 / 0 | 5.25 | 107.00 | 0.75 | load_store |
| fa_map | 9 | 0 / 0 | 0.19 | 3.00 | 0.12 | load_store |
| fa_match | 64 | 4 / 4 | 11.77 | 197.00 | 1.25 | load_store |
| fa_residual | 64 | 0 / 0 | 4.89 | 40.00 | 1.12 | load_store |
| fa_tiles | 32 | 0 / 0 | 3.35 | 99.00 | 0.88 | load_store |
| fm_accum | 64 | 48 / 4 | 6.69 | 12.40 | 1.50 | load_store |
| fm_final | 64 | 0 / 0 | 4.64 | 6.00 | 0.88 | load_store |
| fm_front | 16 | 0 / 0 | 0.88 | 6.00 | 0.00 | load_store |
| fm_mean | 23 | 0 / 0 | 0.31 | 2.00 | 0.50 | load_store |
| fm_omega | 20 | 0 / 0 | 1.04 | 2.00 | 0.50 | load_store |
| fm_refstats | 64 | 0 / 0 | 1.30 | 4.00 | 1.12 | load_store |
| fm_refterms | 32 | 0 / 0 | 1.51 | 15.00 | 1.00 | load_store |
| fm_rfinal | 64 | 184 / 184 | 5.62 | 8.94 | 1.88 | load_store |
| fm_robust | 64 | 0 / 0 | 11.79 | 5.00 | 7.00 | arith_total |
| gat_quad | 16 | 0 / 0 | 0.88 | 5.00 | 0.00 | load_store |
| grey_fir | 13 | 0 / 0 | 1.10 | 8.00 | 0.00 | load_store |
| guide | 10 | 0 / 0 | 0.22 | 5.00 | 0.00 | load_store |
| normalize | 12 | 0 / 0 | 0.20 | 2.00 | 0.00 | load_store |
| omega | 30 | 0 / 0 | 1.22 | 10.00 | 0.00 | load_store |
| reference | 32 | 0 / 0 | 2.79 | 15.00 | 0.00 | load_store |
| robust | 64 | 0 / 0 | 4.17 | 42.00 | 0.00 | load_store |
| stats | 57 | 0 / 0 | 1.21 | 12.00 | 0.00 | load_store |
| vf_load | 17 | 0 / 0 | 0.50 | 3.00 | 0.00 | load_store |
