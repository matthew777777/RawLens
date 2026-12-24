# Mali-G615 reports of the D92 scene-gate shaders

malioc 2026.5.0; sg_in / sg_body / sg_out baked with the shipped weights (specialisation constants), workgroup 8 x 8 (sg_h 64 x 1).

| Shader | work registers | occupancy | arith | load/store | texture | bound | spills |
|---|---|---|---|---|---|---|---|
| sg_apply | 64|50 % | 1.78|3.00|2.00|LS | 0 |
| sg_body | 64|50 % | 20.16|6.00|3.75|A | 0 |
| sg_h | 32|100 % | 3.72|35.00|0.00|LS | 0 |
| sg_in | 32|100 % | 1.95|6.00|0.50|LS | 0 |
| sg_out | 21|100 % | 0.45|2.00|0.38|LS | 0 |
| sg_pool | 62|50 % | 0.50|8.00|2.00|LS | 0 |
| sg_v | 32|100 % | 4.69|19.00|2.62|LS | 0 |
