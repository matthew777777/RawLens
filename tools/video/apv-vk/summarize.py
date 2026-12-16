#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compact table from tools/gpu/shader-analysis output: Mali registers/occupancy/
spills/total cycles per pipeline and Adreno main-stage register/instruction stats."""
import json, sys, pathlib

root = pathlib.Path(sys.argv[1])
rows = []
for f in sorted(root.glob('*/*/*/result.json')):
    d = json.loads(f.read_text())
    name = pathlib.Path(d['input']).stem
    if d['backend'] == 'mali' and d['returncode'] == 0:
        s = json.loads(d['stdout'])['shaders'][0]['variants'][0]
        p = {x['name']: x['value'] for x in s['properties']}
        tc = s['performance']['total_cycles']
        cyc = dict(zip(s['performance']['pipelines'], tc['cycle_count']))
        rows.append((name, d['core'], f"reg {p.get('work_registers_used')} occ {p.get('thread_occupancy')}% "
                     f"spill {p.get('stack_spilling')} shared {p.get('shared_storage')}B | "
                     f"A {cyc.get('arith_total', 0):.2f} LS {cyc.get('load_store', 0):.2f} "
                     f"bound {','.join(x for x in tc['bound_pipelines'] if x)}"))
    elif d['returncode'] != 0:
        rows.append((name, d['core'], 'FAILED: ' + (d['stderr'].strip().splitlines() or ['?'])[-1]))
    else:
        j = json.loads(d['stdout'])
        st = {}
        for sh in j['shader_info']:
            if sh['name'] == 'main_stats':
                st = {x['name']: x['value'] for x in sh['stats']}
        keys = ['Total instruction count', 'ALU instruction count - 32 bit', 'Flow control instruction count',
                'Memory read instruction count', 'Memory write instruction count',
                'Full precision register footprint per shader instance', 'Spill/fill instruction count',
                'Max waves per SP']
        alias = ['instr', 'alu32', 'flow', 'memR', 'memW', 'regs', 'spill', 'waves']
        rows.append((name, d['core'], ' '.join(f"{a} {st.get(k, '?')}" for a, k in zip(alias, keys))))
for r in rows:
    print(f"{r[0]:15s} {r[1]:10s} {r[2]}")
