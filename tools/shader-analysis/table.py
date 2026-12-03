#!/usr/bin/env python3
"""Compact per-shader table from analyze.py summary.json (Mali bound/cycles/regs, Adreno stats, failures).
usage: table.py summary.json [--csv out.csv]"""
import json, sys, os, collections
d = json.load(open(sys.argv[1]))
rows = collections.defaultdict(dict); fails = collections.defaultdict(list)
for x in d['results']:
    name = os.path.basename(x['input']).replace('.spv', ''); core = x['core']
    if x['returncode'] != 0 or '"Compilation failed"' in x['stdout']:
        fails[core].append(name); continue
    try: j = json.loads(x['stdout'])
    except Exception: fails[core].append(name); continue
    if x['backend'] == 'mali':
        s = j['shaders'][0]; v = s['variants'][0]; p = v['performance']
        names = [q['name'] for q in s['hardware']['pipelines']]
        lp = p['longest_path_cycles'] if any(c is not None for c in p['longest_path_cycles']['cycle_count']) else p['total_cycles']
        longest = [c or 0 for c in lp['cycle_count']]
        bound = ','.join(b for b in (lp.get('bound_pipelines') or []) if b)
        props = {q['name']: q['value'] for q in v['properties']}
        rows[name][core] = dict(cyc=max(longest), bound=bound,
            regs=props.get('work_registers_used'), occ=props.get('thread_occupancy'), spill=props.get('has_stack_spilling'),
            ls=longest[names.index('load_store')], tex=longest[names.index('texture')], fma=longest[names.index('arith_fma')])
    else:
        st = {}
        for blk in j['shader_info']:
            for e in blk.get('stats', []): st[(blk['name'], e['name'])] = e['value']
        g = lambda k: next((v for (b, n), v in st.items() if b == 'main_stats' and n == k), None)
        h = lambda k: next((v for (b, n), v in st.items() if k.lower() in n.lower()), None)
        rows[name][core] = dict(ins=g('Total instruction count'), alu32=g('ALU instruction count - 32 bit'), alu16=g('ALU instruction count - 16 bit'),
            tex=g('Texture read instruction count'), mem=g('Memory read instruction count'),
            gpr=g('Overall register footprint per shader instance'), spill=g('Scratch memory usage per shader instance'), occ=g('ALU fiber occupancy percentage'),
            exposed=next((e['value'] for b in j['shader_info'] for e in b.get('latency_hiding_stats', []) if e['name'].startswith('Cycles with exposed long')), None))
cores = sorted({c for r in rows.values() for c in r})
for name in sorted(rows):
    out = [name.ljust(26)]
    for c in cores:
        r = rows[name].get(c)
        if r is None: out.append(f'{c}:FAIL'); continue
        if 'cyc' in r: out.append(f"{c}:{r['cyc']:.2f}cy {r['bound']} r{r['regs']} o{r['occ']}{' SPILL' if r['spill'] else ''}")
        else: out.append(f"{c}:{r['ins']}i a16={r['alu16']} t{r['tex']} m{r['mem']} reg{r['gpr']} occ{r['occ']} exp{r['exposed']}{' SCRATCH'+str(r['spill']) if r['spill'] not in (None,'0') else ''}")
    print('  '.join(out))
print('\nFAILURES')
for c in sorted(fails): print(c, len(fails[c]), ' '.join(sorted(fails[c])))
