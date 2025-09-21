#!/usr/bin/env python3
"""Generate MoST route files deterministically based on legacy generator logic.
Produces route variants and a manifest with SHA256 hashes.
"""
import argparse, os, json, hashlib, numpy as np

FLOWS = [
    [('-10114#1','-10079','10115#2 -10109'),('-10114#1','-10079','-10114#0 10108#0 gneE5'),('-10114#1','-10079','-10114#0 10108#0 10102'),('-10114#1','10076','-10114#0 10107 10102')],
    [('10096#1','10063','10089#3'),('-10185#1','-10071#3','gneE20'),('10096#1','10063','10109'),('-10185#1','-10061#5','gneE19')],
    [('10052#1','10104','10181#1 -10089#3'),('-10064#9','10104','-10068 10102'),('-10051#2','10043','10181#1 gneE4'),('-10064#9','-10110','-10064#4 -10064#3')],
    [('10061#4','-10085','10065#2 10102'),('10071#3','10085','10065#2 -10064#3'),('-10070#1','-10086','gneE9'),('-10063','10085','gneE8')],
]
VOLS_A = [1,2,4,4,4,4,2,1,0,0,0]
VOLS_B = [0,0,0,1,2,4,4,4,4,2,1]
TIMES = list(range(0,3301,300))

FLOW_TEMPLATE = '  <flow id="f{fid}" departPos="random_free" from="{src}" to="{dst}" via="{via}" begin="{begin}" end="{end}" vehsPerHour="{rate}" type="car"/>'


def sha256(path):
    h=hashlib.sha256();
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8192),b''): h.update(chunk)
    return h.hexdigest()


def generate_route(flow_rate:int, seed:int):
    if seed is not None:
        np.random.seed(seed)
    lines = ['<routes>','  <vType id="car" length="5" accel="5" decel="10" speedDev="0.1"/>']
    for idx in range(len(TIMES)-1):
        t_begin, t_end = TIMES[idx], TIMES[idx+1]
        k=0
        # groups 0,1 use VOLS_A; 2,3 use VOLS_B
        for grp, vols in [(0,VOLS_A),(1,VOLS_A),(2,VOLS_B),(3,VOLS_B)]:
            vol = vols[idx]
            if vol<=0: continue
            for ind in range(min(vol,len(FLOWS[grp]))):
                src,dst,via = FLOWS[grp][ind]
                fid = f"{idx}_{k}"; k+=1
                lines.append(FLOW_TEMPLATE.format(fid=fid,src=src,dst=dst,via=via,begin=t_begin,end=t_end,rate=flow_rate))
    lines.append('</routes>')
    return '\n'.join(lines)+"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--variants', type=str, default='200', help='Comma list of variant tags (e.g. 0,40,100,200)')
    ap.add_argument('--flow-rate', type=int, default=325)
    ap.add_argument('--seed', type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {'flow_rate': args.flow_rate, 'seed': args.seed, 'variants': [], 'files': []}
    for tag in [v.strip() for v in args.variants.split(',') if v.strip()]:
        fname = f"most_{tag}.rou.xml"
        content = generate_route(args.flow_rate, args.seed)
        path = os.path.join(args.out_dir, fname)
        with open(path,'w') as f: f.write(content)
        h = sha256(path)
        manifest['variants'].append(tag)
        manifest['files'].append({'file': fname,'sha256': h})
    with open(os.path.join(args.out_dir,'manifest.json'),'w') as f:
        json.dump(manifest,f,indent=2,sort_keys=True)
    print('Generated variants:', manifest['variants'])

if __name__ == '__main__':
    main()
