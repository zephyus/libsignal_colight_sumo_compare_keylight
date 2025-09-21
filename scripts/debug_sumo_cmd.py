#!/usr/bin/env python
"""Debug helper: replicate SUMO command used by LibSignal and run short simulation.
Usage:
  python scripts/debug_sumo_cmd.py --cfg configs/sim/sumo_most.cfg --steps 300
Outputs departed/arrived counts every 60s. Helps diagnose zero-metric issues.
"""
import os, sys, json, argparse

if 'SUMO_HOME' in os.environ:
    sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
import sumolib  # type: ignore
import traci    # prefer traci for simplicity

def build_cmd(sumo_cfg_json):
    with open(sumo_cfg_json) as f:
        cfg = json.load(f)
    if cfg.get('gui') in (True, 'True', 'true'):
        cmd = [sumolib.checkBinary('sumo-gui')]
    else:
        cmd = [sumolib.checkBinary('sumo')]
    if cfg.get('combined_file'):
        cmd += ['-c', os.path.join(cfg['dir'], cfg['combined_file'])]
    else:
        cmd += ['-n', os.path.join(cfg['dir'], cfg['roadnetFile']),
                '-r', os.path.join(cfg['dir'], cfg['flowFile'])]
    if cfg.get('no_warning'):
        cmd.append('--no-warnings')
    return cmd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/sim/sumo_most.cfg')
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--interval', type=int, default=60)
    args = ap.parse_args()
    cmd = build_cmd(args.cfg)
    print('[debug_sumo_cmd] CMD:', ' '.join(cmd))
    # Existence checks
    for flag, path in (('-c/-n net', cmd[2] if len(cmd) > 3 else ''), ('route/combined maybe', cmd[3] if len(cmd) > 4 else '')):
        if path and os.path.exists(path):
            print(f'  exists: {path}')
        elif path:
            print(f'  MISSING: {path}')
    traci.start(cmd)
    departed = arrived = 0
    try:
        for t in range(args.steps):
            traci.simulationStep()
            departed += len(traci.simulation.getDepartedIDList())
            arrived += len(traci.simulation.getArrivedIDList())
            if (t+1) % args.interval == 0:
                running = departed - arrived
                print(f't={t+1}s departed={departed} arrived={arrived} running={running}')
    finally:
        traci.close()
    if departed == 0:
        print('RESULT: NO VEHICLES. Check route file path or combined_file usage.')
    else:
        print('RESULT: Vehicles generated OK.')

if __name__ == '__main__':
    main()
