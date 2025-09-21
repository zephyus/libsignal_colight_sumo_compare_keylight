#!/usr/bin/env python
"""Quick sanity check for MoST scenario vehicle generation.
Runs a short SUMO simulation (300s) with most.sumocfg and prints
departed / arrived vehicle counts every 60s. Helps diagnose 'all metrics zero'.

Usage:
  python scripts/check_most_flow.py [--steps 600]

Requires SUMO_HOME or eclipse-sumo installed (sumolib + traci/libsumo).
"""
import os, sys, argparse

if 'SUMO_HOME' in os.environ:
    TOOLS = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(TOOLS)
else:
    # try import anyway; user may have eclipse-sumo wheel
    pass

import sumolib  # type: ignore
import traci    # use traci for simplicity

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='data/raw_data/most/most.sumocfg')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--interval', type=int, default=60)
    args = ap.parse_args()

    sumo_bin = sumolib.checkBinary('sumo')
    cmd = [sumo_bin, '-c', args.cfg, '--no-step-log', 'true']
    traci.start(cmd)
    departed_total = 0
    arrived_total = 0
    try:
        for t in range(args.steps):
            traci.simulationStep()
            departed_total += len(traci.simulation.getDepartedIDList())
            arrived_total += len(traci.simulation.getArrivedIDList())
            if (t+1) % args.interval == 0:
                print(f"t={t+1}s departed_total={departed_total} arrived_total={arrived_total} running={(departed_total-arrived_total)}")
    finally:
        traci.close()
    if departed_total == 0:
        print("WARNING: No vehicles departed – check <route-files> in most.sumocfg and flow file path.")
    else:
        print("OK: Vehicles generated.")

if __name__ == '__main__':
    main()
