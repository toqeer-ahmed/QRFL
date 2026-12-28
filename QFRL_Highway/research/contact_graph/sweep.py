"""Run short paired CPU experiments. Run from this directory: python sweep.py."""
import argparse, csv, json, platform
from dataclasses import asdict
from pathlib import Path
import numpy as np
from model import Config, POLICIES, Simulation, make_scenario

def run(output, seeds, speeds, rates, counts, directions):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for count in counts:
        for direction in directions:
            for speed in speeds:
                for rate in rates:
                    cfg=Config(n_vehicles=count,speed_kmh=speed,arrival_rate=rate,bidirectional=(direction=="mixed"))
                    for seed in seeds:
                        nodes,arrivals=make_scenario(cfg,seed)
                        for policy in POLICIES:
                            row=Simulation(cfg,nodes,arrivals,policy).run()
                            rows.append({"seed":seed,"vehicles":count,"bidirectional":cfg.bidirectional,
                                         "speed_kmh":speed,"arrival_rate":rate,**row})
    path=output/"phase_a_runs.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    manifest={"scope":"synthetic CPU engineering pilot (not paper reproduction or trained RL)",
              "seeds":seeds,"speeds_kmh":speeds,"arrival_rates_per_vehicle_s":rates,
              "vehicle_counts":counts,"directions":directions,
              "default_config":asdict(Config()),"python":platform.python_version(),"numpy":np.__version__,
              "rows":len(rows)}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    for p in POLICIES:
        x=[r for r in rows if r["policy"]==p]
        print(f'{p:8s} completion={np.mean([r["completion_ratio"] for r in x]):.4f} contact_drops={sum(r["contact_drops"] for r in x)} remote={sum(r["remote_tasks"] for r in x)} timely Mb/J={np.mean([r["timely_mbit_per_j"] for r in x]):.4f}')
    print(f"Wrote {len(rows)} paired runs to {path}")
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="results")
    p.add_argument("--seeds",nargs="+",type=int,default=[42,123,2026])
    p.add_argument("--speeds",nargs="+",type=float,default=[40,80,120])
    p.add_argument("--rates",nargs="+",type=float,default=[1,5])
    p.add_argument("--counts",nargs="+",type=int,default=[30])
    p.add_argument("--directions",nargs="+",choices=["same","mixed"],default=["same","mixed"])
    args=p.parse_args()
    return run(args.output,args.seeds,args.speeds,args.rates,args.counts,args.directions)
if __name__=="__main__": main()
