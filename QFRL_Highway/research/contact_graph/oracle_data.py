"""Leakage-aware offline decision dataset for a supervised GNN feasibility pilot.

Each label is obtained from independent counterfactual queue execution, with the
currently admitted workload, constant velocities, and NO future task arrivals.
This is not RL, not an optimal multi-task scheduler, and not a closed-loop evaluation.
"""
import copy
import math
import numpy as np
from model import Config, Simulation, make_scenario, graph_snapshot

def example(sim, arrival, t):
    cfg=sim.cfg
    full=graph_snapshot(sim.nodes,t,sim.pending_cycles(),cfg)
    ids=full["node_ids"]
    source=int(np.where(ids==arrival.source)[0][0])
    # Local two-hop topology, not globally visible future state.
    adj=np.zeros((len(ids),len(ids)),bool)
    edge=np.zeros((len(ids),len(ids),4),np.float32)
    i,j=full["edge_index"]; adj[i,j]=True; edge[i,j]=full["edge_attr"]
    first=np.flatnonzero(adj[source])
    keep=adj[source].copy(); keep[source]=True
    if len(first): keep |= adj[first].any(axis=0)
    sel=np.flatnonzero(keep)
    ego=int(np.where(sel==source)[0][0])
    x=full["x"][sel]
    radio={n.id:0.0 for n in sim.nodes}
    for task in sim.active:
        if task.destination!=task.arrival.source:
            bits=task.upload_left+task.response_left
            radio[task.destination]+=bits
            radio[task.arrival.source]+=bits
    x=np.column_stack((x,np.asarray([radio[int(ids[k])]/1e6 for k in sel],np.float32),
                        (sel==source).astype(np.float32))).astype(np.float32)
    a=adj[np.ix_(sel,sel)]; e=edge[sel][:,sel].copy()
    # Local execution is a candidate even when no communications are available.
    candidate=a[ego].copy(); candidate[ego]=True
    success=np.zeros(len(sel),np.float32)
    delay=np.zeros(len(sel),np.float32)
    energy=np.zeros(len(sel),np.float32)
    for k in np.flatnonzero(candidate):
        trial=Simulation(cfg,sim.nodes,(),"queue")
        trial.active=copy.deepcopy(sim.active)
        trial.admit(arrival,t,destination=int(ids[sel[k]]))
        for step in range(math.ceil(arrival.deadline_s/cfg.dt)+1):
            trial.tick(t+step*cfg.dt)
            changed=[o for o in trial.outcomes if o.task_id==arrival.id]
            if changed: break
        if not changed:
            raise AssertionError("counterfactual task unresolved past deadline")
        o=changed[0]
        success[k]=o.status=="complete"
        delay[k]=o.latency_s
        energy[k]=o.energy_j
    task=np.array([arrival.bits/1e6,arrival.cycles_per_bit/1000,arrival.deadline_s/1.5],np.float32)
    return dict(x=x,adj=a,edge=e,ego=ego,candidate=candidate,success=success,delay=delay,energy=energy,task=task)

def collect_scene(cfg, seed, samples=32):
    nodes,arrivals=make_scenario(cfg,seed)
    sim=Simulation(cfg,nodes,arrivals,"queue")
    rng=np.random.default_rng(seed+719)
    # Sample arrivals from entire graph trajectory, never split nodes from one scene
    # between train and test. Earlier events still influence the workload.
    selected=set(rng.choice(len(arrivals),min(samples,len(arrivals)),replace=False).tolist()) if arrivals else set()
    by_slot={}
    for a in arrivals: by_slot.setdefault(a.slot,[]).append(a)
    examples=[]
    for slot in range(round(cfg.duration/cfg.dt)):
        t=slot*cfg.dt
        for a in by_slot.get(slot,[]):
            if a.id in selected:
                row=example(sim,a,t);row["scene_seed"]=seed;examples.append(row)
            sim.admit(a,t)
        sim.tick(t)
    return examples

def make_splits(samples=24, train_scenes=3):
    # Synthetic non-IID scene clients: different mobility and arrival load.
    clients=[]
    for client,(speed,load,mixed) in enumerate([(40,1,False),(80,3,True),(120,5,True)]):
        rows=[]
        for scene in range(train_scenes):
            cfg=Config(n_vehicles=30,speed_kmh=speed,arrival_rate=load,bidirectional=mixed,duration=10)
            rows.extend(collect_scene(cfg,10000+client*100+scene,samples))
        if not rows: raise RuntimeError("empty train client")
        clients.append(rows)
    val=[]
    for i in range(3):
        val.extend(collect_scene(Config(n_vehicles=30,speed_kmh=80,arrival_rate=3,bidirectional=True,duration=10),20000+i,samples))
    tests={}
    for name,n,speed,load,first in [("in_range",30,80,3,30000),("ood_density_speed",50,140,5,40000)]:
        tests[name]=[]
        for i in range(3):
            tests[name].extend(collect_scene(Config(n_vehicles=n,speed_kmh=speed,arrival_rate=load,bidirectional=True,duration=10),first+i,samples))
    train_ids={x["scene_seed"] for c in clients for x in c}
    val_ids={x["scene_seed"] for x in val}
    test_ids={x["scene_seed"] for v in tests.values() for x in v}
    assert not train_ids&val_ids and not train_ids&test_ids and not val_ids&test_ids
    return clients,val,tests
