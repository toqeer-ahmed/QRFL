"""A deliberately small slot-based highway model for validating graph/offloading semantics.

All scenario parameters are design assumptions, not values extracted from Khan et al.
Infrastructure is fixed; vehicles travel along a straight open corridor at constant signed
velocity. Radio capacity is per orthogonal receiver resource, not a full interference model.
"""
from dataclasses import dataclass, field
import math
import numpy as np

@dataclass(frozen=True)
class Config:
    dt: float = 0.1
    duration: float = 15.0
    n_vehicles: int = 30
    road_m: float = 2000.0
    speed_kmh: float = 120.0
    speed_spread_kmh: float = 12.0
    bidirectional: bool = False
    rsu_spacing_m: float = 750.0
    rsu_radius_m: float = 300.0
    v2v_radius_m: float = 120.0
    bandwidth_hz: float = 1e6
    tx_power_w: float = 0.1
    noise_w: float = 1e-13
    reference_gain: float = 1e-3
    path_loss_exponent: float = 2.2
    kappa: float = 1e-28
    arrival_rate: float = 2.0
    min_bits: int = 500_000
    max_bits: int = 1_500_000
    min_cycles_per_bit: int = 500
    max_cycles_per_bit: int = 1500
    min_deadline_s: float = 0.4
    max_deadline_s: float = 1.5
    result_fraction: float = 0.02

    def __post_init__(self):
        if self.dt <= 0 or self.duration <= 0 or self.n_vehicles <= 0:
            raise ValueError("positive dt, duration and vehicle count required")
        if min(self.road_m, self.rsu_spacing_m, self.rsu_radius_m, self.v2v_radius_m,
               self.bandwidth_hz, self.noise_w, self.reference_gain, self.path_loss_exponent,
               self.tx_power_w, self.kappa, self.min_bits, self.min_cycles_per_bit,
               self.min_deadline_s) <= 0:
            raise ValueError("invalid physical parameter")
        if (self.speed_kmh < 0 or self.speed_spread_kmh < 0 or self.arrival_rate < 0
            or self.max_bits < self.min_bits or self.max_cycles_per_bit < self.min_cycles_per_bit
            or self.max_deadline_s < self.min_deadline_s or not 0 <= self.result_fraction <= 1):
            raise ValueError("invalid distribution or result fraction")
        if not math.isclose(self.duration / self.dt, round(self.duration / self.dt), abs_tol=1e-7):
            raise ValueError("duration must be an integral number of slots")

@dataclass(frozen=True)
class Node:
    id: int
    kind: str
    x0: float
    v: float
    cpu_hz: float

    def x(self, t):
        return self.x0 + self.v * t

@dataclass(frozen=True)
class Arrival:
    id: int
    source: int
    slot: int
    bits: int
    cycles_per_bit: int
    deadline_s: float

@dataclass
class Task:
    arrival: Arrival
    destination: int
    deadline: float
    stage: str
    upload_left: float
    cycles_left: float
    response_left: float
    energy: float = 0.0

@dataclass
class Outcome:
    task_id: int
    source: int
    destination: int
    bits: int
    status: str
    latency_s: float
    energy_j: float

POLICIES = ("local", "nearest", "queue", "contact")

def contact_duration(relative_position, relative_velocity, radius):
    """Remaining continuous geometric contact under constant signed speed."""
    d, v = float(relative_position), float(relative_velocity)
    if radius <= 0:
        raise ValueError("radius must be positive")
    if abs(d) > radius:
        return 0.0
    if abs(v) < 1e-12:
        return math.inf
    return max(0.0, ((radius if v > 0 else -radius) - d) / v)

def link(a, b, t, cfg):
    """Symmetric geometry, simplified Shannon link; no packet loss or interference."""
    if a.id == b.id or (a.kind == b.kind == "rsu"):
        return 0.0, 0.0, 0.0
    d = b.x(t) - a.x(t)
    radius = cfg.rsu_radius_m if "rsu" in (a.kind, b.kind) else cfg.v2v_radius_m
    lifetime = contact_duration(d, b.v - a.v, radius)
    if lifetime <= 0:
        return abs(d), 0.0, 0.0
    # Orthogonal per-receiver resource. Path gain clamped at 1 m.
    snr = cfg.tx_power_w * cfg.reference_gain / (max(1.0, abs(d)) ** cfg.path_loss_exponent * cfg.noise_w)
    rate = cfg.bandwidth_hz * math.log2(1.0 + snr)
    return abs(d), lifetime, rate

def make_scenario(cfg, seed):
    """Generate one reproducible offered workload; independent of controller actions."""
    rng = np.random.default_rng(seed)
    nodes = []
    for i in range(cfg.n_vehicles):
        direction = (-1 if rng.random() < 0.5 else 1) if cfg.bidirectional else 1
        speed = max(0.0, rng.normal(cfg.speed_kmh, cfg.speed_spread_kmh)) / 3.6
        nodes.append(Node(i, "vehicle", float(rng.uniform(0, cfg.road_m)),
                          direction * speed, float(rng.uniform(2, 4)) * 1e9))
    # Cover all positions reachable over the generation horizon plus deadline drain.
    horizon = cfg.duration + cfg.max_deadline_s + cfg.dt
    xlo = min([0.0] + [n.x(horizon) for n in nodes])
    xhi = max([cfg.road_m] + [n.x(horizon) for n in nodes])
    start = math.floor(xlo / cfg.rsu_spacing_m) * cfg.rsu_spacing_m
    end = math.ceil(xhi / cfg.rsu_spacing_m) * cfg.rsu_spacing_m
    for x in np.arange(start, end + 0.1, cfg.rsu_spacing_m):
        nodes.append(Node(len(nodes), "rsu", float(x), 0.0, 9e9))
    arrivals = []
    for slot in range(round(cfg.duration / cfg.dt)):
        for source in range(cfg.n_vehicles):
            for _ in range(rng.poisson(cfg.arrival_rate * cfg.dt)):
                arrivals.append(Arrival(len(arrivals), source, slot,
                    int(rng.integers(cfg.min_bits, cfg.max_bits + 1)),
                    int(rng.integers(cfg.min_cycles_per_bit, cfg.max_cycles_per_bit + 1)),
                    float(rng.uniform(cfg.min_deadline_s, cfg.max_deadline_s))))
    return tuple(nodes), tuple(arrivals)

def graph_snapshot(nodes, t, pending_cycles, cfg):
    """GNN-ready node features and directed edge attributes; graph ids define row order.
    Features (fixed units/scales, no future label): RSU flag, speed/40 m/s,
    CPU/10 GHz, pending CPU seconds, normalized position; edges: distance/300 m,
    signed relative speed/40 m/s, capped contact/30 s, rate in Mbit/s.
    """
    ids = [n.id for n in nodes]
    x = np.asarray([[float(n.kind == "rsu"), n.v / 40, n.cpu_hz / 1e10,
                    pending_cycles.get(n.id, 0.0) / n.cpu_hz, n.x(t) / cfg.road_m]
                   for n in nodes], dtype=np.float32)
    src, dst, attr = [], [], []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            d, life, rate = link(a,b,t,cfg)
            if life > 0:
                src.append(i); dst.append(j)
                attr.append([d/300.0, (b.v-a.v)/40.0, min(life,30.0)/30.0, rate/1e6])
    return {"node_ids": np.array(ids, dtype=np.int64), "x":x,
            "edge_index":np.array([src,dst],dtype=np.int64),
            "edge_attr":np.array(attr,dtype=np.float32).reshape(-1,4)}

def _slots(service_s, dt):
    return math.ceil(max(0.0, service_s) / dt - 1e-10) * dt

class Simulation:
    def __init__(self, cfg, nodes, arrivals, policy):
        if policy not in POLICIES: raise ValueError(policy)
        self.cfg, self.nodes, self.arrivals, self.policy = cfg, nodes, arrivals, policy
        self.by_id = {n.id:n for n in nodes}
        self.active=[]
        self.outcomes=[]
        self.cpu_busy_cycles=0.0
        self.tx_bits=0.0
        self.energy_cpu=0.0
        self.energy_tx=0.0
        self.edge_count_sum=0
        self.snapshots=0

    def pending_cycles(self):
        out = {n.id:0.0 for n in self.nodes}
        for task in self.active:
            out[task.destination] += task.cycles_left
        return out

    def candidates(self, arrival, t):
        a=self.by_id[arrival.source]
        cfg=self.cfg
        workload=self.pending_cycles()
        cycles=arrival.bits*arrival.cycles_per_bit
        rows=[]
        for b in self.nodes:
            if b.id==a.id:
                d,life,rate=0.0,math.inf,math.inf
            else:
                d,life,rate=link(a,b,t,cfg)
                if life<=0: continue
            # Estimates deliberately ignore radio contention and future arrivals.
            tx=0.0 if b.id==a.id else _slots(arrival.bits / rate,cfg.dt)
            rx=0.0 if b.id==a.id else _slots(arrival.bits*cfg.result_fraction / rate,cfg.dt)
            service=_slots((workload[b.id]+cycles)/b.cpu_hz,cfg.dt)
            delay=tx+service+rx
            energy=cfg.kappa*cycles*b.cpu_hz**2 + cfg.tx_power_w*(0.0 if b.id==a.id else arrival.bits*(1+cfg.result_fraction)/rate)
            rows.append({"id":b.id,"distance":d,"life":life,"delay":delay,"energy":energy,
                         "feasible":delay<=min(life,arrival.deadline_s)+1e-9})
        return rows

    def choose(self,a,t):
        rows=self.candidates(a,t)
        if self.policy=="local": return a.source
        if self.policy=="nearest":
            off=[r for r in rows if r["id"]!=a.source]
            return min(off,key=lambda r:(r["distance"],r["id"]))["id"] if off else a.source
        if self.policy=="queue":
            return min(rows,key=lambda r:(r["delay"],r["energy"],r["id"]))["id"]
        feasible=[r for r in rows if r["feasible"]]
        # Prefer the lowest predicted delay among deadline/contact-feasible candidates;
        # when none is predicted feasible, still serve the least-late candidate.
        return min(feasible,key=lambda r:(r["delay"],r["energy"],r["id"]))["id"] if feasible else min(rows,key=lambda r:(r["delay"],r["energy"],r["id"]))["id"]

    def admit(self,a,t,destination=None):
        d=self.choose(a,t) if destination is None else destination
        remote=d!=a.source
        self.active.append(Task(a,d,t+a.deadline_s,"upload" if remote else "compute",
                                float(a.bits) if remote else 0.0,
                                float(a.bits*a.cycles_per_bit),
                                float(a.bits*self.cfg.result_fraction) if remote else 0.0))

    def finish(self,task,status,t):
        a=task.arrival
        self.outcomes.append(Outcome(a.id,a.source,task.destination,a.bits,status,
                                     max(0.0,t-a.slot*self.cfg.dt),task.energy))

    def tick(self,t):
        cfg=self.cfg
        end=t+cfg.dt
        expired=[]
        for task in self.active:
            if end>task.deadline+1e-9:
                expired.append((task,"deadline"))
            elif task.destination!=task.arrival.source:
                a,b=self.by_id[task.arrival.source],self.by_id[task.destination]
                if link(a,b,t,cfg)[1]+1e-9<cfg.dt:
                    expired.append((task,"contact_loss"))
        for task,status in expired:
            self.finish(task,status,t)
            self.active.remove(task)
        # Snapshot readiness: stage transitions cannot be served until next slot.
        ready=sorted(self.active,key=lambda z:(z.deadline,z.arrival.id))
        cpu_left={n.id:n.cpu_hz*cfg.dt for n in self.nodes}
        # One half-duplex radio resource per node per slot; links orthogonal.
        radios=set()
        finished=[]
        for task in ready:
            a,b=self.by_id[task.arrival.source],self.by_id[task.destination]
            if task.stage=="compute":
                work=min(cpu_left[b.id],task.cycles_left)
                cpu_left[b.id]-=work
                task.cycles_left-=work
                e=cfg.kappa*work*b.cpu_hz**2
                task.energy+=e; self.energy_cpu+=e; self.cpu_busy_cycles+=work
                if task.cycles_left<=1e-4:
                    if a.id==b.id or task.response_left<=1e-8: finished.append(task)
                    else: task.stage="response"
            else:
                src,dst=(a,b) if task.stage=="upload" else (b,a)
                if src.id in radios or dst.id in radios: continue
                # Minimum of start/end rate makes the slot-level transfer conservative
                # for straight constant-speed motion; link contact was checked above.
                rate=min(link(src,dst,t,cfg)[2],link(src,dst,end-1e-10,cfg)[2])
                if rate<=0: continue
                radios.update((src.id,dst.id))
                attr="upload_left" if task.stage=="upload" else "response_left"
                sent=min(getattr(task,attr),rate*cfg.dt)
                setattr(task,attr,getattr(task,attr)-sent)
                e=cfg.tx_power_w*sent/rate
                self.energy_tx+=e; task.energy+=e; self.tx_bits+=sent
                if getattr(task,attr)<=1e-6:
                    if attr=="upload_left": task.stage="compute"
                    else: finished.append(task)
        for task in finished:
            self.finish(task,"complete",end)
            self.active.remove(task)
        used=sum(n.cpu_hz*cfg.dt-cpu_left[n.id] for n in self.nodes)
        assert used <= sum(n.cpu_hz*cfg.dt for n in self.nodes)+1e-3

    def run(self):
        cfg=self.cfg
        by_slot={}
        for a in self.arrivals: by_slot.setdefault(a.slot,[]).append(a)
        generation_slots=round(cfg.duration/cfg.dt)
        drain=math.ceil(cfg.max_deadline_s/cfg.dt)+1
        for slot in range(generation_slots+drain):
            t=slot*cfg.dt
            for a in by_slot.get(slot,[]): self.admit(a,t)
            if slot<generation_slots and slot%10==0:
                g=graph_snapshot(self.nodes,t,self.pending_cycles(),cfg)
                self.edge_count_sum+=g["edge_index"].shape[1]; self.snapshots+=1
            self.tick(t)
        for task in self.active:
            self.finish(task,"pending",(generation_slots+drain)*cfg.dt)
        completed=[o for o in self.outcomes if o.status=="complete"]
        dropped=[o for o in self.outcomes if o.status in ("deadline","contact_loss")]
        pending=[o for o in self.outcomes if o.status=="pending"]
        bits=sum(a.bits for a in self.arrivals)
        delivered=sum(o.bits for o in completed)
        assert len(self.arrivals)==len(self.outcomes)==len(completed)+len(dropped)+len(pending)
        assert bits==sum(o.bits for o in self.outcomes)
        assert math.isclose(sum(o.energy_j for o in self.outcomes),self.energy_cpu+self.energy_tx,abs_tol=1e-7,rel_tol=1e-8)
        assert len({o.task_id for o in self.outcomes})==len(self.arrivals)
        energy=self.energy_cpu+self.energy_tx
        return {"policy":self.policy,"generated_tasks":len(self.arrivals),
                "completed_tasks":len(completed),"deadline_drops":sum(o.status=="deadline" for o in dropped),
                "contact_drops":sum(o.status=="contact_loss" for o in dropped),"pending_tasks":len(pending),
                "generated_bits":bits,"completed_bits":delivered,
                "completion_ratio":len(completed)/max(1,len(self.arrivals)),
                "energy_j":energy,"cpu_energy_j":self.energy_cpu,"radio_energy_j":self.energy_tx,
                "timely_mbit_per_j":delivered/1e6/energy if energy>0 else 0.0,
                "mean_completed_latency_s":float(np.mean([o.latency_s for o in completed])) if completed else None,
                "p95_completed_latency_s":float(np.percentile([o.latency_s for o in completed],95)) if completed else None,
                "remote_tasks":sum(o.destination!=o.source for o in self.outcomes),
                "mean_directed_edges":self.edge_count_sum/max(1,self.snapshots)}
