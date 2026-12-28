# Contact-aware graph research: Phase A / Phase B first pilot

**Status:** Phase A ENGINEERING PILOT PASS; Phase B DATA PIPELINE PASS / GPU TRAINING NOT RUN.
**Parent baseline:** QRFL main at a8a514a938e0762d2196b0b62964f26c1c2bc23b (Stage 9.4).
**Decision:** isolate new experiments here; do not overwrite old reports, checkpoints, reward, state, or environment. This is an independent simplified model: no exact paper-reproduction claim.

## Quick start (CPU)

From the cloned repository:
```bash
cd QFRL_Highway/research/contact_graph
python -m unittest discover -s tests -v
python sweep.py --output new_phase_a_results
```

Requires Python 3.10+ and NumPy. The neural tests explicitly skip if PyTorch is absent. The six original physics tests and three oracle tests pass locally; two neural tests require the remote PyTorch kernel. `results/phase_a_runs.csv` and `results/manifest.json` contain the **actual** first 144 scenario-policy CPU runs. New runs should use a unique directory because the sweep rewrites its own CSV. No historical CSV is changed.

## Remote GPU

Clone / fetch branch `research/contact-graph-pilot`, open `remote_gpu_pilot.ipynb` in Jupyter with a CUDA-capable PyTorch kernel installed according to the university's environment instructions. No environment is modified automatically. The notebook checks CUDA, commit SHA, physics tests and neural preflight, reruns the CPU sweep and launches the small comparison. It writes unique timestamped folders. Alternatively:

```bash
python graph_pilot.py --device cuda --seeds 42 123 2026 --epochs 12 --samples 24 --train-scenes 3 --output remote_runs/pilot01/phase_b
```

The notebook saves CSVs, manifests, plots and checkpoints. **The remote neural experiment has not yet been executed.** Return its complete run folder for audit; do not fabricate results. See `RESEARCH_PLAN.md` and `PHASE_A_REPORT.md`.

### Experiment design and scientific limitations

- Phase A models a straight open 1D road with constant signed velocity, finite contact radius, simple Shannon rate, finite shareable CPU cycles, EDF slot service, half-duplex per-node radios, atomic tasks, uploads and small result downloads. Conservative whole-slot deadline/contact enforcement. Offloaded jobs require uninterrupted direct contact, with no handover/migration. No UAV or IRS, no calibrated interference/fading, no protocol overhead, no idle/flight/device training power, no real vehicle traces. All parameters are **implementation assumptions**; not literature-sourced deployment constants.
- Same synthetic mobility and arrival trace per scenario across local-only, nearest connected helper, queue-aware and contact-aware. Contact-aware simply masks candidates with estimated service time exceeding the remaining lifetime/deadline; it is a heuristic rather than a new learning algorithm.
- Phase B is a **supervised offline counterfactual success** benchmark. For one arriving task, roll out each current destination given the existing queue and no future arrivals, with constant velocity; labels are synthetic. Local two-hop graphs contain node, edge and task features. Models are pair MLP, GNN, GNN with explicit lifetime feature zeroed (not all mobility information removed) and graph model with synchronous sample-weighted FedAvg, using non-IID synthetic scene clients. Training seeds share fixed scene-disjoint data. The matched-width baseline is selected by parameter count, not performance. No FL link scheduling, no real wireless traffic, no learned RL reward, no QNN. Logical FL bytes omit overhead. Counterfactual success is not closed-loop completion. Phase A is not an empirical replication of the original paper.
- Future work requires calibrated dynamics/real trajectories, closed-loop task control, stronger graph-context non-GNN control, matched hyperparameter search and traffic-seed sampling, actual FL radio budget and staleness, and only then a fair quantum readout test.
