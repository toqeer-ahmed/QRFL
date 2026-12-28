# Phase A: controlled synthetic mobility and feasibility pilot (28 December 2026)

**PHASE_A_STATUS = PASS (engineering pilot only)**  
**PHASE_B_DATA_GENERATION = PASS in small CPU smoke test**  
**PHASE_B_NEURAL_TRAINING = NOT RUN (PyTorch absent in this executor; remote notebook provided)**

Preserved the existing paper-inspired baseline without modifications. All new model/sweep/graph code is in this isolated directory. Phase A parameters are explicit implementation assumptions recorded in results/manifest.json. No actual RSU measured range or average highway speed is claimed. No quantum, RL, federated training, clustering, UAV or IRS was exercised in this CPU sweep.

## Results (actual run)
30 vehicles, 15 seconds of arrivals plus deadline drain, nominal speeds 40/80/120 km/h, 1 or 5 Poisson tasks per vehicle-second, same-direction and mixed-direction, seeds 42/123/2026. 36 distinct scenario/seed combinations x 4 policies = 144 runs. Task offers paired exactly per scenario. Generated 48,393 tasks per policy across 36 scenarios.

| Controller | Mean scenario completion | Completed / offered (pooled) | Contact-loss drops | Deadline drops | Mean scenario timely Mbit/J |
|---|---:|---:|---:|---:|---:|
| local | 64.1464% | 22,962 / 48,393 | 0 | 25,431 | 0.809673 |
| nearest remote | 41.0508% | 10,159 / 48,393 | 382 | 37,852 | 0.283457 |
| queue aware | 70.8325% | 26,352 / 48,393 | 883 | 21,158 | 0.282367 |
| contact aware | 70.9432% | 26,336 / 48,393 | 715 | 21,342 | 0.283410 |

No unresolved pending tasks after drain. Completing tasks incurs actual radio/CPU work; work expended on dropped tasks remains in the energy denominator.

The contact-aware variant reduced contact-loss drops by 168 (19.0%) relative to the queue-aware controller; mean scenario completion improved only +0.11 percentage points, and pooled completed-task count decreased by 16. **Do not claim overall superiority or significance.** Equal-scenario and workload-weighted pooled measures disagree. Local-only has much higher modeled energy efficiency but worse mean completion, reflecting the energy/capacity trade-off and assumed CPU-frequency-dependent energy coefficient.

## Tests and limitations
9 CPU tests passed (contact time, changing graph adjacency, rate, deadline/capacity, accounting, return transmission, determinism and oracle labels). Two PyTorch tests were skipped; architecture code and notebook cells parsed. A small scene-disjoint data pipeline smoke test generated 12 training, 12 validation, and 12 examples in each of two test splits; synthetic data and model labels are not real-world evidence. The full remote experiment is not verified. Phase A implements straightforward one-dimensional constant-velocity mobility; queue/radio constraints are conservative, bandwidth simplified, no measured channel traces, no handovers and no infrastructure flight/idle power. Validate against external traces and calibrated constraints before scientific claims.

## Record of design decisions
- Initial 30 vehicle pilot for continuity with historical work; use configurable signed velocity and per-scenario seeded workload.
- Geometric contact and finite CPU/radio service are the first-order mechanisms; one half-duplex radio per node per slot, orthogonal receiver links, simple Shannon approximation.
- Delay-prioritized contact heuristic masks predictions exceeding deadline or remaining contact without pretending perfect knowledge of future contention.
- Expose graph features and local ego graphs for a staged GNN investigation; no fixed 150-dimensional padding.
- Avoid using the publication's older CSVs as new results; raw engineering results and manifest included.
- Use an offline supervised GNN prototype before expensive closed-loop RL and FL. The Phase B neural comparison is an engineering screening experiment; a benchmark model on synthetic oracle labels is not a fully trained task-offloading policy.
