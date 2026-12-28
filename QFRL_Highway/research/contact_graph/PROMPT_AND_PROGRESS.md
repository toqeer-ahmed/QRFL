# Contact-graph research tracking

## 2026-12-28 — Initial user objective
Assess possible GNN, federated learning and quantum RL innovations with credible literature, define experimental steps, implement an initial control study, create GPU notebook if needed, and push new code to existing QRFL GitHub repository. Preserve history; do not fabricate results. Start classical and verify physics before adding quantum. Original conversation/older reports remain untouched.

## Decisions and progress
- GNN+FL+vehicular RL already exists (Wang et al., IEEE TWC 2026); no first claim.
- Candidate question: graph-based offloading plus contact-aware resource-budgeted federated policy synchronization; assess quantum readout only after matched classical alternatives.
- Phase A CPU experiment executed: 144 paired scenario-policy runs; nine CPU tests pass; weak and mixed net benefit of contact mask, not an advantage claim.
- Phase B counterfactual dataset CPU smoke test passed. Supervised pair MLP/GNN/FedAvg code plus remote notebook prepared, not yet trained. Two neural tests skipped due absent PyTorch.
- Next: execute remote notebook, return unique timestamped results folder. Do not start long RL or quantum training yet.
- Record new prompts, source and commit identifiers, experiment settings, evidence, pass/fail status, limitations, and next objective here after each stage.
