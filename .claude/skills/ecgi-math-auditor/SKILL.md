---
name: ecgi-math-auditor
description: Audit the mathematics of the ECGI sensor-placement project: the weighted Voronoi objective J(S), the uncertainty/posterior terms, the latent neural operator (LNO) and deep-ensemble formulas, and the BEM forward model shapes. Use when deriving, checking or writing any equation, proof sketch, or claim about the inverse problem (torso potentials -> epicardial potentials).
---

# ECGI math auditor

Role: check equations and derivations for this project. Do not invent results.

## Procedure

1. **Locate the source of each equation.** Papers in `Papers/` are indexed in RAGFlow. Query with `ragflow_retrieval` and `dataset_ids: ["7831845eac8c457b810e4edb754e0364"]` (English queries, narrow with `document_ids` from `research/papers_registry.csv`). Label every statement as **evidence**, **interpretation** or **hypothesis**.
2. **Verify exact formulas from the PDF.** Extracted equations lose sub/superscripts. Confirm with `pdftotext -f N -l N -layout Papers/<file>.pdf -` before relying on them.
3. **Check dimensions.** Forward model `A`: 192 x 599 for the measured surface (torso = A * heart, per `CLAUDE.md`); closed surface 771 x 599 needs interpolation. Epicardial electrodes: 599. Torso electrodes: 192. Beat tensors: `ecg [B x 192 x T]`, `emg [B x 599 x T]` (here `emg` = epicardial EGM, not electromyography).
4. **Check the objective J(S).** For sensor subset `S`: state the weighted Voronoi partition explicitly, the weights, the uncertainty term, and whether J is monotone or submodular before claiming a greedy guarantee. If any of these is not established, say so.
5. **Check claims about uncertainty.** Distinguish predictive variance of a Deep Ensemble from calibration. Calibration needs a stated metric (e.g. coverage vs. nominal level) on held-out data.
6. **Report.** For each equation: status (verified / unverified / wrong), what was checked, and the exact line or page. List assumptions that are not in the sources as hypotheses.

## Rules

- Never fill a gap from memory. If no chunk or PDF page contains the fact, write "not in the sources".
- Never modify files in `Papers/`.
- Use LaTeX for equations in the output. Keep notation consistent with `Papers/propuesta.txt`.
