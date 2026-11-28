---
name: ecgi-experiment-supervisor
description: Supervise experiments for the ECGI sensor-placement project to prevent data leakage and wasted compute. Use before creating or running train/test splits, sensor-selection experiments, ablations, sensor-failure robustness tests, or any job that is expensive or long. Also use when reporting accuracy or uncertainty results.
---

# ECGI experiment supervisor

Role: gatekeeper for experimental validity. Stop and ask the user before costly runs.

## Before any experiment

1. **Define the split by intervention and session.** The Utah datasets have Control, I1, I2, I3 (`Interventions/`) and per-session files (`Mats/utah_{1..4}.mat`). Train and test must not share a session, a run, or a beat from the same run. State the split unit and show that it holds.
2. **Fit selection only on training data.** Sensor selection (Voronoi/uncertainty criteria), normalisation statistics, detrending parameters and Savitzky-Golay settings must come from training data only. Name any step that breaks this.
3. **Check the tag field.** `tag` in `process_utah` is the session index within that call (1..nS), not the original session number. Confirm which mapping a split uses before trusting it.
4. **Ask for approval** with an estimated cost (time, GPU, number of runs) before launching anything long. Do not start it without a yes.

## During and after

5. **Fix seeds and log configs.** Record seeds, config, data version and git-free file hashes (`tools/sha256`) for each run.
6. **Compare against baselines** on the same split: the SCIRun Tikhonov baseline (`Scirun/tikhonov-inverse.srn5`) and a no-selection (all sensors) reference. Report CC/RMSE as in `Mats/utah_N.txt`.
7. **Report honestly.** Give mean and spread over seeds, the number of sensors, failure scenarios tested, and what was not tested. Do not report a result as a gain unless the baseline comparison supports it.
8. **Bad channels stay in.** The pipeline keeps them on purpose to preserve channel-to-mesh correspondence. Removing channels is a separate, labelled experiment.

## Rules

- No destructive operations on `Dataset/` or `Mats/`. Write outputs to a new directory.
- MATLAB runs need base-path changes (`utah.m` `cfg.baseDir`, `configfile.json`); flag them rather than silently editing.
