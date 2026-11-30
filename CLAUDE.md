# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research workspace (Spanish-language, not a git repo, no build/test tooling except the RAGFlow helper scripts in `tools/`) for an ECG imaging (ECGI) inverse-problem project. Goal (`Papers/propuesta.txt`): uncertainty-guided sensor selection integrated with a neural operator to solve the inverse problem (torso potentials → heart/epicardial potentials) under incomplete measurements and varying geometry. Claims to demonstrate: fewer sensors for the same accuracy, robustness to sensor failure, and reliable uncertainty.

## Layout

- `Dataset/Utah-2002-05-15/` — existing MATLAB pipeline (from a previous student) on the Utah 2002-05-15 tank experiment. Code (`utah.m`, `configfile.json`, `Mats/concatenate.m`, `Code/*.mlx`, `Scirun/`, `Docs/` text files) is tracked in git; data (`.mat`, `Interventions/`, `Meshes/`, `Forward_Transforms/`) is not.
- `Dataset/Utah-10-03-02/` — a second, larger Utah EDGAR experiment (download URL in `Dataset/dataset.txt`). Not yet used by any code. Has sock (epicardial), needle (intramural) and tank (torso) signals, plus `_ARI` / `_ITG` variants, control vs. supply/demand ischemia interventions, meshes, BEM forward transforms and registration files.
- `Papers/` — reference PDFs (NeurIPS neural-operator / sensor-placement / Bayesian-recovery papers, ECGI review, the thesis `Documento_de_grado.pdf`).

## Scientific papers: query RAGFlow, don't guess

The PDFs in `Papers/` are indexed in a local RAGFlow v1.0.0 instance (dataset `Research-Papers`, id `7831845eac8c457b810e4edb754e0364`), exposed as the project MCP server `ragflow` (`.mcp.json`). Operations, sync and validation: `research/RAGFLOW.md`.

- Before making any claim about methods, equations, results, datasets or limitations from the literature, call `ragflow_retrieval` and **always pass `dataset_ids: ["7831845eac8c457b810e4edb754e0364"]`**. Narrow to one paper with `document_ids` (ids in `research/papers_registry.csv`).
- Write queries in **English** (the embedding model is the English-only `bge-small-en-v1.5`) and use specific terms; generic words ("method", "limitations") match the NeurIPS checklist pages. If dense results are weak, retry with `keyword: true`.
- Cite as *paper short name, p. N* using the chunk `positions` (first element = PDF page). Label every statement as **evidence** (found in a chunk), **interpretation**, or **hypothesis**.
- Similarity scores aren't a reliable signal on their own: unrelated chunks can score ~0.3, the same as some weaker real hits. If no chunk actually contains the requested fact, say it is not in the sources. Don't fill gaps from memory.
- Extracted equations lose sub/superscripts and table headers can be misaligned. Verify exact numbers or formulas with `pdftotext -f N -l N -layout Papers/<file>.pdf -` before relying on them.
- `research/knowledge_map.md` is a page-cited overview per paper plus cross-paper relations; extend it rather than duplicating.
- Never modify or delete files in `Papers/`. After adding or replacing a PDF, run the sync (below).

```bash
set -a; . ~/.config/ragflow-research/secrets.env; set +a   # secrets live outside the project
uv run tools/ragflow_sync.py --dry-run     # preview: new / update / unchanged / duplicate
uv run tools/ragflow_sync.py --wait        # upload + parse; appends research/sync_log.jsonl
uv run tools/mcp_validate.py "question" [--doc <document_id>]   # real MCP retrieval from the shell
~/ragflow-research/rf ps | up -d | stop    # RAGFlow stack (compose project "ragflow-research")
```

## Running code

MATLAB is not installed locally; scripts were written for MATLAB Online and hardcode `/MATLAB Drive/data/Utah-2002-05-15` (in `utah.m` `cfg.baseDir` and in every path of `configfile.json`). Running locally requires changing those base paths. `.mlx` files (`Code/pantompins_utah2002.mlx`, `Code/utah2002_interpolator.mlx`) are live scripts — binary zip format, open in MATLAB, not editable as text. `.mat` files can be read from Python with `scipy.io.loadmat` (use `h5py` if saved as v7.3).

## Utah-2002 pipeline (data flow)

1. Raw runs: `Interventions/{Control,I1,I2,I3}/{Torso,Cage}/rsm15may02-{ts,cage}-NNNN.mat`. Run-to-intervention mapping is in `Docs/rsm15may02_header.txt`; `configfile.json` lists the same grouping (`root_ecg` = torso, `root_egm` = cage).
2. Per-session merged files `Mats/utah_{1..4}.mat` (struct `dataStruct` with `ecgRAW`, `egmRAW`, stored T×C). `Mats/utah_N.txt` hold CC/RMSE summaries of earlier reconstructions. `Mats/concatenate.m` merges sessions into `Mats/utah_data.mat` (older format with `egm`, `ecg`, `tags`, `egmr`, `A`).
3. `utah.m` defines `process_utah(sessions, outName, keepTags)`: NaN fill → cubic polynomial detrend + Savitzky–Golay (order 5, window 21) → beat segmentation around **hardcoded per-session R-peak indices** (`cfg.Rpeaks`, window 50 before / 100 after) → equalize length → save `{ecg [B×192×T], emg [B×599×T], tag, heart, torso, necg, nemg, fs=1024, info}`. Output layout deliberately matches the Auckland/Bordeaux datasets used elsewhere.
   - `emg` here means **epicardial electrograms (EGM)**, not electromyography.
   - `tag` is the index of the session *within that call* (1..nS), not the original session number.
   - Bad channels are intentionally not removed, to keep channel ↔ mesh-node correspondence.
   - The file starts with a function but ends with a bare call `process_utah([2 4], 'utah2002');` after the local functions; MATLAB does not allow that in a function file, so invoke `process_utah(...)` from the command window instead.
4. Geometry: `Meshes/cage.mat` (599 epicardial cage electrodes), `tank_192.mat` (192 torso electrodes), `tank_771_closed.mat` (closed torso). Fields are `node`/`pts` and `face`/`fac`, 1-based.
5. Forward model: `Forward_Transforms/BEM_forward_transformation_measured_surface.mat` is 192×599 (usable directly on recorded data, torso = A · heart); the `closed_surface` one is 771×599 and needs interpolation to the closed mesh. `Scirun/tikhonov-inverse.srn5` is the SCIRun Tikhonov baseline.
