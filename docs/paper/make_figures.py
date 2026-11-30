"""Genera las figuras y las cifras del artículo desde los runs crudos de Utah-2002.
Lectura solamente: no escribe en el dataset. Ruta por variable de entorno UTAH2002_DIR."""
import os, re, json, sys
import numpy as np, scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Estilo único del artículo: misma familia que el LaTeX (\usepackage{lmodern}, Latin Modern Roman).
PALETTE = {"Control": "#1f4e79", "I1": "#c55a11", "I2": "#38761d", "I3": "#a61c00", "ref": "#7f7f7f"}
import subprocess
_lm = subprocess.run(["fc-match", "-f", "%{file}", "Latin Modern Roman"], capture_output=True, text=True).stdout.strip()
if _lm and os.path.exists(_lm):
    font_manager.fontManager.addfont(_lm)
    FONT_OK = font_manager.FontProperties(fname=_lm).get_name()
else:
    FONT_OK = "DejaVu Serif"
    print("AVISO: Latin Modern no encontrada; figuras con", FONT_OK)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.5, "legend.frameon": False,
})
ROOT = os.environ["UTAH2002_DIR"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
sys.path.insert(0, os.path.join(ROOT, "..", "..", "tools")) if False else None
sys.path.insert(0, "/home/carlos/Documents/ECG_PROJ/Clase/tools")
from scirun_mat import read_dense_double

GROUPS = ["Control", "I1", "I2", "I3"]

def runs(group):
    d = os.path.join(ROOT, "Interventions", group, "Torso")
    return sorted(int(re.search(r"ts-(\d+)", f).group(1)) for f in os.listdir(d))

def load(group, n):
    t = sio.loadmat(os.path.join(ROOT, "Interventions", group, "Torso", f"rsm15may02-ts-{n:04d}.mat"),
                    struct_as_record=False, squeeze_me=True)["ts"].potvals.astype(float)
    x = sio.loadmat(os.path.join(ROOT, "Interventions", group, "Cage", f"rsm15may02-cage-{n:04d}.mat"),
                    struct_as_record=False, squeeze_me=True)["ts"].potvals.astype(float)
    return t, x

A = read_dense_double(os.path.join(ROOT, "Forward_Transforms", "BEM_forward_transformation_measured_surface.mat"))["scirunmatrix"]
assert A.shape == (192, 599), A.shape

def corr_median(T, P):
    # correlación ESPACIAL por instante: entre electrodos (filas), en cada frame (columna)
    cs = [np.corrcoef(T[:, j], P[:, j])[0, 1] for j in range(T.shape[1])
          if T[:, j].std() > 0 and P[:, j].std() > 0]
    return float(np.median(cs))

rng = np.random.default_rng(42)
rows = []
for g in GROUPS:
    for n in runs(g):
        t, x = load(g, n)
        p = A @ x
        perm = rng.permutation(x.shape[0])
        rows.append(dict(group=g, run=n, T=int(t.shape[1]),
                         corr=corr_median(t, p),
                         corr_ctrl=corr_median(t, A @ x[perm]),
                         rel_err=float(np.linalg.norm(t - p) / np.linalg.norm(t))))

stats = {g: {"n_runs": sum(r["group"] == g for r in rows),
             "corr_min": min(r["corr"] for r in rows if r["group"] == g),
             "corr_max": max(r["corr"] for r in rows if r["group"] == g)} for g in GROUPS}
stats["all"] = {"n_runs": len(rows), "corr_min": min(r["corr"] for r in rows),
                "corr_max": max(r["corr"] for r in rows),
                "rel_err_min": min(r["rel_err"] for r in rows), "rel_err_max": max(r["rel_err"] for r in rows),
                "ctrl_max": max(r["corr_ctrl"] for r in rows)}
json.dump({"runs": rows, "summary": stats}, open(os.path.join(os.path.dirname(OUT), "cifras.json"), "w"), indent=1)

# Figura 1: validación directa por run frente al control
fig, ax = plt.subplots(figsize=(6.6, 3.4))
x_idx = np.arange(len(rows))
for g in GROUPS:
    m = [i for i, r in enumerate(rows) if r["group"] == g]
    ax.scatter(x_idx[m], [rows[i]["corr"] for i in m], s=22, color=PALETTE[g], label=f"{g}: BEM medida", zorder=3)
ax.scatter(x_idx, [r["corr_ctrl"] for r in rows], s=16, marker="x", color=PALETTE["ref"], label="control con canales permutados", zorder=3)
ax.set_xticks(x_idx); ax.set_xticklabels([str(r["run"]) for r in rows], fontsize=6, rotation=90)
for g in GROUPS:
    idx = [i for i, r in enumerate(rows) if r["group"] == g]
    ax.annotate(g, xy=((idx[0] + idx[-1]) / 2, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -38), textcoords="offset points", ha="center", fontsize=8, annotation_clip=False)
ax.set_ylabel("correlación espacial mediana")
ax.set_ylim(-0.3, 1.05); ax.axhline(0, color="k", lw=0.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=7)
ax.set_title("Validación directa por run (29 runs crudos)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_validacion_directa.pdf")); plt.close(fig)

# Figura 2: curva de error de validación frente a λ, fold Control (validación I1–I3)
lams = np.logspace(-6, 1, 36)
val_runs = [(g, n) for g in ["I1", "I2", "I3"] for n in runs(g)]
data = {k: load(*k) for k in val_runs}
def xhat(y, lam):
    return A.T @ np.linalg.solve(A @ A.T + lam * np.eye(192), y)
err = []
for lam in lams:
    s = 0.0
    for k, (y, x) in data.items():
        s += np.sum((xhat(y, lam) - x) ** 2)
    err.append(s)
err = np.array(err); i_best = int(np.argmin(err))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.semilogx(lams, err / err.min(), "o-", ms=3, lw=1.0, color=PALETTE["Control"])
ax.axvline(lams[i_best], color=PALETTE["I3"], ls="--", lw=0.9)
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("error total de validación (normalizado)")
ax.set_title(rf"Fold Control: $\lambda^\star={lams[i_best]:.3g}$ en validación I1–I3", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_curva_lambda.pdf")); plt.close(fig)

# Figura 3: geometría de electrodos (cage 599, tanque 192), desde los mismos .mat del dataset
from scipy.io import loadmat
cage = loadmat(os.path.join(ROOT, "Meshes", "cage.mat"), struct_as_record=False, squeeze_me=True)
tank = loadmat(os.path.join(ROOT, "Meshes", "tank_192.mat"), struct_as_record=False, squeeze_me=True)
def pts(d):
    for k in d:
        if not k.startswith("__"):
            s = d[k]
            for name in ("node", "pts"):
                if hasattr(s, name):
                    return np.asarray(getattr(s, name), float)
    raise KeyError("sin node/pts")
Pc, Pt = pts(cage), pts(tank)
fig = plt.figure(figsize=(7, 3.2))
ax1 = fig.add_subplot(121, projection="3d"); ax1.scatter(*Pc, s=3, color=PALETTE["Control"])
ax1.set_title(f"cage: {Pc.shape[1]} electrodos", fontsize=9)
ax2 = fig.add_subplot(122, projection="3d"); ax2.scatter(*Pt, s=6, color=PALETTE["I1"])
ax2.set_title(f"tanque: {Pt.shape[1]} electrodos", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_geometria.pdf")); plt.close(fig)

cifras = {"n_cage": int(Pc.shape[1]), "n_tank": int(Pt.shape[1]), "lambda_star_control": float(lams[i_best]),
          "lambda_grid": "logspace(-6,1,36)", "n_val_runs": len(val_runs)}
json.dump(cifras, open(os.path.join(os.path.dirname(OUT), "cifras_geometria.json"), "w"), indent=1)
print(json.dumps(stats, indent=1)); print(cifras)
