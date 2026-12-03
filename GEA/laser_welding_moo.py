"""
Multi-objective parameter optimisation of fibre laser welding
(energy consumption vs. bead geometry)

Pipeline (mirrors the "metamodel + multi-objective evolutionary search" idea
of the reference paper):

  1. Build a data set of "welding experiments"  (P, S, D) -> (E, Wb, Dp)
  2. Fit metamodels: Kriging (Gaussian process) + SVR, combined as a
     weighted ensemble (weights from cross-validated error)
  3. Run NSGA-II (written from scratch) on the ensemble to find the
     Pareto-optimal welding parameters
  4. Pick a compromise solution, validate it against the "true" process,
     and produce plots + a CSV of the Pareto set

IMPORTANT: the real experimental data of the paper are not available, so the
"experiments" are generated from a physics-inspired synthetic process
(see `true_process`). To use real data, replace `generate_dataset` with a
loader that returns X (n x 3) and Y (n x 3) in the same column order.

Run:  python laser_welding_moo.py
Needs: numpy, scipy, pandas, scikit-learn, matplotlib
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import qmc
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ----------------------------------------------------------------------------
# 1. PROBLEM DEFINITION
# ----------------------------------------------------------------------------
VAR_NAMES = ["Laser power P (kW)", "Welding speed S (m/min)", "Defocus D (mm)"]
LB = np.array([2.0, 2.5, -2.0])      # lower bounds  (P, S, D)
UB = np.array([3.5, 3.5, 0.0])       # upper bounds
OUT_NAMES = ["Energy E (kJ/m)", "Bead width Wb (mm)", "Penetration Dp (mm)"]

# Quality constraints
DP_MIN = 2.5      # minimum depth of penetration (mm)
AR_MIN = 1.4      # minimum depth / width ratio (keyhole-mode weld)

SEED = 42
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def true_process(X):
    """Synthetic 'ground truth' welding process (noise-free).

    Physics-inspired, NOT fitted to the paper's data:
      * electrical energy per metre = (P/eta + P_aux) / v
      * penetration grows with P, falls with S, peaks near D = -1 mm
      * bead width grows with P and |D|, falls slightly with S
    """
    P, S, D = X[:, 0], X[:, 1], X[:, 2]
    eta, p_aux = 0.35, 1.2                     # wall-plug efficiency, auxiliary kW
    E = (P / eta + p_aux) * 60.0 / S           # kW / (m/s)  -> kJ/m
    f_def = 1.0 - 0.07 * (D + 1.0) ** 2        # defocus effect on penetration
    Dp = 1.15 * P * (S / 3.0) ** -0.8 * f_def
    Wb = 0.60 + 0.32 * P * (S / 3.0) ** -0.4 - 0.18 * D
    return np.column_stack([E, Wb, Dp])


def generate_dataset(n, rng, noise=0.03):
    """Latin-hypercube 'experiments' with multiplicative Gaussian noise."""
    sampler = qmc.LatinHypercube(d=3, seed=int(rng.integers(1_000_000)))
    X = qmc.scale(sampler.random(n), LB, UB)
    Y = true_process(X) * (1.0 + noise * rng.standard_normal((n, 3)))
    return X, Y


def to_unit(X):
    return (X - LB) / (UB - LB)


def from_unit(U):
    return LB + U * (UB - LB)


# ----------------------------------------------------------------------------
# 2. METAMODELS  (Kriging + SVR ensemble)
# ----------------------------------------------------------------------------
class EnsembleMetamodel:
    """One ensemble (Kriging + SVR) per output; weights ~ 1 / CV-MSE."""

    def __init__(self, seed=0):
        self.seed = seed
        self.models = []        # per output: list of fitted regressors
        self.weights = []       # per output: np.array of weights
        self.cv_rmse = []       # per output: dict

    def _make_kriging(self):
        kernel = (C(1.0, (1e-2, 1e2))
                  * Matern(length_scale=[0.5] * 3,
                           length_scale_bounds=(1e-2, 1e2), nu=2.5)
                  + WhiteKernel(1e-3, (1e-8, 1e-1)))
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                        n_restarts_optimizer=5,
                                        random_state=self.seed)

    def _make_svr(self, U, y):
        base = TransformedTargetRegressor(regressor=SVR(kernel="rbf"),
                                          transformer=StandardScaler())
        grid = {"regressor__C": [1, 10, 100, 1000],
                "regressor__gamma": [0.1, 0.5, 1, 2, 5],
                "regressor__epsilon": [0.01, 0.05, 0.1]}
        gs = GridSearchCV(base, grid, scoring="neg_root_mean_squared_error",
                          cv=KFold(5, shuffle=True, random_state=self.seed))
        gs.fit(U, y)
        return gs.best_estimator_

    def fit(self, X, Y):
        U = to_unit(X)
        kf = KFold(5, shuffle=True, random_state=self.seed)
        for j in range(Y.shape[1]):
            y = Y[:, j]
            gp = self._make_kriging()
            svr = self._make_svr(U, y)
            rmse = []
            for m in (gp, svr):
                pred = cross_val_predict(clone(m), U, y, cv=kf)
                rmse.append(np.sqrt(np.mean((pred - y) ** 2)))
            rmse = np.array(rmse)
            w = 1.0 / rmse ** 2
            w /= w.sum()
            gp.fit(U, y)
            svr.fit(U, y)
            self.models.append([gp, svr])
            self.weights.append(w)
            self.cv_rmse.append({"Kriging": rmse[0], "SVR": rmse[1]})
        return self

    def predict(self, X, which="ensemble"):
        U = to_unit(np.atleast_2d(X))
        out = np.zeros((len(U), len(self.models)))
        for j, (ms, w) in enumerate(zip(self.models, self.weights)):
            preds = [m.predict(U) for m in ms]
            if which == "kriging":
                out[:, j] = preds[0]
            elif which == "svr":
                out[:, j] = preds[1]
            else:
                out[:, j] = w[0] * preds[0] + w[1] * preds[1]
        return out


# ----------------------------------------------------------------------------
# 3. NSGA-II (from scratch, constrained-domination)
# ----------------------------------------------------------------------------
def objectives_and_violation(X, model):
    """F = [E, Wb, -Dp] (all minimised); cv = total normalised violation."""
    E, Wb, Dp = model.predict(X).T
    F = np.column_stack([E, Wb, -Dp])
    g1 = np.maximum(0.0, DP_MIN - Dp) / DP_MIN
    g2 = np.maximum(0.0, AR_MIN - Dp / np.maximum(Wb, 1e-6)) / AR_MIN
    return F, g1 + g2


def dominance_matrix(F, cv):
    """dom[i, j] = True if i constrained-dominates j."""
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    pareto = le & lt
    feas = cv <= 0
    dom = pareto & feas[:, None] & feas[None, :]
    dom |= feas[:, None] & ~feas[None, :]
    dom |= (~feas[:, None] & ~feas[None, :]) & (cv[:, None] < cv[None, :])
    return dom


def fast_nondominated_sort(F, cv):
    dom = dominance_matrix(F, cv)
    n_dom = dom.sum(axis=0).astype(int)
    fronts, current = [], np.where(n_dom == 0)[0]
    while len(current):
        fronts.append(current)
        n_dom = n_dom - dom[current].sum(axis=0)
        n_dom[current] = -1
        current = np.where(n_dom == 0)[0]
    return fronts


def crowding_distance(F, idx):
    d = np.zeros(len(idx))
    Ff = F[idx]
    for m in range(F.shape[1]):
        o = np.argsort(Ff[:, m])
        d[o[0]] = d[o[-1]] = np.inf
        rng_ = Ff[o[-1], m] - Ff[o[0], m]
        if rng_ > 0 and len(idx) > 2:
            d[o[1:-1]] += (Ff[o[2:], m] - Ff[o[:-2], m]) / rng_
    return d


def rank_and_crowding(F, cv):
    rank = np.zeros(len(F), int)
    crowd = np.zeros(len(F))
    for r, f in enumerate(fast_nondominated_sort(F, cv)):
        rank[f] = r
        crowd[f] = crowding_distance(F, f)
    return rank, crowd


def tournament(rank, crowd, n, rng):
    a = rng.integers(len(rank), size=n)
    b = rng.integers(len(rank), size=n)
    a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
    return np.where(a_wins, a, b)


def sbx(p1, p2, eta, pc, rng):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    do = (rng.random((len(p1), 1)) < pc) & (rng.random(p1.shape) < 0.5)
    return np.clip(np.where(do, c1, p1), 0, 1), np.clip(np.where(do, c2, p2), 0, 1)


def poly_mutation(x, eta, pm, rng):
    u = rng.random(x.shape)
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1,
                     1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    return np.clip(x + (rng.random(x.shape) < pm) * delta, 0, 1)


# fixed reference box for a Monte-Carlo hypervolume estimate (convergence plot)
HV_IDEAL = np.array([100.0, 1.0, -5.0])
HV_REF = np.array([300.0, 2.6, -2.0])


def hypervolume_fraction(F_front, pts):
    """Fraction of the reference box dominated by the front (MC estimate)."""
    if len(F_front) == 0:
        return 0.0
    dominated = np.any(np.all(F_front[None, :, :] <= pts[:, None, :], axis=2), axis=1)
    return dominated.mean()


def nsga2(model, pop_size=100, n_gen=200, pc=0.9, eta_c=15, eta_m=20, seed=SEED):
    rng = np.random.default_rng(seed)
    n_var = 3
    pm = 1.0 / n_var
    hv_pts = HV_IDEAL + rng.random((20000, 3)) * (HV_REF - HV_IDEAL)

    U = qmc.LatinHypercube(d=n_var, seed=seed).random(pop_size)
    F, cv = objectives_and_violation(from_unit(U), model)
    rank, crowd = rank_and_crowding(F, cv)
    history = {"gen": [], "hv": [], "n_feasible": []}

    for gen in range(n_gen + 1):
        feas_front = (rank == 0) & (cv <= 0)
        history["gen"].append(gen)
        history["hv"].append(hypervolume_fraction(F[feas_front], hv_pts))
        history["n_feasible"].append(int((cv <= 0).sum()))
        if gen == n_gen:
            break

        # --- variation
        pa = U[tournament(rank, crowd, pop_size, rng)]
        pb = U[tournament(rank, crowd, pop_size, rng)]
        c1, c2 = sbx(pa, pb, eta_c, pc, rng)
        off = np.vstack([c1, c2])[:pop_size]
        off = poly_mutation(off, eta_m, pm, rng)
        Fo, cvo = objectives_and_violation(from_unit(off), model)

        # --- environmental selection (mu + lambda)
        Ua = np.vstack([U, off])
        Fa = np.vstack([F, Fo])
        cva = np.concatenate([cv, cvo])
        chosen = []
        for f in fast_nondominated_sort(Fa, cva):
            if len(chosen) + len(f) <= pop_size:
                chosen.extend(f)
            else:
                cd = crowding_distance(Fa, f)
                chosen.extend(f[np.argsort(-cd)[: pop_size - len(chosen)]])
                break
        chosen = np.array(chosen)
        U, F, cv = Ua[chosen], Fa[chosen], cva[chosen]
        rank, crowd = rank_and_crowding(F, cv)

    keep = (rank == 0) & (cv <= 0)
    return from_unit(U[keep]), F[keep], history


# ----------------------------------------------------------------------------
# 4. DECISION MAKING
# ----------------------------------------------------------------------------
def pick_compromise(F):
    """Closest point to the ideal in min-max normalised objective space."""
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
    return int(np.argmin(np.linalg.norm(Fn, axis=1)))


# ----------------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    # ---- data ----
    X_tr, Y_tr = generate_dataset(40, rng)       # 40 training "experiments"
    X_te, Y_te = generate_dataset(25, rng)       # 25 hold-out experiments
    print(f"Training experiments: {len(X_tr)}, hold-out experiments: {len(X_te)}")

    # ---- metamodels ----
    model = EnsembleMetamodel(seed=SEED).fit(X_tr, Y_tr)
    print("\n=== Metamodel accuracy on hold-out data ===")
    rows = []
    for which in ("kriging", "svr", "ensemble"):
        P = model.predict(X_te, which)
        for j, nm in enumerate(OUT_NAMES):
            rows.append({"model": which, "output": nm,
                         "R2": r2_score(Y_te[:, j], P[:, j]),
                         "MAPE_%": 100 * mean_absolute_percentage_error(Y_te[:, j], P[:, j])})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("Ensemble weights [Kriging, SVR] per output:",
          [np.round(w, 2).tolist() for w in model.weights])

    # ---- optimisation ----
    X_par, F_par, hist = nsga2(model, pop_size=100, n_gen=200)
    Y_par = np.column_stack([F_par[:, 0], F_par[:, 1], -F_par[:, 2]])
    print(f"\nPareto-optimal feasible solutions found: {len(X_par)}")

    ic = pick_compromise(F_par)
    picks = {"Min energy": int(np.argmin(F_par[:, 0])),
             "Min bead width": int(np.argmin(F_par[:, 1])),
             "Max penetration": int(np.argmin(F_par[:, 2])),
             "Compromise": ic}

    # ---- validation of selected solutions against the noise-free process ----
    print("\n=== Selected solutions (surrogate vs. true process) ===")
    table = []
    for name, i in picks.items():
        true = true_process(X_par[i:i + 1])[0]
        table.append({"solution": name,
                      "P (kW)": X_par[i, 0], "S (m/min)": X_par[i, 1], "D (mm)": X_par[i, 2],
                      "E pred": Y_par[i, 0], "E true": true[0],
                      "Wb pred": Y_par[i, 1], "Wb true": true[1],
                      "Dp pred": Y_par[i, 2], "Dp true": true[2],
                      "Dp/Wb true": true[2] / true[1]})
    tdf = pd.DataFrame(table)
    print(tdf.round(3).to_string(index=False))

    # reference: best single-objective "naive" design (max power, slow speed)
    naive = np.array([[3.5, 2.5, -1.0]])
    tn = true_process(naive)[0]
    comp = true_process(X_par[ic:ic + 1])[0]
    print(f"\nNaive high-power design (3.5 kW, 2.5 m/min, -1 mm): "
          f"E={tn[0]:.1f} kJ/m, Wb={tn[1]:.2f}, Dp={tn[2]:.2f}")
    print(f"Compromise design saves {100 * (1 - comp[0] / tn[0]):.1f}% energy "
          f"vs the naive design while keeping Dp={comp[2]:.2f} mm (>= {DP_MIN})")

    # ---- save Pareto set ----
    pdf = pd.DataFrame({"P_kW": X_par[:, 0], "S_m_min": X_par[:, 1], "D_mm": X_par[:, 2],
                        "E_kJ_per_m": Y_par[:, 0], "Wb_mm": Y_par[:, 1], "Dp_mm": Y_par[:, 2]})
    pdf.sort_values("E_kJ_per_m").to_csv("pareto_set.csv", index=False)

    # ---------------- plots ----------------
    # Fig 1: metamodel parity plots
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    P_ens = model.predict(X_te)
    for j, a in enumerate(ax):
        a.scatter(Y_te[:, j], P_ens[:, j], c="tab:blue", edgecolor="k", s=40)
        lo, hi = Y_te[:, j].min(), Y_te[:, j].max()
        a.plot([lo, hi], [lo, hi], "r--")
        a.set_xlabel("Measured (hold-out)")
        a.set_ylabel("Ensemble prediction")
        a.set_title(f"{OUT_NAMES[j]}\nR²={r2_score(Y_te[:, j], P_ens[:, j]):.3f}")
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("fig1_metamodel_validation.png", dpi=150)

    # Fig 2: Pareto front
    fig = plt.figure(figsize=(15, 9))
    a3 = fig.add_subplot(2, 3, (1, 4), projection="3d")
    sc = a3.scatter(Y_par[:, 0], Y_par[:, 1], Y_par[:, 2], c=Y_par[:, 2], cmap="viridis", s=25)
    a3.scatter(*Y_par[ic], c="red", s=140, marker="*", label="Compromise")
    a3.set_xlabel("Energy (kJ/m)")
    a3.set_ylabel("Bead width (mm)")
    a3.set_zlabel("Penetration (mm)")
    a3.set_title("3-D Pareto front")
    a3.legend()

    pairs = [(0, 2, 1), (0, 1, 2), (1, 2, 0)]
    for k, (i, j, c) in enumerate(pairs):
        a = fig.add_subplot(2, 3, [2, 3, 6][k])
        s = a.scatter(Y_par[:, i], Y_par[:, j], c=Y_par[:, c], cmap="plasma", s=30)
        a.scatter(Y_par[ic, i], Y_par[ic, j], c="red", marker="*", s=200, zorder=5)
        a.set_xlabel(OUT_NAMES[i])
        a.set_ylabel(OUT_NAMES[j])
        a.grid(alpha=.3)
        plt.colorbar(s, ax=a, label=OUT_NAMES[c])
    fig.suptitle("NSGA-II Pareto front (red star = compromise)", fontsize=13)
    fig.tight_layout()
    fig.savefig("fig2_pareto_front.png", dpi=150)

    # Fig 3: decision variables of the Pareto set + convergence
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    s = ax[0].scatter(X_par[:, 0], X_par[:, 1], c=X_par[:, 2], cmap="coolwarm", s=35)
    ax[0].scatter(X_par[ic, 0], X_par[ic, 1], c="k", marker="*", s=200)
    ax[0].set_xlabel(VAR_NAMES[0])
    ax[0].set_ylabel(VAR_NAMES[1])
    ax[0].set_title("Pareto-optimal process parameters")
    plt.colorbar(s, ax=ax[0], label=VAR_NAMES[2])
    ax[0].grid(alpha=.3)

    ax[1].hist(X_par[:, 2], bins=15, color="tab:green", edgecolor="k")
    ax[1].set_xlabel(VAR_NAMES[2])
    ax[1].set_ylabel("count")
    ax[1].set_title("Defocus distribution on the Pareto set")

    ax[2].plot(hist["gen"], hist["hv"], lw=2)
    ax[2].set_xlabel("Generation")
    ax[2].set_ylabel("Hypervolume fraction (MC)")
    ax[2].set_title("Convergence")
    ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("fig3_parameters_convergence.png", dpi=150)

    # Fig 4: response surfaces of the true process (context for the reader)
    Pg, Sg = np.meshgrid(np.linspace(LB[0], UB[0], 60), np.linspace(LB[1], UB[1], 60))
    Dfix = X_par[ic, 2]
    Xg = np.column_stack([Pg.ravel(), Sg.ravel(), np.full(Pg.size, Dfix)])
    Yg = model.predict(Xg).reshape(60, 60, 3)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for j, a in enumerate(ax):
        cs = a.contourf(Pg, Sg, Yg[:, :, j], 20, cmap="viridis")
        a.scatter(X_par[:, 0], X_par[:, 1], c="w", s=8, alpha=.6)
        a.scatter(X_par[ic, 0], X_par[ic, 1], c="r", marker="*", s=200)
        a.set_xlabel(VAR_NAMES[0])
        a.set_ylabel(VAR_NAMES[1])
        a.set_title(f"{OUT_NAMES[j]}  (D = {Dfix:.2f} mm)")
        plt.colorbar(cs, ax=a)
    fig.tight_layout()
    fig.savefig("fig4_response_surfaces.png", dpi=150)
    print("\nSaved: fig1..fig4 PNG files and pareto_set.csv")


if __name__ == "__main__":
    main()
