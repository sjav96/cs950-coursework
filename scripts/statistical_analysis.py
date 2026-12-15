"""Reproducible analysis of the archived CS950 cohort.

Run from the repository root: python scripts/statistical_analysis.py
All estimates are observational. The bootstrap conditions on the selected cohort.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = ROOT / "report"
FIGURES = ROOT / "figures"
DRAWS = 1000

# The original cohort has nine October 2020 arrivals recovered by correcting
# the international registration window. Their types are documented in the
# 2020 summer register. Other unmarked arrivals remain unmarked.
TYPES_2020 = {
    "Wesley Fofana": "permanent", "Rayan Aït-Nouri": "loan",
    "Raphinha": "permanent", "Robin Olsen": "loan", "Joachim Andersen": "loan",
    "Ruben Loftus-Cheek": "loan", "Ben Godfrey": "permanent",
    "Thomas Partey": "permanent", "Edinson Cavani": "permanent",
}
CONT = ["big", "log_prior_value", "rating_pre", "age_at_transfer"]
CATS = ["position", "season", "origin_league"]
SPORT_CONT = ["international", "big", "rating_pre", "age_at_transfer"]
SPORT_CATS = ["position", "season"]

def load_cohort():
    d = pd.read_csv(DATA / "processed/analysis_cohort_revised.csv",
                    parse_dates=["transfer_date", "valuation_date"])
    mask = d["season"].eq(2020) & d["transfer_status"].eq("unverified_new_arrival")
    d.loc[mask, "transfer_status"] = d.loc[mask, "player_name"].map(TYPES_2020)
    d.loc[mask, "source_url"] = "https://www.premierleague.com/en/news/1674059"
    d["big"] = d["is_big_six"].astype(int)
    d["international"] = d["origin_league"].ne("GB1").astype(int)
    d["interaction"] = d["big"] * d["international"]
    d["log_fee"] = np.log(d["transfer_fee"].where(d["transfer_fee"].gt(0)))
    d["log_fee_ratio"] = d["log_fee"] - d["log_prior_value"]
    assert d["arrival_id"].is_unique
    assert not d.duplicated(["season", "player_id", "to_club_id"]).any()
    assert d["available_minutes_pct"].dropna().between(0, 100).all()
    assert not (d["rating_post"].notna() & d["destination_minutes"].eq(0)).any()
    np.testing.assert_allclose(d["delta_rating"], d["rating_post"] - d["rating_pre"],
                               equal_nan=True, atol=1e-10)
    return d

def matrix(frame, continuous, categorical):
    # Drop the alphabetically first category. Fixed columns are reused in
    # every bootstrap sample and held-out fold.
    cols = [np.ones(len(frame))]
    names = ["intercept"]
    for name in continuous:
        cols.append(frame[name].to_numpy(float))
        names.append(name)
    for name in categorical:
        values = frame[name].astype(str)
        for level in sorted(values.unique())[1:]:
            cols.append(values.eq(level).to_numpy(float))
            names.append(f"{name}:{level}")
    return np.column_stack(cols), names

def least_squares(X, y):
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    return b if rank == X.shape[1] else None

def huber(X, y, max_iter=100, tol=1e-9):
    """Huber M-estimator, k=1.345 and MAD residual scale, via IRLS."""
    b = least_squares(X, y)
    if b is None:
        return None
    for _ in range(max_iter):
        residual = y - X @ b
        scale = np.median(np.abs(residual)) / 0.6744897501960817
        weight = np.sqrt(np.minimum(1, 1.345 * scale /
                                    np.maximum(1e-12, np.abs(residual))))
        new = least_squares(X * weight[:, None], y * weight)
        if new is None:
            return None
        if np.max(np.abs(new - b)) < tol:
            return new
        b = new
    return b

def random_indices(seed):
    # Explicit integer PRNG keeps the 1,000 resamples reproducible across
    # Python and the archived independent verification.
    while True:
        seed = (1664525 * seed + 1013904223) % 2**32
        yield seed / 2**32

def resamples(frame, seed=950, draws=DRAWS):
    rng = random_indices(seed)
    big = frame["big"].to_numpy()
    club = frame["to_club_id"].to_numpy()
    blocks = [[np.flatnonzero((big == g) & (club == c))
               for c in sorted(set(club[big == g]))] for g in [0, 1]]
    for _ in range(draws):
        yield np.concatenate([b[int(next(rng) * len(b))]
                              for b in blocks for _ in b])

def pct(b):
    return float(100 * np.expm1(b))

def interval(values):
    v = np.array([x for x in values if np.isfinite(x)])
    if len(v) < DRAWS / 2:
        raise RuntimeError("Too few valid bootstrap estimates")
    lo, hi = np.quantile(v, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "valid": int(len(v))}

def estimate(frame, continuous, categorical, outcome, term,
             transform=float, estimator=least_squares):
    X, names = matrix(frame, continuous, categorical)
    y = frame[outcome].to_numpy(float)
    k = names.index(term)
    b = estimator(X, y)
    if b is None:
        raise ValueError("Primary model is rank deficient")
    draws = []
    for idx in resamples(frame):
        z = estimator(X[idx], y[idx])
        if z is not None:
            draws.append(transform(z[k]))
    return {"n": len(frame), "big": int(frame["big"].sum()),
            "estimate": transform(b[k]), **interval(draws)}

def earlier_valuations(paid):
    valuations = pd.read_csv(DATA / "raw/transfermarket/player_valuations.csv",
                             usecols=["player_id", "date", "market_value_in_eur"],
                             parse_dates=["date"])
    valuations = valuations.loc[valuations["market_value_in_eur"].gt(0)].copy()
    left = paid.assign(cutoff=paid["transfer_date"] - pd.Timedelta(days=180))
    left = left.sort_values("cutoff", kind="stable")
    right = valuations.sort_values("date", kind="stable")
    joined = pd.merge_asof(left, right, left_on="cutoff", right_on="date",
                           by="player_id", direction="backward",
                           tolerance=pd.Timedelta(days=360))
    joined = joined.loc[joined["market_value_in_eur"].notna()].copy()
    # Restore cohort order for identical bootstrap draws.
    joined = joined.set_index("arrival_id").loc[
        paid.loc[paid["arrival_id"].isin(joined["arrival_id"]), "arrival_id"]
    ].reset_index()
    joined["log_value_old"] = np.log(joined["market_value_in_eur"])
    return joined

def two_stage(X, Z, y, endog=2):
    first = least_squares(Z, X[:, endog])
    if first is None:
        return None
    projected = X.copy()
    projected[:, endog] = Z @ first
    b = least_squares(projected, y)
    return None if b is None else (b, first, projected)

def iv_analysis(paid):
    d = earlier_valuations(paid)
    X, names = matrix(d, CONT, CATS)
    Z = X.copy()
    Z[:, names.index("log_prior_value")] = d["log_value_old"]
    y = d["log_fee"].to_numpy(float)
    b, first, projected = two_stage(X, Z, y)
    first_stage = sm.OLS(X[:, 2], Z).fit(
        cov_type="cluster", cov_kwds={"groups": d["to_club_id"]})
    # Cluster sandwich for 2SLS uses structural residuals, not the
    # residuals from regressing y on the projected regressors.
    bread = np.linalg.inv(projected.T @ projected)
    residual = y - X @ b
    groups = d["to_club_id"].to_numpy()
    scores = np.stack([projected[groups == g].T @ residual[groups == g]
                       for g in np.unique(groups)])
    G = len(scores)
    n, k = X.shape
    cov = bread @ scores.T @ scores @ bread * G/(G-1) * (n-1)/(n-k)
    se = np.sqrt(np.diag(cov))
    values = []
    for idx in resamples(d):
        ans = two_stage(X[idx], Z[idx], y[idx])
        if ans is not None:
            values.append(pct(ans[0][1]))
    return {"n": n, "estimate": pct(b[1]), "elasticity": float(b[2]),
            "elasticitySE": float(se[2]),
            "firstStageF": float(first_stage.tvalues[2]**2),
            "firstStageCorr": float(np.corrcoef(X[:, 2], Z[:, 2])[0, 1]),
            "analyticLo": pct(b[1]-1.96*se[1]), "analyticHi": pct(b[1]+1.96*se[1]),
            **interval(values),
            "olsSame": estimate(d, CONT, CATS, "log_fee", "big", pct)}

def fee_analysis(d):
    paid = d.loc[d["transfer_fee"].gt(0) &
                 d["valuation_age_days"].between(1, 120)].dropna(
                     subset=CONT + CATS).copy()
    X, names = matrix(paid, CONT, CATS)
    y = paid["log_fee"].to_numpy(float)
    raw = sm.OLS(y, X).fit()
    clustered = raw.get_robustcov_results(cov_type="cluster",
                                         groups=paid["to_club_id"])
    hc3 = raw.get_robustcov_results(cov_type="HC3")
    player = raw.get_robustcov_results(cov_type="cluster",
                                      groups=paid["player_id"])
    cook = raw.get_influence().cooks_distance[0]
    influence = paid[["player_name","transfer_fee","prior_value_eur"]].copy()
    influence["cook"] = cook
    influence = influence.sort_values("cook", ascending=False)
    influence.to_csv(REPORT / "influence_diagnostics.csv", index=False)
    lower = paid.groupby("big")["prior_value_eur"].min().max()
    upper = paid.groupby("big")["prior_value_eur"].max().min()
    def model(frame):
        return estimate(frame, CONT, CATS, "log_fee", "big", pct)
    results = {
        "unadjusted": estimate(paid, ["big"], [], "log_fee", "big", pct),
        "adjusted": model(paid),
        "overlap": model(paid.loc[paid["prior_value_eur"].between(lower, upper)]),
        "noRapid": model(paid.loc[~paid["rapid_exit"]]),
        "recent": model(paid.loc[paid["valuation_age_days"].le(60)]),
        "cook": model(paid.loc[cook <= 4/len(paid)]),
        "huber": estimate(paid, CONT, CATS, "log_fee", "big", pct, huber),
        "iv": iv_analysis(paid),
        "ratio": estimate(paid, ["big", "rating_pre", "age_at_transfer"], CATS,
                          "log_fee_ratio", "big", pct),
        "elasticity": float(raw.params[2]),
        "elasticitySE": float(clustered.bse[2]),
        "unitT": float((raw.params[2]-1)/clustered.bse[2]),
        "fee_pvalues": {k: float(m.pvalues[1]) for k,m in
                        [("club",clustered),("HC3",hc3),("player",player)]},
        "influential_n": int((cook > 4/len(paid)).sum()),
        "median_value": paid.groupby("big")["prior_value_eur"].median().to_dict(),
        "median_ratio": (paid.assign(ratio=paid["transfer_fee"]/paid["prior_value_eur"])
                         .groupby("big")["ratio"].median().to_dict()),
        "range": [float(lower),float(upper)],
    }
    # Leave-one-club and leave-one-season checks retain the flexible elasticity.
    def point(frame):
        xx, names = matrix(frame, CONT, CATS)
        bb = least_squares(xx, frame["log_fee"].to_numpy(float))
        return pct(bb[names.index("big")])
    results["leave_club"] = [
        {"excluded": c, "estimate": point(paid.loc[paid["to_club_name"].ne(c)])}
        for c in sorted(paid.loc[paid["big"].eq(1), "to_club_name"].unique())
    ]
    results["leave_season"] = [
        {"excluded": int(s), "estimate": point(paid.loc[paid["season"].ne(s)])}
        for s in sorted(paid["season"].unique())
    ]
    # Model-based covariate adjustment: average every control except group
    # and log valuation. Back-transform adjusted log fees, not raw fees.
    averages = X.mean(axis=0)
    adjusted = np.exp(y - (X[:,3:] - averages[3:]) @ raw.params[3:]) / 1e6
    figure = paid[["big","prior_value_eur"]].copy()
    figure["adjusted_fee_m"] = adjusted
    intercept = raw.params[0] + averages[3:] @ raw.params[3:]
    fee_figure(figure, intercept, raw.params[1], raw.params[2])
    return paid, results

def sport_analysis(d):
    sport = d.loc[~d["rapid_exit"] & d["pre_minutes"].ge(450) &
                  d["post_minutes"].ge(450)].dropna(
                      subset=["rating_pre","rating_post","age_at_transfer","position"]).copy()
    def model(frame, term):
        return estimate(frame, SPORT_CONT, SPORT_CATS, "rating_post", term)
    results = {"international": model(sport,"international"),
               "big": model(sport,"big"),
               "min900": model(sport.loc[sport["pre_minutes"].ge(900) &
                                           sport["post_minutes"].ge(900)],"international"),
               "mean": float(sport["rating_post"].mean()),
               "sd": float(sport["rating_post"].std()), "groups": [], "follow_up": []}
    # Check heteroskedasticity and clustering by either club or player.
    sx, snames = matrix(sport, SPORT_CONT, SPORT_CATS)
    sraw = sm.OLS(sport["rating_post"].to_numpy(), sx).fit()
    variants = {
        "HC3": sraw.get_robustcov_results(cov_type="HC3"),
        "club": sraw.get_robustcov_results(cov_type="cluster", groups=sport["to_club_id"]),
        "player": sraw.get_robustcov_results(cov_type="cluster", groups=sport["player_id"]),
    }
    k = snames.index("international")
    results["international_pvalues"] = {name: float(fit.pvalues[k]) for name,fit in variants.items()}
    origin = sport.assign(origin=sport["origin_league"].replace({"GB1":"0_GB1"}))
    X, names = matrix(origin, ["big","rating_pre","age_at_transfer"],
                      ["position","season","origin"])
    m = sm.OLS(origin["rating_post"].to_numpy(), X).fit(cov_type="HC3")
    mc = m.get_robustcov_results(cov_type="cluster", groups=origin["to_club_id"])
    rows = [{"league": name.split(":")[1],"coef":float(m.params[i]),
             "p_HC3":float(m.pvalues[i]),"se_club":float(mc.bse[i]),
             "n":int(origin["origin"].eq(name.split(":")[1]).sum())}
            for i,name in enumerate(names) if name.startswith("origin:")]
    adjusted_p = multipletests([r["p_HC3"] for r in rows],method="holm")[1]
    for row,p in zip(rows,adjusted_p):
        row["p_Holm"] = float(p)
    results["origin"] = rows
    ix, names = matrix(sport, ["international","big","interaction",
                              "rating_pre","age_at_transfer"], SPORT_CATS)
    interaction = sm.OLS(sport["rating_post"].to_numpy(), ix).fit(
        cov_type="cluster",cov_kwds={"groups":sport["to_club_id"]})
    k = names.index("interaction")
    results["interaction"] = {"coef":float(interaction.params[k]),
                               "se":float(interaction.bse[k]),
                               "p":float(interaction.pvalues[k])}
    for big in [1,0]:
        for international in [0,1]:
            g = sport.loc[sport["big"].eq(big) &
                          sport["international"].eq(international)]
            e = g.loc[g["season"].le(2022)]
            follow = e.dropna(subset=["rating_post2"])
            results["groups"].append({"big":big,"international":international,
                                      "n":len(g),"median":float(g["delta_rating"].median())})
            results["follow_up"].append({"big":big,"international":international,
                "eligible":len(e),"n":len(follow),
                "year1":float(follow["delta_rating"].median()),
                "year2":float((follow["rating_post2"]-follow["rating_pre"]).median())})
    return results

def crossfit(frame, continuous, categorical, target):
    X, _ = matrix(frame, continuous, categorical)
    y = frame[target].to_numpy(float)
    folds = frame["player_id"].to_numpy() % 5
    pred = np.empty(len(y))
    for fold in range(5):
        train = folds != fold
        b = least_squares(X[train],y[train])
        if b is None:
            raise ValueError("Rank-deficient held-out fold")
        pred[~train] = X[~train] @ b
    residual = y - pred
    return residual, float(np.mean(np.abs(residual))), float(
        1 - np.sum(residual**2)/np.sum((y-y.mean())**2))

def efficiency_analysis(paid):
    results = {}
    for label, outcome in [("rating","rating_post"),("minutes","available_minutes_pct")]:
        frame = paid.loc[~paid["rapid_exit"]].dropna(subset=[outcome]).copy()
        if label == "rating":
            frame = frame.loc[frame["pre_minutes"].ge(450) & frame["post_minutes"].ge(450)]
        f, fm, fr = crossfit(frame, CONT[1:], CATS, "log_fee")
        p, pm, pr = crossfit(frame, CONT, CATS, outcome)
        big = frame["big"].to_numpy()
        club = frame["to_club_id"].to_numpy()
        groups = []
        rng = random_indices(952)
        for g in [1,0]:
            ids = np.flatnonzero(big == g)
            blocks = [ids[club[ids] == c] for c in sorted(set(club[ids]))]
            values = []
            for _ in range(DRAWS):
                idx = np.concatenate([blocks[int(next(rng)*len(blocks))] for _ in blocks])
                values.append(spearmanr(f[idx],p[idx]).statistic)
            groups.append({"big":g,"n":len(ids),"rho":float(spearmanr(f[ids],p[ids]).statistic),
                           **interval(values)})
        points = frame[["player_name","to_club_name","big","season","transfer_fee"]].copy()
        points["fee_gap"] = 100*np.expm1(f)
        points["sport_gap"] = p
        points.to_csv(REPORT / f"efficiency_{label}.csv", index=False)
        results[label] = {"n":len(frame),"fee_mae":fm,"fee_r2":fr,
                          "sport_mae":pm,"sport_r2":pr,"groups":groups}
        if label == "rating":
            efficiency_figure(points)
    return results

def fee_figure(frame, intercept, beta, elasticity):
    fig, ax = plt.subplots(figsize=(3.2, 2.57), layout="constrained")
    fig.get_layout_engine().set(w_pad=3/72, h_pad=3/72)
    for g, marker, label in [(0,"o","Other PL"),(1,"o","Big Six")]:
        subset = frame.loc[frame["big"].eq(g)]
        ax.scatter(subset["prior_value_eur"]/1e6, subset["adjusted_fee_m"],
                   s=13, marker=marker, facecolors="black" if g else "none",
                   edgecolors="black", linewidths=.55, label=f"{label} ({len(subset)})")
    x = np.geomspace(frame["prior_value_eur"].min()/1e6,
                     frame["prior_value_eur"].max()/1e6, 150)
    ax.plot(x,np.exp(intercept+elasticity*np.log(x*1e6))/1e6,":",color="black",
            label="_nolegend_")
    ax.plot(x,np.exp(intercept+beta+elasticity*np.log(x*1e6))/1e6,"-",color="black",
            label="_nolegend_")
    ax.plot(x,x,"--",color=".55",label="_nolegend_")
    ax.set(xscale="log",yscale="log",xlabel="Prior valuation (€m)",ylabel="Adjusted fee (€m)")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    # Fitted lines are explained in the report caption, not the legend.
    ax.legend(loc="upper left", frameon=False, fontsize=10.5, handlelength=.7,
              handletextpad=.35, labelspacing=.12, borderaxespad=.35)
    fig.savefig(FIGURES / "fee_vs_valuation.pdf")
    plt.close(fig)

def efficiency_figure(points):
    fig, ax = plt.subplots(figsize=(3.2,2.45),layout="constrained")
    fig.get_layout_engine().set(w_pad=3/72, h_pad=3/72)
    for g, label in [(0,"Other PL"),(1,"Big Six")]:
        s = points.loc[points["big"].eq(g)]
        # Plot log fee residual, so the displayed axis is symmetric in log space.
        ax.scatter(np.log1p(s["fee_gap"]/100),s["sport_gap"],s=13,
                   facecolors="black" if g else "none",edgecolors="black",
                   linewidths=.55,label=label)
    ax.axhline(0,color=".6",lw=.7)
    ax.axvline(0,color=".6",lw=.7)
    ax.set(xlabel="Log(actual fee / predicted fee)",ylabel="Rating residual")
    fig.savefig(FIGURES / "spending_efficiency.pdf")
    plt.close(fig)

def run_analysis():
    REPORT.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"serif","font.size":10.5,
                         "axes.labelsize":10.5,"xtick.labelsize":10.5,"ytick.labelsize":10.5})
    d = load_cohort()
    paid, fee = fee_analysis(d)
    results = {"fee":fee,"adaptation":sport_analysis(d),
               "efficiency":efficiency_analysis(paid),
               "coverage":{"arrivals":len(d),"players":int(d["player_id"].nunique()),
                           "clubs":int(d["to_club_id"].nunique()),
                           "total_fees":d.groupby("big")["transfer_fee"].sum().to_dict()}}
    (REPORT / "results_python.json").write_text(json.dumps(results,indent=2)+"\n",
                                               encoding="utf-8")
    return results

def verify_against_archive(results):
    """Independently implemented results must agree up to numerical tolerance."""
    old = json.loads((REPORT/"diagnostics_verified.json").read_text(encoding="utf-8"))
    for key in ["unadjusted","adjusted","overlap"]:
        np.testing.assert_allclose(results["fee"][key]["estimate"],
                                   old["fee"][key]["estimate"],atol=1e-6)
    for key in ["cook","huber"]:
        np.testing.assert_allclose(results["fee"][key]["estimate"],
                                   old["diagnostics"]["hub" if key=="huber" else key]["estimate"],atol=1e-5)
    np.testing.assert_allclose(results["fee"]["iv"]["estimate"],
                               old["diagnostics"]["iv"]["estimate"],atol=1e-5)
    np.testing.assert_allclose(results["fee"]["elasticity"],old["diagnostics"]["elasticity"],atol=1e-7)
    for key in ["international","big"]:
        np.testing.assert_allclose(results["adaptation"][key]["estimate"],
                                   old["adaptation"][key]["estimate"],atol=1e-7)
    for label in ["rating","minutes"]:
        for a,b in zip(results["efficiency"][label]["groups"],old["efficiency"][label]["groups"]):
            np.testing.assert_allclose(a["rho"],b["rho"],atol=1e-7)
    print("Independent point-estimate checks passed.")

if __name__ == "__main__":
    result = run_analysis()
    verify_against_archive(result)
    print(json.dumps(result, indent=2))
