# %% [markdown]
# # Sujet 7 : prévision des déchets municipaux et typologie des pays
# Données : Eurostat `env_wasmun` (déchets) et `nama_10_pc` (PIB/habitant).
# Question : les modèles ML battent-ils la persistance (valeur de l'année précédente) ?

# %% Imports et configuration
import json, time, itertools, pathlib, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, requests, joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score, davies_bouldin_score, adjusted_rand_score)
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
DATA, OUT = pathlib.Path("data"), pathlib.Path("outputs")
DATA.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
SEED, N_TEST, N_VAL = 42, 4, 4          # 4 années de test, 4 années de validation
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"

# %% Téléchargement (mis en cache dans data/)
def jsonstat_to_df(js):
    """Convertit une réponse JSON-stat 2.0 en tableau long (1 ligne par observation)."""
    dims = js["id"]
    codes = [sorted(js["dimension"][d]["category"]["index"],
                    key=js["dimension"][d]["category"]["index"].get) for d in dims]
    flags, rows = js.get("status", {}), []
    for i, combo in enumerate(itertools.product(*codes)):
        v = js["value"].get(str(i))
        if v is not None:
            rows.append((*combo, v, flags.get(str(i), "")))
    return pd.DataFrame(rows, columns=dims + ["value", "flag"])

def load(code, params):
    path = DATA / f"{code}.csv"
    if not path.exists():
        r = requests.get(API + code, params={"format": "JSON", "lang": "en", **params}, timeout=120)
        r.raise_for_status()
        jsonstat_to_df(r.json()).to_csv(path, index=False)
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df.geo.str.len() == 2].copy()        # exclut les agrégats UE / zone euro
    df["year"] = df.time.astype(int)
    return df

waste = load("env_wasmun", {"unit": "KG_HAB"})
gdp = load("nama_10_pc", {"unit": "CP_EUR_HAB", "na_item": "B1GQ"})

# %% Préparation : un tableau pays x année
wide = waste.pivot_table(index=["geo", "year"], columns="wst_oper", values="value")
if "GEN" not in wide:
    raise SystemExit(f"Code GEN absent. Codes disponibles : {list(wide.columns)}")
wide = wide.join(gdp.set_index(["geo", "year"]).value.rename("gdp"))
OPS = {"RCY_M": "recyclage", "RCY_C_D": "compostage", "RCV_E": "valorisation_energ", "DSP_L_OTH": "decharge"}
OPS = {k: v for k, v in OPS.items() if k in wide}
for code, name in OPS.items():
    wide[name] = wide[code] / wide["GEN"]
wide = wide.rename(columns={"GEN": "gen"})[["gen", "gdp", *OPS.values()]]
quality = {"pays": waste.geo.nunique(), "annee_min": int(waste.year.min()), "annee_max": int(waste.year.max()),
           "observations_GEN": int(wide.gen.notna().sum()),
           "valeurs_signalees": int((waste.flag != "").sum()),
           "manquants_pct": (wide.isna().mean() * 100).round(1).to_dict()}

# %% Variables explicatives : uniquement des informations des années <= t-1
last = int(wide.dropna(subset=["gen"]).index.get_level_values("year").max())
full = wide.reindex(pd.MultiIndex.from_product(
    [wide.index.levels[0], range(int(wide.index.get_level_values("year").min()), last + 2)],
    names=["geo", "year"]))
g = full.groupby(level="geo")
X = pd.DataFrame(index=full.index)
for k in (1, 2, 3):
    X[f"gen_lag{k}"] = g.gen.shift(k)
X["moy3"] = X[["gen_lag1", "gen_lag2", "gen_lag3"]].mean(axis=1)
X["variation_lag"] = X.gen_lag1 - X.gen_lag2
for c in ["gdp", *OPS.values()]:                  # report du passé seulement (2 ans max)
    X[f"{c}_lag1"] = full.groupby(level="geo")[c].transform(lambda s: s.ffill(limit=2).shift(1))
X["gdp_croissance"] = X.gdp_lag1 / g.gdp.shift(2) - 1
X["annee"] = X.index.get_level_values("year")
FEATURES = list(X.columns)
data = X.assign(y=full.gen).reset_index()
data.to_csv(OUT / "dataset.csv", index=False)
d = data.dropna(subset=["y", "gen_lag1", "gen_lag2", "gen_lag3"]).sort_values(["year", "geo"]).reset_index(drop=True)

# %% Découpage chronologique
test_start = int(d.year.max()) - N_TEST + 1
train, test = d[d.year < test_start].reset_index(drop=True), d[d.year >= test_start].reset_index(drop=True)
cv = [(np.where(train.year < y)[0], np.where(train.year == y)[0]) for y in range(test_start - N_VAL, test_start)]
print(f"Train : {train.year.min()}-{train.year.max()} ({len(train)}), test : {test_start}-{test.year.max()} ({len(test)})")

# %% Analyse exploratoire
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(d.y, bins=30); ax[0].set(title="Distribution de la cible", xlabel="kg/hab")
d.groupby("year").y.median().plot(ax=ax[1], title="Médiane par année (kg/hab)")
fig.tight_layout(); fig.savefig(OUT / "eda.png", dpi=150); plt.close(fig)

# %% Cinq modèles, deux formulations (niveau / variation), réglage sur la validation
MODELS = {
 "Arbre de décision": (DecisionTreeRegressor(random_state=SEED), {"max_depth": [3, 5, 8, None], "min_samples_leaf": [3, 10, 20]}),
 "KNN": (KNeighborsRegressor(), {"n_neighbors": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"]}),
 "SVM": (SVR(), {"C": [1, 10, 100, 1000], "epsilon": [0.5, 5], "gamma": ["scale", 0.03]}),
 "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=1), {"n_estimators": [300], "min_samples_leaf": [1, 5, 15], "max_features": [0.5, 1.0]}),
 "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=1), {"n_estimators": [100, 300], "max_depth": [2, 4], "learning_rate": [0.03, 0.1]}),
}

def pipe(model, scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return Pipeline(steps + [("m", model)])

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}

def fit_one(name, mode, feats=FEATURES, scale=True):
    est, grid = MODELS[name]
    target = train.y if mode == "niveau" else train.y - train.gen_lag1
    gs = GridSearchCV(pipe(clone(est), scale), {f"m__{k}": v for k, v in grid.items()},
                      cv=cv, scoring="neg_mean_absolute_error", refit=False, n_jobs=-1)
    gs.fit(train[feats], target)
    best = pipe(clone(est), scale).set_params(**gs.best_params_)
    t = time.perf_counter(); best.fit(train[feats], target); fit_s = time.perf_counter() - t
    t = time.perf_counter(); pred = best.predict(test[feats]); pred_ms = (time.perf_counter() - t) * 1000
    if mode == "variation":
        pred = pred + test.gen_lag1.values
    row = {"modele": name, "cible": mode, "MAE_val": -gs.best_score_, **metrics(test.y, pred),
           "fit_s": fit_s, "pred_ms": pred_ms, "params": json.dumps({k[3:]: v for k, v in gs.best_params_.items()})}
    return row, best, pred

runs = {(n, m): fit_one(n, m) for n in MODELS for m in ("niveau", "variation")}
ablation_cible = pd.DataFrame([r[0] for r in runs.values()])
ablation_cible.to_csv(OUT / "ablation_cible.csv", index=False)
chosen = {n: min(("niveau", "variation"), key=lambda m: runs[n, m][0]["MAE_val"]) for n in MODELS}  # jamais sur le test
rows = [{"modele": "Baseline persistance", **metrics(test.y, test.gen_lag1)},
        {"modele": "Baseline moyenne 3 ans", **metrics(test.y, test.moy3)}]
rows += [runs[n, chosen[n]][0] for n in MODELS]
results = pd.DataFrame(rows)
results.to_csv(OUT / "resultats.csv", index=False)
print(results[["modele", "cible", "MAE", "RMSE", "R2"]].round(3))

# %% Ablation : effet du PIB, des variables de traitement et de la normalisation
abl = []
for n in MODELS:
    variants = {"complet": (FEATURES, True),
                "sans PIB": ([f for f in FEATURES if not f.startswith("gdp")], True),
                "historique seul": (["gen_lag1", "gen_lag2", "gen_lag3", "moy3", "variation_lag", "annee"], True),
                "sans normalisation": (FEATURES, False)}
    for label, (feats, sc) in variants.items():
        r = fit_one(n, chosen[n], feats, sc)[0]
        abl.append({"modele": n, "variante": label, "MAE": r["MAE"]})
ablation = pd.DataFrame(abl).pivot(index="modele", columns="variante", values="MAE")
ablation.to_csv(OUT / "ablation_variables.csv")

# %% Analyse des erreurs et importance des variables
best_name = min(MODELS, key=lambda n: runs[n, chosen[n]][0]["MAE_val"])   # choisi sur validation
_, best_model, best_pred = runs[best_name, chosen[best_name]]
err = test[["geo", "year", "y", "gen_lag1"]].assign(pred=best_pred)
err["erreur_abs"] = (err.y - err.pred).abs()
err["erreur_persistance"] = (err.y - err.gen_lag1).abs()
err.to_csv(OUT / "erreurs.csv", index=False)
imp_target = test.y if chosen[best_name] == "niveau" else test.y - test.gen_lag1
imp = permutation_importance(best_model, test[FEATURES], imp_target, n_repeats=20,
                             random_state=SEED, scoring="neg_mean_absolute_error")
importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
importance.to_csv(OUT / "importance.csv")
fig, ax = plt.subplots(figsize=(7, 4.5)); importance.plot.barh(ax=ax)
ax.set_title(f"Importance par permutation ({best_name})"); fig.tight_layout()
fig.savefig(OUT / "importance.png", dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(5, 5)); ax.scatter(test.y, best_pred, s=15)
lim = [test.y.min(), test.y.max()]; ax.plot(lim, lim, "k--"); ax.set(xlabel="Réel", ylabel="Prédit", title=best_name)
fig.tight_layout(); fig.savefig(OUT / "reel_vs_predit.png", dpi=150); plt.close(fig)

# %% K-Means : typologie des pays (5 dernières années de la période d'entraînement)
period = wide[(wide.index.get_level_values("year") >= test_start - 5) & (wide.index.get_level_values("year") < test_start)]
prof = period.groupby(level="geo").mean().dropna()
excluded = sorted(set(period.index.get_level_values("geo")) - set(prof.index))
Z = StandardScaler().fit_transform(prof.assign(gdp=np.log(prof.gdp)))
ks = range(2, min(8, len(prof)))
scores = []
for k in ks:
    km = KMeans(k, n_init=50, random_state=SEED).fit(Z)
    rng = np.random.default_rng(SEED); ari = []
    for _ in range(50):                                   # stabilité par bootstrap
        idx = rng.integers(0, len(Z), len(Z))
        other = KMeans(k, n_init=10, random_state=SEED).fit(Z[idx]).predict(Z)
        ari.append(adjusted_rand_score(km.labels_, other))
    scores.append({"K": k, "inertie": km.inertia_, "silhouette": silhouette_score(Z, km.labels_),
                   "davies_bouldin": davies_bouldin_score(Z, km.labels_), "stabilite_ARI": np.mean(ari)})
scores = pd.DataFrame(scores); scores.to_csv(OUT / "kmeans_choix_k.csv", index=False)
K_FINAL = None          # mettre un entier pour imposer K (et le justifier dans le rapport)
k = K_FINAL or int(scores.loc[scores.silhouette.idxmax(), "K"])
prof["cluster"] = KMeans(k, n_init=50, random_state=SEED).fit_predict(Z)
prof.to_csv(OUT / "clusters_pays.csv")
profil = prof.groupby("cluster").mean(); profil["nb_pays"] = prof.cluster.value_counts()
profil.to_csv(OUT / "clusters_profils.csv")
err.merge(prof[["cluster"]], left_on="geo", right_index=True).groupby("cluster")[
    ["erreur_abs", "erreur_persistance"]].mean().to_csv(OUT / "erreurs_par_cluster.csv")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for a, c in zip(ax, ["inertie", "silhouette", "davies_bouldin"]):
    a.plot(scores.K, scores[c], "o-"); a.set(title=c, xlabel="K")
fig.tight_layout(); fig.savefig(OUT / "kmeans_k.png", dpi=150); plt.close(fig)
P = PCA(2).fit_transform(Z)
fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(*P.T, c=prof.cluster, cmap="tab10", vmin=0, vmax=9)
for name, xy in zip(prof.index, P):
    ax.annotate(name, xy, fontsize=8)
ax.set_title(f"Clusters (K={k}), projection ACP"); fig.tight_layout()
fig.savefig(OUT / "clusters_acp.png", dpi=150); plt.close(fig)

# %% Sauvegarde pour la démo et le rapport
joblib.dump({"model": best_model, "mode": chosen[best_name], "features": FEATURES, "name": best_name}, OUT / "modele.joblib")
meta = {**quality, "test_start": test_start, "test_end": int(test.year.max()), "train_start": int(train.year.min()),
        "n_train": len(train), "n_test": len(test), "meilleur": best_name, "cible_meilleur": chosen[best_name],
        "K": k, "pays_clustering": len(prof), "pays_exclus": excluded}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print("Terminé. Résultats dans outputs/")
