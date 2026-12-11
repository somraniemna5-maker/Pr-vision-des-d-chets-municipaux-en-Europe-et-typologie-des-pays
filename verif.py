"""À placer à côté de pipeline.py, puis : python verif.py"""
from pipeline import *

print("\n1. MAE de la persistance sur la validation (SVM : voir resultats.csv)")
print(np.mean([np.abs(train.y.iloc[i] - train.gen_lag1.iloc[i]).mean() for _, i in cv]))

print("\n2. Écart MAE (modèle - persistance), IC 95 % par bootstrap sur les pays")
groups = [(g.erreur_abs - g.erreur_persistance).values for _, g in err.groupby("geo")]
rng = np.random.default_rng(SEED)
boot = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(5000)]
print((err.erreur_abs - err.erreur_persistance).mean(), np.percentile(boot, [2.5, 97.5]))

print("\n3. Taille moyenne des variations prédites par le SVM")
for scale in (True, False):
    pred = fit_one("SVM", chosen["SVM"], FEATURES, scale)[2]
    print("normalisé" if scale else "sans normalisation", np.abs(pred - test.gen_lag1).mean())
print("réelle", np.abs(test.y - test.gen_lag1).mean())

print("\n4. Drapeaux des pays les plus difficiles")
raw = pd.read_csv(DATA / "env_wasmun.csv", keep_default_na=False)
print(raw[(raw.wst_oper == "GEN") & raw.geo.isin(["FI", "NO", "AL", "FR", "IS"]) & (raw.time >= 2019) & (raw.flag != "")][["geo", "time", "value", "flag"]].to_string(index=False))

print("\n5. Pays absent du clustering")
print(sorted(set(wide.index.get_level_values("geo")) - set(prof.index) - set(excluded)))
