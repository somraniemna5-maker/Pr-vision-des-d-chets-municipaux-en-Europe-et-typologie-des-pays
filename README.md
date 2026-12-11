# Prévision des déchets municipaux en Europe et typologie des pays

Projet IDS4, Machine Learning, sujet 7.
Etudiante: Somrani Emna

## Objectif
Prédire les déchets municipaux (kg/habitant) un an à l'avance et regrouper les pays par profil.

## Données
Eurostat : `env_wasmun` (déchets) et `nama_10_pc` (PIB/habitant), 38 pays, 1995-2024.
Source : https://ec.europa.eu/eurostat/web/waste/database

## Méthodes
- Régression : arbre de décision, KNN, SVM, Random Forest, XGBoost
- Baselines : persistance et moyenne sur 3 ans
- Découpage chronologique (test 2021-2024)
- K-Means pour la typologie des pays

## Structure
| Fichier | Rôle |
|---|---|
| `pipeline.py` / `sujet7.ipynb` | préparation, modèles, évaluation, K-Means |
| `app.py` | démo Streamlit |
| `rapport.py`, `soutenance.py` | génération du brouillon de rapport et des slides |
| `verif.py` | vérifications complémentaires |
| `data/` | données Eurostat |
| `outputs/` | résultats, figures, rapport final |