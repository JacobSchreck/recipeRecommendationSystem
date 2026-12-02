# Recipe Recommendation System

This project predicts Food.com ratings and ranks recipes with the methods taught
in the course recommendation-system lecture. `RecommendationSystem.ipynb` is
the comprehensive, executed submission notebook; the Python modules keep its
implementation readable and reusable. The earlier `FoodRec.ipynb` is retained
only as development history.

## What is implemented

- A fair comparison of rating-regression counterparts for the course model
  families: global-mean baseline, linear regression, KNN, decision tree, random
  forest, bagging, AdaBoost, support-vector regression, stacking, and a small
  neural network. Every model uses the same stratified train/test split and is
  compared with MAE, RMSE, R-squared, and fit time.
- Content-based filtering using NLP: TF-IDF vectors from recipe names,
  ingredients, tags, and descriptions, followed by cosine similarity.
- User-based collaborative filtering with a sparse user-item matrix, cosine
  neighbors, and similarity-weighted rating predictions.
- A weighted hybrid (60% collaborative, 40% content), matching the lecture's
  weighted-hybrid strategy.
- Leakage-aware leave-one-out evaluation with Precision@K, Recall@K, MAP@K,
  and NDCG@K for K = 5, 10, and 20. Each user ranks one held-out relevant dish
  against 99 reproducibly sampled unseen dishes, a standard sampled-candidate
  protocol; the live recommender still searches the full catalog.
- An `input()` terminal onboarding flow that solves new-user cold start by
  requiring ratings for at least five existing dishes before building a
  preference profile.

Ratings of 0 are excluded because they are not values on the stated 1--5 rating
scale. Logistic regression and SVC from the classification assignments are not
reported as regressors; their correct continuous-target counterparts are linear
regression and SVR.

## Run it

Keep `RAW_recipes.csv` and `RAW_interactions.csv` in this directory, then run:

```powershell
python -m pip install -r requirements.txt
python run_analysis.py
```

The full defaults use a 30,000-row regression sample, 50 held-out users, and a
15,000-term TF-IDF vocabulary. These caps keep the experiment repeatable on a
normal laptop while still fitting every model to the same data. For a fast smoke
run:

```powershell
python run_analysis.py --sample-size 5000 --evaluation-users 10 --max-features 5000
```

Result tables are written to `artifacts/`. To onboard a brand-new user and print
personalized recommendations:

```powershell
python cold_start.py
```

The prompt searches only recipes with enough community history for collaborative
filtering, prevents duplicate choices, validates ratings from 1 through 5, and
will not continue until at least five distinct dishes have been rated.

## Project layout

- `RecommendationSystem.ipynb` — comprehensive, executed submission notebook.
- `foodrec/data.py` — memory-conscious loading and regression features.
- `foodrec/regression.py` — model definitions and comparison.
- `foodrec/recommenders.py` — content, collaborative, and hybrid recommenders.
- `foodrec/evaluation.py` — temporal holdout and ranking metrics at K.
- `run_analysis.py` — complete non-interactive experiment.
- `cold_start.py` — interactive new-user experience.
- `tests/` — small deterministic checks that do not load the large CSV files.

Run the checks with `python -m unittest discover -s tests -v`.
