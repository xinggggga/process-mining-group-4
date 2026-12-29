"""One training-only grid search per target and predictor set."""
import json
import pandas as pd
from IPython.display import ProgressBar, display
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from .data import TARGETS, RESULTS
from .evaluation import metrics

GRID = {"tree__max_depth": [3, 5, 8, 12, None], "tree__min_samples_leaf": [5, 10, 20, 50]}


def run(frame, groups, partitions, config, grid=GRID, jobs=2):
    train, test, folds, manifest = partitions
    out = RESULTS / config["strategy"]
    out.mkdir(parents=True, exist_ok=True)
    scores, best, predictions, importance, searches, models = [], [], [], [], [], {}
    for target in TARGETS:
        print(target)
        progress = ProgressBar(len(groups))
        display(progress)
        for i, (name, cols) in enumerate(groups.items(), 1):
            key = dict(group=name, target=target)
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("tree", DecisionTreeRegressor(random_state=config["seed"])),
            ])
            search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error",
                                  cv=folds, n_jobs=jobs, error_score="raise")
            search.fit(frame.loc[train, cols], frame.loc[train, target])
            model = search.best_estimator_
            models[target, name] = model
            cv = search.cv_results_
            for j, params in enumerate(cv["params"]):
                errors = {f"fold_{k+1}": -cv[f"split{k}_test_score"][j] for k in range(len(folds))}
                row = dict(**key, **params, **errors, cv_mae=-cv["mean_test_score"][j],
                           cv_std=cv["std_test_score"][j])
                searches.append(row)
                if j == search.best_index_:
                    best.append(row)

            actual = frame.loc[test, target]
            pred = model.predict(frame.loc[test, cols])
            scores.append(dict(**key, **metrics(actual, pred)))
            predictions.append(frame.loc[test, ["model_id", "dataset", "origin"]].assign(
                **key, actual=actual, predicted=pred, residual=actual-pred))
            features = model["imputer"].get_feature_names_out()
            importance.append(pd.DataFrame(dict(**key, feature=features,
                                                 importance=model["tree"].feature_importances_)))
            progress.progress = i

    tables = dict(split_manifest=manifest, cv_results=pd.DataFrame(searches),
                  best_parameters=pd.DataFrame(best), test_metrics=pd.DataFrame(scores),
                  predictions=pd.concat(predictions), feature_importance=pd.concat(importance))
    for label, table in tables.items():
        table.to_csv(out / f"{label}.csv", index=False)
    (out / "config.json").write_text(json.dumps(dict(**config, grid=grid, groups=groups,
                                                    targets=TARGETS), indent=2))
    return tables, models
