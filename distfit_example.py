"""Optional integration example. Estimate a distribution on training data only."""
import numpy as np
import pandas as pd
from distfit import distfit
from stabilizer import PowerStabilizer


def choose_distributions(train):
    names = {}
    for column in train:
        fit = distfit(distr=["norm", "lognorm", "laplace"], verbose=0)
        summary = fit.fit_transform(train[column].dropna())["summary"]
        names[column] = summary.loc[summary.score.idxmin(), "name"]
    return names


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    values = pd.DataFrame({"amount": rng.lognormal(2, 0.8, 2010)})
    train, holdout = values.iloc[:2000], values.iloc[2000:]
    names = choose_distributions(train)
    transformer = PowerStabilizer(distribution_names=names, verbose=False).fit(train)
    result = transformer.transform(holdout)
    print("Selected distribution", names)
    print("Transform", transformer.fitted_params_)
    assert names["amount"] == "lognorm"
    assert transformer.fitted_params_["amount"]["method"] == "lognorm"
    assert result.index.equals(holdout.index) and np.isfinite(result.to_numpy()).all()
