# PowerStabilizer

Estimate power transformations for skewed numeric features and reuse fitted parameters on new data.

## How to use it

The transformer supports Box–Cox and Yeo–Johnson transformations. Mark signed inputs in negative_cols and inspect the learned transformation before applying it to data with a different domain.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment. All inputs are synthetic.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

The example compares skewness before and after transformation on positive and signed features. A second check verifies that a fitted transform gives consistent values for a subset of rows.

[Implementation](stabilizer.py) · [Example](example.py) · [Tests](test_transformer.py)

## Using distfit

[Optional integration example](distfit_example.py) fits candidate distributions on the training rows, passes their names to PowerStabilizer and transforms held-out rows. This standalone example was added for the portfolio. The original pipeline passed no name mapping.

```sh
python -m pip install distfit==2.0.4
python distfit_example.py
```

If OutlierScaler has already been fitted on the training data, reuse its fitted names without fitting distributions twice.

```python
names = {col: info["distribution"] for col, info in scaler.fitted_columns.items()}
stabilizer = PowerStabilizer(distribution_names=names, verbose=False).fit(train)
result = stabilizer.transform(holdout)
```

A recognized distribution selects a dedicated method. For an unknown or missing name, the transformer uses Box–Cox on positive inputs and falls back to Yeo–Johnson for nonpositive values or a failed Box–Cox fit.

## Scope

Standalone research code adapted from a larger Python workflow. The tests cover the cases above. The implementation retains the original Polish technical notes.

Arkadiusz Pajda · BSD-3-Clause
