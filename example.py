import numpy as np
import pandas as pd
from stabilizer import PowerStabilizer

X = pd.DataFrame(
    {"amount": np.geomspace(1, 1000, 100), "change": np.linspace(-5, 9, 100)}
)
model = PowerStabilizer(negative_cols={"change": True}, verbose=False)
out = model.fit_transform(X)
assert out.shape == X.shape and np.isfinite(out.to_numpy()).all()
assert not np.allclose(out.amount, X.amount)
print(pd.concat([X.skew(), out.skew()], axis=1, keys=["before", "after"]))
