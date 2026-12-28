import runpy
from pathlib import Path
import pandas as pd
import numpy as np


def test_example():
    runpy.run_path(str(Path(__file__).with_name("example.py")))


def test_batch_independence():
    from stabilizer import PowerStabilizer

    X = pd.DataFrame({"x": np.geomspace(1, 500, 130)})
    m = PowerStabilizer(verbose=False).fit(X)
    np.testing.assert_allclose(m.transform(X.iloc[:8]), m.transform(X).iloc[:8])
