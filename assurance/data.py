"""The three breast-lesion datasets used in the assurance study (1 = malignant)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from wdbc.data import DEFAULT_DATA_DIR, Dataset, load_original, load_wdbc

MAMMO_COLUMNS = ["birads", "age", "shape", "margin", "density", "malignant"]
DATASETS = ("wdbc", "original", "mammographic")


def mammographic_frame(data_dir: str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, "mammographic_keel.csv"), header=None, names=MAMMO_COLUMNS,
                       skipinitialspace=True)


def load_mammographic(data_dir: str = DEFAULT_DATA_DIR) -> Dataset:
    """KEEL complete cases. BI-RADS is excluded: it is the reader's assessment, not a predictor."""
    f = mammographic_frame(data_dir)
    cols = MAMMO_COLUMNS[1:5]
    return Dataset("mammographic", f[cols].to_numpy(float), f["malignant"].to_numpy(int), cols)


def get(name: str) -> Dataset:
    return {"wdbc": load_wdbc, "original": load_original, "mammographic": load_mammographic,
            "cbis-mass": lambda: load_cbis("mass"), "cbis-calc": lambda: load_cbis("calc")}[name]()


# ---------------------------------------------------------------- CBIS-DDSM case tables (reader descriptors, no images)
SHAPE = {"ROUND": 1, "OVAL": 2, "LOBULATED": 3, "IRREGULAR": 4, "ARCHITECTURAL_DISTORTION": 4}
MARGIN = {"CIRCUMSCRIBED": 1, "MICROLOBULATED": 2, "OBSCURED": 3, "ILL_DEFINED": 4, "SPICULATED": 5}
CBIS = ("cbis-mass", "cbis-calc")


def _worst(value, table):
    v = [table[p] for p in str(value).split("-") if p in table]
    return max(v) if v else np.nan


def cbis_views(kind: str, data_dir: str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """One row per view. kind: 'mass' or 'calc'."""
    f = pd.read_csv(os.path.join(data_dir, "cbis_ddsm", f"{kind}.csv"))
    f["lesion"] = f.patient_id + "_" + f.left_or_right_breast + "_" + f.abnormality_id.astype(str)
    f["y"] = (f.pathology == "MALIGNANT").astype(int)
    f["birads"] = f.assessment.where(f.assessment > 0)                 # 0 = assessment incomplete
    f["density"] = f.breast_density.where(f.breast_density > 0)
    if kind == "mass":
        f["shape"] = [_worst(v, SHAPE) for v in f.mass_shape]; f["margin"] = [_worst(v, MARGIN) for v in f.mass_margins]
    else:
        fix = lambda s: str(s).replace("LUCENT_CENTERED", "LUCENT_CENTER")
        for col in ("calc_type", "calc_distribution"):
            parts = [set() if pd.isna(v) else set(fix(v).split("-")) for v in f[col]]
            for p in sorted(set().union(*parts)):
                f[f"{col}:{p}"] = [float(p in s) if s else np.nan for s in parts]
    return f


def load_cbis(kind: str, columns=None, data_dir: str = DEFAULT_DATA_DIR) -> Dataset:
    """One row per lesion; with two views the more suspicious (larger) value is kept. Groups are patients."""
    f = cbis_views(kind, data_dir)
    if columns is None:
        columns = (["shape", "margin"] if kind == "mass" else [c for c in f if ":" in c]) + ["density", "subtlety"]
    g = f.groupby("lesion", sort=True)
    X = g[list(columns)].max(); y = g.y.max(); p = g.patient_id.first()
    return Dataset(f"cbis-{kind}", X.to_numpy(float), y.to_numpy(int), list(columns), p.to_numpy())


def load_mammographic_shared(birads: bool = False, data_dir: str = DEFAULT_DATA_DIR) -> Dataset:
    """German mammographic masses with only the descriptors that CBIS-DDSM also has."""
    f = mammographic_frame(data_dir); cols = ["shape", "margin"] + (["birads"] if birads else [])
    return Dataset("mammographic-shared", f[cols].to_numpy(float), f["malignant"].to_numpy(int), cols)
