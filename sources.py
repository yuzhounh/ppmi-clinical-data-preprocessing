"""Select the baseline and annual clinical panel from the dated release."""

from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("PPMI_DATA_DIR", ROOT / "data/raw"))
PANEL = ROOT / "data/derived/workflow/panel.parquet"
WORK = ROOT / "data/derived/workflow"
OUT = ROOT / "results/workflow"
SHEET = "20260810"
CUTOFF = 2026 * 12 + 7
KEY = ["PATNO", "EVENT_ID"]
FIELDS = (
    KEY
    + (
        "COHORT visit_date age age_at_visit SEX EDUCYRS handed agediag ageonset duration_yrs "
        "BMI gds ess stai_state PDTRTMNT LEDD moca updrs2_score cogstate scopa"
    ).split()
)
VITAL = "clinical_20261116/Raw Tables/"
FORMS = "questionnaires_20261022/"
SOURCES = dict(
    vital=VITAL + "Vital_Signs_16Nov2026.csv",
    part2=VITAL + "MDS_UPDRS_Part_II__Patient_Questionnaire_16Nov2026.csv",
    part3=VITAL + "MDS-UPDRS_Part_III_16Nov2026.csv",
    scopa=VITAL + "SCOPA-AUT_16Nov2026.csv",
    mood=FORMS + "Geriatric_Depression_Scale__Short_Version__21Oct2026.csv",
    sleep=FORMS + "Epworth_Sleepiness_Scale_21Oct2026.csv",
    anxiety=FORMS + "State-Trait_Anxiety_Inventory_for_Adults_21Oct2026.csv",
    cog="clinical_20260929/Cognitive_Categorization_29Sep2026.csv",
    moca="clinical_20260929/Montreal_Cognitive_Assessment__MoCA__29Sep2026.csv",
)
PLAN = {
    "BL": 0,
    "V04": 12,
    "V06": 24,
    "V08": 36,
    "V10": 48,
    "V12": 60,
    **{f"V{i}": (i - 7) * 12 for i in range(13, 24)},
}


def month(s):
    a = pd.to_datetime(s, format="%m/%Y", errors="coerce")
    a = a.fillna(pd.to_datetime(s, format="ISO8601", errors="coerce"))
    return a.dt.year * 12 + a.dt.month


def save(name, obj):
    OUT.mkdir(exist_ok=True, parents=True)

    def scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=scalar) + "\n",
        encoding="utf8",
    )


def form(name):
    data = pd.read_csv(RAW / SOURCES[name], dtype={"PATNO": str}, low_memory=False)
    data["fm"] = month(data.INFODT)
    return data


def panel():
    return pd.read_parquet(PANEL)


def extract():
    WORK.mkdir(exist_ok=True, parents=True)
    path = RAW / "curated" / f"PPMI_Curated_Data_Cut_Public_{SHEET}.xlsx"
    x = pd.read_excel(path, sheet_name=SHEET, usecols=FIELDS, dtype={"PATNO": str})
    x = x[pd.to_numeric(x.COHORT, errors="coerce").isin([1, 4])].copy()
    x["cm"] = month(x.visit_date)
    for col in set(FIELDS) - {*KEY, "visit_date"}:
        x[col] = pd.to_numeric(x[col].replace(".", np.nan), errors="raise").astype(float)
    assert not x.duplicated(KEY).any() and not x.cm.isna().any()
    print(x.groupby(["COHORT", "EVENT_ID"], observed=True).size().unstack().to_string())
    x["plan"] = x.EVENT_ID.map(PLAN)
    x = x[x.plan.notna() & (x.cm <= CUTOFF)].copy()
    anchor = x[x.EVENT_ID.eq("BL")].set_index("PATNO").cm
    x["blm"] = x.PATNO.map(anchor)
    print("rows missing BL", x.blm.isna().sum())
    x = x[x.blm.notna()].copy()
    x["gap"] = x.cm - x.blm
    x.drop(columns="visit_date").sort_values(KEY).reset_index(drop=True).to_parquet(
        PANEL, index=False
    )
    print(x.groupby("COHORT").PATNO.nunique().to_dict())


if __name__ == "__main__":
    extract()
