"""
Prepare the Phase 4 regression dataset.

The analysis builds on the Phase 2 practical assignment: the cleaned student
performance file (320 students, validated in Phase 2) is the starting point.
This script

1. copies the Phase 2 clean file into ``data/`` so the project is
   self-contained after the first run (provenance is printed),
2. restricts the data to students who completed the module (the outcome
   ``final_score`` only exists for them),
3. derives the binary classification target used in Meeting 13
   (``passed`` = final_score >= 50),
4. writes ``data/analysis_dataset.csv`` and ``data/feature_dictionary.csv``.

The feature dictionary records the ROLE of every column: outcome, feature,
or excluded — with the reason.  The component marks (assignment, midterm,
final exam, coursework) are deliberately excluded: ``final_score`` is a
fixed weighted sum of them, so using them as predictors would be *target
leakage* (see Meeting 13 in the notebook).

Run from the project root:
    python scripts/prepare_data.py
"""

from pathlib import Path
from shutil import copyfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PHASE2_CLEAN = ROOT.parent / "datapreparation" / "data" / "clean" / "student_performance_clean.csv"
LOCAL_CLEAN = DATA_DIR / "student_performance_clean.csv"
ANALYSIS_PATH = DATA_DIR / "analysis_dataset.csv"
DICTIONARY_PATH = DATA_DIR / "feature_dictionary.csv"

PASS_MARK = 50.0

# Columns that mechanically compose final_score (weights: 0.3 assignment +
# 0.2 midterm + 0.5 final_exam; coursework = 0.4 assignment + 0.6 midterm).
LEAKAGE_COLUMNS = [
    "assignment_score",
    "midterm_score",
    "final_exam_score",
    "coursework_score",
]

NUMERIC_FEATURES = [
    "attendance_rate",
    "study_hours_per_week",
    "previous_gpa",
    "library_visits_per_month",
    "age",
    "year_of_study",
]

CATEGORICAL_FEATURES = [
    "gender",
    "programme",
    "internet_access",
    "part_time_job",
]


def load_clean() -> pd.DataFrame:
    """Copy the Phase 2 clean file locally (first run) and load it."""
    if PHASE2_CLEAN.exists():
        copyfile(PHASE2_CLEAN, LOCAL_CLEAN)
        print(f"Copied Phase 2 clean dataset from {PHASE2_CLEAN}")
    elif LOCAL_CLEAN.exists():
        print(f"Using local copy {LOCAL_CLEAN}")
    else:
        raise FileNotFoundError(
            "No clean dataset found. Expected either\n"
            f"  {PHASE2_CLEAN}\n  {LOCAL_CLEAN}\n"
            "Re-run the Phase 2 pipeline (../datapreparation/scripts/run_all.sh) "
            "or place student_performance_clean.csv in data/."
        )
    df = pd.read_csv(LOCAL_CLEAN)
    print(f"Loaded {len(df)} student records, {df.shape[1]} columns")
    return df


def build_analysis_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to completers and derive the classification target."""
    analysis = df[df["course_completed"].eq("Yes")].copy()
    n_withdrawn = len(df) - len(analysis)

    if analysis["final_score"].isna().any():
        raise ValueError("final_score missing for some completers — data contract broken")

    analysis["passed"] = (analysis["final_score"] >= PASS_MARK).astype(int)

    keep = (
        ["student_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + LEAKAGE_COLUMNS
        + ["final_score", "final_grade", "passed"]
    )
    analysis = analysis[keep].sort_values("student_id").reset_index(drop=True)

    print(
        f"Analysis dataset: {len(analysis)} completers "
        f"({n_withdrawn} withdrawals excluded — they have no final_score; "
        "see the withdrawal-bias discussion in the report)"
    )
    return analysis


def build_dictionary() -> pd.DataFrame:
    rows = [
        ("student_id", "identifier", "excluded", "record identifier, carries no information"),
        ("final_score", "outcome", "target (regression)",
         "weighted module mark = 0.3*assignment + 0.2*midterm + 0.5*final_exam"),
        ("passed", "outcome", "target (classification)",
         "derived: final_score >= 50"),
        ("final_grade", "outcome", "excluded", "letter-grade recoding of final_score"),
    ]
    for column in NUMERIC_FEATURES:
        rows.append((column, "numeric feature", "included", "pre-registered predictor"))
    for column in CATEGORICAL_FEATURES:
        rows.append((column, "categorical feature", "included",
                     "pre-registered predictor (dummy-coded in the model)"))
    for column in LEAKAGE_COLUMNS:
        rows.append((column, "score component", "excluded — leakage",
                     "mechanical component of final_score; used only in the "
                     "leakage demonstration (Meeting 13)"))
    rows += [
        ("course_completed", "status", "excluded", "used to define the analysis subset"),
        ("enrolment_date", "date", "excluded", "not an exposure of interest; partly missing"),
    ]
    return pd.DataFrame(rows, columns=["column", "type", "role", "reason"])


def main() -> None:
    clean = load_clean()
    analysis = build_analysis_dataset(clean)
    dictionary = build_dictionary()

    analysis.to_csv(ANALYSIS_PATH, index=False)
    dictionary.to_csv(DICTIONARY_PATH, index=False)

    print(f"\nWrote {ANALYSIS_PATH.relative_to(ROOT)} ({len(analysis)} rows)")
    print(f"Wrote {DICTIONARY_PATH.relative_to(ROOT)} ({len(dictionary)} rows)")
    print(
        f"Outcome: mean {analysis['final_score'].mean():.1f}, "
        f"SD {analysis['final_score'].std(ddof=1):.1f}, "
        f"pass rate {analysis['passed'].mean() * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
