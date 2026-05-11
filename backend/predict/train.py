"""
train.py  –  Salary Predictor Model Training
Dataset: Stack Overflow Developer Survey (synthetic replica for portability)

Run:
    python manage.py train_model
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

# ─── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
META_PATH  = os.path.join(BASE_DIR, "model_meta.joblib")


# ─── Synthetic Dataset ────────────────────────────────────────
def generate_dataset(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic salary dataset based on Stack Overflow survey
    distributions. Replace with pd.read_csv('survey.csv') for real data.
    """
    rng = np.random.default_rng(seed)

    roles = {
        "Backend Developer":   110_000,
        "Frontend Developer":  95_000,
        "Full-Stack Developer":105_000,
        "Data Scientist":      120_000,
        "ML Engineer":         130_000,
        "DevOps Engineer":     115_000,
        "Mobile Developer":    100_000,
        "Engineering Manager": 150_000,
        "QA Engineer":         80_000,
        "Security Engineer":   125_000,
    }

    education_bonus = {
        "High School": -15_000,
        "Associate":   -5_000,
        "Bachelor's":   0,
        "Master's":    10_000,
        "PhD":         18_000,
    }

    country_factor = {
        "United States":  1.00,
        "United Kingdom": 0.72,
        "Canada":         0.78,
        "Germany":        0.68,
        "Australia":      0.80,
        "India":          0.22,
        "Brazil":         0.28,
        "Nigeria":        0.18,
        "France":         0.65,
        "Netherlands":    0.74,
    }

    company_bonus = {
        "Startup (1-50)":     -8_000,
        "Small (51-200)":      0,
        "Mid (201-1000)":      8_000,
        "Large (1001-5000)":  15_000,
        "Enterprise (5000+)": 22_000,
    }

    rows = []
    role_list    = list(roles.keys())
    edu_list     = list(education_bonus.keys())
    country_list = list(country_factor.keys())
    company_list = list(company_bonus.keys())

    for _ in range(n):
        role    = rng.choice(role_list)
        edu     = rng.choice(edu_list)
        country = rng.choice(country_list)
        company = rng.choice(company_list)
        yoe     = int(rng.integers(0, 26))  # 0-25 years
        remote  = rng.choice(["Remote", "Hybrid", "On-site"])
        langs   = int(rng.integers(1, 9))   # languages known

        base = roles[role]
        base += education_bonus[edu]
        base += company_bonus[company]
        base += yoe * 3_200          # ~$3.2k per year of experience
        base += langs * 900          # polyglot bonus
        if remote == "Remote":
            base += 5_000
        base *= country_factor[country]

        # Add noise (±15%)
        salary = int(base * rng.uniform(0.85, 1.15))
        salary = max(15_000, salary)

        rows.append({
            "role":              role,
            "education":         edu,
            "country":           country,
            "company_size":      company,
            "years_experience":  yoe,
            "remote_work":       remote,
            "languages_known":   langs,
            "salary":            salary,
        })

    return pd.DataFrame(rows)


# ─── Training ─────────────────────────────────────────────────
def train():
    print("⚙  Generating dataset…")
    df = generate_dataset()

    X = df.drop("salary", axis=1)
    y = df["salary"]

    categorical = ["role", "education", "country", "company_size", "remote_work"]
    numerical   = ["years_experience", "languages_known"]

    preprocessor = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", StandardScaler(), numerical),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.08,
            max_depth=5,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=42,
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🚀  Training Gradient Boosting model…")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)

    # Cross-val for robust R²
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")

    print(f"✅  MAE : ${mae:,.0f}")
    print(f"✅  R²  : {r2:.4f}")
    print(f"✅  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importance (GB gives feature_importances_ after encoding)
    enc     = pipeline.named_steps["preprocessor"]
    cat_features = enc.transformers_[0][1].get_feature_names_out(categorical).tolist()
    num_features = numerical
    all_features = cat_features + num_features

    importances = pipeline.named_steps["model"].feature_importances_
    top_raw = sorted(zip(all_features, importances), key=lambda x: -x[1])[:12]

    # Collapse one-hot back to original feature names
    collapsed = {}
    for fname, imp in top_raw:
        orig = fname.split("_")[0] if any(fname.startswith(c) for c in categorical) else fname
        collapsed[orig] = collapsed.get(orig, 0) + imp

    top_features = sorted(collapsed.items(), key=lambda x: -x[1])[:8]

    meta = {
        "mae":          round(mae),
        "r2":           round(r2, 4),
        "cv_r2_mean":   round(cv_scores.mean(), 4),
        "cv_r2_std":    round(cv_scores.std(), 4),
        "train_samples": len(X_train),
        "test_samples":  len(X_test),
        "feature_importance": [{"feature": f, "importance": round(v, 4)} for f, v in top_features],
        "options": {
            "roles":       list({r["role"] for r in df.to_dict("records")}),
            "educations":  ["High School", "Associate", "Bachelor's", "Master's", "PhD"],
            "countries":   sorted(df["country"].unique().tolist()),
            "company_sizes": ["Startup (1-50)", "Small (51-200)", "Mid (201-1000)", "Large (1001-5000)", "Enterprise (5000+)"],
            "remote_options": ["Remote", "Hybrid", "On-site"],
        },
    }

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(meta, META_PATH)
    print(f"💾  Model saved → {MODEL_PATH}")
    return pipeline, meta


if __name__ == "__main__":
    train()