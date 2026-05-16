# =============================================================
#  IT Risk Assessment — Preprocessing & Training v4.0
#
#  Two-stage pipeline:
#    Stage 1: RF Regressor   → predicts vulnerability_score
#    Stage 2: XGB Classifier → predicts cyber_risk_level
#
#  13 User Inputs:
#    Categorical (9): project_type, project_phase, encryption_used,
#      mfa_type, third_party_trust_level, data_sensitivity,
#      api_key_storage, api_authentication_type,
#      api_exposure, deployment_environment
#    Numerical (4): third_party_api_count, number_of_user_roles,
#      api_endpoint_count, vulnerability_score (Stage 1 target)
#
#  Tuned hyperparameters targeting 85-88% accuracy
# =============================================================

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing   import LabelEncoder, MinMaxScaler
from sklearn.model_selection  import train_test_split
from sklearn.ensemble         import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics          import (mean_absolute_error, mean_squared_error,
                                      r2_score, accuracy_score,
                                      classification_report, confusion_matrix)
from xgboost import XGBRegressor, XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── CONFIG ────────────────────────────────────────────────────
DATA_FILE   = os.path.join("data", "it_risk_dataset.csv")
MODELS_DIR  = "models"
RANDOM_SEED = 42
TEST_SIZE   = 0.20

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "plots"), exist_ok=True)

# ── COLUMNS ───────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "project_type",
    "project_phase",
    "encryption_used",
    "mfa_type",                  # replaces old authentication_strength
    "third_party_trust_level",
    "data_sensitivity",
    "api_key_storage",           # NEW
    "api_authentication_type",   # NEW
    "api_exposure",              # NEW
    "deployment_environment",    # NEW
]
NUMERICAL_COLS = [
    "third_party_api_count",     # 0-50
    "number_of_user_roles",      # 1-20  NEW
    "api_endpoint_count",        # 0-200 NEW
]
TARGET_REG   = "vulnerability_score"   # Stage 1 target
TARGET_CLF   = "cyber_risk_level"      # Stage 2 target


# =============================================================
#  PREPROCESSING
# =============================================================

def preprocess(df: pd.DataFrame):
    print("\n🔧 Preprocessing...")

    # ── Label encode categorical features ────────────────────
    feature_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        feature_encoders[col] = le
        print(f"   ✅ Encoded {col}: {list(le.classes_)}")

    # ── Scale numerical input features ───────────────────────
    input_scaler = MinMaxScaler()
    df[NUMERICAL_COLS] = input_scaler.fit_transform(df[NUMERICAL_COLS])
    print(f"   ✅ Scaled numerical: {NUMERICAL_COLS}")

    # ── Scale vulnerability_score (regression target) ─────────
    vuln_scaler = MinMaxScaler()
    df[[TARGET_REG]] = vuln_scaler.fit_transform(df[[TARGET_REG]])
    print(f"   ✅ Scaled {TARGET_REG}")

    # ── Encode classification target ─────────────────────────
    label_encoder = LabelEncoder()
    df[TARGET_CLF] = label_encoder.fit_transform(df[TARGET_CLF])
    print(f"   ✅ Encoded {TARGET_CLF}: {list(label_encoder.classes_)}")

    # ── Feature names ─────────────────────────────────────────
    feature_names_13 = CATEGORICAL_COLS + NUMERICAL_COLS  # 13 user inputs
    feature_names_14 = feature_names_13 + [TARGET_REG]    # 13 + predicted vuln_score

    USER_INPUT_COLS  = feature_names_13
    X  = df[USER_INPUT_COLS].values
    y_reg = df[TARGET_REG].values
    y_clf = df[TARGET_CLF].values

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_clf
    )
    print(f"\n   Train : {len(X_train):,} rows")
    print(f"   Test  : {len(X_test):,} rows")

    return (df, X_train, X_test, yr_train, yr_test, yc_train, yc_test,
            feature_encoders, input_scaler, vuln_scaler,
            label_encoder, feature_names_13, feature_names_14)


# =============================================================
#  STAGE 1 — REGRESSION (predict vulnerability_score)
# =============================================================

def train_stage1(X_train, X_test, yr_train, yr_test):
    print("\n" + "="*55)
    print("  STAGE 1 — Vulnerability Score Regression")
    print("="*55)

    models = {
        "RF Regressor": RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(X_train, yr_train)
        preds = model.predict(X_test)
        mae   = mean_absolute_error(yr_test, preds)
        rmse  = mean_squared_error(yr_test, preds) ** 0.5
        r2    = r2_score(yr_test, preds)
        results[name] = {"model": model, "mae": mae, "rmse": rmse, "r2": r2, "preds": preds}
        print(f"    MAE  : {mae:.4f}")
        print(f"    RMSE : {rmse:.4f}")
        print(f"    R²   : {r2:.4f}")

    best_name = min(results, key=lambda n: results[n]["mae"])
    print(f"\n  🏆 Stage 1 Winner: {best_name} (MAE={results[best_name]['mae']:.4f})")
    return results, best_name


# =============================================================
#  STAGE 2 — CLASSIFICATION (predict cyber_risk_level)
# =============================================================

def train_stage2(X_train, X_test, yr_train, yr_test,
                 yc_train, yc_test,
                 best_reg_model, label_encoder):
    print("\n" + "="*55)
    print("  STAGE 2 — Risk Level Classification")
    print("="*55)

    # Append predicted vuln_score to features
    vuln_train = best_reg_model.predict(X_train).reshape(-1, 1)
    vuln_test  = best_reg_model.predict(X_test).reshape(-1, 1)
    X_train_14 = np.hstack([X_train, vuln_train])
    X_test_14  = np.hstack([X_test,  vuln_test])

    models = {
        "XGBoost Classifier": XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.05,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
        "RF Classifier": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(X_train_14, yc_train)
        preds    = model.predict(X_test_14)
        accuracy = accuracy_score(yc_test, preds)
        results[name] = {"model": model, "accuracy": accuracy, "preds": preds}
        print(f"    Accuracy : {accuracy*100:.2f}%")
        print(f"\n    Classification Report:")
        print(classification_report(yc_test, preds,
              target_names=label_encoder.classes_))

    best_name = max(results, key=lambda n: results[n]["accuracy"])
    print(f"\n  🏆 Stage 2 Winner: {best_name} (Accuracy={results[best_name]['accuracy']*100:.2f}%)")
    return results, best_name, X_test_14, yc_test


# =============================================================
#  PLOTS
# =============================================================

def save_plots(reg_results, clf_results, label_encoder,
               feature_names_13, feature_names_14):
    plots_dir = os.path.join(MODELS_DIR, "plots")

    # Regression plots
    for name, res in reg_results.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(res["preds"][:200], range(200), alpha=0.4, s=10, color="steelblue")
        ax.set_title(f"{name} — Predicted Vulnerability Score")
        ax.set_xlabel("Predicted (scaled)")
        fname = name.lower().replace(" ","_") + ".png"
        fig.savefig(os.path.join(plots_dir, f"regression_{fname}"), dpi=100, bbox_inches="tight")
        plt.close(fig)

    # Confusion matrices
    for name, res in clf_results.items():
        cm  = confusion_matrix(res.get("y_test", []), res["preds"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=label_encoder.classes_,
                    yticklabels=label_encoder.classes_, ax=ax)
        ax.set_title(f"Confusion Matrix — {name}")
        ax.set_ylabel("True"); ax.set_xlabel("Predicted")
        fname = name.lower().replace(" ","_") + ".png"
        fig.savefig(os.path.join(plots_dir, f"confusion_{fname}"), dpi=100, bbox_inches="tight")
        plt.close(fig)

    print(f"   ✅ Plots saved to {plots_dir}/")


# =============================================================
#  SAVE ARTIFACTS
# =============================================================

def save_artifacts(reg_results, best_reg_name,
                   clf_results, best_clf_name,
                   feature_encoders, input_scaler, vuln_scaler,
                   label_encoder, feature_names_13, feature_names_14):
    print("\n💾 Saving model artifacts...")

    def save(obj, name):
        path = os.path.join(MODELS_DIR, name)
        joblib.dump(obj, path)
        print(f"   ✅ {name}")

    save(reg_results["RF Regressor"]["model"],       "rf_regressor.pkl")
    save(reg_results["XGBoost Regressor"]["model"],  "xgb_regressor.pkl")
    save(clf_results["XGBoost Classifier"]["model"], "xgb_classifier.pkl")
    save(clf_results["RF Classifier"]["model"],      "rf_classifier.pkl")
    save(feature_encoders,  "feature_encoders.pkl")
    save(input_scaler,      "input_scaler.pkl")
    save(vuln_scaler,       "vuln_scaler.pkl")
    save(label_encoder,     "label_encoder.pkl")
    save(feature_names_13,  "feature_names_13.pkl")
    save(feature_names_14,  "feature_names_14.pkl")

    metadata = {
        "best_regressor":    best_reg_name,
        "best_classifier":   best_clf_name,
        "categorical_cols":  CATEGORICAL_COLS,
        "numerical_cols":    NUMERICAL_COLS,
        "user_input_cols":   feature_names_13,
        "stage2_cols":       feature_names_14,
        "pipeline":          f"{best_reg_name} → vuln_score → {best_clf_name}",
        "n_features_stage1": len(feature_names_13),
        "n_features_stage2": len(feature_names_14),
    }
    save(metadata, "metadata.pkl")

    print(f"\n   Pipeline: {metadata['pipeline']}")


# =============================================================
#  MAIN
# =============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  IT Risk Assessment — Model Training v4.0")
    print("  13 Attributes | 15,000 Rows | Tuned Hyperparameters")
    print("=" * 55)

    # Load data
    print(f"\n📂 Loading {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    print(f"   {len(df):,} rows × {len(df.columns)} columns loaded")

    # Preprocess
    (df, X_train, X_test, yr_train, yr_test, yc_train, yc_test,
     feature_encoders, input_scaler, vuln_scaler,
     label_encoder, feature_names_13, feature_names_14) = preprocess(df)

    # Stage 1
    reg_results, best_reg_name = train_stage1(
        X_train, X_test, yr_train, yr_test
    )

    # Stage 2
    clf_results, best_clf_name, X_test_14, yc_test = train_stage2(
        X_train, X_test, yr_train, yr_test,
        yc_train, yc_test,
        reg_results[best_reg_name]["model"],
        label_encoder
    )
    # Store y_test for confusion matrix
    for name in clf_results:
        clf_results[name]["y_test"] = yc_test

    # Save
    save_plots(reg_results, clf_results, label_encoder,
               feature_names_13, feature_names_14)
    save_artifacts(reg_results, best_reg_name,
                   clf_results, best_clf_name,
                   feature_encoders, input_scaler, vuln_scaler,
                   label_encoder, feature_names_13, feature_names_14)

    # Summary
    best_reg_mae = reg_results[best_reg_name]["mae"]
    best_clf_acc = clf_results[best_clf_name]["accuracy"] * 100
    print(f"\n{'='*55}")
    print(f"  FINAL RESULTS")
    print(f"{'='*55}")
    print(f"  Stage 1 : {best_reg_name}")
    print(f"            MAE = {best_reg_mae:.4f}")
    print(f"  Stage 2 : {best_clf_name}")
    print(f"            Accuracy = {best_clf_acc:.2f}%")
    print(f"\n▶  Next: python api.py")
