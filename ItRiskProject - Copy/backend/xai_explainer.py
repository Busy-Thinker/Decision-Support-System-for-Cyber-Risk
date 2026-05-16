# =============================================================
#  IT Risk Assessment — XAI Explainer (Two-Stage Pipeline)
#
#  Stage 1: RF Regressor   → predicts vulnerability_score
#  Stage 2: XGB Classifier → predicts cyber_risk_level
#
#  Techniques: SHAP + NLG
#  Called by: api.py for every prediction request
# =============================================================

import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# Always resolve models path relative to this file's location
import os as _os
MODELS_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "models")


# =============================================================
#  LOAD ARTIFACTS
# =============================================================

def load_artifacts() -> dict:
    """Loads all saved model artifacts from /models/"""
    a = {}
    a["xgb_regressor"]    = joblib.load(os.path.join(MODELS_DIR, "xgb_regressor.pkl"))
    a["rf_regressor"]     = joblib.load(os.path.join(MODELS_DIR, "rf_regressor.pkl"))
    a["xgb_classifier"]   = joblib.load(os.path.join(MODELS_DIR, "xgb_classifier.pkl"))
    a["rf_classifier"]    = joblib.load(os.path.join(MODELS_DIR, "rf_classifier.pkl"))
    a["feature_encoders"] = joblib.load(os.path.join(MODELS_DIR, "feature_encoders.pkl"))
    a["input_scaler"]     = joblib.load(os.path.join(MODELS_DIR, "input_scaler.pkl"))
    a["vuln_scaler"]      = joblib.load(os.path.join(MODELS_DIR, "vuln_scaler.pkl"))
    a["label_encoder"]    = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    a["feature_names_13"] = joblib.load(os.path.join(MODELS_DIR, "feature_names_13.pkl"))
    a["feature_names_14"] = joblib.load(os.path.join(MODELS_DIR, "feature_names_14.pkl"))
    a["metadata"]         = joblib.load(os.path.join(MODELS_DIR, "metadata.pkl"))
    return a


# =============================================================
#  PREPROCESSING
# =============================================================

def preprocess_input(user_input: dict, artifacts: dict) -> np.ndarray:
    """
    Encodes and scales the 7 user inputs using the saved
    encoders and scaler from training — never re-fitted.
    """
    feature_encoders = artifacts["feature_encoders"]
    input_scaler     = artifacts["input_scaler"]
    feature_names_13 = artifacts["feature_names_13"]
    metadata         = artifacts["metadata"]
    categorical_cols = metadata["categorical_cols"]
    numerical_cols   = metadata["numerical_cols"]

    row = {}

    for col in categorical_cols:
        le  = feature_encoders[col]
        val = user_input[col]
        if val not in le.classes_:
            val = le.classes_[0]
        row[col] = le.transform([val])[0]

    num_vals   = np.array([[user_input[col] for col in numerical_cols]])
    num_scaled = input_scaler.transform(num_vals)[0]
    for i, col in enumerate(numerical_cols):
        row[col] = num_scaled[i]

    return np.array([row[f] for f in feature_names_13]).reshape(1, -1)


# =============================================================
#  TWO-STAGE PREDICTION
# =============================================================

def predict(user_input: dict, artifacts: dict) -> dict:
    """
    Stage 1: RF Regressor  → vulnerability_score (0-100)
    Stage 2: XGB Classifier → cyber_risk_level (Low/Med/High)
    """
    rf_reg        = artifacts["rf_regressor"]
    xgb_clf       = artifacts["xgb_classifier"]
    vuln_scaler   = artifacts["vuln_scaler"]
    label_encoder = artifacts["label_encoder"]

    X7           = preprocess_input(user_input, artifacts)
    vuln_scaled  = rf_reg.predict(X7)[0]
    vuln_actual  = float(np.clip(
        round(vuln_scaler.inverse_transform([[vuln_scaled]])[0][0], 1),
        0, 100
    ))

    X8         = np.hstack([X7, [[vuln_scaled]]])
    pred_idx   = int(xgb_clf.predict(X8)[0])
    risk_level = label_encoder.inverse_transform([pred_idx])[0]

    proba      = xgb_clf.predict_proba(X8)[0]
    proba_dict = {
        label: round(float(p) * 100, 1)
        for label, p in zip(label_encoder.classes_, proba)
    }

    weights    = {"Low": 0, "Medium": 50, "High": 100}
    risk_score = round(sum(weights[l] * (p / 100) for l, p in proba_dict.items()), 1)

    return {
        "risk_level":          risk_level,
        "risk_score":          risk_score,
        "vulnerability_score": vuln_actual,
        "probabilities":       proba_dict,
    }


# =============================================================
#  SHAP — Stage 1 (Regressor)
# =============================================================

def explain_shap_regressor(user_input: dict, artifacts: dict) -> dict:
    try:
        import shap
    except ImportError:
        return {"error": "shap not installed"}

    rf_reg        = artifacts["rf_regressor"]
    feature_names = artifacts["feature_names_13"]
    X7            = preprocess_input(user_input, artifacts)

    explainer = shap.TreeExplainer(rf_reg)
    shap_vals = explainer.shap_values(X7)

    if isinstance(shap_vals, list):
        sv = shap_vals[0][0]
    elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 2:
        sv = shap_vals[0]
    else:
        sv = shap_vals[0]

    ev       = explainer.expected_value
    base_val = float(ev[0]) if isinstance(ev, (list, np.ndarray)) else float(ev)

    shap_dict = dict(sorted(
        {feature_names[i]: round(float(sv[i]), 4) for i in range(len(feature_names))}.items(),
        key=lambda x: abs(x[1]), reverse=True
    ))

    return {"shap_values": shap_dict, "base_value": round(base_val, 4),
            "stage": "Stage 1 — Vulnerability Score"}


# =============================================================
#  SHAP — Stage 2 (Classifier)
# =============================================================

def explain_shap_classifier(user_input: dict, artifacts: dict,
                              vuln_scaled: float) -> dict:
    try:
        import shap
    except ImportError:
        return {"error": "shap not installed"}

    xgb_clf       = artifacts["xgb_classifier"]
    label_encoder = artifacts["label_encoder"]
    feature_names = artifacts["feature_names_14"]

    X7       = preprocess_input(user_input, artifacts)
    X8       = np.hstack([X7, [[vuln_scaled]]])
    pred_idx = int(xgb_clf.predict(X8)[0])

    explainer = shap.TreeExplainer(xgb_clf)
    shap_vals = explainer.shap_values(X8)

    if isinstance(shap_vals, list):
        class_shap = shap_vals[pred_idx][0]
    elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
        class_shap = shap_vals[0, :, pred_idx]
    else:
        class_shap = shap_vals[0]

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base_val = float(ev[pred_idx]) if pred_idx < len(ev) else float(ev[0])
    else:
        base_val = float(ev)

    shap_dict = dict(sorted(
        {feature_names[i]: round(float(class_shap[i]), 4)
         for i in range(len(feature_names))}.items(),
        key=lambda x: abs(x[1]), reverse=True
    ))

    return {"shap_values": shap_dict, "base_value": round(base_val, 4),
            "stage": "Stage 2 — Risk Classification"}


# =============================================================
#  NLG — FEATURE RISK MAP
#
#  Maps each actual input VALUE → correct template key.
#  This is the source of truth for sentence selection.
#
#  IMPORTANT: Sentences are chosen based on the ACTUAL VALUE
#  the user entered — NOT on the SHAP number.
#
#  Why? SHAP measures influence in THIS prediction, not danger.
#  Example: mfa_type="Password Only" with SHAP=0.0005 is still
#  risky — it must still say "Password Only is risky", not safe.
# =============================================================

FEATURE_RISK_MAP = {
    "encryption_used": {
        "No":        "high_risk",
        "Yes":       "low_risk",
    },
    "mfa_type": {
        "No Authentication":             "high_risk",
        "Password Only":                 "high_risk",
        "Password + OTP (SMS/Email)":    "medium_risk",
        "Password + Authenticator App":  "low_risk",
        "Password + Hardware Key":       "low_risk",
    },
    "third_party_trust_level": {
        "Low":       "high_risk",
        "Medium":    "medium_risk",
        "High":      "low_risk",
    },
    "data_sensitivity": {
        "High":      "high_risk",
        "Medium":    "medium_risk",
        "Low":       "low_risk",
    },
    "project_phase": {
        "Production":  "high_risk",
        "Staging":     "high_risk",
        "Testing":     "medium_risk",
        "Development": "medium_risk",
        "Maintenance": "medium_risk",
        "Design":      "low_risk",
        "Planning":    "low_risk",
    },
    "project_type": {
        "Web App":       "high_risk",
        "REST API":      "high_risk",
        "GraphQL API":   "high_risk",
        "Microservices": "medium_risk",
        "Mobile App":    "medium_risk",
        "Desktop App":   "low_risk",
        "Data Pipeline": "low_risk",
        "IoT & Embedded":"low_risk",
    },
    "api_key_storage": {
        "Hardcoded in Source Code":       "high_risk",
        "Config File (committed to git)": "high_risk",
        "Environment Variables (.env)":   "medium_risk",
        "Secret Manager (AWS / Vault)":   "low_risk",
    },
    "api_authentication_type": {
        "None":         "high_risk",
        "API Key Only": "high_risk",
        "OAuth 2.0":    "low_risk",
        "JWT":          "low_risk",
        "mTLS":         "low_risk",
    },
    "api_exposure": {
        "Public (open internet)":         "high_risk",
        "Partner (known third parties)":  "medium_risk",
        "Internal Only":                  "low_risk",
    },
    "deployment_environment": {
        "On-Premise":                       "high_risk",
        "Public Cloud (AWS / Azure / GCP)": "medium_risk",
        "Private Cloud":                    "medium_risk",
        "Hybrid":                           "medium_risk",
        "Serverless":                       "low_risk",
        "Edge":                             "low_risk",
    },
}


def _api_count_tier(count: int) -> str:
    if count > 30:    return "high_risk"
    elif count > 10:  return "medium_risk"
    else:             return "low_risk"


def _vuln_score_tier(score: float) -> str:
    if score >= 70:   return "high_risk"
    elif score >= 40: return "medium_risk"
    else:             return "low_risk"


def _user_roles_tier(roles: int) -> str:
    if roles <= 1:   return "high_risk"
    elif roles <= 4: return "medium_risk"
    else:            return "low_risk"


def _endpoint_count_tier(count: int) -> str:
    if count > 50:   return "high_risk"
    elif count > 10: return "medium_risk"
    else:            return "low_risk"


# =============================================================
#  NLG — SENTENCE TEMPLATES
#
#  Every feature has exactly 3 templates — high / medium / low.
#  Each template:
#    - Starts with the correct emoji (🔴 / 🟡 / 🟢)
#    - Mentions the specific feature value context
#    - Explains the business impact
# =============================================================

NLG_TEMPLATES = {

    "encryption_used": {
        "high_risk":
            "🔴 Encryption is NOT enabled — this is your biggest security gap and "
            "significantly increases the risk of data breach and interception.",
        "medium_risk":
            "🟡 Encryption is partially configured — ensure all data in transit "
            "and at rest is fully encrypted.",
        "low_risk":
            "🟢 Encryption is enabled, which is actively protecting your data "
            "in transit and at rest.",
    },

    "mfa_type": {
        "high_risk":
            "🔴 No Authentication or Password Only — your system is highly vulnerable "
            "to brute force, credential stuffing, and account takeover attacks.",
        "medium_risk":
            "🟡 OTP-based MFA provides some protection but SMS OTPs can be intercepted "
            "via SIM swapping — consider upgrading to an Authenticator App.",
        "low_risk":
            "🟢 Strong MFA (Authenticator App or Hardware Key) is in place — this "
            "significantly reduces the risk of unauthorised account access.",
    },

    "vulnerability_score": {
        "high_risk":
            "🔴 Your predicted vulnerability score is critically high — indicating "
            "likely unpatched or severe vulnerabilities that attackers actively exploit.",
        "medium_risk":
            "🟡 Your predicted vulnerability score is moderate — regular patching "
            "and a vulnerability scan are recommended to reduce exposure.",
        "low_risk":
            "🟢 Your predicted vulnerability score is low — your project appears "
            "well hardened with few known exploitable weaknesses.",
    },

    "third_party_api_count": {
        "high_risk":
            "🔴 A high number of third-party API integrations (>30) significantly "
            "expands your attack surface and increases supply chain risk.",
        "medium_risk":
            "🟡 A moderate number of third-party APIs (11–30) introduces some "
            "supply chain risk — each integration should be audited and monitored.",
        "low_risk":
            "🟢 Few third-party integrations (≤10) means a smaller, more "
            "manageable attack surface with reduced supply chain exposure.",
    },

    "number_of_user_roles": {
        "high_risk":
            "🔴 Only 1 user role means everyone has the same level of access — "
            "no least-privilege principle is enforced, making privilege abuse trivial.",
        "medium_risk":
            "🟡 A small number of user roles provides basic access separation "
            "but consider adding more granular roles to limit blast radius of a breach.",
        "low_risk":
            "🟢 Fine-grained user roles enforce least-privilege access — "
            "reducing the blast radius if any single account is compromised.",
    },

    "api_endpoint_count": {
        "high_risk":
            "🔴 A high number of API endpoints (>50) significantly expands your "
            "attack surface — each endpoint must be individually secured and monitored.",
        "medium_risk":
            "🟡 A moderate number of API endpoints (11–50) requires consistent "
            "authentication, rate limiting, and input validation across all routes.",
        "low_risk":
            "🟢 A small number of API endpoints (≤10) means a contained attack "
            "surface — easier to secure, monitor, and audit thoroughly.",
    },

    "deployment_environment": {
        "high_risk":
            "🔴 On-Premise deployment means YOUR team is responsible for ALL security — "
            "OS patching, firewall configuration, physical access, and network segmentation.",
        "medium_risk":
            "🟡 Cloud or Hybrid deployment — the provider secures the infrastructure "
            "but misconfigurations (open storage buckets, overly permissive IAM roles) "
            "are the leading cause of cloud security incidents.",
        "low_risk":
            "🟢 Serverless or Edge deployment significantly reduces your attack surface — "
            "the provider manages OS and infrastructure security, leaving only your "
            "application code and configuration to secure.",
    },

    "third_party_trust_level": {
        "high_risk":
            "🔴 Low trust in your third-party providers raises serious supply "
            "chain attack concerns — unvetted providers can introduce backdoors.",
        "medium_risk":
            "🟡 Medium trust in third-party providers suggests some vetting is "
            "done, but formal security certifications should be obtained.",
        "low_risk":
            "🟢 High trust third-party providers with strong security certifications "
            "considerably reduce your supply chain risk.",
    },

    "data_sensitivity": {
        "high_risk":
            "🔴 Your project handles highly sensitive data (PII / financial / health) "
            "— a breach would trigger regulatory penalties and severe reputational damage.",
        "medium_risk":
            "🟡 Moderately sensitive data is involved — adequate data classification, "
            "access controls, and encryption must be in place.",
        "low_risk":
            "🟢 Low sensitivity data reduces the potential impact of any security "
            "incident — continue applying baseline data protection controls.",
    },

    "project_phase": {
        "high_risk":
            "🔴 Your project is in Production or Staging — the highest-risk phase "
            "where unresolved security issues directly impact live users and systems.",
        "medium_risk":
            "🟡 Your project is in an active development or maintenance phase — "
            "conduct regular security reviews before moving to staging or production.",
        "low_risk":
            "🟢 Your project is in an early phase (Design or Planning) — the best "
            "time to establish strong security baselines before writing any code.",
    },

    "project_type": {
        "high_risk":
            "🔴 Web App / REST API / GraphQL API projects face the widest attack "
            "surface — SQL injection, XSS, CSRF, auth bypass, and DDoS threats. "
            "OWASP Top 10 controls are essential.",
        "medium_risk":
            "🟡 Microservices and Mobile Apps require careful inter-service auth, "
            "API gateway protection, and secure local storage respectively.",
        "low_risk":
            "🟢 Your project type has a more contained attack surface — continue "
            "applying secure coding practices and dependency scanning.",
    },
}


# =============================================================
#  NLG — GENERATE EXPLANATION
# =============================================================

def generate_nlg_explanation(user_input: dict,
                              shap_clf: dict,
                              prediction: dict) -> dict:
    """
    Converts prediction + SHAP values into human-readable explanation.

    Sentence selection logic:
      Categorical features → look up actual value in FEATURE_RISK_MAP
      third_party_api_count → _api_count_tier(actual integer value)
      vulnerability_score   → _vuln_score_tier(predicted float value)

    SHAP values are used only to ORDER the sentences (most
    influential first) — NOT to select which sentence to show.
    """
    risk_level  = prediction["risk_level"]
    risk_score  = prediction["risk_score"]
    vuln_score  = prediction["vulnerability_score"]
    shap_values = shap_clf.get("shap_values", {})

    # ── Vulnerability score sentence (Stage 1 result) ─────────
    vuln_tier     = _vuln_score_tier(vuln_score)
    vuln_sentence = NLG_TEMPLATES["vulnerability_score"][vuln_tier].replace(
        "Your predicted vulnerability score is",
        f"Your predicted vulnerability score is {vuln_score}/100 —"
    )
    # Clean up double "is"
    vuln_sentence = (
        f"🔴 Your predicted vulnerability score is {vuln_score}/100 — "
        f"indicating significant unpatched vulnerabilities."
        if vuln_tier == "high_risk" else
        f"🟡 Your predicted vulnerability score is {vuln_score}/100 — "
        f"some vulnerabilities present that need attention."
        if vuln_tier == "medium_risk" else
        f"🟢 Your predicted vulnerability score is {vuln_score}/100 — "
        f"your project appears relatively well hardened."
    )

    # ── Summary sentence ──────────────────────────────────────
    level_desc = {"High": "critically high", "Medium": "moderate", "Low": "low"}
    summary    = (
        f"Your project is assessed at {risk_level.upper()} cyber risk "
        f"with a score of {risk_score}/100. "
        f"The overall risk is {level_desc.get(risk_level, risk_level)}."
    )

    # ── Per-feature sentences ─────────────────────────────────
    feature_sentences = []
    for feature, shap_val in shap_values.items():
        template = NLG_TEMPLATES.get(feature)
        if not template:
            continue

        # ── Select correct template key ───────────────────────
        risk_map = FEATURE_RISK_MAP.get(feature)

        if risk_map:
            # Categorical: map actual value → template key
            actual_val   = user_input.get(feature, "")
            template_key = risk_map.get(actual_val)
            if not template_key:
                continue  # unknown value — skip

        elif feature == "third_party_api_count":
            template_key = _api_count_tier(
                int(user_input.get("third_party_api_count", 0))
            )
        elif feature == "number_of_user_roles":
            template_key = _user_roles_tier(
                int(user_input.get("number_of_user_roles", 1))
            )
        elif feature == "api_endpoint_count":
            template_key = _endpoint_count_tier(
                int(user_input.get("api_endpoint_count", 0))
            )

        elif feature == "vulnerability_score":
            # Numerical: map predicted score → template key
            template_key = _vuln_score_tier(vuln_score)

        else:
            continue  # unknown feature — skip

        sentence = template[template_key]

        feature_sentences.append({
            "feature":      feature,
            "value":        user_input.get(feature, vuln_score
                            if feature == "vulnerability_score" else ""),
            "sentence":     sentence,
            "shap_value":   shap_val,
            "impact":       "increases risk" if shap_val > 0 else "reduces risk",
            "risk_tier":    template_key,
        })

    # ── Closing advice ────────────────────────────────────────
    closing = {
        "High":   "Immediate action required — address the critical items above before proceeding.",
        "Medium": "Risk is manageable but should not be ignored. Work through the items above.",
        "Low":    "Good security posture. Continue monitoring and maintain your current controls.",
    }.get(risk_level, "")

    # ── Full paragraph ────────────────────────────────────────
    # Exclude vulnerability_score from feature loop to avoid
    # repeating what vuln_sentence already states
    non_vuln = [s["sentence"] for s in feature_sentences
                if s["feature"] != "vulnerability_score"]
    sentences_text = " ".join(non_vuln[:4])
    full_paragraph = f"{summary} {vuln_sentence} {sentences_text} {closing}".strip()

    return {
        "summary_sentence":  summary,
        "vuln_sentence":     vuln_sentence,
        "feature_sentences": feature_sentences,
        "closing_advice":    closing,
        "full_paragraph":    full_paragraph,
    }


# =============================================================
#  MASTER FUNCTION — called by api.py
# =============================================================

def full_explanation(user_input: dict, artifacts: dict) -> dict:
    """
    Runs the complete two-stage XAI pipeline.
    This is the single function called by the FastAPI endpoint.
    """
    print("\n🔍 Running two-stage XAI explanation...")

    pred_result = predict(user_input, artifacts)
    print(f"   Step 1/4 — Prediction: vuln={pred_result['vulnerability_score']} "
          f"risk={pred_result['risk_level']}")

    rf_reg      = artifacts["rf_regressor"]
    X7          = preprocess_input(user_input, artifacts)
    vuln_scaled = float(rf_reg.predict(X7)[0])

    print("   Step 2/4 — SHAP Stage 1 (vulnerability score)...")
    shap_s1 = explain_shap_regressor(user_input, artifacts)

    print("   Step 3/4 — SHAP Stage 2 (risk classification)...")
    shap_s2 = explain_shap_classifier(user_input, artifacts, vuln_scaled)

    print("   Step 4/4 — NLG sentence generation...")
    nlg_result = generate_nlg_explanation(user_input, shap_s2, pred_result)

    print(f"   ✅ Done — Risk: {pred_result['risk_level']} | "
          f"Score: {pred_result['risk_score']}/100 | "
          f"Vuln: {pred_result['vulnerability_score']}/100")

    return {
        "prediction":  pred_result,
        "shap_stage1": shap_s1,
        "shap_stage2": shap_s2,
        "nlg":         nlg_result,
    }


# =============================================================
#  TEST — run directly to verify all cases
# =============================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  XAI Explainer — Full Test Suite")
    print("=" * 65)

    print("\n📦 Loading artifacts...")
    try:
        artifacts = load_artifacts()
        print(f"   ✅ Loaded — "
              f"Best Regressor: {artifacts['metadata']['best_regressor']} | "
              f"Best Classifier: {artifacts['metadata']['best_classifier']}")
    except FileNotFoundError as e:
        print(f"   ❌ {e}\n   Run 02_preprocess_and_train.py first.")
        exit(1)

    test_cases = [
        ("HIGH RISK — worst case", {
            "project_type":            "Web App",
            "project_phase":           "Production",
            "encryption_used":         "No",
            "mfa_type":                "No Authentication",
            "third_party_api_count":   42,
            "third_party_trust_level": "Low",
            "data_sensitivity":        "High",
            "api_key_storage":         "Hardcoded in Source Code",
            "api_authentication_type": "None",
            "api_exposure":            "Public (open internet)",
            "deployment_environment":  "On-Premise",
            "number_of_user_roles":    1,
            "api_endpoint_count":      80,
        }),
        ("MEDIUM RISK — mixed signals", {
            "project_type":            "Microservices",
            "project_phase":           "Testing",
            "encryption_used":         "Yes",
            "mfa_type":                "Password + OTP (SMS/Email)",
            "third_party_api_count":   20,
            "third_party_trust_level": "Medium",
            "data_sensitivity":        "Medium",
            "api_key_storage":         "Environment Variables (.env)",
            "api_authentication_type": "OAuth 2.0",
            "api_exposure":            "Partner (known third parties)",
            "deployment_environment":  "Public Cloud (AWS / Azure / GCP)",
            "number_of_user_roles":    4,
            "api_endpoint_count":      25,
        }),
        ("LOW RISK — best case", {
            "project_type":            "Desktop App",
            "project_phase":           "Planning",
            "encryption_used":         "Yes",
            "mfa_type":                "Password + Hardware Key",
            "third_party_api_count":   3,
            "third_party_trust_level": "High",
            "data_sensitivity":        "Low",
            "api_key_storage":         "Secret Manager (AWS / Vault)",
            "api_authentication_type": "mTLS",
            "api_exposure":            "Internal Only",
            "deployment_environment":  "Serverless",
            "number_of_user_roles":    8,
            "api_endpoint_count":      5,
        }),
    ]

    for label, inp in test_cases:
        print(f"\n{'='*65}")
        print(f"  TEST: {label}")
        print(f"{'='*65}")

        result  = full_explanation(inp, artifacts)
        pred    = result["prediction"]
        nlg     = result["nlg"]

        print(f"\n  Vuln Score  : {pred['vulnerability_score']}/100")
        print(f"  Risk Level  : {pred['risk_level']}")
        print(f"  Risk Score  : {pred['risk_score']}/100")
        print(f"  Proba       : {pred['probabilities']}")

        print(f"\n  Sentences (all features):")
        for s in nlg["feature_sentences"]:
            tier_icon = {"high_risk":"🔴","medium_risk":"🟡","low_risk":"🟢"}.get(s["risk_tier"],"")
            print(f"    {tier_icon} [{s['feature']:<30}] {s['sentence'][:70]}...")

        print(f"\n  Summary : {nlg['summary_sentence']}")
        print(f"  Vuln    : {nlg['vuln_sentence']}")
        print(f"  Closing : {nlg['closing_advice']}")

    print(f"\n{'='*65}")
    print("  ✅ Test complete!")
    print("  ▶  Start API with: python api.py")
    print("="*65)
