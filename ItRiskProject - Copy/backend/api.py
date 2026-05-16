from typing import Dict
# =============================================================
#  IT Risk Assessment — FastAPI Backend (Two-Stage Pipeline)
#
#  User gives 7 inputs:
#    Stage 1: RF Regressor   → predicts vulnerability_score
#    Stage 2: XGB Classifier → predicts cyber_risk_level
#
#  Endpoints:
#    GET  /health   — health check
#    POST /predict  — full risk assessment
#    POST /scenario — re-run with modified inputs
#    GET  /options  — dropdown values for frontend
# =============================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import joblib
import os
import sys
import traceback

# ── Always resolve paths relative to THIS file's location ────
# This means api.py works correctly regardless of which folder
# the terminal is in when you run it.
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Add backend folder to Python path so imports always work
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xai_explainer import load_artifacts, full_explanation
from rule_engine   import run_rule_engine

API_VERSION = "2.0.0"

# =============================================================
#  APP SETUP
# =============================================================

app = FastAPI(
    title       = "IT Project Cyber Risk Assessment API",
    description = (
        "Two-stage AI pipeline: "
        "Stage 1 predicts vulnerability_score from 7 project attributes, "
        "Stage 2 predicts cyber_risk_level using all 8 features."
    ),
    version = API_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# =============================================================
#  LOAD ARTIFACTS AT STARTUP
# =============================================================

artifacts = {}

@app.on_event("startup")
def load_models():
    global artifacts
    print("\nLoading model artifacts at startup...")
    try:
        artifacts = load_artifacts()
        meta      = artifacts["metadata"]
        print(f"   [OK] Models loaded successfully")
        print(f"   Best Regressor  : {meta['best_regressor']}")
        print(f"   Best Classifier : {meta['best_classifier']}")
        print(f"   Pipeline        : {meta['pipeline']}")
    except Exception as e:
        print(f"   [ERROR] Failed to load models: {e}")
        print("   Make sure you ran 02_preprocess_and_train.py first.")


# =============================================================
#  INPUT SCHEMA — 7 user inputs only
#  vulnerability_score is NOT included — it is predicted
# =============================================================

class RiskInput(BaseModel):
    project_type: str = Field(
        ..., example="Web App",
        description="Type of IT project"
    )
    project_phase: str = Field(
        ..., example="Development",
        description="Current SDLC phase"
    )
    encryption_used: str = Field(
        ..., example="No",
        description="Whether encryption is enabled: Yes / No"
    )
    mfa_type: str = Field(
        ..., example="Password Only",
        description="Authentication type used"
    )
    third_party_api_count: int = Field(
        ..., ge=0, le=50, example=10,
        description="Number of third-party API integrations (0-50)"
    )
    third_party_trust_level: str = Field(
        ..., example="Medium",
        description="Trust level of third-party providers: Low / Medium / High"
    )
    data_sensitivity: str = Field(
        ..., example="High",
        description="Data sensitivity: Low / Medium / High"
    )
    api_key_storage: str = Field(
        ..., example="Environment Variables (.env)",
        description="How API keys and secrets are stored"
    )
    api_authentication_type: str = Field(
        ..., example="OAuth 2.0",
        description="Authentication mechanism used for the project API"
    )
    api_exposure: str = Field(
        ..., example="Internal Only",
        description="Who can access the project API"
    )
    deployment_environment: str = Field(
        ..., example="Public Cloud (AWS / Azure / GCP)",
        description="Where the project is deployed"
    )
    number_of_user_roles: int = Field(
        ..., ge=1, le=20, example=3,
        description="Number of distinct user roles (1-20)"
    )
    api_endpoint_count: int = Field(
        ..., ge=0, le=200, example=15,
        description="Number of API endpoints exposed (0-200)"
    )

    @field_validator("project_type")
    @classmethod
    def validate_project_type(cls, v):
        valid = ["Web App", "Mobile App", "Desktop App", "REST API",
                 "GraphQL API", "Microservices", "Data Pipeline", "IoT & Embedded"]
        if v not in valid:
            raise ValueError(f"project_type must be one of {valid}")
        return v

    @field_validator("project_phase")
    @classmethod
    def validate_project_phase(cls, v):
        valid = ["Planning", "Design", "Development", "Testing",
                 "Staging", "Production", "Maintenance"]
        if v not in valid:
            raise ValueError(f"project_phase must be one of {valid}")
        return v

    @field_validator("encryption_used")
    @classmethod
    def validate_encryption(cls, v):
        valid = ["Yes", "No"]
        if v not in valid:
            raise ValueError(f"encryption_used must be one of {valid}")
        return v

    @field_validator("mfa_type")
    @classmethod
    def validate_mfa(cls, v):
        valid = ["No Authentication", "Password Only", "Password + OTP (SMS/Email)",
                 "Password + Authenticator App", "Password + Hardware Key"]
        if v not in valid:
            raise ValueError(f"mfa_type must be one of {valid}")
        return v

    @field_validator("third_party_trust_level")
    @classmethod
    def validate_trust(cls, v):
        valid = ["Low", "Medium", "High"]
        if v not in valid:
            raise ValueError(f"third_party_trust_level must be one of {valid}")
        return v

    @field_validator("data_sensitivity")
    @classmethod
    def validate_sensitivity(cls, v):
        valid = ["Low", "Medium", "High"]
        if v not in valid:
            raise ValueError(f"data_sensitivity must be one of {valid}")
        return v

    @field_validator("api_key_storage")
    @classmethod
    def validate_api_key_storage(cls, v):
        valid = ["Hardcoded in Source Code", "Config File (committed to git)",
                 "Environment Variables (.env)", "Secret Manager (AWS / Vault)"]
        if v not in valid:
            raise ValueError(f"api_key_storage must be one of {valid}")
        return v

    @field_validator("api_authentication_type")
    @classmethod
    def validate_api_auth_type(cls, v):
        valid = ["None", "API Key Only", "OAuth 2.0", "JWT", "mTLS"]
        if v not in valid:
            raise ValueError(f"api_authentication_type must be one of {valid}")
        return v

    @field_validator("api_exposure")
    @classmethod
    def validate_api_exposure(cls, v):
        valid = ["Public (open internet)", "Partner (known third parties)", "Internal Only"]
        if v not in valid:
            raise ValueError(f"api_exposure must be one of {valid}")
        return v

    @field_validator("deployment_environment")
    @classmethod
    def validate_deployment_env(cls, v):
        valid = ["On-Premise", "Public Cloud (AWS / Azure / GCP)",
                 "Private Cloud", "Hybrid", "Serverless", "Edge"]
        if v not in valid:
            raise ValueError(f"deployment_environment must be one of {valid}")
        return v


# =============================================================
#  HELPER — build full response
# =============================================================

def build_response(user_input: dict) -> dict:
    """
    Runs the full two-stage pipeline for a given 7-field input.

    Flow:
      1. Stage 1: RF Regressor  → vulnerability_score
      2. Stage 2: XGB Classifier → cyber_risk_level
      3. SHAP Stage 1 + Stage 2
      4. NLG sentences
      5. Rule engine: recommendations + threats
    """
    if not artifacts:
        raise HTTPException(
            status_code = 503,
            detail      = "Models not loaded. Please restart the server."
        )

    # XAI: two-stage prediction + SHAP + NLG
    xai_result = full_explanation(user_input, artifacts)

    risk_level  = xai_result["prediction"]["risk_level"]
    risk_score  = xai_result["prediction"]["risk_score"]
    vuln_score  = xai_result["prediction"]["vulnerability_score"]

    # Rule engine needs vuln_score added to user_input
    input_with_vuln = {**user_input, "vulnerability_score": vuln_score}
    rule_result = run_rule_engine(input_with_vuln, risk_level)

    return {
        # ── Core predictions ──────────────────────────────────
        "risk_level":          risk_level,
        "risk_score":          risk_score,
        "vulnerability_score": vuln_score,      # predicted by Stage 1
        "probabilities":       xai_result["prediction"]["probabilities"],

        # ── SHAP — Stage 1 (vulnerability score drivers) ──────
        "shap_stage1": {
            "values":     xai_result["shap_stage1"].get("shap_values", {}),
            "base_value": xai_result["shap_stage1"].get("base_value", 0),
            "label":      "What drove the vulnerability score prediction",
        },

        # ── SHAP — Stage 2 (risk level drivers) ───────────────
        "shap_stage2": {
            "values":     xai_result["shap_stage2"].get("shap_values", {}),
            "base_value": xai_result["shap_stage2"].get("base_value", 0),
            "label":      "What drove the risk level classification",
        },

        # ── NLG explanation ───────────────────────────────────
        "explanation": {
            "summary":           xai_result["nlg"]["summary_sentence"],
            "vuln_sentence":     xai_result["nlg"]["vuln_sentence"],
            "feature_sentences": xai_result["nlg"]["feature_sentences"],
            "closing_advice":    xai_result["nlg"]["closing_advice"],
            "full_paragraph":    xai_result["nlg"]["full_paragraph"],
        },

        # ── Recommendations ───────────────────────────────────
        "recommendations": rule_result["recommendations"],

        # ── Threats ───────────────────────────────────────────
        "threats": rule_result["threats"],

        # ── Summary counts ────────────────────────────────────
        "summary": rule_result["summary"],

        # ── Echo back input ───────────────────────────────────
        "input": user_input,
    }


# =============================================================
#  ENDPOINTS
# =============================================================

@app.get("/")
def root():
    """Root endpoint — redirects to API documentation."""
    return {
        "message": "IT Risk Assessment API v2.0",
        "docs": "http://localhost:8000/docs",
        "redoc": "http://localhost:8000/redoc",
        "health": "http://localhost:8000/health",
    }


@app.get("/health")
def health_check():
    """Health check — confirms server and models are running."""
    model_loaded = bool(artifacts)
    meta         = artifacts.get("metadata", {}) if model_loaded else {}
    return {
        "status":          "ok" if model_loaded else "models_not_loaded",
        "api_version":     API_VERSION,
        "model_loaded":    model_loaded,
        "best_regressor":  meta.get("best_regressor",  "unknown"),
        "best_classifier": meta.get("best_classifier", "unknown"),
        "pipeline":        meta.get("pipeline",        "unknown"),
        "user_inputs":     meta.get("user_input_cols", []),
    }


@app.post("/predict")
def predict(input_data: RiskInput) -> dict:
    """
    Main endpoint — full two-stage risk assessment.

    Takes 7 project attributes, returns:
    - vulnerability_score  : predicted by RF Regressor (0-100)
    - risk_level           : predicted by XGB Classifier (Low/Med/High)
    - risk_score           : weighted probability score (0-100)
    - probabilities        : % chance of each risk level
    - shap_stage1          : SHAP values for vulnerability prediction
    - shap_stage2          : SHAP values for risk classification
    - explanation          : human-readable NLG sentences
    - recommendations      : prioritised fix actions
    - threats              : applicable cyber threats with MITRE IDs
    - summary              : counts of recommendations and threats
    """
    try:
        user_input = input_data.model_dump()
        return build_response(user_input)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/scenario")
def scenario(input_data: RiskInput) -> dict:
    """
    Scenario analysis — same as /predict.
    Frontend uses this to let the user tweak inputs and compare
    the new risk score against the original prediction.
    """
    try:
        user_input = input_data.model_dump()
        response   = build_response(user_input)
        response["is_scenario"] = True
        return response
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Scenario failed: {str(e)}")


@app.get("/options")
def get_options():
    """
    Returns all valid values for each input field.
    Frontend uses this to populate dropdowns and slider ranges.
    """
    return {
        "project_type":            ["Web App", "Mobile App", "Desktop App", "REST API", "GraphQL API", "Microservices", "Data Pipeline", "IoT & Embedded"],
        "project_phase":           ["Planning", "Design", "Development", "Testing", "Staging", "Production", "Maintenance"],
        "encryption_used":            ["Yes", "No"],
        "mfa_type":                   ["No Authentication", "Password Only",
                                       "Password + OTP (SMS/Email)",
                                       "Password + Authenticator App",
                                       "Password + Hardware Key"],
        "api_key_storage":            ["Hardcoded in Source Code",
                                       "Config File (committed to git)",
                                       "Environment Variables (.env)",
                                       "Secret Manager (AWS / Vault)"],
        "api_authentication_type":    ["None", "API Key Only",
                                       "OAuth 2.0", "JWT", "mTLS"],
        "api_exposure":               ["Public (open internet)",
                                       "Partner (known third parties)",
                                       "Internal Only"],
        "deployment_environment":     ["On-Premise",
                                       "Public Cloud (AWS / Azure / GCP)",
                                       "Private Cloud", "Hybrid",
                                       "Serverless", "Edge"],
        "third_party_api_count":   {"min": 0, "max": 50,  "type": "integer"},
        "number_of_user_roles":    {"min": 1, "max": 20,  "type": "integer"},
        "api_endpoint_count":      {"min": 0, "max": 200, "type": "integer"},
        "third_party_trust_level": ["Low", "Medium", "High"],
        "data_sensitivity":        ["Low", "Medium", "High"],
        "note": "vulnerability_score is predicted automatically — not required from user",
    }


# =============================================================
#  RUN
# =============================================================

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("  IT Risk Assessment API v2.0 - Two-Stage Pipeline")
    print("  URL  : http://localhost:8000")
    print("  Docs : http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
