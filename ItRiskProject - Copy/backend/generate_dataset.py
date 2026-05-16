# =============================================================
#  IT Risk Assessment — Dataset Generation v4.0
#
#  13 Attributes:
#    Categorical (9):
#      project_type, project_phase, encryption_used,
#      mfa_type, third_party_trust_level, data_sensitivity,
#      api_key_storage, api_authentication_type,
#      api_exposure, deployment_environment
#    Numerical (4):
#      third_party_api_count (0-50)
#      number_of_user_roles  (1-20)
#      api_endpoint_count    (0-200)
#      vulnerability_score   (0-100) ← Stage 1 regression target
#  Target:
#    cyber_risk_level : Low / Medium / High ← Stage 2 classification target
# =============================================================

import requests
import pandas as pd
import numpy as np
import os
import time

NVD_API_KEY  = ""
TARGET_ROWS  = 15000
RESULTS_PAGE = 200
RANDOM_SEED  = 42
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_FILE  = os.path.join(OUTPUT_DIR, "it_risk_dataset.csv")

np.random.seed(RANDOM_SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Value lists ───────────────────────────────────────────────
PROJECT_TYPES = ["Web App","Mobile App","Desktop App","REST API",
                 "GraphQL API","Microservices","Data Pipeline","IoT & Embedded"]
PHASES        = ["Production","Staging","Testing","Development",
                 "Design","Planning","Maintenance"]
MFA_VALS      = ["No Authentication","Password Only","Password + OTP (SMS/Email)",
                 "Password + Authenticator App","Password + Hardware Key"]
TRUST_VALS    = ["Low","Medium","High"]
DS_VALS       = ["High","Medium","Low"]
AKS_VALS      = ["Hardcoded in Source Code","Config File (committed to git)",
                 "Environment Variables (.env)","Secret Manager (AWS / Vault)"]
AAT_VALS      = ["None","API Key Only","OAuth 2.0","JWT","mTLS"]
AEX_VALS      = ["Public (open internet)","Partner (known third parties)","Internal Only"]
DEP_VALS      = ["On-Premise","Public Cloud (AWS / Azure / GCP)",
                 "Private Cloud","Hybrid","Serverless","Edge"]


# =============================================================
#  NVD API
# =============================================================

def fetch_nvd_data(target: int) -> pd.DataFrame:
    print("\n📡 Fetching CVE data from NVD API...")
    headers     = {"apiKey": NVD_API_KEY} if NVD_API_KEY else {}
    delay       = 0.6 if NVD_API_KEY else 6.5
    collected   = []
    start_index = 0
    base_url    = "https://services.nvd.nist.gov/rest/json/cves/2.0"

    while len(collected) < target:
        try:
            resp = requests.get(base_url, headers=headers,
                params={"resultsPerPage": RESULTS_PAGE, "startIndex": start_index},
                timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  ⚠️  API error: {e} — switching to synthetic")
            return pd.DataFrame()

        vulns = data.get("vulnerabilities", [])
        if not vulns:
            break
        for item in vulns:
            r = extract_cvss(item.get("cve", {}).get("metrics", {}))
            if r:
                collected.append(r)
        start_index += RESULTS_PAGE
        print(f"  📥  {len(collected)}/{target}")
        time.sleep(delay)

    df = pd.DataFrame(collected[:target])
    print(f"  ✅  Fetched {len(df)} NVD records")
    return df


def extract_cvss(metrics: dict) -> dict:
    for v in ["cvssMetricV31","cvssMetricV30","cvssMetricV2"]:
        entries = metrics.get(v, [])
        if not entries:
            continue
        d = entries[0].get("cvssData", {})
        score = d.get("baseScore", 0)
        if not score:
            continue
        if v in ["cvssMetricV31","cvssMetricV30"]:
            return {"base_score": score,
                    "attack_vector": d.get("attackVector","NETWORK"),
                    "auth_required": d.get("privilegesRequired","NONE"),
                    "conf_impact":   d.get("confidentialityImpact","NONE"),
                    "integ_impact":  d.get("integrityImpact","NONE")}
        else:
            return {"base_score": score,
                    "attack_vector": d.get("accessVector","NETWORK"),
                    "auth_required": d.get("authentication","NONE"),
                    "conf_impact":   d.get("confidentialityImpact","NONE"),
                    "integ_impact":  d.get("integrityImpact","NONE")}
    return {}


def map_nvd_hints(df: pd.DataFrame) -> pd.DataFrame:
    def pt_from_av(av):
        if av == "NETWORK": return "Web App"
        elif av == "ADJACENT": return "REST API"
        else: return "Mobile App"

    def mfa_from_pr(pr):
        if pr == "NONE": return "No Authentication"
        elif pr == "LOW": return "Password Only"
        else: return "Password + OTP (SMS/Email)"

    def ds_from_impact(row):
        c = row.get("conf_impact","NONE")
        i = row.get("integ_impact","NONE")
        if c == "HIGH" and i == "HIGH": return "High"
        elif c in ["HIGH","MEDIUM"] or i in ["HIGH","MEDIUM"]: return "Medium"
        else: return "Low"

    df["_hint_pt"]  = df["attack_vector"].apply(pt_from_av)
    df["_hint_mfa"] = df["auth_required"].apply(mfa_from_pr)
    df["_hint_ds"]  = df.apply(ds_from_impact, axis=1)
    df["vulnerability_score"] = (df["base_score"] * 10).clip(0, 100).round(1)
    return df


# =============================================================
#  SYNTHETIC GENERATION
# =============================================================

# Probability weights per risk tier
WEIGHTS = {
    "high": {
        "enc":   [0.75, 0.25],
        "phase": [0.25, 0.20, 0.20, 0.15, 0.08, 0.07, 0.05],
        "trust": [0.55, 0.30, 0.15],
        "mfa":   [0.35, 0.35, 0.18, 0.09, 0.03],
        "ds":    [0.60, 0.28, 0.12],
        "aks":   [0.40, 0.35, 0.20, 0.05],
        "aat":   [0.30, 0.40, 0.10, 0.15, 0.05],
        "aex":   [0.55, 0.30, 0.15],
        "dep":   [0.35, 0.30, 0.15, 0.12, 0.05, 0.03],
    },
    "medium": {
        "enc":   [0.40, 0.60],
        "phase": [0.10, 0.15, 0.20, 0.25, 0.15, 0.10, 0.05],
        "trust": [0.30, 0.40, 0.30],
        "mfa":   [0.10, 0.25, 0.35, 0.22, 0.08],
        "ds":    [0.30, 0.45, 0.25],
        "aks":   [0.15, 0.30, 0.40, 0.15],
        "aat":   [0.10, 0.25, 0.30, 0.30, 0.05],
        "aex":   [0.30, 0.40, 0.30],
        "dep":   [0.15, 0.30, 0.20, 0.20, 0.10, 0.05],
    },
    "low": {
        "enc":   [0.10, 0.90],
        "phase": [0.05, 0.05, 0.15, 0.25, 0.20, 0.20, 0.10],
        "trust": [0.15, 0.35, 0.50],
        "mfa":   [0.02, 0.08, 0.25, 0.40, 0.25],
        "ds":    [0.15, 0.35, 0.50],
        "aks":   [0.05, 0.10, 0.45, 0.40],
        "aat":   [0.02, 0.08, 0.35, 0.40, 0.15],
        "aex":   [0.10, 0.25, 0.65],
        "dep":   [0.05, 0.25, 0.20, 0.15, 0.20, 0.15],
    },
}

TPC_RANGES   = {"high": (25, 50),  "medium": (8, 35),  "low": (0, 15)}
ROLES_RANGES = {"high": (1, 4),    "medium": (3, 10),  "low": (5, 20)}
EPC_RANGES   = {"high": (40, 200), "medium": (10, 80), "low": (1, 30)}
VS_RANGES    = {"high": (55, 100), "medium": (30, 70), "low": (0, 40)}


def get_tier(vs: float) -> str:
    if vs >= 65: return "high"
    elif vs >= 35: return "medium"
    else: return "low"


def build_row(t: str, vs: float, hints: dict = None) -> dict:
    w = WEIGHTS[t]
    hints = hints or {}

    enc   = np.random.choice(["No", "Yes"], p=w["enc"])
    phase = np.random.choice(PHASES,        p=w["phase"])
    trust = np.random.choice(TRUST_VALS,    p=w["trust"])
    mfa   = np.random.choice(MFA_VALS,      p=w["mfa"])
    ds    = np.random.choice(DS_VALS,       p=w["ds"])
    aks   = np.random.choice(AKS_VALS,      p=w["aks"])
    aat   = np.random.choice(AAT_VALS,      p=w["aat"])
    aex   = np.random.choice(AEX_VALS,      p=w["aex"])
    dep   = np.random.choice(DEP_VALS,      p=w["dep"])
    pt    = np.random.choice(PROJECT_TYPES)

    # Use NVD hints when available
    if hints.get("pt")  and np.random.random() < 0.60: pt  = hints["pt"]
    if hints.get("mfa") and np.random.random() < 0.55: mfa = hints["mfa"]
    if hints.get("ds")  and np.random.random() < 0.65: ds  = hints["ds"]

    tpc   = int(np.random.randint(*[TPC_RANGES[t][0],   TPC_RANGES[t][1]+1]))
    roles = int(np.random.randint(*[ROLES_RANGES[t][0], ROLES_RANGES[t][1]+1]))
    epc   = int(np.random.randint(*[EPC_RANGES[t][0],   EPC_RANGES[t][1]+1]))

    return {
        "project_type":            pt,
        "project_phase":           phase,
        "encryption_used":         enc,
        "mfa_type":                mfa,
        "third_party_api_count":   tpc,
        "third_party_trust_level": trust,
        "data_sensitivity":        ds,
        "api_key_storage":         aks,
        "api_authentication_type": aat,
        "api_exposure":            aex,
        "deployment_environment":  dep,
        "number_of_user_roles":    roles,
        "api_endpoint_count":      epc,
        "vulnerability_score":     vs,
    }


def generate_from_nvd(nvd_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in nvd_df.iterrows():
        vs   = row["vulnerability_score"]
        t    = get_tier(vs)
        hints = {"pt": row.get("_hint_pt"), "mfa": row.get("_hint_mfa"), "ds": row.get("_hint_ds")}
        rows.append(build_row(t, vs, hints))
    return pd.DataFrame(rows)


def generate_pure_synthetic(target: int) -> pd.DataFrame:
    print(f"\n🔧 Generating {target:,} synthetic rows...")
    tier_list = (["high"] * (target // 3) +
                 ["medium"] * (target // 3) +
                 ["low"] * (target - 2 * (target // 3)))
    np.random.shuffle(tier_list)
    rows = []
    for t in tier_list:
        vs = round(float(np.random.uniform(*VS_RANGES[t])), 1)
        rows.append(build_row(t, vs))
    print(f"  ✅  {len(rows):,} rows generated")
    return pd.DataFrame(rows)


# =============================================================
#  SCORING & LABELING
# =============================================================

def compute_risk_points(row) -> float:
    pts = row["vulnerability_score"] / 10.0

    # encryption
    if row["encryption_used"] == "No": pts += 2.5

    # mfa_type
    mfa_pts = {"No Authentication": 3.0, "Password Only": 2.5,
               "Password + OTP (SMS/Email)": 1.5,
               "Password + Authenticator App": 0.5, "Password + Hardware Key": 0.0}
    pts += mfa_pts.get(row["mfa_type"], 0)

    # third_party_api_count
    tpc = row["third_party_api_count"]
    if tpc > 30: pts += 2.0
    elif tpc > 10: pts += 1.0

    # third_party_trust_level
    trust_pts = {"Low": 2.0, "Medium": 1.0, "High": 0.0}
    pts += trust_pts.get(row["third_party_trust_level"], 0)

    # data_sensitivity
    ds_pts = {"High": 2.5, "Medium": 1.0, "Low": 0.0}
    pts += ds_pts.get(row["data_sensitivity"], 0)

    # api_key_storage
    aks_pts = {"Hardcoded in Source Code": 3.0,
               "Config File (committed to git)": 2.0,
               "Environment Variables (.env)": 0.5,
               "Secret Manager (AWS / Vault)": 0.0}
    pts += aks_pts.get(row["api_key_storage"], 0)

    # api_authentication_type
    aat_pts = {"None": 3.0, "API Key Only": 1.5,
               "OAuth 2.0": 0.0, "JWT": 0.0, "mTLS": 0.0}
    pts += aat_pts.get(row["api_authentication_type"], 0)

    # api_exposure
    aex_pts = {"Public (open internet)": 2.0,
               "Partner (known third parties)": 0.5,
               "Internal Only": 0.0}
    pts += aex_pts.get(row["api_exposure"], 0)

    # deployment_environment
    dep_pts = {"On-Premise": 2.0,
               "Public Cloud (AWS / Azure / GCP)": 1.0,
               "Private Cloud": 1.0, "Hybrid": 1.0,
               "Serverless": 0.0, "Edge": 0.0}
    pts += dep_pts.get(row["deployment_environment"], 0)

    # number_of_user_roles
    roles = row["number_of_user_roles"]
    if roles == 1: pts += 2.0
    elif roles <= 3: pts += 1.0

    # api_endpoint_count
    epc = row["api_endpoint_count"]
    if epc > 50: pts += 2.0
    elif epc > 10: pts += 1.0

    # project_phase
    phase_pts = {"Production": 2.0, "Staging": 1.5,
                 "Testing": 1.0, "Maintenance": 1.0,
                 "Development": 0.5, "Design": 0.0, "Planning": 0.0}
    pts += phase_pts.get(row["project_phase"], 0)

    return pts


def assign_label(pts: float) -> str:
    if pts >= 18.0: return "High"
    elif pts >= 11.0: return "Medium"
    else: return "Low"


# =============================================================
#  BUILD DATASET
# =============================================================

def build_dataset(target: int = TARGET_ROWS) -> pd.DataFrame:
    nvd_df = fetch_nvd_data(target)

    if len(nvd_df) >= target * 0.3:
        print("\n🔧 Mapping NVD hints...")
        nvd_df  = map_nvd_hints(nvd_df)
        base_df = generate_from_nvd(nvd_df)
    else:
        base_df = generate_pure_synthetic(target)

    # Top up if needed
    if len(base_df) < target:
        topup   = generate_pure_synthetic(target - len(base_df))
        base_df = pd.concat([base_df, topup], ignore_index=True)

    base_df = base_df.head(target).copy()

    print("\n📊 Assigning labels...")
    base_df["risk_points"]      = base_df.apply(compute_risk_points, axis=1)
    base_df["cyber_risk_level"] = base_df["risk_points"].apply(assign_label)

    # 12% label noise for model generalisation
    noise_mask = np.random.random(len(base_df)) < 0.12
    label_map  = {"Low":["Medium","High"], "Medium":["Low","High"], "High":["Low","Medium"]}
    base_df.loc[noise_mask, "cyber_risk_level"] = base_df.loc[noise_mask, "cyber_risk_level"].apply(
        lambda l: np.random.choice(label_map[l])
    )

    FINAL_COLS = [
        "project_type","project_phase","encryption_used","mfa_type",
        "third_party_api_count","third_party_trust_level","data_sensitivity",
        "api_key_storage","api_authentication_type","api_exposure",
        "deployment_environment","number_of_user_roles","api_endpoint_count",
        "vulnerability_score","cyber_risk_level",
    ]
    df   = base_df[FINAL_COLS].copy()
    dist = df["cyber_risk_level"].value_counts(normalize=True) * 100
    print("\n  Label distribution:")
    for label, pct in dist.items():
        print(f"    {label:<8}: {pct:.1f}%")
    return df


# =============================================================
#  MAIN
# =============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  IT Risk Dataset Generator v4.0")
    print(f"  Target rows : {TARGET_ROWS:,}")
    print(f"  Attributes  : 13 (9 categorical + 4 numerical)")
    print("=" * 60)

    df = build_dataset(TARGET_ROWS)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\n✅ Saved to {OUTPUT_FILE}")
    print(f"   Rows    : {len(df):,}")
    print(f"   Columns : {len(df.columns)}")
    print(f"\n▶  Next: python 02_preprocess_and_train.py")
