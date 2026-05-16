# =============================================================
#  IT Risk Assessment — Step 3b: Rule Engine
#  Two components:
#    A) Recommendation Engine — fix actions per risk factor
#    B) Threat Mapper         — specific threats per config
#  Note: Uses RAW user input (not encoded values)
# =============================================================


# =============================================================
#  COMPONENT A — RECOMMENDATION ENGINE
#  Evaluates each feature independently and in combination,
#  assigns priority (Critical / Important / Advisory),
#  and returns actionable fix recommendations.
# =============================================================

# Priority levels
CRITICAL  = "Critical"
IMPORTANT = "Important"
ADVISORY  = "Advisory"


def get_recommendations(user_input: dict, risk_level: str) -> list:
    """
    Takes raw user input and predicted risk level.
    Returns a list of recommendation dicts sorted by priority.

    Each recommendation:
    {
        "id":          unique identifier
        "priority":    Critical / Important / Advisory
        "feature":     which attribute triggered this
        "issue":       what the problem is
        "impact":      what could happen if ignored
        "action":      what to do to fix it
        "effort":      Low / Medium / High (implementation effort)
    }
    """
    recommendations = []

    pt   = user_input.get("project_type",             "Web App")
    pp   = user_input.get("project_phase",             "Production")
    enc  = user_input.get("encryption_used",           "No")
    mfa  = user_input.get("mfa_type",   "Password Only")
    tpc  = int(user_input.get("third_party_api_count", 0))
    tpt  = user_input.get("third_party_trust_level",   "Low")
    ds   = user_input.get("data_sensitivity",          "Low")
    vs   = float(user_input.get("vulnerability_score", 0))

    # ── Rule 1: Encryption ────────────────────────────────────
    if enc == "No":
        priority = CRITICAL if risk_level == "High" else IMPORTANT
        recommendations.append({
            "id":       "REC_ENC_01",
            "priority": priority,
            "feature":  "encryption_used",
            "issue":    "Encryption is not enabled on this project.",
            "impact":   "All data transmitted is vulnerable to interception "
                        "(Man-in-the-Middle attacks). Sensitive data could be "
                        "exposed in transit.",
            "action":   "Implement TLS 1.2+ for all data in transit. "
                        "Enable AES-256 encryption for data at rest. "
                        "Obtain and configure an SSL/TLS certificate immediately.",
            "effort":   "Medium",
        })

    # ── Rule 2: Authentication ────────────────────────────────
    if mfa in ["No Authentication", "Password Only"]:
        recommendations.append({
            "id":       "REC_AUTH_01",
            "priority": CRITICAL,
            "feature":  "mfa_type",
            "issue":    "Authentication is weak — likely single-factor or no MFA.",
            "impact":   "System is highly vulnerable to brute force attacks, "
                        "credential stuffing, and account takeover.",
            "action":   "Implement Multi-Factor Authentication (MFA) immediately. "
                        "Enforce strong password policies (min 12 chars, complexity). "
                        "Consider OAuth 2.0 or SSO for enterprise deployments.",
            "effort":   "Medium",
        })
    elif mfa == "Password + OTP (SMS/Email)":
        recommendations.append({
            "id":       "REC_MFA_03",
            "priority": IMPORTANT,
            "feature":  "mfa_type",
            "issue":    "OTP via SMS/Email is vulnerable to SIM swapping and phishing.",
            "impact":   "SMS OTPs can be intercepted via SIM swap attacks. "
                        "Email OTPs are vulnerable if the email account is compromised.",
            "action":   "Upgrade to an Authenticator App (Google Authenticator / Authy) "
                        "or Hardware Key for sensitive operations and admin accounts.",
            "effort":   "Low",
        })

    # ── Rule 3: Vulnerability Score ───────────────────────────
    if vs >= 70:
        recommendations.append({
            "id":       "REC_VULN_01",
            "priority": CRITICAL,
            "feature":  "vulnerability_score",
            "issue":    f"Vulnerability score is critically high ({vs}/100).",
            "impact":   "Known exploitable vulnerabilities are present. "
                        "Attackers actively scan for these — exploitation risk is immediate.",
            "action":   "Run a full vulnerability scan (OWASP ZAP / Nessus). "
                        "Patch all critical CVEs within 24–48 hours. "
                        "Apply security updates and review dependency versions.",
            "effort":   "High",
        })
    elif vs >= 40:
        recommendations.append({
            "id":       "REC_VULN_02",
            "priority": IMPORTANT,
            "feature":  "vulnerability_score",
            "issue":    f"Vulnerability score is moderate ({vs}/100).",
            "impact":   "Some vulnerabilities exist that could be chained "
                        "with other weaknesses to cause a breach.",
            "action":   "Schedule a vulnerability assessment within 1 week. "
                        "Prioritise patching medium-severity CVEs. "
                        "Enable automated dependency scanning in CI/CD pipeline.",
            "effort":   "Medium",
        })

    # ── Rule 4: Third-Party API Count ─────────────────────────
    if tpc > 30:
        recommendations.append({
            "id":       "REC_TPC_01",
            "priority": CRITICAL if tpt == "Low" else IMPORTANT,
            "feature":  "third_party_api_count",
            "issue":    f"High number of third-party API integrations ({tpc} APIs).",
            "impact":   "Each integration is a potential entry point for supply chain "
                        "attacks. A single compromised dependency can affect your entire system.",
            "action":   "Audit all third-party APIs — remove unused integrations. "
                        "Implement API gateway with rate limiting and monitoring. "
                        "Subscribe to CVE alerts for all dependencies.",
            "effort":   "High",
        })
    elif tpc > 10:
        recommendations.append({
            "id":       "REC_TPC_02",
            "priority": IMPORTANT,
            "feature":  "third_party_api_count",
            "issue":    f"Moderate number of third-party integrations ({tpc} APIs).",
            "impact":   "Growing attack surface from external dependencies.",
            "action":   "Document and review all third-party integrations quarterly. "
                        "Use Software Composition Analysis (SCA) tools. "
                        "Implement zero-trust for all external API calls.",
            "effort":   "Medium",
        })

    # ── Rule 5: Third-Party Trust Level ───────────────────────
    if tpt == "Low":
        recommendations.append({
            "id":       "REC_TPT_01",
            "priority": CRITICAL if tpc > 20 else IMPORTANT,
            "feature":  "third_party_trust_level",
            "issue":    "Third-party providers have low trust rating.",
            "impact":   "Unvetted providers significantly increase supply chain risk. "
                        "Malicious or compromised providers can introduce backdoors.",
            "action":   "Conduct vendor security assessments for all providers. "
                        "Request SOC 2 / ISO 27001 certifications from vendors. "
                        "Implement strict input validation on all external API responses.",
            "effort":   "High",
        })
    elif tpt == "Medium":
        recommendations.append({
            "id":       "REC_TPT_02",
            "priority": ADVISORY,
            "feature":  "third_party_trust_level",
            "issue":    "Third-party trust level is medium.",
            "impact":   "Some providers may not meet enterprise security standards.",
            "action":   "Establish a vendor review process. "
                        "Request security documentation from key providers. "
                        "Monitor third-party changelogs for security updates.",
            "effort":   "Low",
        })

    # ── Rule 6: Data Sensitivity ──────────────────────────────
    if ds == "High":
        recommendations.append({
            "id":       "REC_DS_01",
            "priority": CRITICAL,
            "feature":  "data_sensitivity",
            "issue":    "Project handles highly sensitive data (PII / financial / health).",
            "impact":   "A breach would trigger regulatory penalties (GDPR, HIPAA), "
                        "reputational damage, and potential legal liability.",
            "action":   "Implement data classification and labelling. "
                        "Apply field-level encryption for sensitive records. "
                        "Conduct a Data Protection Impact Assessment (DPIA). "
                        "Implement strict access controls with least-privilege.",
            "effort":   "High",
        })
    elif ds == "Medium":
        recommendations.append({
            "id":       "REC_DS_02",
            "priority": IMPORTANT,
            "feature":  "data_sensitivity",
            "issue":    "Project handles moderately sensitive data.",
            "impact":   "Exposure of this data could affect business operations "
                        "and lead to compliance issues.",
            "action":   "Apply role-based access control (RBAC). "
                        "Implement audit logging for all data access. "
                        "Review data retention and deletion policies.",
            "effort":   "Medium",
        })

    # ── Rule 7: Project Phase specific ───────────────────────
    if pp in ["Production", "Staging"] and risk_level == "High":
        recommendations.append({
            "id":       "REC_PHASE_01",
            "priority": CRITICAL,
            "feature":  "project_phase",
            "issue":    "High risk identified during Production or Staging phase.",
            "impact":   "Deploying with unresolved critical risks increases "
                        "the probability of a security incident in production.",
            "action":   "Conduct an emergency security review before go-live. "
                        "Do not deploy until Critical findings are resolved. "
                        "Engage a penetration testing team immediately.",
            "effort":   "High",
        })
    elif pp in ["Design", "Planning"]:
        recommendations.append({
            "id":       "REC_PHASE_02",
            "priority": ADVISORY,
            "feature":  "project_phase",
            "issue":    "Security baseline not yet established in Initiation phase.",
            "impact":   "Security gaps introduced early are harder and more "
                        "expensive to fix in later phases.",
            "action":   "Define security requirements in the project charter. "
                        "Assign a security champion to the project team. "
                        "Include threat modelling in the planning phase.",
            "effort":   "Low",
        })

    # ── API Key Storage ──────────────────────────────────────
    api_key = user_input.get("api_key_storage", "")
    if api_key == "Hardcoded in Source Code":
        recommendations.append({
            "id": "REC_API_KEY_01", "priority": CRITICAL,
            "feature": "api_key_storage",
            "issue": "API keys are hardcoded directly in source code.",
            "impact": "Anyone with repository access can extract ALL credentials. A single git push exposes every external service.",
            "action": "Immediately rotate all hardcoded keys. Move to environment variables or a Secret Manager. Audit git history with truffleHog.",
            "effort": "Medium",
        })
    elif api_key == "Config File (committed to git)":
        recommendations.append({
            "id": "REC_API_KEY_02", "priority": CRITICAL,
            "feature": "api_key_storage",
            "issue": "API keys stored in config files committed to git.",
            "impact": "Keys in git history persist even after deletion. All developers and CI/CD systems can see credentials.",
            "action": "Move all credentials to environment variables. Add config files to .gitignore. Rotate all exposed keys immediately.",
            "effort": "Medium",
        })
    elif api_key == "Environment Variables (.env)":
        recommendations.append({
            "id": "REC_API_KEY_03", "priority": IMPORTANT,
            "feature": "api_key_storage",
            "issue": "API keys in environment variables — verify .env files are not in git.",
            "impact": "If .env files are accidentally committed, all keys are exposed.",
            "action": "Verify .env is in .gitignore. Consider upgrading to a Secret Manager for centralised rotation and audit logging.",
            "effort": "Low",
        })

    # ── API Authentication Type ───────────────────────────────
    api_auth = user_input.get("api_authentication_type", "")
    if api_auth == "None":
        recommendations.append({
            "id": "REC_API_AUTH_01", "priority": CRITICAL,
            "feature": "api_authentication_type",
            "issue": "Your API has no authentication — completely open to anyone.",
            "impact": "Any person or bot that finds your endpoint can call it freely, extract data, or exhaust resources.",
            "action": "Implement OAuth 2.0 or JWT immediately. Add rate limiting and IP-based access controls as minimum.",
            "effort": "High",
        })
    elif api_auth == "API Key Only":
        recommendations.append({
            "id": "REC_API_AUTH_02", "priority": CRITICAL,
            "feature": "api_authentication_type",
            "issue": "Static API keys only — no token expiry or revocation capability.",
            "impact": "A leaked API key provides permanent access until manually rotated.",
            "action": "Upgrade to OAuth 2.0 or JWT — provides expiry, per-client scoping, and instant revocation.",
            "effort": "High",
        })

    # ── API Exposure ──────────────────────────────────────────
    api_exp = user_input.get("api_exposure", "")
    if api_exp == "Public (open internet)":
        recommendations.append({
            "id": "REC_API_EXP_01",
            "priority": CRITICAL if risk_level == "High" else IMPORTANT,
            "feature": "api_exposure",
            "issue": "API is publicly exposed to the internet.",
            "impact": "Public APIs are constantly scanned by bots. Vulnerable to abuse, scraping, enumeration, and DDoS.",
            "action": "Implement rate limiting (100 req/min per IP). Deploy a WAF. Enable API monitoring and anomaly alerts.",
            "effort": "Medium",
        })
    elif api_exp == "Partner (known third parties)":
        recommendations.append({
            "id": "REC_API_EXP_02", "priority": IMPORTANT,
            "feature": "api_exposure",
            "issue": "API exposed to partner organisations.",
            "impact": "Partner systems can be compromised, turning a trusted connection into an attack vector.",
            "action": "Enforce mutual TLS for partner connections. IP-whitelist endpoints. Monitor partner API usage.",
            "effort": "Medium",
        })

    # ── Deployment Environment ────────────────────────────────
    dep = user_input.get("deployment_environment", "")
    if dep == "On-Premise":
        recommendations.append({
            "id": "REC_DEP_01", "priority": IMPORTANT,
            "feature": "deployment_environment",
            "issue": "On-Premise deployment — your team manages all infrastructure security.",
            "impact": "Missed patches, misconfigured firewalls, or physical access breaches are entirely your responsibility.",
            "action": "Establish automated patch management. Conduct quarterly infrastructure security reviews. Implement network segmentation.",
            "effort": "High",
        })
    elif dep in ["Public Cloud (AWS / Azure / GCP)", "Hybrid"]:
        recommendations.append({
            "id": "REC_DEP_02", "priority": ADVISORY,
            "feature": "deployment_environment",
            "issue": "Cloud deployment — misconfiguration is the #1 cause of cloud breaches.",
            "impact": "Accidentally public storage buckets and overly permissive IAM roles have caused major breaches.",
            "action": "Enable cloud security posture management (CSPM). Review IAM for least-privilege. Audit storage permissions regularly.",
            "effort": "Medium",
        })

    # ── Number of User Roles ──────────────────────────────────
    roles = int(user_input.get("number_of_user_roles", 1))
    if roles <= 1:
        recommendations.append({
            "id": "REC_ROLES_01", "priority": IMPORTANT,
            "feature": "number_of_user_roles",
            "issue": "Only 1 user role — everyone has the same level of access.",
            "impact": "No least-privilege enforced. A compromised low-privilege account gains full system access.",
            "action": "Implement RBAC: Admin, User, Read-Only roles minimum. Apply principle of least privilege throughout.",
            "effort": "Medium",
        })

    # ── API Endpoint Count ────────────────────────────────────
    epc = int(user_input.get("api_endpoint_count", 0))
    if epc > 50:
        recommendations.append({
            "id": "REC_EPC_01", "priority": IMPORTANT,
            "feature": "api_endpoint_count",
            "issue": f"High number of API endpoints ({epc}) — large attack surface.",
            "impact": "Each endpoint is a potential injection, auth bypass, or data exposure vector.",
            "action": "Audit all endpoints for auth coverage. Remove unused endpoints. Implement centralised API gateway with logging.",
            "effort": "Medium",
        })

    # ── Rule 8: Combined high-risk scenario ──────────────────
    if enc == "No" and mfa  in ["No Authentication","Password Only"] and vs >= 70:
        recommendations.append({
            "id":       "REC_COMBO_01",
            "priority": CRITICAL,
            "feature":  "combined",
            "issue":    "Critical combination: No encryption + No/Weak MFA + High vulnerability score.",
            "impact":   "This combination represents maximum exposure — an attacker "
                        "can intercept traffic, bypass authentication, and exploit "
                        "known vulnerabilities simultaneously.",
            "action":   "Treat this as a security emergency. "
                        "Stop new feature development and address these three issues first. "
                        "Consider engaging an incident response team for a security audit.",
            "effort":   "High",
        })

    if ds == "High" and enc == "No":
        recommendations.append({
            "id":       "REC_COMBO_02",
            "priority": CRITICAL,
            "feature":  "combined",
            "issue":    "Highly sensitive data is being handled without encryption.",
            "impact":   "This is a direct compliance violation under GDPR, HIPAA, "
                        "and most data protection frameworks.",
            "action":   "Encrypting sensitive data must be your immediate priority. "
                        "This combination is likely illegal under current data protection laws.",
            "effort":   "Medium",
        })

    # ── Sort: Critical first, then Important, then Advisory ──
    priority_order = {CRITICAL: 0, IMPORTANT: 1, ADVISORY: 2}
    recommendations.sort(key=lambda x: priority_order[x["priority"]])

    return recommendations


# =============================================================
#  COMPONENT B — THREAT MAPPER
#  Maps input configuration to specific threat types
# =============================================================

# Master threat library
THREAT_LIBRARY = {
    "SQL_INJECTION": {
        "name":        "SQL Injection",
        "category":    "Web Application",
        "severity":    "Critical",
        "description": "Attackers inject malicious SQL into input fields to "
                       "manipulate your database, extract data, or gain admin access.",
        "mitre_id":    "T1190",
    },
    "XSS": {
        "name":        "Cross-Site Scripting (XSS)",
        "category":    "Web Application",
        "severity":    "High",
        "description": "Malicious scripts are injected into web pages viewed by "
                       "other users, enabling session hijacking and data theft.",
        "mitre_id":    "T1059",
    },
    "CSRF": {
        "name":        "Cross-Site Request Forgery (CSRF)",
        "category":    "Web Application",
        "severity":    "Medium",
        "description": "Tricks authenticated users into unknowingly submitting "
                       "malicious requests, leading to unauthorised actions.",
        "mitre_id":    "T1185",
    },
    "DDOS": {
        "name":        "Distributed Denial of Service (DDoS)",
        "category":    "Availability",
        "severity":    "High",
        "description": "Floods your system with traffic to make it unavailable "
                       "to legitimate users, causing downtime and business loss.",
        "mitre_id":    "T1498",
    },
    "MITM": {
        "name":        "Man-in-the-Middle (MitM)",
        "category":    "Network",
        "severity":    "Critical",
        "description": "Attacker intercepts communication between client and server "
                       "to eavesdrop or modify data in transit.",
        "mitre_id":    "T1557",
    },
    "DATA_INTERCEPTION": {
        "name":        "Data Interception",
        "category":    "Network",
        "severity":    "High",
        "description": "Unencrypted data transmitted over networks can be captured "
                       "and read by anyone on the same network.",
        "mitre_id":    "T1040",
    },
    "BRUTE_FORCE": {
        "name":        "Brute Force Attack",
        "category":    "Authentication",
        "severity":    "High",
        "description": "Automated tools attempt thousands of password combinations "
                       "per second to gain unauthorised access.",
        "mitre_id":    "T1110",
    },
    "CREDENTIAL_STUFFING": {
        "name":        "Credential Stuffing",
        "category":    "Authentication",
        "severity":    "High",
        "description": "Leaked username/password pairs from other breaches are "
                       "used to attempt login to your system.",
        "mitre_id":    "T1110.004",
    },
    "SESSION_HIJACKING": {
        "name":        "Session Hijacking",
        "category":    "Authentication",
        "severity":    "High",
        "description": "Attackers steal or forge session tokens to impersonate "
                       "authenticated users without needing credentials.",
        "mitre_id":    "T1539",
    },
    "SUPPLY_CHAIN": {
        "name":        "Supply Chain Attack",
        "category":    "Third-Party",
        "severity":    "Critical",
        "description": "A compromised third-party dependency injects malicious "
                       "code into your system through trusted update channels.",
        "mitre_id":    "T1195",
    },
    "DEPENDENCY_CONFUSION": {
        "name":        "Dependency Confusion",
        "category":    "Third-Party",
        "severity":    "High",
        "description": "Attackers publish malicious packages with the same name "
                       "as your internal packages to public repositories.",
        "mitre_id":    "T1195.001",
    },
    "CLOUD_MISCONFIGURATION": {
        "name":        "Cloud Misconfiguration",
        "category":    "Cloud",
        "severity":    "Critical",
        "description": "Incorrectly configured cloud resources expose storage, "
                       "databases, or services to the public internet.",
        "mitre_id":    "T1530",
    },
    "ACCOUNT_HIJACKING": {
        "name":        "Cloud Account Hijacking",
        "category":    "Cloud",
        "severity":    "Critical",
        "description": "Attackers gain control of cloud admin accounts to access "
                       "all resources, exfiltrate data, or deploy ransomware.",
        "mitre_id":    "T1078",
    },
    "INSECURE_STORAGE": {
        "name":        "Insecure Local Storage",
        "category":    "Mobile",
        "severity":    "High",
        "description": "Sensitive data stored unencrypted on mobile devices can "
                       "be extracted if the device is lost, stolen, or rooted.",
        "mitre_id":    "T1533",
    },
    "API_ABUSE": {
        "name":        "API Abuse & Scraping",
        "category":    "API Security",
        "severity":    "High",
        "description": "Automated bots enumerate, scrape, or abuse API endpoints to extract data or perform unauthorised operations.",
        "mitre_id":    "T1190",
    },
    "BROKEN_API_AUTH": {
        "name":        "Broken API Authentication",
        "category":    "API Security",
        "severity":    "Critical",
        "description": "Missing or weak API authentication allows attackers to access endpoints without valid credentials.",
        "mitre_id":    "T1078",
    },
    "CREDENTIAL_EXPOSURE": {
        "name":        "API Key / Credential Exposure",
        "category":    "API Security",
        "severity":    "Critical",
        "description": "Hardcoded or improperly stored API keys exposed in source code or git history give attackers direct access to external services.",
        "mitre_id":    "T1552",
    },
    "CLOUD_MISCONFIG_IAM": {
        "name":        "Cloud IAM Misconfiguration",
        "category":    "Cloud",
        "severity":    "Critical",
        "description": "Overly permissive IAM roles or accidentally public cloud resources expose your entire infrastructure.",
        "mitre_id":    "T1530",
    },
    "REVERSE_ENGINEERING": {
        "name":        "Mobile App Reverse Engineering",
        "category":    "Mobile",
        "severity":    "Medium",
        "description": "Attackers decompile the app binary to extract API keys, "
                       "hardcoded credentials, or business logic.",
        "mitre_id":    "T1576",
    },
    "DATA_EXFILTRATION": {
        "name":        "Data Exfiltration",
        "category":    "Data",
        "severity":    "Critical",
        "description": "Attackers steal and transfer sensitive data outside your "
                       "organisation, often for sale on dark web markets.",
        "mitre_id":    "T1041",
    },
    "RANSOMWARE": {
        "name":        "Ransomware",
        "category":    "Data",
        "severity":    "Critical",
        "description": "Malware encrypts your data and demands payment for "
                       "decryption. High-sensitivity data makes you a prime target.",
        "mitre_id":    "T1486",
    },
    "ZERO_DAY": {
        "name":        "Zero-Day Exploitation",
        "category":    "Vulnerability",
        "severity":    "Critical",
        "description": "Attackers exploit unknown or unpatched vulnerabilities "
                       "before fixes are available, giving no time to react.",
        "mitre_id":    "T1203",
    },
    "PRIVILEGE_ESCALATION": {
        "name":        "Privilege Escalation",
        "category":    "Vulnerability",
        "severity":    "High",
        "description": "Attackers exploit vulnerabilities to gain higher-level "
                       "permissions than originally granted.",
        "mitre_id":    "T1068",
    },
    "INSIDER_THREAT": {
        "name":        "Insider Threat",
        "category":    "Data",
        "severity":    "High",
        "description": "Malicious or negligent employees with access to sensitive "
                       "data can leak, steal, or misuse it.",
        "mitre_id":    "T1078.002",
    },
}


def get_threats(user_input: dict) -> list:
    """
    Maps user input configuration to applicable threat types.
    Returns a list of threat dicts sorted by severity.

    Each threat:
    {
        "name":        threat name
        "category":    threat category
        "severity":    Critical / High / Medium
        "description": what this threat does
        "mitre_id":    MITRE ATT&CK technique ID
        "triggered_by": which feature caused this threat to be flagged
    }
    """
    pt   = user_input.get("project_type",             "Web App")
    enc  = user_input.get("encryption_used",           "No")
    mfa  = user_input.get("mfa_type",   "Password Only")
    tpc  = int(user_input.get("third_party_api_count", 0))
    tpt  = user_input.get("third_party_trust_level",   "Low")
    ds   = user_input.get("data_sensitivity",          "Low")
    vs   = float(user_input.get("vulnerability_score", 0))

    active_threat_ids = set()
    triggered_by      = {}   # threat_id → feature that triggered it

    # ── Project type threats ──────────────────────────────────
    if pt in ["Web App", "REST API", "GraphQL API"]:
        for tid in ["SQL_INJECTION", "XSS", "CSRF", "DDOS", "API_ABUSE", "BROKEN_API_AUTH"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = f"project_type ({pt})"

    elif pt in ["Microservices", "Data Pipeline"]:
        for tid in ["CLOUD_MISCONFIGURATION", "ACCOUNT_HIJACKING", "API_ABUSE"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = f"project_type ({pt})"

    elif pt in ["Mobile App", "IoT & Embedded"]:
        for tid in ["INSECURE_STORAGE", "REVERSE_ENGINEERING"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = "project_type (Mobile)"

    # ── Encryption threats ────────────────────────────────────
    if enc == "No":
        for tid in ["MITM", "DATA_INTERCEPTION"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = "encryption_used (No)"

    # ── Authentication threats ────────────────────────────────
    if mfa in ["No Authentication", "Password Only"]:
        for tid in ["BRUTE_FORCE", "CREDENTIAL_STUFFING", "SESSION_HIJACKING"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = f"mfa_type ({mfa})"
    elif mfa == "Password + OTP (SMS/Email)":
        for tid in ["CREDENTIAL_STUFFING", "SESSION_HIJACKING"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = "mfa_type (OTP — SIM swap risk)"

    # ── Third-party threats ───────────────────────────────────
    if tpc > 20 or tpt == "Low":
        for tid in ["SUPPLY_CHAIN", "DEPENDENCY_CONFUSION"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = (
                f"third_party_api_count ({tpc}) + "
                f"third_party_trust_level ({tpt})"
            )
    elif tpc > 10:
        active_threat_ids.add("DEPENDENCY_CONFUSION")
        triggered_by["DEPENDENCY_CONFUSION"] = f"third_party_api_count ({tpc})"

    # ── Data sensitivity threats ──────────────────────────────
    if ds == "High":
        for tid in ["DATA_EXFILTRATION", "RANSOMWARE", "INSIDER_THREAT"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = "data_sensitivity (High)"
    elif ds == "Medium":
        active_threat_ids.add("DATA_EXFILTRATION")
        triggered_by["DATA_EXFILTRATION"] = "data_sensitivity (Medium)"

    # ── Vulnerability score threats ───────────────────────────
    if vs >= 70:
        for tid in ["ZERO_DAY", "PRIVILEGE_ESCALATION"]:
            active_threat_ids.add(tid)
            triggered_by[tid] = f"vulnerability_score ({vs})"
    elif vs >= 40:
        active_threat_ids.add("PRIVILEGE_ESCALATION")
        triggered_by["PRIVILEGE_ESCALATION"] = f"vulnerability_score ({vs})"

    # ── Build threat list ─────────────────────────────────────
    severity_order = {"Critical": 0, "High": 1, "Medium": 2}
    threats = []

    for tid in active_threat_ids:
        threat = THREAT_LIBRARY[tid].copy()
        threat["triggered_by"] = triggered_by.get(tid, "multiple factors")
        threats.append(threat)

    # Sort by severity
    threats.sort(key=lambda x: severity_order.get(x["severity"], 3))

    return threats


# =============================================================
#  MASTER FUNCTION — called by 04_api.py
# =============================================================

def run_rule_engine(user_input: dict, risk_level: str) -> dict:
    """
    Runs both components and returns combined output.
    Called by the FastAPI endpoint after ML prediction.

    Returns:
    {
        "recommendations": [ list of recommendation dicts ],
        "threats":         [ list of threat dicts ],
        "summary": {
            "total_recommendations": int,
            "critical_count":        int,
            "important_count":       int,
            "advisory_count":        int,
            "total_threats":         int,
            "critical_threats":      int,
        }
    }
    """
    recommendations = get_recommendations(user_input, risk_level)
    threats         = get_threats(user_input)

    # Build summary counts
    critical_recs  = sum(1 for r in recommendations if r["priority"] == CRITICAL)
    important_recs = sum(1 for r in recommendations if r["priority"] == IMPORTANT)
    advisory_recs  = sum(1 for r in recommendations if r["priority"] == ADVISORY)
    critical_threats = sum(1 for t in threats if t["severity"] == "Critical")

    return {
        "recommendations": recommendations,
        "threats":         threats,
        "summary": {
            "total_recommendations": len(recommendations),
            "critical_count":        critical_recs,
            "important_count":       important_recs,
            "advisory_count":        advisory_recs,
            "total_threats":         len(threats),
            "critical_threats":      critical_threats,
        }
    }


# =============================================================
#  TEST — run directly to verify
# =============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  IT Risk Assessment — Rule Engine Test")
    print("=" * 60)

    # HIGH risk input
    test_high = {
        "project_type":             "Web App",
        "project_phase":            "Production",
        "encryption_used":          "No",
        "mfa_type":  "Password Only",
        "third_party_api_count":    42,
        "third_party_trust_level":  "Low",
        "data_sensitivity":         "High",
        "vulnerability_score":      88.0,
    }

    # LOW risk input
    test_low = {
        "project_type":             "Mobile App",
        "project_phase":            "Design",
        "encryption_used":          "Yes",
        "mfa_type":  "Password + Hardware Key",
        "third_party_api_count":    5,
        "third_party_trust_level":  "High",
        "data_sensitivity":         "Low",
        "vulnerability_score":      12.0,
    }

    for label, test_input, risk_lvl in [
        ("HIGH RISK", test_high, "High"),
        ("LOW RISK",  test_low,  "Low"),
    ]:
        print(f"\n{'='*60}")
        print(f"  TEST: {label}")
        print(f"{'='*60}")

        result = run_rule_engine(test_input, risk_lvl)

        print(f"\n📋 SUMMARY:")
        s = result["summary"]
        print(f"   Recommendations : {s['total_recommendations']} total  "
              f"({s['critical_count']} Critical, "
              f"{s['important_count']} Important, "
              f"{s['advisory_count']} Advisory)")
        print(f"   Threats         : {s['total_threats']} total  "
              f"({s['critical_threats']} Critical)")

        print(f"\n🔴 RECOMMENDATIONS:")
        for rec in result["recommendations"]:
            print(f"\n   [{rec['priority']}] {rec['issue']}")
            print(f"   Action : {rec['action'][:80]}...")
            print(f"   Effort : {rec['effort']}")

        print(f"\n🦠 THREATS IDENTIFIED:")
        for threat in result["threats"]:
            print(f"\n   [{threat['severity']}] {threat['name']}  "
                  f"(MITRE: {threat['mitre_id']})")
            print(f"   Category    : {threat['category']}")
            print(f"   Triggered by: {threat['triggered_by']}")
            print(f"   Description : {threat['description'][:80]}...")

    print("\n✅ Rule Engine test complete!")
    print("▶  Next: run 04_api.py")
