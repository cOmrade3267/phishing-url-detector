
import numpy as np
import joblib
from urllib.parse import urlparse, parse_qs

from features import (
    extract_features,
    get_domain,
    normalize_url,
    domain_typo_distance,
)

# Expanded list of trusted domains
TRUSTED_DOMAINS = {
    # Major tech companies
    "google.com", "youtube.com", "gmail.com", "drive.google.com",
    "microsoft.com", "live.com", "outlook.com", "office.com",
    "apple.com", "icloud.com",
    "amazon.com", "aws.amazon.com",
    
    # Social media
    "facebook.com", "instagram.com", "whatsapp.com",
    "twitter.com", "x.com", "linkedin.com", "reddit.com",
    "tiktok.com", "snapchat.com", "pinterest.com",
    
    # Financial
    "paypal.com", "stripe.com", "square.com",
    "chase.com", "wellsfargo.com", "bankofamerica.com",
    
    # Entertainment & services
    "netflix.com", "spotify.com", "disney.com",
    "zoom.us", "slack.com", "discord.com",
    "dropbox.com", "github.com", "gitlab.com",
    
    # E-commerce
    "ebay.com", "etsy.com", "walmart.com", "target.com",
    
    # Education & reference
    "wikipedia.org", "stackexchange.com", "stackoverflow.com",
    "nfsu.ac.in",  # Your university
    
    # News & media
    "cnn.com", "bbc.com", "nytimes.com", "theguardian.com",
}

# Suspicious file extensions (often used for malware)
SUSPICIOUS_EXTS = [
    ".exe", ".apk", ".js", ".jar", ".bat", ".cmd",
    ".vbs", ".scr", ".dll", ".ps1"
]


def normalize_obfuscation(url: str) -> str:
    """
    Normalize common obfuscation tricks.
    """
    url = url.strip()
    url = url.replace("[.]", ".").replace("(.)", ".")
    url = url.replace("hxxp://", "http://").replace("hxxps://", "https://")
    return url


def unwrap_redirect(url: str) -> str:
    """
    Extract target from known redirect URLs (Google /url).
    """
    url = normalize_obfuscation(url)
    url = normalize_url(url)
    parsed = urlparse(url)
    domain = get_domain(url)

    # Google redirect: https://www.google.com/url?sa=...&url=<TARGET>
    if domain in ("google.com",) and parsed.path.startswith("/url"):
        qs = parse_qs(parsed.query)
        target_list = qs.get("url") or qs.get("q")
        if target_list:
            target = target_list[0].strip()
            return normalize_obfuscation(target)

    return url


def explain_features(url: str):
    """
    Generate human-readable reasons why a URL may be suspicious.
    """
    reasons = []
    url_norm = normalize_obfuscation(url)
    url_norm = normalize_url(url_norm)
    length_url = len(url_norm)

    if length_url > 120:
        reasons.append(f"- Very long URL length ({length_url} characters).")

    if "@" in url_norm:
        reasons.append("- Contains '@' symbol which can hide the real domain.")

    domain = get_domain(url_norm)
    if "-" in domain:
        reasons.append("- Domain contains '-' (dash), often used in fake domains.")

    if url_norm.count(".") > 4:
        reasons.append("- Many dots/subdomains — may try to confuse users.")

    lower = url_norm.lower()
    suspicious_found = []
    for kw in ["login", "verify", "update", "secure", "account", "free", "bonus", "win", "payment"]:
        if kw in lower:
            suspicious_found.append(kw)
    
    if suspicious_found:
        reasons.append(f"- Contains suspicious keywords: {', '.join(suspicious_found)}")

    # Suspicious file extension in path
    path = urlparse(url_norm).path.lower()
    for ext in SUSPICIOUS_EXTS:
        if path.endswith(ext):
            reasons.append(f"- URL path ends with suspicious file extension '{ext}'")
            break

    if domain in TRUSTED_DOMAINS:
        reasons.append(f"✓ Domain '{domain}' is in the trusted list.")

    return reasons


def is_trusted_domain(domain: str) -> bool:
    """
    Check if the domain exactly matches a trusted domain.
    Do NOT match subdomains of trusted domains automatically.
    """
    domain = domain.lower()
    return domain in TRUSTED_DOMAINS


def main():
    print("=" * 50)
    print("[!]___   SOHAM NILESH KHARDIKAR 012300300002004044 ___\n")
    print("[!]___   PYTHON TA-2  CTBTCSE SV P3 ___\n")
    print("=" * 50)
    print("  # Interactive Phishing URL Detector (ML)")
    print("=" * 50)
    print()

    print("[*] Loading trained model from phishing_model.pkl ...")
    try:
        model = joblib.load("phishing_model.pkl")
        print("[*] Model loaded successfully.")
    except FileNotFoundError:
        print("[ERROR] phishing_model.pkl not found!")
        print("[*] Please run train_model.py first.")
        return
    
    # Load scaler if it exists
    try:
        scaler = joblib.load("phishing_scaler.pkl")
        print("[*] Scaler loaded successfully.\n")
        use_scaler = True
    except FileNotFoundError:
        print("[*] No scaler found - using unscaled features.\n")
        use_scaler = False
    while True:
        url = input("Enter URL (or 'q' to quit): ").strip()
        if url.lower() in ("q", "quit", "exit"):
            print("Exiting.")
            break

        if not url:
            print("Please enter a non-empty URL.\n")
            continue

        original_url = url
        url_norm = normalize_obfuscation(original_url)
        effective_url = unwrap_redirect(url_norm)

        # Extract features from effective URL
        features = extract_features(effective_url)
        X = np.array(features).reshape(1, -1)
        if use_scaler:
            X = scaler.transform(X)

        # Model prediction
        pred = model.predict(X)[0]            # 0 = legit, 1 = phishing
        proba = model.predict_proba(X)[0][1]  # prob of phishing (class 1)

        domain_original = get_domain(url_norm)
        domain_effective = get_domain(effective_url)

        print(f"\n[Original URL]  {original_url}")
        if effective_url != original_url:
            print(f"[Analyzed URL]  {effective_url}")
        print(f"[Domain]        {domain_effective}")

        # Parse path of effective URL
        parsed_effective = urlparse(normalize_url(effective_url))
        path_effective = parsed_effective.path.lower()

        # 1) Typo-squatting check: domain very close to known brands
        typo_dist = domain_typo_distance(domain_effective) if domain_effective else 99
        looks_like_typo = (typo_dist <= 2)  # allow 1–2 edits

        # 2) Suspicious executable / script extension
        has_bad_ext = any(path_effective.endswith(ext) for ext in SUSPICIOUS_EXTS)

        # Is this an exactly trusted domain?
        trusted = is_trusted_domain(domain_effective)

        # Heuristic override: if NOT trusted and (typo OR bad extension), treat as phishing
        heuristic_phishing = False
        if not trusted and (looks_like_typo or has_bad_ext):
            heuristic_phishing = True

        # --- FINAL DECISION LOGIC ---

        if trusted and not heuristic_phishing:
            print("\n✓ Prediction: LEGITIMATE URL")
            print(f"  Reason: '{domain_effective}' is a trusted domain.")
            print(f"  Model phishing probability: {proba * 100:.1f}% (overridden by allowlist).")
        else:
            if heuristic_phishing:
                print("\n⚠ Prediction: PHISHING URL")
                print("  Reason: Strong heuristic indicators (typo-squat or bad extension).")
                print(f"  Model phishing probability: {proba * 100:.1f}% (model may underestimate).")
            else:
                # No strong heuristics → rely more on the model + threshold
                if pred == 1 or proba > 0.7:
                    print("\n⚠ Prediction: PHISHING URL")
                    print(f"  Risk probability (model): {proba * 100:.1f}%.")
                else:
                    print("\n✓ Prediction: LEGITIMATE URL")
                    print(f"  Phishing probability (model): {proba * 100:.1f}%.")

        # Show heuristic explanation
        reasons = explain_features(effective_url)
        if reasons:
            print("\n  Analysis:")
            for r in reasons:
                print(f"    {r}")
        else:
            print("\n  No strong suspicious indicators found.")

        print()


if __name__ == "__main__":
    main()
