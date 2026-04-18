
import re
from urllib.parse import urlparse

# Keywords often used in phishing URLs
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure", "account",
    "bank", "free", "bonus", "win", "confirm",
    "invoice", "payment", "signin", "password"
]

# Brand names often targeted
BRANDS = [
    "google", "facebook", "paypal", "amazon", "microsoft",
    "netflix", "instagram", "linkedin", "coinbase", "apple",
    "whatsapp", "twitter", "ebay", "chase", "wellsfargo"
]

# TLDs frequently seen in shady / disposable hosting
SUSPICIOUS_TLDS = {
    "xyz", "top", "tk", "gq", "ml", "cf", "click", "work",
    "loan", "party", "zip", "cam", "kim", "pw", "ga", "pe"
}


def normalize_url(url: str) -> str:
    """
    Normalize URL by adding scheme if missing and cleaning up.
    """
    url = url.strip()
    
    # Add scheme if missing
    if not url.startswith(("http://", "https://", "//")):
        # Check if it looks like a URL (has dots and no spaces)
        if "." in url and " " not in url:
            url = "http://" + url
    
    return url


def get_domain(url: str) -> str:
    """
    Extract and normalize domain from URL.
    Now handles URLs without schemes properly.
    """
    url = normalize_url(url)
    parsed = urlparse(url)

    # Get netloc (domain part)
    netloc = parsed.netloc if parsed.netloc else parsed.path.split("/")[0]
    
    # Clean up
    netloc = netloc.split("@")[-1]  # remove userinfo if present
    netloc = netloc.split(":")[0]   # remove port

    # Remove www prefix
    if netloc.startswith("www."):
        netloc = netloc[4:]

    return netloc.lower()


def has_ip_address(domain: str) -> int:
    """
    Check if the domain looks like an IPv4 address.
    """
    ip_pattern = r"^\d{1,3}(\.\d{1,3}){3}$"
    return int(re.match(ip_pattern, domain) is not None)


def levenshtein(a: str, b: str) -> int:
    """
    Compute Levenshtein edit distance between two strings.
    """
    a, b = a.lower(), b.lower()
    len_a, len_b = len(a), len(b)

    dp = [[0] * (len_b + 1) for _ in range(len_a + 1)]

    for i in range(len_a + 1):
        dp[i][0] = i
    for j in range(len_b + 1):
        dp[0][j] = j

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


def domain_typo_distance(domain: str) -> int:
    """
    Measure how close this domain is to any famous brand domain.
    """
    if not domain:
        return 99
    
    # Remove TLD for comparison
    domain_base = domain.rsplit(".", 1)[0] if "." in domain else domain
    
    distances = []
    for brand in BRANDS:
        distances.append(levenshtein(domain_base, brand))
    
    return min(distances) if distances else 99


def split_domain_parts(domain: str):
    """
    Split domain into subdomain and registered domain.
    """
    parts = domain.split(".")
    if len(parts) >= 2:
        reg_domain = ".".join(parts[-2:])
        subdomain = ".".join(parts[:-2])
    else:
        reg_domain = domain
        subdomain = ""
    return subdomain, reg_domain


def get_tld(domain: str) -> str:
    """
    Get the top-level domain (TLD) from a domain.
    """
    parts = domain.split(".")
    return parts[-1] if len(parts) > 1 else ""


def extract_features(url: str):
    """
    Convert a URL string into a numeric feature vector.
    Now with improved URL normalization.
    """
    url = url.strip()
    url_normalized = normalize_url(url)
    parsed = urlparse(url_normalized)

    # 0: length of the full URL
    length_url = len(url)

    # 1: count of '.'
    count_dot = url.count(".")

    # 2: count of digits
    count_digits = sum(ch.isdigit() for ch in url)

    # 3: '@' anywhere in URL
    has_at = int("@" in url)

    # 5: special characters often found in query strings
    count_special = url.count("?") + url.count("&") + url.count("=")

    # Scheme / HTTPS usage
    scheme = parsed.scheme.lower()
    uses_https = int(scheme == "https")

    # Work with domain info
    domain = get_domain(url)
    has_hyphen_domain = int("-" in domain)
    ip_in_domain = has_ip_address(domain)

    # Domain / subdomain structure
    subdomain, reg_domain = split_domain_parts(domain)
    domain_length = len(domain)
    subdomain_count = subdomain.count(".") if subdomain else 0

    # TLD info
    tld = get_tld(reg_domain)
    is_suspicious_tld = int(tld in SUSPICIOUS_TLDS)

    # Typo-squatting score and flag
    typo_score = domain_typo_distance(domain)
    is_typo = int(typo_score <= 1)

    # Suspicious keywords count
    lower_url = url.lower()
    keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url)

    # Brand in subdomain but not in registered domain
    brand_in_subdomain = 0
    subdomain_lower = subdomain.lower()
    reg_domain_lower = reg_domain.lower()
    for b in BRANDS:
        if b in subdomain_lower and b not in reg_domain_lower:
            brand_in_subdomain = 1
            break

    # NEW: Brand present anywhere in full domain (strong phishing indicator)
    brand_in_domain = 0
    domain_lower = domain.lower()
    for b in BRANDS:
        if b in domain_lower:
            brand_in_domain = 1
            break

    features = [
        length_url,
        count_dot,
        count_digits,
        has_at,
        has_hyphen_domain,
        count_special,
        ip_in_domain,
        keyword_count,
        typo_score,
        uses_https,
        domain_length,
        subdomain_count,
        is_suspicious_tld,
        brand_in_subdomain,
        is_typo,
        brand_in_domain,
    ]

    return features