"""Fitur handcrafted khas phishing + transformer sklearn."""
import re
from urllib.parse import urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .preprocessing import URL_RE, TAG_RE

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspend", "suspended", "confirm", "password",
    "account", "security alert", "click here", "act now", "expire", "expires", "limited time",
    "update your", "login", "unusual activity", "locked", "bank", "winner", "prize",
]
URGENCY_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in URGENCY_WORDS) + r")\b", re.I)
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
ANCHOR_RE = re.compile(r"<a\s[^>]*?href=[\"']?([^\"'\s>]+)[\"']?[^>]*>(.*?)</a>", re.I | re.S)
DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", re.I)

FEATURE_NAMES = [
    "n_urls", "n_ip_urls", "n_shortener_urls", "n_at_urls", "max_url_len", "max_host_dots",
    "n_http_insecure", "n_href_mismatch", "n_html_tags", "has_form", "has_script",
    "n_urgency_words", "n_exclaim", "n_dollar", "upper_ratio", "digit_ratio", "log_text_len",
]
_NO_LOG = {"has_form", "has_script", "upper_ratio", "digit_ratio", "log_text_len"}


def _hostname(url: str) -> str:
    url = url.rstrip(".,;:!?")
    if not url.lower().startswith("http"):
        url = "http://" + url
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def extract_indicators(text: str) -> dict:
    """Detail indikator mencurigakan (dipakai untuk penjelasan di web app)."""
    urls = [u.rstrip(".,;:!?") for u in URL_RE.findall(text)]
    hosts = [_hostname(u) for u in urls]
    mismatches = []
    for href, label in ANCHOR_RE.findall(text):
        shown = DOMAIN_RE.search(TAG_RE.sub("", label))
        host = _hostname(href)
        if shown and host and shown.group(0).lower().removeprefix("www.") not in host:
            mismatches.append((shown.group(0), href))
    return {
        "urls": urls,
        "ip_urls": [u for u, h in zip(urls, hosts) if IP_RE.match(h)],
        "shortened_urls": [u for u, h in zip(urls, hosts) if h in SHORTENERS],
        "at_urls": [u for u in urls if "@" in u],
        "insecure_urls": [u for u in urls if u.lower().startswith("http://")],
        "href_mismatch": mismatches,
        "urgency_words": sorted({m.lower() for m in URGENCY_RE.findall(text)}),
        "n_exclaim": text.count("!"),
        "has_form": bool(re.search(r"<form", text, re.I)),
        "has_script": bool(re.search(r"<script", text, re.I)),
    }


def _features_single(text: str) -> list:
    ind = extract_indicators(text)
    hosts = [_hostname(u) for u in ind["urls"]]
    n_chars = max(len(text), 1)
    vals = {
        "n_urls": len(ind["urls"]),
        "n_ip_urls": len(ind["ip_urls"]),
        "n_shortener_urls": len(ind["shortened_urls"]),
        "n_at_urls": len(ind["at_urls"]),
        "max_url_len": max((len(u) for u in ind["urls"]), default=0),
        "max_host_dots": max((h.count(".") for h in hosts), default=0),
        "n_http_insecure": len(ind["insecure_urls"]),
        "n_href_mismatch": len(ind["href_mismatch"]),
        "n_html_tags": len(TAG_RE.findall(text)),
        "has_form": int(ind["has_form"]),
        "has_script": int(ind["has_script"]),
        "n_urgency_words": len(URGENCY_RE.findall(text)),
        "n_exclaim": ind["n_exclaim"],
        "n_dollar": text.count("$"),
        "upper_ratio": sum(c.isupper() for c in text) / n_chars,
        "digit_ratio": sum(c.isdigit() for c in text) / n_chars,
        "log_text_len": np.log1p(n_chars),
    }
    return [np.log1p(vals[n]) if n not in _NO_LOG else vals[n] for n in FEATURE_NAMES]


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """Input: Series/list teks MENTAH email. Output: matriks fitur numerik (non-negatif)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([_features_single(str(t)) for t in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
