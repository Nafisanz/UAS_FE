"""Loading dataset dan pembersihan teks email."""
import re
import pandas as pd

TEXT_COLS = ["email text", "text", "body", "email_text", "content", "message"]
LABEL_COLS = ["email type", "label", "class", "type", "target"]
PHISH_VALUES = {"phishing email", "phishing", "phish", "malicious", "1", "1.0"}

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
TAG_RE = re.compile(r"<[^>]+>")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")
MAX_CHARS = 20000   # potong email ekstrem (ada yang >17 juta karakter) agar regex & vectorizer tidak lambat


def clean_text(text: str) -> str:
    """Lowercase, hapus HTML, ganti URL/email/angka dengan token."""
    text = str(text)
    text = URL_RE.sub(" urltoken ", text)
    text = TAG_RE.sub(" ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = text.lower()
    text = NUM_RE.sub(" numtoken ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def load_dataset(path: str) -> pd.DataFrame:
    """Baca CSV -> DataFrame dengan kolom: raw, clean, label (1 = phishing)."""
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols[c] for c in TEXT_COLS if c in cols), None)
    label_col = next((cols[c] for c in LABEL_COLS if c in cols), None)
    if text_col is None or label_col is None:
        raise ValueError(f"Kolom teks/label tidak ditemukan. Kolom tersedia: {list(df.columns)}")

    df = df[[text_col, label_col]].rename(columns={text_col: "raw", label_col: "label"})
    df = df.dropna(subset=["raw", "label"])
    df["label"] = df["label"].astype(str).str.lower().str.strip().isin(PHISH_VALUES).astype(int)
    df["raw"] = df["raw"].astype(str).str.slice(0, MAX_CHARS)
    df = df[df["raw"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset="raw").reset_index(drop=True)
    df["clean"] = df["raw"].map(clean_text)
    return df
