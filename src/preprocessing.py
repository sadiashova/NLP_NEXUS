"""
preprocessing.py – Unicode normalization, emoji→text, Banglish cleanup,
                   spelling normalization, and noise injection.
"""

import re
import random
import unicodedata
from typing import Optional

# ── Optional: emoji library ───────────────────────────────────────────────────
try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False

# ─── Banglish canonical spelling map ─────────────────────────────────────────
# Maps common variant spellings to a canonical Romanized form.
BANGLISH_MAP = {
    # Bengali vowel sounds
    "ae": "e", "aa": "a", "ii": "i", "uu": "u",
    # Common word variants
    "khrap":  "kharap",
    "kharab": "kharap",
    "boka":   "boka",
    "boro":   "boro",
    "choto":  "choto",
    "amar":   "amar",
    "tomar":  "tomar",
    "tui":    "tui",
    "tumi":   "tumi",
    "apni":   "apni",
    "vai":    "bhai",
    "bai":    "bhai",
    "bhaiya": "bhai",
    "sala":   "shala",
    "shala":  "shala",
    "harami": "harami",
    "haramee":"harami",
    "pagol":  "pagol",
    "pagla":  "pagol",
    "beshya": "beshya",
    "besya":  "beshya",
}

# Characters to substitute during noise injection
SUBSTITUTION_MAP = {
    "a": ["@", "4"], "e": ["3"], "i": ["1", "!"], "o": ["0"],
    "s": ["$", "5"], "t": ["+"], "l": ["1"],
}


def normalize_unicode(text: str) -> str:
    """NFC normalization + strip zero-width characters."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def remove_noise(text: str) -> str:
    """Remove URLs, @mentions, and normalize whitespace."""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_duplicates_in_chars(text: str, max_repeat: int = 3) -> str:
    """aaaaaaa → aaa (keep up to max_repeat)."""
    return re.sub(r"(.)\1{%d,}" % max_repeat, r"\1" * max_repeat, text)


def emoji_to_text(text: str) -> str:
    """Convert emojis to their text description (keeps sentiment)."""
    if EMOJI_AVAILABLE:
        return emoji.demojize(text, delimiters=(" ", " "))
    # Fallback: strip emojis if library missing
    return text.encode("ascii", "ignore").decode("ascii")


def normalize_banglish_spelling(text: str) -> str:
    """Apply rule-based Banglish spelling normalization."""
    words = text.split()
    normalized = []
    for w in words:
        lower = w.lower()
        normalized.append(BANGLISH_MAP.get(lower, w))
    return " ".join(normalized)


def inject_character_noise(text: str, noise_rate: float = 0.10,
                           seed: Optional[int] = None) -> str:
    """
    Inject synthetic spelling noise: randomly substitute or drop characters.
    noise_rate: fraction of characters to perturb.
    """
    if seed is not None:
        random.seed(seed)
    chars = list(text)
    n_to_perturb = max(1, int(len(chars) * noise_rate))
    indices = random.sample(range(len(chars)), min(n_to_perturb, len(chars)))
    for idx in indices:
        ch = chars[idx].lower()
        if ch in SUBSTITUTION_MAP and random.random() < 0.7:
            chars[idx] = random.choice(SUBSTITUTION_MAP[ch])
        elif random.random() < 0.3:
            chars[idx] = ""  # deletion
    return "".join(chars)


def preprocess_text(text: str, normalize_spelling: bool = True) -> str:
    """Full preprocessing pipeline."""
    text = normalize_unicode(text)
    text = remove_noise(text)
    text = remove_duplicates_in_chars(text)
    text = emoji_to_text(text)
    if normalize_spelling:
        text = normalize_banglish_spelling(text)
    return text.strip()


def preprocess_dataframe(df, text_col: str = "text",
                         normalize_spelling: bool = True):
    """Apply preprocess_text to a full DataFrame column."""
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str).apply(
        lambda t: preprocess_text(t, normalize_spelling=normalize_spelling)
    )
    return df
