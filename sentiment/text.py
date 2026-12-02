import re
import unicodedata

LABELS = ("negative", "neutral", "positive")
ALIASES = {
    "acha": "achha", "accha": "achha", "achaa": "achha", "achaaa": "achha",
    "achay": "achhe", "achi": "achhi", "acchi": "achhi",
    "bht": "bohat", "bahut": "bohat", "bohot": "bohat", "buhat": "bohat",
    "bhut": "bohat", "nhi": "nahi", "nhe": "nahi", "nahin": "nahi", "nai": "nahi",
    "ni": "nahi", "sai": "sahi", "sahih": "sahi", "mjhe": "mujhe",
    "mjy": "mujhe", "khrab": "kharab", "khraab": "kharab", "passand": "pasand",
    "zbrdst": "zabardast", "zabrdast": "zabardast", "bakwaas": "bakwas",
    "plz": "please", "thk": "theek", "thik": "theek", "hy": "hai",
    "barhiya": "badhiya", "intezar": "intizar", "shukria": "shukriya",
}
NEGATORS = {"nahi", "na", "mat", "never", "not", "no", "without"}
CONTRAST = {"lekin", "magar", "but", "however", "lakin"}
TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[.!?,;:]", re.UNICODE)
PUNCT = set(".!?,;:")
URL = re.compile(r"(?:https?://|www\.)[^\s]+", re.I)
MENTION = re.compile(r"(?<!\w)@[\w.]+")


def tokens(text):
    cleaned = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    cleaned = MENTION.sub(" ", URL.sub(" ", cleaned))
    cleaned = re.sub(r"\bcan't\b", "can not", cleaned)
    cleaned = re.sub(r"\bwon't\b", "will not", cleaned)
    cleaned = re.sub(r"\b(\w+)n't\b", r"\1 not", cleaned)
    return tuple(TOKEN.findall(cleaned))


def normalize(text):
    return tuple(ALIASES.get(token, token) for token in tokens(text))


def features(text):
    words = normalize(text)
    bigrams = [f"{left}_{right}" for left, right in zip(words, words[1:])
               if left not in PUNCT and right not in PUNCT]
    return [word for word in words if word not in PUNCT] + bigrams


def duplicate_key(text):
    return " ".join(token for token in normalize(text) if token not in PUNCT)


def spreadsheet_text(text):
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text
