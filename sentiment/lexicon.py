from .text import CONTRAST, NEGATORS, PUNCT, normalize

SEED_POSITIVE = "good great excellent amazing love nice fast helpful recommend happy best"
SEED_NEGATIVE = "bad awful terrible hate slow worst broken useless disappointing rude waste"
ROMAN_POSITIVE = "achha achhi achhe zabardast behtareen umda kamaal shandar mazedar pasand khush asaan lajawab khoobsurat pasandeeda lazeez badhiya"
ROMAN_NEGATIVE = "bura buri bure kharab bakwas bekar fazool ghatiya bekaar afsos mayoos mushkil nakam mehnga mehngi pareshan dhoka"
POSITIVE = set((SEED_POSITIVE + " " + ROMAN_POSITIVE).split())
NEGATIVE = set((SEED_NEGATIVE + " " + ROMAN_NEGATIVE).split())
INTENSIFIERS = {"bohat", "very", "really", "kaafi", "extremely"}
PHRASES = {
    ("paisa", "wasool"): 2,
    ("worth", "it"): 2,
    ("time", "waste"): -2,
    ("paison", "ka", "zaya"): -2,
}


def predict(text):
    words = normalize(text)
    score = 0
    index = 0
    previous_sentiment_end = 0
    while index < len(words):
        token = words[index]
        if token in CONTRAST:
            score *= 0.5
        phrase = next((item for item in PHRASES if words[index:index + len(item)] == item), None)
        value = PHRASES[phrase] if phrase else int(token in POSITIVE) - int(token in NEGATIVE)
        end = index + (len(phrase) if phrase else 1)
        if value:
            before = words[max(previous_sentiment_end, index - 3):index]
            after = words[end:end + 3]
            start = 0
            for position, word in enumerate(before):
                if word in PUNCT or word in CONTRAST:
                    start = position + 1
            before = before[start:]
            for position, word in enumerate(after):
                if word in PUNCT or word in CONTRAST or word in POSITIVE or word in NEGATIVE:
                    after = after[:position]
                    break
            if any(word in NEGATORS for word in before) or "nahi" in after:
                value *= -1
                if "nahi" in after:
                    end += after.index("nahi") + 1
            if any(word in INTENSIFIERS for word in before[-2:]):
                value *= 2
            score += value
            previous_sentiment_end = end
        index = end
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"
