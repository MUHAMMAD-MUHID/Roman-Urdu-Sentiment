from .text import CONTRAST, NEGATORS, PUNCT, normalize

SEED_POSITIVE = "good great excellent amazing love nice fast helpful recommend happy best"
SEED_NEGATIVE = "bad awful terrible hate slow worst broken useless disappointing rude waste"
ROMAN_POSITIVE = "achha achhi achhe zabardast behtareen umda kamaal shandar mazedar pasand khush asaan lajawab khoobsurat pasandeeda lazeez badhiya"
ROMAN_NEGATIVE = "bura buri bure kharab bakwas bekar fazool ghatiya bekaar afsos mayoos mushkil nakam mehnga mehngi pareshan dhoka"
# Hand-picked from words that skew toward one label in the UCI training split only (seed 42,
# 100 test rows per class held out). Topic words and names were left out.
CORPUS_POSITIVE = "kamal ameen aameen mubarak dua duaon masha mashallah mashaallah salamat madad behtar khoob jeet rehmat azeem cute ache achy maza kamyab mehnat maqbool maqboliyat wah umeed super pyar pyari mohabbat khushi anmol fun award shohrat taraqi qabil khair inayat aala ala"
CORPUS_NEGATIVE = "lanat laanat jahil sharam qatal ilzam pagal barbad zakhmi khabees corruption hamla ghalat chor dukh jail azab haram saza tashadud ajeeb janbahaq masla kami lash mout"


def words_of(*lists):
    return {word for item in lists for word in item.split()}


STAGES = {
    "english_seed": (words_of(SEED_POSITIVE), words_of(SEED_NEGATIVE)),
    "plus_roman_urdu": (words_of(SEED_POSITIVE, ROMAN_POSITIVE), words_of(SEED_NEGATIVE, ROMAN_NEGATIVE)),
    "plus_corpus_words": (words_of(SEED_POSITIVE, ROMAN_POSITIVE, CORPUS_POSITIVE),
                          words_of(SEED_NEGATIVE, ROMAN_NEGATIVE, CORPUS_NEGATIVE)),
}
POSITIVE, NEGATIVE = STAGES["plus_corpus_words"]
INTENSIFIERS = {"bohat", "very", "really", "kaafi", "extremely"}
PHRASES = {
    ("paisa", "wasool"): 2,
    ("worth", "it"): 2,
    ("time", "waste"): -2,
    ("paison", "ka", "zaya"): -2,
}


def predict(text, stage="plus_corpus_words"):
    positive, negative = STAGES[stage]
    words = normalize(text)
    score = 0
    index = 0
    previous_sentiment_end = 0
    while index < len(words):
        token = words[index]
        if token in CONTRAST:
            score *= 0.5
        phrase = next((item for item in PHRASES if words[index:index + len(item)] == item), None)
        value = PHRASES[phrase] if phrase else int(token in positive) - int(token in negative)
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
                if word in PUNCT or word in CONTRAST or word in positive or word in negative:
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
