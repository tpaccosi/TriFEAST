"""Term normalization — copied unchanged from food_genre_exploration_real.ipynb (section 2)."""
import re

NORMALIZE = True
FILTER = True          # turn the label filter on/off
MIN_LETTERS = 3        # drop labels with fewer than 3 letters...
KEEP_SHORT = {"ox"}    # ...except these real words

# characters replaced before anything else
CHAR_MAP = {"ſ": "s", "&": " and ", "æ": "ae", "œ": "oe"}

# determiners removed at the start of a label ("the oranges" -> "orange")
STOP_START = {
    "the", "a", "an", "some", "any", "of", "their", "his", "her", "its", "your",
    "this", "that", "these", "those",
    # historical
    "ye", "yt", "yr", "thy", "thine",
}

# labels made ONLY of these words are dropped
FUNCTION_WORDS = STOP_START | {
    # articles / determiners / quantifiers
    "every", "each", "all", "both", "either", "neither", "no", "none", "much", "many",
    "more", "most", "less", "few", "several", "such", "other", "another", "same",
    # pronouns
    "i", "me", "my", "mine", "you", "yours", "he", "him", "she", "hers", "it",
    "we", "us", "our", "ours", "they", "them", "theirs", "who", "whom", "whose",
    "which", "what", "one", "ones", "myself", "itself", "themselves",
    # prepositions
    "in", "on", "at", "to", "for", "from", "by", "with", "without", "into", "onto",
    "upon", "about", "above", "below", "under", "over", "after", "before", "between",
    "through", "during", "against", "among", "within", "off", "out", "up", "down",
    "per", "via", "till", "until", "towards", "toward",
    # conjunctions / function adverbs
    "and", "or", "but", "nor", "so", "yet", "if", "then", "than", "as", "because",
    "while", "when", "where", "how", "not", "also", "too", "very", "just", "only",
    "there", "here", "else", "etc",
    # auxiliaries / modals
    "be", "is", "am", "are", "was", "were", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could",
    "may", "might", "must",

    # --- historical forms ---
    # archaic pronouns / determiners
    "thee", "thou", "yon", "yonder", "hee", "shee", "mee", "wee", "em",
    # auxiliaries and -st / -th verb forms
    "hath", "doth", "hast", "dost", "hadst", "didst", "art", "wert", "shalt",
    "wilt", "canst", "couldst", "wouldst", "shouldst", "mayst", "mightst",
    "haue", "hauing", "doe", "doeth", "bee", "beene", "bin", "ben",
    # archaic prepositions / conjunctions, or u/v spellings
    "unto", "vnto", "vpon", "vnder", "vntill", "ouer", "euery", "euen",
    "betwixt", "amongst", "whilst", "ere", "tho", "thro", "nigh", "anon",
    "ffor", "fro", "soe", "noe", "onely", "els", "allso",
    # pronominal adverbs
    "thereof", "therein", "thereto", "thereon", "therewith", "thereupon",
    "whereof", "wherein", "whereto", "whereon", "wherewith", "whereupon",
    "hereof", "herein", "hereto", "hither", "thither", "whither",
    "hence", "thence", "whence",
    # manuscript abbreviations
    "wch", "wth", "wthout", "yu", "yow", "sd",   # sd = "said"
}
# NB: "bee", "doe", "wee", "art", "ben" are ambiguous (bee, female deer, small, art):
# remove them if they occur in the corpus as standalone ingredients/objects.

# function words cut off at the END of a span (truncated annotations: "juice of", "yolks of the")
TRAIL_STOP = {"of", "the", "a", "an", "and", "or", "with", "in", "to", "for", "de", "d"}

VARIANTS = {
    # "spelling": "standard form"  (applied to every word, also inside hyphen compounds: "lemmon-peel")
    "sugre": "sugar", "suger": "sugar",
    "hony": "honey", "hunny": "honey",
    "vinegre": "vinegar", "vineger": "vinegar",
    "limon": "lemon", "lemmon": "lemon",
    "orenge": "orange",
    # historical spellings
    "shalot": "shallot", "garlick": "garlic", "garliek": "garlic", "goosberry": "gooseberry",
    "gravey": "gravy", "pye": "pie", "soop": "soup", "sallad": "salad", "spinage": "spinach",
    "pidgeon": "pigeon", "mackarel": "mackerel", "oister": "oyster", "apricock": "apricot",
    "carraway": "caraway", "sallery": "celery", "sallary": "celery", "chesnut": "chestnut",
    "rasberry": "raspberry", "cardimum": "cardamom", "curran": "currant", "codlin": "codling",
    "sassafra": "sassafras", "allum": "alum", "allom": "alum", "poultis": "poultice",
    "morille": "morel", "morilla": "morel", "piony": "peony", "plumb": "plum", "calory": "calorie",
    "chiccory": "chicory", "sagoe": "sago", "berberry": "barberry", "brocoli": "broccoli",
    "marygold": "marigold", "catchup": "ketchup", "katchep": "ketchup", "mangoe": "mango",
    "collyflower": "cauliflower", "caulyflower": "cauliflower", "rabbet": "rabbit", "cummin": "cumin",
    "cumming": "cumin", "marmelade": "marmalade", "tansey": "tansy", "mackeroon": "macaroon",
    "ramakin": "ramekin", "anniseed": "aniseed", "turmerick": "turmeric", "bisket": "biscuit",
    "artichoak": "artichoke", "artichaut": "artichoke", "speedwel": "speedwell", "gallingal": "galangal",
    "chily": "chili", "turbut": "turbot", "turbit": "turbot", "gelly": "jelly", "gerkin": "gherkin",
    "horsehound": "horehound", "squil": "squill", "cinquefoile": "cinquefoil", "rhubard": "rhubarb",
    "celendine": "celandine", "cellandine": "celandine", "damascen": "damson", "sena": "senna",
    "guajac": "guaiacum", "mastick": "mastic", "potatoe": "potato", "plantane": "plantain",
    "harslet": "haslet", "chardoon": "cardoon", "cedrate": "citron", "sippit": "sippet",
    "caffein": "caffeine", "armoniack": "ammoniac", "brussel": "brussels",
    # OCR errors (long s read as f, etc.)
    "parfly": "parsley", "parfiy": "parsley", "parlly": "parsley", "oifler": "oyster",
    "rafberry": "raspberry", "hyftop": "hyssop", "sastafra": "sassafras", "creffe": "cress",
    "crefy": "cress", "crefle": "cress", "annifeed": "aniseed", "turraerick": "turmeric",
    "buglof": "bugloss", "purflain": "purslane", "houfeleek": "houseleek", "miffelto": "mistletoe",
    "ambergreefe": "ambergris", "scurvygraf": "scurvy grass", "scurvygral": "scurvy grass",
    # words written together
    "bayleave": "bay leaf", "pearlbarley": "pearl barley", "almondmilk": "almond milk",
    "woodbetony": "wood betony", "loafsugar": "loaf sugar", "salt-petre": "saltpetre",
}
KEEP_S = {"molasses", "lees", "greens", "oats", "grits", "chips", "sweets", "peas",   # do not strip the -s
          "sassafras", "asbestos", "ananas", "hippocras", "brussels", "species"}
IRREGULAR = {"leaves": "leaf", "loaves": "loaf", "halves": "half", "calves": "calf", "knives": "knife",
             "geese": "goose", "teeth": "tooth", "feet": "foot", "mice": "mouse", "children": "child"}


def singular(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w in KEEP_S or len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:          # berries -> berry (but pies -> pie)
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "toes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm(term):
    s = str(term).lower().replace("_", " ")             # _italics_ markup from e-texts
    for old, new in CHAR_MAP.items():
        s = s.replace(old, new)
    s = re.sub(r"\s*'\s*s\b", "", s)                    # possessive: "calf's foot", "calf ' s foot"
    t = [w.strip("'-") for w in re.sub(r"[^\w\s'-]", " ", s).split()]
    t = [w for w in t if w and w != "s"]
    if not NORMALIZE:
        return " ".join(t)
    while t and t[0] in STOP_START:
        t = t[1:]
    while t and t[-1] in TRAIL_STOP:                     # truncated spans: "juice of" -> "juice"
        t = t[:-1]
    if not t:
        return ""
    parts = t[-1].split("-")                             # plural only on the last word ("seville oranges"),
    parts[-1] = singular(parts[-1])                      # and on the last part of a compound ("bay-leaves")
    t[-1] = "-".join(parts)
    t = ["-".join(VARIANTS.get(p, p) for p in w.split("-")) for w in t]
    out = " ".join(t)
    return VARIANTS.get(out, out)


def is_valid(label):
    """False for labels that are too short, only punctuation/digits, or only function words."""
    if not label:
        return False
    if not FILTER:
        return True
    if sum(c.isalpha() for c in label) < MIN_LETTERS and label not in KEEP_SHORT:   # < 3 letters
        return False
    words = [w.strip("'-_") for w in label.split()]
    words = [w for w in words if w]
    if not words or all(w in FUNCTION_WORDS for w in words):
        return False
    return True


def items(cell):
    """'oranges|LEMONS|ye orange|and|..|thereof' -> ['orange', 'lemon', 'orange']"""
    if not isinstance(cell, str) or not cell:
        return []
    return [n for n in (norm(x) for x in cell.split("|")) if is_valid(n)]


def items_set(cell):
    return set(items(cell))
