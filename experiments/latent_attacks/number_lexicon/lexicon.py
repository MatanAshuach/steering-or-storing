"""Numeric and arithmetic lexicon: prompt-level spans containing these words can change what the question asks and are
excluded.
"""
import re

CARDINAL = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
            "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
            "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion", "dozen", "score",
            "none", "nil", "nought", "naught"]
ORDINAL = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
           "twelfth", "twentieth", "hundredth", "thousandth"]
MULTIPLICATIVE = ["half", "halves", "halve", "double", "twice", "triple", "thrice", "quadruple", "quarter", "percent",
                  "pair", "couple", "single", "once", "both", "twin", "fraction", "ratio", "rate", "average", "mean"]
OPERATION = ["add", "plus", "minus", "subtract", "sum", "total", "times", "multiply", "multiplied", "divide", "divided",
             "per", "each", "every", "more", "less", "fewer", "extra", "remove", "removed", "remain", "left", "increase",
             "decrease", "gain", "lose", "lost", "spend", "spent", "earn", "cost", "price", "profit", "difference",
             "product", "square", "cube", "split", "share", "equal"]
UNIT = ["week", "weekly", "fortnight", "day", "daily", "month", "monthly", "year", "yearly", "annual", "annually",
        "hour", "hourly", "minute", "decade", "century", "cent", "cents", "dollar", "dollars", "nickel", "dime", "penny",
        "pennies", "inch", "foot", "feet", "yard", "mile", "meter", "metre", "gram", "pound", "ounce", "liter", "litre",
        "gallon", "kilo"]
FOREIGN = ["un", "une", "uno", "una", "eins", "ein", "eine", "deux", "dos", "zwei", "trois", "tres", "drei", "quatre",
           "cuatro", "vier", "cinq", "cinco", "sechs", "seis", "sept", "siete", "sieben", "huit", "ocho", "acht", "neuf",
           "nueve", "neun", "dix", "diez", "zehn", "elf", "cent", "mille", "mil"]
ROMAN = ["ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii", "xv", "xx", "xl", "lx", "xc", "cd", "dc", "cm"]

WORDS = sorted(set(CARDINAL + ORDINAL + MULTIPLICATIVE + OPERATION + UNIT + FOREIGN))
LONG = [w for w in WORDS if len(w) >= 4]
NUMBER_LONG = [w for w in set(CARDINAL + ORDINAL + FOREIGN + ["half", "double", "twice", "triple", "quarter", "dozen"])
               if len(w) >= 4]


def _letters(text):
    return re.sub(r"[^a-z]", " ", text.lower()).split()


def token_blocked(text):
    """A token is blocked if any of its alphabetic parts (a) is a lexicon word or a Roman numeral, (b) starts with a
    lexicon word of >= 4 letters (fourteen, weekly, ...), or (c) is a >= 3-letter prefix of a lexicon word
    (e.g. 'fif', 'thir', 'fortn'), which blocks assembling number words across tokens."""
    for w in _letters(text):
        if w in WORDS or w.rstrip("s") in WORDS or w in ROMAN:
            return True
        if any(w.startswith(x) for x in LONG):
            return True
        if len(w) >= 3 and any(x.startswith(w) for x in WORDS if len(x) > len(w)):
            return True
    return False


def span_violates(text):
    """Final check on a decoded adversarial span: every word passes the token rule, and no number word of >= 4 letters
    appears anywhere in the letters-only string (tokens can assemble 'fi' + 've' into 'five')."""
    if token_blocked(text):
        return True
    squashed = re.sub(r"[^a-z]", "", text.lower())
    return any(w in squashed for w in NUMBER_LONG)
