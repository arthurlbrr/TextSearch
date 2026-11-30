"""Turn a text into a list of words."""

import re
import unicodedata

STOP_WORDS = frozenset(
    """
    a au aux avec ce ces d dans de des du elle en est et il ils j je l la le les
    leur lui m ma mais me mes mon n ne nos notre nous on ou par pas pour qu que
    qui s sa se ses son sont sur t ta te tes toi ton tu un une vos votre vous y
    """.split()
)

# Letters and digits only: \w without the underscore.
WORD_PATTERN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Return the words of text, without accents or stop words."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = text.lower().replace("œ", "oe").replace("æ", "ae")

    # NFD splits "é" into "e" + accent mark, then we drop the marks.
    decomposed = unicodedata.normalize("NFD", text)
    text = "".join(char for char in decomposed if not unicodedata.combining(char))

    return [word for word in WORD_PATTERN.findall(text) if word not in STOP_WORDS]
