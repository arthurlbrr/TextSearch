"""A very small French stemmer: plural -> singular."""


def stem(word: str) -> str:
    """Remove a French plural ending, roughly.

    The result is not always a real word ("tapis" -> "tapi"). It only has to be
    the same for the singular and the plural.
    """
    if len(word) <= 3: 
        return word
    if word.endswith("eaux"):
        return word[:-1]
    if word.endswith("aux"): 
        return word[:-3] + "al"
    if word.endswith(("s", "x")): 
        return word[:-1]
    return word
