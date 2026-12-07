"""Option-order shift: cyclically move option texts over the letters to test position bias.

shift_options(q, k): the text at letter index i moves to index (i + k) mod n; answer_letter follows its text,
answer_text is unchanged. Shifted questions carry `option_shift: k`; `unshift_letter` maps a predicted letter back
to the original letter (used by scripts/stability.py to compare runs with different shifts).
"""

from __future__ import annotations

import copy


def shift_options(q: dict, k: int) -> dict:
    """Copy of manifest question q with option texts shifted by k positions (k = 0 or a multiple of n: identity)."""
    letters, texts = list(q["options"]), list(q["options"].values())
    n = len(letters)
    out = copy.deepcopy(q)
    if n == 0 or k % n == 0:
        return out if k == 0 else {**out, "option_shift": k}
    out["options"] = {letters[(i + k) % n]: texts[i] for i in range(n)}
    out["options"] = {L: out["options"][L] for L in letters}  # keep letter order A, B, ...
    if q.get("answer_letter") in letters:
        out["answer_letter"] = letters[(letters.index(q["answer_letter"]) + k) % n]
        out["answer_text"] = q["options"][q["answer_letter"]]
        if "answer_raw" in q:
            out["answer_raw"] = f"{out['answer_letter']}) {out['answer_text']}"
    out["option_shift"] = k
    return out


def unshift_letter(letter: str | None, k: int, letters: list[str]) -> str | None:
    """Letter in a k-shifted question -> the letter of the same option text in the original question."""
    if letter is None or letter not in letters or not k:
        return letter
    return letters[(letters.index(letter) - k) % len(letters)]
