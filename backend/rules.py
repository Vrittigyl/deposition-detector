"""Deterministic impeachment classifier. No model calls.

Rule order is the order in the spec, so a hedged time gap inside the memory
tolerance is a FRE 403 false positive before it can be called a Wigmore shift.
That is what lets the tolerance slider move borderline pairs between
FALSE_POSITIVE and INFERENTIAL without another model call.
"""

from __future__ import annotations

import math
import re

HEDGE_RE = re.compile(
    r"around|maybe|i think|or something|might|probably",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "from", "with", "that", "this", "it", "is", "was", "were", "be", "been",
    "am", "are", "i", "you", "he", "she", "we", "they", "my", "your", "his",
    "her", "our", "not", "no", "yes", "did", "do", "does", "doing", "when",
    "what", "where", "who", "how", "which", "there", "then", "than", "as",
    "if", "so", "but", "about", "into", "also", "only", "any", "had", "have",
    "has", "its", "me", "him", "them", "like",
}

# Hedge tokens are scored by the penalty, not as shared subject matter.
HEDGE_TOKENS = {"around", "maybe", "think", "something", "might", "probably"}

BASE = {"DIRECT": 55, "INFERENTIAL": 40, "FALSE_POSITIVE": 20}


def evaluate_pairs(pairs: list[dict], tolerance_mins: int = 30) -> dict:
    tolerance = max(0, int(tolerance_mins))
    actionable: list[dict] = []
    filtered: list[dict] = []

    for index, pair in enumerate(pairs or []):
        if not isinstance(pair, dict):
            continue
        rel = str(pair.get("rel") or "").strip().upper()
        if rel == "CONSISTENT":
            continue

        quote1 = str(pair.get("quote1") or "")
        quote2 = str(pair.get("quote2") or "")
        stance1 = _stance(pair.get("stance1"))
        stance2 = _stance(pair.get("stance2"))
        t1 = _minutes(pair.get("t1"))
        t2 = _minutes(pair.get("t2"))
        hedged1 = _is_hedged(quote1, pair.get("approx1"))
        hedged2 = _is_hedged(quote2, pair.get("approx2"))
        time_diff = abs(t1 - t2) if t1 is not None and t2 is not None else None
        stance_conflict = bool(stance1 and stance2 and stance1 != stance2)

        # Rule 1 — FRE 403 collateral variance.
        if rel == "COMPATIBLE_ADDITION" or (
            time_diff is not None
            and time_diff <= tolerance
            and (hedged1 or hedged2)
        ):
            classification = "FALSE_POSITIVE"
            legal_rule = "FRE 403"
        # Rule 2 — FRE 613(b) direct repugnancy.
        elif rel == "POLARITY_FLIP" or stance_conflict:
            classification = "DIRECT"
            legal_rule = "FRE 613(b)"
        # Rule 3 — Wigmore material shift.
        elif rel in {"TIME_SHIFT", "EPISTEMIC_RETREAT"}:
            classification = "INFERENTIAL"
            legal_rule = "Wigmore"
        else:
            classification = "FALSE_POSITIVE"
            legal_rule = "FRE 403"

        entity_pts = _round(_jaccard(quote1, quote2) * 25)
        if time_diff is not None and time_diff > tolerance:
            time_pts = min(20, _round((time_diff / 90) * 20))
        else:
            time_pts = 10
        hedge_penalty = -7 * (int(hedged1) + int(hedged2))
        base = BASE[classification]
        confidence = max(5, min(98, base + entity_pts + time_pts + hedge_penalty))

        topic = str(pair.get("topic") or f"pair_{index + 1}")
        item = {
            "uid": f"{index}:{topic}",
            "topic": topic,
            "q1": str(pair.get("q1") or ""),
            "quote1": quote1,
            "stance1": stance1 or "",
            "t1": t1,
            "approx1": _as_bool(pair.get("approx1")),
            "q2": str(pair.get("q2") or ""),
            "quote2": quote2,
            "stance2": stance2 or "",
            "t2": t2,
            "approx2": _as_bool(pair.get("approx2")),
            "rel": rel,
            "classification": classification,
            "legal_rule": legal_rule,
            "confidence": confidence,
            "time_diff": time_diff,
            "hedged1": hedged1,
            "hedged2": hedged2,
            "breakdown": {
                "base": base,
                "entity_pts": entity_pts,
                "time_pts": time_pts,
                "hedge_penalty": hedge_penalty,
            },
            "reasoning": _reasoning(
                topic=topic,
                rel=rel,
                classification=classification,
                quote1=quote1,
                quote2=quote2,
                t1=t1,
                t2=t2,
                time_diff=time_diff,
                hedged1=hedged1,
                hedged2=hedged2,
                tolerance=tolerance,
            ),
        }
        if classification == "FALSE_POSITIVE":
            filtered.append(item)
        else:
            actionable.append(item)

    actionable.sort(key=lambda item: item["confidence"], reverse=True)
    filtered.sort(key=lambda item: item["confidence"], reverse=True)
    return {"actionable": actionable, "filtered": filtered, "raw_pairs": pairs}


def _reasoning(
    *,
    topic: str,
    rel: str,
    classification: str,
    quote1: str,
    quote2: str,
    t1: int | None,
    t2: int | None,
    time_diff: int | None,
    hedged1: bool,
    hedged2: bool,
    tolerance: int,
) -> str:
    subject = topic.replace("_", " ") or "this point"
    if classification == "DIRECT":
        return (
            f"On {subject}, the answers cannot both be true. "
            f'One states "{quote1}" and the other states "{quote2}". '
            "That is direct repugnancy. FRE 613(b) allows the prior statement "
            "to impeach the witness once the witness has a chance to explain or deny it."
        )
    if classification == "INFERENTIAL" and rel == "EPISTEMIC_RETREAT":
        return (
            f'On {subject}, the witness does not flatly deny the earlier account ("{quote1}") '
            f'but retreats from it into a hedge ("{quote2}"). '
            "Wigmore treats that drop in certainty as a material inferential inconsistency."
        )
    if classification == "INFERENTIAL":
        return (
            f"Both answers address {subject}, but the times differ by {_gap(time_diff, t1, t2)}, "
            f"outside the {tolerance}-minute memory tolerance. "
            "The shift supports an inference that the accounts cannot both be right. "
            "Wigmore allows impeachment on that material inconsistency without a yes-or-no flip."
        )
    if rel == "COMPATIBLE_ADDITION":
        return (
            f'The later answer ("{quote2}") adds a fact and does not take back '
            f'the earlier answer ("{quote1}"). '
            "The two can be true together. FRE 403 keeps this collateral addition "
            "out of the impeachment sequence."
        )
    hedge = " At least one answer is hedged." if (hedged1 or hedged2) else ""
    if rel in {"TIME_SHIFT", "EPISTEMIC_RETREAT", "POLARITY_FLIP", "COMPATIBLE_ADDITION"}:
        return (
            f"The stated times differ by {_gap(time_diff, t1, t2)}, "
            f"inside the {tolerance}-minute memory tolerance.{hedge} "
            "FRE 403 treats that as a non-material variance, not a contradiction worth confronting."
        )
    return (
        "This pair does not meet the direct-repugnancy or material-shift tests, "
        "so it stays off the impeachment list under FRE 403."
    )


def _gap(time_diff: int | None, t1: int | None, t2: int | None) -> str:
    if time_diff is None:
        return "an unstated interval"
    clocks = ""
    left, right = _clock(t1), _clock(t2)
    if left and right:
        clocks = f" ({left} versus {right})"
    unit = "minute" if time_diff == 1 else "minutes"
    return f"{time_diff} {unit}{clocks}"


def _clock(minutes: int | None) -> str | None:
    if minutes is None:
        return None
    hours, mins = divmod(int(minutes), 60)
    hours = hours % 24
    suffix = "a.m." if hours < 12 else "p.m."
    hour12 = hours % 12 or 12
    return f"{hour12}:{mins:02d} {suffix}"


def _is_hedged(quote: str, approx_flag: object) -> bool:
    if _as_bool(approx_flag):
        return True
    return bool(HEDGE_RE.search(quote or ""))


def _jaccard(left: str, right: str) -> float:
    a = _keywords(left)
    b = _keywords(right)
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        token
        for token in tokens
        if len(token) >= 3 and token not in STOPWORDS and token not in HEDGE_TOKENS
    }


def _stance(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in {"ASSERTION", "DENIAL"}:
        return text
    return None


def _minutes(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower()
    if text in {"", "null", "none"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def _round(value: float) -> int:
    return int(math.floor(float(value) + 0.5))
