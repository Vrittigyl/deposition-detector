"""Perception only. The model returns claim pairs. It does not score or rule."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy

from groq import Groq

from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # Points to deposition-detector/
load_dotenv(ROOT / ".env", override=True)
DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "qwen/qwen3.8-27b"

SAMPLE_TRANSCRIPT_1 = """DEPOSITION OF MARCUS WEBB
March 14, 2023
Harborline Logistics, night-shift incident

Q. Please state your name for the record.
A. Marcus Webb.

Q. What was your job in March of 2023?
A. I was the night supervisor at the Harborline warehouse.

Q. Did you see Dana Ruiz in the loading yard that night?
A. Yes. I saw Dana Ruiz by the bay door.

Q. What time did you leave the building?
A. I left the building at 7:00 p.m.

Q. When did dispatch call you?
A. I got the call from dispatch at 9:15 p.m., maybe.

Q. When did the alarm go off?
A. The alarm went off at 8:00 p.m.

Q. Was the forklift still running when you reached aisle four?
A. The forklift was definitely still running.

Q. Did you speak with the security guard?
A. I spoke with the security guard.
"""

SAMPLE_TRANSCRIPT_2 = """DEPOSITION OF MARCUS WEBB
September 22, 2023
Harborline Logistics, night-shift incident

Q. Please state your name for the record.
A. Marcus Webb.

Q. What was your job in March of 2023?
A. I was the night supervisor at the Harborline warehouse.

Q. Did you see Dana Ruiz in the loading yard that night?
A. No. I did not see Dana Ruiz at any point.

Q. What time did you leave the building?
A. I left around 10:30 p.m.

Q. When did dispatch call you?
A. The dispatch call came at 10:00 p.m.

Q. When did the alarm go off?
A. I think the alarm was at 8:20 p.m.

Q. Was the forklift still running when you reached aisle four?
A. I think the forklift was still running, or something like that.

Q. Did you speak with the security guard?
A. I spoke with the security guard and I also signed the log.
"""

# 7:00 p.m. = 1140, 8:00 p.m. = 1200, 8:20 p.m. = 1220,
# 9:15 p.m. = 1275, 10:00 p.m. = 1320, 10:30 p.m. = 1350.
MOCK_EXTRACTED_PAIRS = [
    {
        "topic": "dana_ruiz_presence",
        "q1": "Did you see Dana Ruiz in the loading yard that night?",
        "quote1": "Yes. I saw Dana Ruiz by the bay door.",
        "stance1": "ASSERTION",
        "t1": None,
        "approx1": False,
        "q2": "Did you see Dana Ruiz in the loading yard that night?",
        "quote2": "No. I did not see Dana Ruiz at any point.",
        "stance2": "DENIAL",
        "t2": None,
        "approx2": False,
        "rel": "POLARITY_FLIP",
    },
    {
        "topic": "departure_time",
        "q1": "What time did you leave the building?",
        "quote1": "I left the building at 7:00 p.m.",
        "stance1": "ASSERTION",
        "t1": 1140,
        "approx1": False,
        "q2": "What time did you leave the building?",
        "quote2": "I left around 10:30 p.m.",
        "stance2": "ASSERTION",
        "t2": 1350,
        "approx2": True,
        "rel": "TIME_SHIFT",
    },
    {
        "topic": "dispatch_call",
        "q1": "When did dispatch call you?",
        "quote1": "I got the call from dispatch at 9:15 p.m., maybe.",
        "stance1": "ASSERTION",
        "t1": 1275,
        "approx1": True,
        "q2": "When did dispatch call you?",
        "quote2": "The dispatch call came at 10:00 p.m.",
        "stance2": "ASSERTION",
        "t2": 1320,
        "approx2": False,
        "rel": "TIME_SHIFT",
    },
    {
        "topic": "alarm_time",
        "q1": "When did the alarm go off?",
        "quote1": "The alarm went off at 8:00 p.m.",
        "stance1": "ASSERTION",
        "t1": 1200,
        "approx1": False,
        "q2": "When did the alarm go off?",
        "quote2": "I think the alarm was at 8:20 p.m.",
        "stance2": "ASSERTION",
        "t2": 1220,
        "approx2": True,
        "rel": "TIME_SHIFT",
    },
    {
        "topic": "forklift_running",
        "q1": "Was the forklift still running when you reached aisle four?",
        "quote1": "The forklift was definitely still running.",
        "stance1": "ASSERTION",
        "t1": None,
        "approx1": False,
        "q2": "Was the forklift still running when you reached aisle four?",
        "quote2": "I think the forklift was still running, or something like that.",
        "stance2": "ASSERTION",
        "t2": None,
        "approx2": True,
        "rel": "EPISTEMIC_RETREAT",
    },
    {
        "topic": "security_guard_contact",
        "q1": "Did you speak with the security guard?",
        "quote1": "I spoke with the security guard.",
        "stance1": "ASSERTION",
        "t1": None,
        "approx1": False,
        "q2": "Did you speak with the security guard?",
        "quote2": "I spoke with the security guard and I also signed the log.",
        "stance2": "ASSERTION",
        "t2": None,
        "approx2": False,
        "rel": "COMPATIBLE_ADDITION",
    },
    {
        "topic": "job_title",
        "q1": "What was your job in March of 2023?",
        "quote1": "I was the night supervisor at the Harborline warehouse.",
        "stance1": "ASSERTION",
        "t1": None,
        "approx1": False,
        "q2": "What was your job in March of 2023?",
        "quote2": "I was the night supervisor at the Harborline warehouse.",
        "stance2": "ASSERTION",
        "t2": None,
        "approx2": False,
        "rel": "CONSISTENT",
    },
]

SYSTEM_PROMPT = """You compare two deposition transcripts and return JSON only.
Shape: {"pairs":[...]} with no scores, no legal rulings, and no markdown.
Each item uses only these keys:
topic (short snake_case),
q1, quote1, stance1 ("ASSERTION" or "DENIAL"), t1 (integer minutes from midnight, or null), approx1 (boolean),
q2, quote2, stance2, t2, approx2,
rel ("POLARITY_FLIP" or "TIME_SHIFT" or "EPISTEMIC_RETREAT" or "COMPATIBLE_ADDITION" or "CONSISTENT").
quote1 must be an exact contiguous substring of the witness's words in Transcript 1.
quote2 must be an exact contiguous substring of the witness's words in Transcript 2.
q1 and q2 are the questions that drew those answers, copied exactly, without the Q. label.
t1 and t2 convert a clock time stated in that answer. 7:00 p.m. = 1140. 10:30 p.m. = 1350. Midnight = 1440.
Use null when that answer states no clock time.
approx is true only when that answer hedges (around, maybe, I think, or something, might, probably).
POLARITY_FLIP: one answer asserts a fact and the other denies it.
TIME_SHIFT: same event, different clock time, same direction of claim.
EPISTEMIC_RETREAT: the claim stays, but certainty collapses into a hedge, with no flat denial. Use the same stance on both sides.
COMPATIBLE_ADDITION: the later answer adds a fact and does not retract the earlier one.
CONSISTENT: the answers do not materially differ.
One pair per comparable topic. Skip pleasantries.
"""


class ExtractionError(Exception):
    pass


def extract_claim_pairs(transcript_1: str, transcript_2: str) -> tuple[list[dict], str]:
    first = transcript_1 or ""
    second = transcript_2 or ""
    if not first.strip() or not second.strip():
        raise ExtractionError("Both transcripts are required.")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        if _is_webb_sample(first, second):
            return deepcopy(MOCK_EXTRACTED_PAIRS), "mock"
        raise ExtractionError(
            "GROQ_API_KEY is not set. Add it to .env to analyze transcripts "
            "other than the included Marcus Webb sample, or restore that sample."
        )

    client = Groq(
        api_key=api_key,
    )
    primary = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    models = [primary]
    if FALLBACK_MODEL not in models:
        models.append(FALLBACK_MODEL)

    errors: list[str] = []
    for model in models:
        try:
            pairs = _call_model(client, model, first, second)
            return pairs, f"groq:{model}"
        except Exception as exc:  # noqa: BLE001 — surface a clean message, then try the fallback model.
            errors.append(f"{model}: {_public_error(exc)}")
    raise ExtractionError("Groq extraction failed. " + " | ".join(errors))


def _call_model(client: Groq, model: str, transcript_1: str, transcript_2: str) -> list[dict]:
    user = f"Transcript 1:\n{transcript_1}\n\nTranscript 2:\n{transcript_2}"
    try:
        content = _complete(client, model, user, json_mode=True)
    except Exception as exc:
        message = str(exc).lower()
        if "response_format" not in message and "json" not in message:
            raise
        content = _complete(client, model, user, json_mode=False)
    return _parse_pairs(content)


def _complete(client: Groq, model: str, user: str, json_mode: bool) -> str:
    kwargs = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _parse_pairs(content: str) -> list[dict]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionError("The model did not return JSON.") from exc
    raw_pairs = payload.get("pairs", []) if isinstance(payload, dict) else []
    if not isinstance(raw_pairs, list):
        raise ExtractionError("The model JSON did not contain a pairs array.")

    pairs: list[dict] = []
    allowed_rel = {
        "POLARITY_FLIP",
        "TIME_SHIFT",
        "EPISTEMIC_RETREAT",
        "COMPATIBLE_ADDITION",
        "CONSISTENT",
    }
    for item in raw_pairs:
        if not isinstance(item, dict):
            continue
        rel = str(item.get("rel") or "").strip().upper()
        if rel not in allowed_rel:
            continue
        stance1 = str(item.get("stance1") or "").strip().upper()
        stance2 = str(item.get("stance2") or "").strip().upper()
        if stance1 not in {"ASSERTION", "DENIAL"} or stance2 not in {"ASSERTION", "DENIAL"}:
            continue
        quote1 = str(item.get("quote1") or "").strip()
        quote2 = str(item.get("quote2") or "").strip()
        if not quote1 or not quote2:
            continue
        pairs.append(
            {
                "topic": str(item.get("topic") or "untitled").strip().replace(" ", "_").lower(),
                "q1": str(item.get("q1") or "").strip(),
                "quote1": quote1,
                "stance1": stance1,
                "t1": _nullable_int(item.get("t1")),
                "approx1": _as_bool(item.get("approx1")),
                "q2": str(item.get("q2") or "").strip(),
                "quote2": quote2,
                "stance2": stance2,
                "t2": _nullable_int(item.get("t2")),
                "approx2": _as_bool(item.get("approx2")),
                "rel": rel,
            }
        )
    return pairs


def _nullable_int(value: object) -> int | None:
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
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _is_webb_sample(transcript_1: str, transcript_2: str) -> bool:
    return _norm(transcript_1) == _norm(SAMPLE_TRANSCRIPT_1) and _norm(transcript_2) == _norm(
        SAMPLE_TRANSCRIPT_2
    )


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _public_error(exc: Exception) -> str:
    text = str(exc)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        text = text.replace(key, "[redacted]")
    return text[:400]
