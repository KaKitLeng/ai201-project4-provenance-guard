"""
Detection signals and combined scoring for Provenance Guard.

- Signal 1 (llm_signal): LLM-based classification via Groq (llama-3.3-70b-versatile),
  returning an `ai_probability` in [0, 1] (1.0 = very AI-like) plus a rationale.
- Signal 2 (stylometric_signal): pure-Python structural heuristics returning a
  `style_score` in [0, 1] (1.0 = very AI-like) from three normalized metrics.
- combine_scores: merges the two into one P(AI) confidence + three-band attribution,
  with the planning.md disagreement guard.

See planning.md section 1 (Detection Signals) and section 2 (Uncertainty Representation).
All functions are standalone and independently callable.
"""

import json
import os
import re
import statistics
import sys

from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from a .env file. The key is never hardcoded, printed, or logged.
load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You are a forensic text classifier. Judge whether a passage reads as "
    "human-written or AI-generated, considering semantic coherence, tonal "
    "uniformity, hedging, and evenness of argument. AI prose tends to be smooth, "
    "evenly weighted, hedge-heavy, and 'balanced', with few risks or rough edges. "
    "Respond with ONLY a JSON object of the exact form "
    '{"ai_probability": <number between 0 and 1>, "rationale": "<one sentence>"} '
    "where 1.0 means very AI-like and 0.0 means very human-like. "
    "Do not include markdown, code fences, or any text outside the JSON object."
)

# Returned when the API call or parsing fails: ambiguity resolves to "uncertain"
# (planning.md design principle) instead of crashing the caller.
NEUTRAL_RESULT = {
    "ai_probability": 0.5,
    "rationale": "parse failure, defaulted to uncertain",
}


def _strip_code_fences(raw: str) -> str:
    """Remove a surrounding markdown code fence (``` or ```json ... ```), if present."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def llm_signal(text: str) -> dict:
    """
    Run the Groq LLM signal on `text`.

    Returns {"ai_probability": <float in [0, 1]>, "rationale": "<one short sentence>"}.
    On any failure (API error, unparseable response), returns a neutral 0.5 result
    rather than raising, so this signal can never crash the caller.
    """
    try:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
        )
        raw = completion.choices[0].message.content
        parsed = json.loads(_strip_code_fences(raw))

        # Coerce and clamp defensively in case the model drifts out of [0, 1].
        probability = max(0.0, min(1.0, float(parsed["ai_probability"])))
        rationale = str(parsed.get("rationale", "")).strip() or "no rationale provided"
        return {"ai_probability": probability, "rationale": rationale}
    except Exception as exc:
        # Diagnostic to stderr to aid the standalone test below. The Groq client holds
        # the API key in request headers, so it is never part of these messages.
        print(f"[llm_signal] {type(exc).__name__}: {exc}", file=sys.stderr)
        return dict(NEUTRAL_RESULT)


# ---------------------------------------------------------------------------
# Signal 2: Stylometric heuristics (pure Python, no external NLP libraries).
# planning.md section 1 ("Signal 2") and section 5 (edge cases).
# ---------------------------------------------------------------------------

# Distinct punctuation types counted for the punctuation-variety metric. Few distinct
# types reads as uniform / AI-like; many distinct types reads as human.
_PUNCT_TYPES = (".", ",", ";", ":", "!", "?", "--", '"', "(", ")")


def _split_sentences(text: str) -> list[str]:
    """Rough sentence split on runs of . ! ? — a pure-Python heuristic, no NLP libs."""
    return [part.strip() for part in re.split(r"[.!?]+", text) if part.strip()]


def _tokenize_words(text: str) -> list[str]:
    """Lowercased alphanumeric word tokens, punctuation stripped (contractions get split)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def stylometric_signal(text: str) -> dict:
    """
    Signal 2: structural AI-likeness from three normalized stylometric metrics.

    Returns {"style_score": <float 0..1>, "metrics": {<raw values + sub-scores>}}, where
    style_score (1.0 = very AI-like) is the average of the three sub-scores below.

    SHORT-TEXT GUARD: stylometrics is statistically meaningless under ~3 sentences
    (planning.md section 5, edge case 3), so for fewer than 3 sentences we return a
    neutral 0.5 and flag "short_text": true rather than trusting a noisy score.
    """
    sentences = _split_sentences(text)
    sentence_count = len(sentences)

    if sentence_count < 3:
        return {
            "style_score": 0.5,
            "metrics": {
                "short_text": True,  # planning.md edge case: too short to score reliably
                "sentence_count": sentence_count,
            },
        }

    # --- Metric 1: sentence-length burstiness (stdev of per-sentence word counts) ---
    # Low variance reads as AI (uniform); high variance reads as human (bursty).
    word_counts = [len(s.split()) for s in sentences]
    length_stdev = statistics.pstdev(word_counts)
    # stdev >= 8 -> 0.0 (very human); stdev <= 2 -> 1.0 (very AI); linear in between.
    burstiness_sub = _clamp01((8.0 - length_stdev) / (8.0 - 2.0))

    # --- Metric 2: type-token ratio (vocabulary diversity) ---
    # NOTE: TTR falls naturally as text gets longer, so it is a rough signal. High
    # uniformity is not simply high or low TTR, so a MID-RANGE TTR is treated as human;
    # the score rises the further OUTSIDE the [0.45, 0.75] band the value falls.
    words = _tokenize_words(text)
    ttr = (len(set(words)) / len(words)) if words else 0.0
    if 0.45 <= ttr <= 0.75:
        ttr_sub = 0.0
    elif ttr < 0.45:
        ttr_sub = _clamp01((0.45 - ttr) / 0.20)  # scale: 0.20 outside the band -> 1.0
    else:
        ttr_sub = _clamp01((ttr - 0.75) / 0.20)

    # --- Metric 3: punctuation variety (count of distinct punctuation types present) ---
    distinct_punct = sum(1 for mark in _PUNCT_TYPES if mark in text)
    # >= 5 distinct -> 0.0 (human); <= 1 distinct -> 1.0 (AI); linear in between.
    punctuation_sub = _clamp01((5.0 - distinct_punct) / (5.0 - 1.0))

    # Flat average of the three sub-scores, each weighted equally.
    style_score = (burstiness_sub + ttr_sub + punctuation_sub) / 3.0

    return {
        "style_score": style_score,
        "metrics": {
            "short_text": False,
            "sentence_count": sentence_count,
            "sentence_length_stdev": length_stdev,
            "ttr": ttr,
            "distinct_punct_types": distinct_punct,
            "burstiness_subscore": burstiness_sub,
            "ttr_subscore": ttr_sub,
            "punctuation_subscore": punctuation_sub,
        },
    }


# ---------------------------------------------------------------------------
# Combined confidence scoring (planning.md sections 1 and 2).
# ---------------------------------------------------------------------------

def _attribution_from_confidence(confidence: float) -> str:
    """Three-band attribution from a P(AI) confidence (planning.md section 2 thresholds)."""
    if confidence >= 0.75:
        return "likely_ai"
    if confidence >= 0.45:
        return "uncertain"
    return "likely_human"


def combine_scores(llm_score: float, style_score: float) -> dict:
    """
    Merge the two signals into one P(AI) confidence and a three-band attribution.

    Returns {"confidence": <float>, "attribution": <str>, "guard_triggered": <bool>}.
    The LLM is weighted higher (planning.md section 1) because the stylometric signal is
    the one most prone to the costly false positive on formal human prose.
    """
    confidence = 0.65 * llm_score + 0.35 * style_score

    # planning.md DISAGREEMENT GUARD: if the signals disagree by more than 0.50, the
    # system acknowledges uncertainty rather than accusing — clamp into the uncertain
    # band [0.45, 0.74] so disagreement alone can never reach the AI band (>= 0.75).
    guard_triggered = abs(llm_score - style_score) > 0.50
    if guard_triggered:
        confidence = max(0.45, min(0.74, confidence))

    return {
        "confidence": confidence,
        "attribution": _attribution_from_confidence(confidence),
        "guard_triggered": guard_triggered,
    }


if __name__ == "__main__":
    # M4 stylometric regression. Deterministic: each input is paired with a FIXED llm_score
    # (provided during calibration) and run through combine_scores, so the stylometric
    # normalization can be judged on its own without any live Groq calls.
    cases = [
        ("A. Clearly AI", 0.90, (
            "Artificial intelligence represents a transformative paradigm shift in modern "
            "society. It is important to note that while the benefits of AI are numerous, "
            "it is equally essential to consider the ethical implications. Furthermore, "
            "stakeholders across various sectors must collaborate to ensure responsible "
            "deployment."
        )),
        ("B. Clearly human (ramen)", 0.10, (
            "ok so i finally tried that new ramen place downtown and honestly? "
            "underwhelming. the broth was fine but they put WAY too much sodium in it and "
            "i was thirsty for like three hours after. my friend got the spicy version and "
            "said it was better. probably won't go back unless someone drags me there"
        )),
        ("C. Borderline formal-human", 0.60, (
            "The relationship between monetary policy and asset price inflation has been "
            "extensively studied in the literature. Central banks face a fundamental "
            "tension between their mandate for price stability and the unintended "
            "consequences of prolonged low interest rates on equity and real estate "
            "valuations."
        )),
        ("D. Borderline edited-AI", 0.55, (
            "I've been thinking a lot about remote work lately. There are genuine "
            "tradeoffs, flexibility and no commute on one side, isolation and blurred "
            "work-life boundaries on the other. Studies show productivity varies widely by "
            "individual and role type."
        )),
    ]

    for case_label, llm_score, case_text in cases:
        style = stylometric_signal(case_text)
        combined = combine_scores(llm_score, style["style_score"])

        print(f"=== {case_label} (llm_score={llm_score:.2f}) ===")
        print("  metrics:")
        for metric_name, metric_value in style["metrics"].items():
            shown = f"{metric_value:.3f}" if isinstance(metric_value, float) else metric_value
            print(f"    {metric_name:22s}: {shown}")
        print(f"  style_score      : {style['style_score']:.3f}")
        print(f"  combined conf.   : {combined['confidence']:.3f}")
        print(f"  attribution      : {combined['attribution']}")
        print(f"  guard_triggered  : {combined['guard_triggered']}")
        print()
