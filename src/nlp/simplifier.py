"""
WP1 (part 1) - Prompt rewriter: make shorter-answer versions of a prompt.

Notebook 02: energy ~= (energy per token of the model) x (ANSWER length). An output token costs
65-100x an input token, so a greener prompt is one that gets a SHORTER ANSWER, not one with
fewer words. Two rule-based moves:
  1. add a length limit at the end ("Answer in one sentence.")  -> measured: median 81% saving
  2. strip filler and "be long" requests ("could you please", "in detail")
"""

import re

from nlp.complexity_score import split_prompt

# Length limits. The first one is EXACTLY the measured concise suffix (notebook 02):
# it is the only one in the training data, so the predictor knows it best.
LENGTH_LIMITS = [
    "Please answer as briefly as possible, in one or two sentences.",
    "Answer briefly, in at most three sentences.",
    "Answer in one sentence.",
]


# Only the first limit was measured (notebook 02). The others are predictor extrapolations
# (notebook 06, section 8) until WP7 measures them.
MEASURED_LIMITS = LENGTH_LIMITS[:1]


def add_length_limit(prompt, limit):
    """Append a length limit as a separate closing paragraph (the shape of the measured concise prompt)."""
    return f"{prompt.rstrip()}\n\n{limit}"


# Each rule is (pattern, replacement), applied in order to the INSTRUCTION only.
# Patterns with ^ only match at the start: "Can you explain X?" -> "Explain X?",
# but "What can you do with X?" must stay as it is.
_VERBOSE_WORDS = (
    r"(very |extremely )?(detailed|comprehensive|exhaustive|in-depth|lengthy)"
)
SIMPLIFY_RULES = [
    # filler: changes nothing about the task
    (r"^\s*(hi|hello|hey)( there)?[,!.]*\s+", ""),
    (
        r"^\s*(i was wondering|i would like to know|i want to know|i'd like to know)( if| whether)?\s*",
        "",
    ),
    (
        r"^\s*(can|could|would|will) you( please| kindly)?( tell me| help me( to)?)?\s+",
        "",
    ),
    (r"\b(please|kindly)[,]?\s+", ""),
    (r"\s*\b(thank you|thanks)( so much| in advance| a lot)?[.!]*\s*$", ""),
    # "make it long" requests: removing them is what actually shortens the answer.
    # ("long" is NOT here: "how long does it take" is a question, not a request for a long answer.)
    (
        r",?\s*\b(in (great|full|much) detail|in detail|thoroughly|step[- ]by[- ]step|at length)\b",
        "",
    ),
    (
        r"\ban? " + _VERBOSE_WORDS + r"\s+(?=[aeiou])",
        "an ",
    ),  # "a detailed essay"  -> "an essay"
    (
        r"\ban? " + _VERBOSE_WORDS + r"\s+(?=\w)",
        "a ",
    ),  # "an in-depth guide" -> "a guide"
    (
        r"\b" + _VERBOSE_WORDS + r"\s+(?=\w)",
        "",
    ),  # "give detailed steps" -> "give steps"
]
_RULES = [(re.compile(p, re.IGNORECASE), r) for p, r in SIMPLIFY_RULES]


def _tidy(text):
    """Fix the spacing left behind by removals and capitalise the first letter."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"\s+([?.!,])", r"\1", text)
    return text[:1].upper() + text[1:] if text else text


def strip_filler(prompt):
    """Remove filler and 'be long' requests from the instruction. The pasted context is left
    untouched: changing the user's own text could change the task."""
    instruction, context = split_prompt(prompt)
    if not instruction:
        return prompt
    short = instruction
    for pattern, replacement in _RULES:
        short = pattern.sub(replacement, short)
    short = _tidy(short)
    if len(short.split()) < 2:  # stripped too much ("Please?"): keep the original
        return prompt
    return f"{short}\n\n{context}" if context else short


def generate_rewrites(prompt, limits=LENGTH_LIMITS):
    """Candidate rewrites (3-7, no duplicates, never the original itself).

    Candidates: the stripped prompt alone, and each length limit added to the original
    and to the stripped prompt. They are only CANDIDATES: the recommender keeps those whose
    meaning stays close and ranks them by predicted energy.
    """
    stripped = strip_filler(prompt)
    bases = [prompt] if stripped == prompt else [prompt, stripped]
    candidates = [stripped] + [
        add_length_limit(base, limit) for base in bases for limit in limits
    ]

    seen, out = {prompt.strip()}, []
    for c in candidates:
        if c.strip() not in seen:
            seen.add(c.strip())
            out.append(c)
    return out
