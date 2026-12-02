"""
Prompt features for the energy predictor.

The same function is used in two places:
  * training  -> notebooks/experiments/03_feature_engineering.ipynb
  * the app   -> src/gui (when a user types a prompt)
Using one shared function guarantees the model sees features computed the same way in both.

Every feature here can be computed from the prompt text alone, BEFORE the LLM runs.
That matters: the tool must predict energy before the answer exists.

Main idea (from notebook 02): energy ~ (energy per token of the model) x (answer length).
So most features try to capture how LONG the answer is likely to be:
  * cues for long answers:  "list", "explain", "write a story", "compare" ...
  * cues for short answers: "briefly", "in one sentence", "who", "when", "how many" ...
  * explicit limits:        "list 5 ...", "in 50 words", "in two sentences"
"""

import re

# ----------------------------------------------------------------------------------------------
# Keyword cues. Each group is a list of regular expressions, matched on the lower-cased
# INSTRUCTION part of the prompt (not the pasted context passage; see split_prompt()).
# ----------------------------------------------------------------------------------------------
CUE_PATTERNS = {
    # answers that are lists or collections of items -> usually long
    "cue_list": [r"\blist\b", r"\bbullet", r"\benumerate\b", r"\bideas?\b", r"\bways\b", r"\bexamples?\b",
                 r"\boptions\b", r"\btips\b", r"\bsuggestions?\b", r"\bgive me (some|a few|several)\b",
                 r"\bwhat are (some|the)\b", r"\bname (some|a few|several)\b", r"\btop \w+\b"],
    # explanations -> long
    "cue_explain": [r"\bexplain", r"\bdescribe", r"\bwhy\b", r"\bhow (do|does|did|can|could|would|should|to)\b",
                    r"\bdiscuss", r"\belaborate", r"\bin detail\b", r"\bdetailed\b", r"\bwhat is\b", r"\bwhat are\b",
                    r"\btell me about\b"],
    # creative writing -> long
    "cue_creative": [r"\bwrite\b", r"\bstory\b", r"\bpoem\b", r"\bessay\b", r"\bletter\b", r"\bsong\b",
                     r"\bimagine\b", r"\bmake up\b", r"\bcompose\b", r"\bdraft\b", r"\bblog\b", r"\bspeech\b"],
    # comparisons and opinions -> long
    "cue_compare": [r"\bcompare\b", r"\bdifference(s)? between\b", r"\bpros and cons\b", r"\badvantages\b",
                    r"\bdisadvantages\b", r"\bvs\.?\b", r"\bversus\b", r"\bshould i\b", r"\bbest\b"],
    # summaries -> medium
    "cue_summarize": [r"\bsummar", r"\btl;?dr\b", r"\bin your own words\b", r"\bparaphrase\b"],
    # classification -> short
    "cue_classify": [r"\bclassify\b", r"\bcategori[sz]e\b", r"\bidentify which\b", r"\bwhich (of these|one|ones)\b",
                     r"\bpositive or negative\b", r"\bis (it|this|that) (a|an)\b", r"\bor not\b"],
    # extracting facts from a given text -> short
    "cue_extract": [r"\bextract\b", r"\bfrom the (passage|text|paragraph|article)\b", r"\bgiven (this|the|a)\b",
                    r"\bbased on (this|the)\b", r"\baccording to\b", r"\breference text\b", r"\bparagraph\b"],
    # explicit requests for a short answer -> short
    "cue_short": [r"\bbrief(ly)?\b", r"\bshort\b(?! (story|stories|essay|poem|film|novel))", r"\bconcise(ly)?\b", r"\bone (word|sentence|line)\b",
                  r"\b(one|two|a) or (two|three) sentences\b", r"\bin a (word|sentence)\b", r"\byes or no\b",
                  r"\btrue or false\b", r"\bjust (the|give)\b", r"\bonly (the|give)\b"],
    # factual questions that usually have a short answer
    "cue_factoid": [r"^(who|when|where|which)\b", r"\bhow (many|much|old|long|far|tall)\b", r"\bwhat year\b",
                    r"\bwhat is the name\b", r"\bname (the|a)\b"],
}
_COMPILED = {name: [re.compile(p) for p in pats] for name, pats in CUE_PATTERNS.items()}

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20}
_NUM = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
_COUNT_RE = re.compile(r"\b(list|give|name|top|provide|suggest|share|write)\b[^.?!\n]{0,25}?\b" + _NUM + r"\b")
_WORD_LIMIT_RE = re.compile(r"\b(in|under|within|less than|fewer than|no more than|max(imum)?( of)?)\s+" + _NUM + r"\s+words?\b")
_SENT_LIMIT_RE = re.compile(r"\b" + _NUM + r"(\s+or\s+" + _NUM + r")?\s+sentences?\b")
_WH_RE = re.compile(r"^(what|who|when|where|which|why|how)\b")
_AUX_RE = re.compile(r"^(is|are|was|were|do|does|did|can|could|should|would|will|has|have)\b")
_REQUEST_RE = re.compile(r"^(please|answer|respond|reply|keep|use|limit|only|just|be|make|give|write|do not|don't|"
                         r"no more|in (one|two|a|\d+)|summari[sz]e|explain|list)\b")
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?=\s|$)")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _to_int(token):
    return int(token) if token.isdigit() else NUMBER_WORDS.get(token, 0)


def split_prompt(prompt):
    """Split a prompt into (instruction, context).

    Dolly prompts look like  "instruction\\n\\ncontext". A user might also add a short request at the
    end (like our "concise" suffix). So: the instruction is the first paragraph, plus the last paragraph
    if it is short (<= 30 words) AND reads like a request ("Please ...", "Answer ...", "Keep it ...");
    everything else is context.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", prompt.strip()) if p.strip()]
    if not paragraphs:
        return "", ""
    instruction_parts, context_parts = [paragraphs[0]], paragraphs[1:]
    if (context_parts and len(_WORD_RE.findall(context_parts[-1])) <= 30
            and _REQUEST_RE.match(context_parts[-1].lower())):
        instruction_parts.append(context_parts.pop())
    return " ".join(instruction_parts), "\n\n".join(context_parts)


def count_syllables(word):
    """Rough English syllable count: number of vowel groups, with a silent-e correction."""
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def readability(text):
    """Flesch Reading Ease (higher = easier, ~0-100) and Flesch-Kincaid Grade (school grade level)."""
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0, 0.0
    n_sent = max(len([s for s in _SENT_SPLIT_RE.split(text) if s.strip()]), 1)
    syllables = sum(count_syllables(w) for w in words)
    words_per_sent = len(words) / n_sent
    syll_per_word = syllables / len(words)
    ease = 206.835 - 1.015 * words_per_sent - 84.6 * syll_per_word
    grade = 0.39 * words_per_sent + 11.8 * syll_per_word - 15.59
    return round(ease, 2), round(grade, 2)


def extract_prompt_features(prompt):
    """Return a dict of numeric features computed from the prompt text only."""
    instruction, context = split_prompt(prompt)
    instr_lower = instruction.lower().strip()
    words = _WORD_RE.findall(prompt)
    instr_words = _WORD_RE.findall(instruction)
    sentences = [s for s in _SENT_SPLIT_RE.split(prompt) if s.strip()]

    f = {}
    # --- size of the prompt ---
    f["n_chars"] = len(prompt)
    f["n_words"] = len(words)
    f["n_sentences"] = max(len(sentences), 1)
    f["n_paragraphs"] = len([p for p in re.split(r"\n\s*\n", prompt) if p.strip()])
    f["instruction_words"] = len(instr_words)
    f["context_words"] = len(_WORD_RE.findall(context))
    f["has_context"] = int(f["context_words"] > 0)
    f["n_list_items_in_prompt"] = len(re.findall(r"(?m)^\s*([-*•]|\d+[.)])\s+", prompt)) + instruction.count(",")

    # --- linguistic complexity (of the instruction) ---
    f["avg_word_len"] = round(sum(len(w) for w in instr_words) / len(instr_words), 3) if instr_words else 0.0
    instr_sents = max(len([s for s in _SENT_SPLIT_RE.split(instruction) if s.strip()]), 1)
    f["avg_sentence_len"] = round(len(instr_words) / instr_sents, 3)
    f["type_token_ratio"] = round(len({w.lower() for w in words}) / len(words), 3) if words else 0.0
    f["flesch_reading_ease"], f["fk_grade"] = readability(instruction)
    # The protocol's "complexity score": a simple 0-1 mix of sentence length, word length and grade level
    f["complexity_score"] = round(
        (min(f["avg_sentence_len"] / 30, 1) + min(f["avg_word_len"] / 8, 1) + min(max(f["fk_grade"], 0) / 20, 1)) / 3, 3)

    # --- question form ---
    f["is_question"] = int(instr_lower.endswith("?") or bool(_WH_RE.match(instr_lower)) or bool(_AUX_RE.match(instr_lower)))
    f["starts_with_wh"] = int(bool(_WH_RE.match(instr_lower)))
    f["starts_with_yes_no"] = int(bool(_AUX_RE.match(instr_lower)))

    # --- length cues ---
    for name, patterns in _COMPILED.items():
        f[name] = int(any(p.search(instr_lower) for p in patterns))

    # --- explicit limits requested by the user ---
    m = _COUNT_RE.search(instr_lower)
    f["requested_count"] = _to_int(m.group(2)) if m else 0
    m = _WORD_LIMIT_RE.search(instr_lower)
    f["word_limit"] = _to_int(m.group(4)) if m else 0
    m = _SENT_LIMIT_RE.search(instr_lower)
    f["sentence_limit"] = max(_to_int(m.group(1)), _to_int(m.group(3)) if m.group(3) else 0) if m else 0
    f["has_length_limit"] = int(f["word_limit"] > 0 or f["sentence_limit"] > 0 or f["cue_short"] == 1)
    return f


# Short descriptions, used to build the feature dictionary in notebook 03
FEATURE_DESCRIPTIONS = {
    "n_chars": "Characters in the whole prompt",
    "n_words": "Words in the whole prompt",
    "n_sentences": "Sentences in the whole prompt",
    "n_paragraphs": "Paragraphs (blocks separated by a blank line)",
    "instruction_words": "Words in the instruction part (first paragraph + a short closing request, if any)",
    "context_words": "Words in the pasted context/passage",
    "has_context": "1 if the prompt includes a context passage",
    "n_list_items_in_prompt": "Bullet/numbered lines in the prompt + commas in the instruction (items to handle)",
    "avg_word_len": "Average word length in the instruction (characters)",
    "avg_sentence_len": "Average sentence length in the instruction (words)",
    "type_token_ratio": "Unique words / total words (vocabulary variety)",
    "flesch_reading_ease": "Flesch Reading Ease of the instruction (higher = easier)",
    "fk_grade": "Flesch-Kincaid grade level of the instruction",
    "complexity_score": "Protocol's complexity score: 0-1 mix of sentence length, word length and grade level",
    "is_question": "1 if the instruction is phrased as a question",
    "starts_with_wh": "1 if it starts with what/who/when/where/which/why/how",
    "starts_with_yes_no": "1 if it starts with is/are/do/can/... (yes-no question)",
    "requested_count": "Number of items explicitly requested ('list 5 ...'), else 0",
    "word_limit": "Word limit requested ('in 50 words'), else 0",
    "sentence_limit": "Sentence limit requested ('in two sentences'), else 0",
    "has_length_limit": "1 if any explicit length limit or 'briefly/short/concise' cue",
}
FEATURE_DESCRIPTIONS.update({name: "Keyword cue: " + ", ".join(p.replace("\\b", "") for p in pats[:4]) + " ..."
                             for name, pats in CUE_PATTERNS.items()})
