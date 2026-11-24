"""Dissatisfaction factor lexicon.

v1 (step 2, FROZEN): hand-built from the negative n-grams of the TF-IDF baseline
(notebooks/02_baseline.ipynb) plus domain terms (packaging, reformulation,
logistics). All step-2 statistics and regression tests use v1 (the default).

v2 (step 3): v1 revised with the families revealed by BERTopic on negative
reviews (notebooks/03_transformer_topics.ipynb, reports/topics_summary.json):
- new families: skin_type_mismatch, condition_not_treated, tool_defect,
  underfill, ethics_sustainability;
- skin_reaction restricted to reactions CAUSED by the product (bare condition
  words such as "redness" / "breakouts" moved to condition_not_treated contexts);
- extra terms for texture, no_effect, color_finish;
- "raw" patterns: patterns that contain their own negation ("doesnt absorb",
  "not hydrating") are matched on the unmasked text even in NEGATABLE families.
  In v1 such patterns sat in NEGATABLE families and were masked away (dead code
  with handle_negation=True); v1 is kept as is for reproducibility.

Rule-based and transparent: a review mentions a factor if any of its patterns
matches the normalized text. Negation: a cue + 3 words are masked for NEGATABLE
families only. Known limits: pattern matching ignores most context; false
matches are measured via the negative rate (lift) and spot-checked.
"""
from __future__ import annotations

import re
import warnings

import pandas as pd

# Patterns apply to normalized text: lowercase, apostrophes removed ("didn't" -> "didnt").

# ----------------------------------------------------------------------------- v1 (frozen)
FACTORS: dict[str, list[str]] = {
    "no_effect": [
        r"no (visible |real )?(difference|results?|change|improvement)",
        r"(any|zero) (difference|results?|change|improvement)",
        r"(did|does|do) (absolutely )?nothing",
        r"(didnt|doesnt|dont|did not|does not|do not) (really )?(work|help|do (anything|much))",
        r"not (work|effective)",
        r"ineffective",
        r"useless",
        r"saw no",
    ],
    "skin_reaction": [
        r"(broke|breaking|broken) (me )?out",
        r"breakouts?",
        r"cystic",
        r"bumps",
        r"rash(es)?",
        r"itch(y|ing|iness)",
        r"burn(s|ed|ing)?",
        r"sting(s|ing)?",
        r"irritat(ed|ion|ing)",
        r"redness",
        r"allergic",
        r"reaction",
        r"clogged( my)? pores",
        r"hives",
        r"(?<!anti-)(?<!anti )inflam(ed|mation|matory)",
        r"purg(e|ed|es|ing)",
    ],
    "dryness": [
        r"drying",
        r"dri(ed|es) (me |my skin |my face )?out",
        r"(so|too|more|very) dry(?! skin)",
        r"drier",
        r"flak(y|ing|iness)",
        r"not (moisturizing|hydrating)",
        r"feels? tight",
        r"tightness",
    ],
    "texture": [
        r"pill(s|ed|ing)",
        r"sticky",
        r"tacky",
        r"greasy",
        r"sits on (top of )?(my )?skin",
        r"film",
        r"patchy",
        r"residue",
        r"(doesnt|didnt|does not|did not|wont) absorb",
    ],
    "scent": [
        r"smell(s|ed|y)?",
        r"scent(ed)?",
        r"fragrance",
        r"odou?r",
        r"stinks?",
    ],
    "value": [
        r"overpriced",
        r"not worth",
        r"waste of (money|time)",
        r"your money",
        r"(too|so|very) expensive",
        r"pricey",
        r"for (this|the) price",
        r"price tag",
    ],
    "hype": [
        r"over ?hyped",
        r"(?<!worth the )hype",
        r"over ?rated",
        r"(great|good|rave) reviews",
        r"(really )?wanted to (love|like)",
        r"high hopes",
        r"was (so )?excited",
    ],
    "color_finish": [
        r"white cast",
        r"streak(s|y|ing)",
        r"(turned|turns|turning|look|looks|looked|went|goes) (me |my skin |my face )?(orange|yellow)",
        r"(orange|yellow) (tint|tone|undertone|color|colour|cast|hue)",
        r"oxidi[sz](e|es|ed)",
        r"ashy",
    ],
    "packaging": [
        r"packaging",
        r"pump",
        r"dispenser",
        r"leak(s|ed|ing|y)?",
        r"spill(s|ed)?",
        r"(cap|lid) (broke|came off|fell off|cracked)",
    ],
    "reformulation": [
        r"reformulat(e|ed|ion)",
        r"(new|old|original) formula",
        r"(changed|change) the formula",
        r"formula (has )?changed",
    ],
    "logistics": [
        r"shipping",
        r"expired",
        r"out of stock",
        r"arrived (broken|damaged|open|opened|leaking|empty)",
        r"(box|bottle|package|packaging|product|item|jar|order) (was |came |arrived )?(damaged|broken|crushed)",
        r"damaged (box|bottle|package|packaging|product|item|jar)",
    ],
    # Outcome rather than cause: reported separately in the analysis.
    "return_intent": [
        r"return(ed|ing)? (it|this|them)",
        r"returned",
        r"returning",
        r"took it back",
    ],
}
FACTORS_V1 = FACTORS

OUTCOME_FACTORS = {"return_intent"}

# Families whose meaning flips under negation ("no breakouts", "not greasy", "fragrance free").
# Not applied to no_effect / value / hype / return_intent: their patterns contain the negation.
NEGATABLE = {"skin_reaction", "dryness", "texture", "scent", "color_finish", "packaging"}

# ----------------------------------------------------------------------------- v2 (step 3)
_SKIN = r"(?:oily|dry|combo|combination|sensitive|acne[- ]prone|mature|normal)"
_CONDITION = (
    r"(?:redness|rosacea|dark (?:spots?|circles|marks)|sun ?spots|hyperpigmentation|"
    r"pigmentation|discoloration|melasma|puffiness|under ?eye bags|acne|breakouts?|"
    r"blemishes|blackheads|pores|fine lines|wrinkles|scars|scarring|dullness)"
)
_NEG = r"(?:didnt|doesnt|did not|does not|wont|never|couldnt)"
_FAIL_VERB = (
    r"(?:help(?: with)?|improve|reduce|fade|lighten|clear(?: up)?|minimi[sz]e|shrink|"
    r"diminish|brighten|treat|get rid of|do anything (?:for|about)|do much for|"
    r"make a difference (?:in|on|for|with))"
)
_GAP = r"(?:\w+\W+){0,4}?"  # up to 4 words in between (lazy)

FACTORS_V2: dict[str, list[str]] = {
    "no_effect": FACTORS["no_effect"] + [
        r"(didnt|doesnt|did not|does not|wont|never) (really |even )?(hydrate|moisturi[sz]e)",
        r"not (very |at all |really )?(moisturizing|hydrating)",
    ],
    "condition_not_treated": [
        _NEG + r" (?:really |even |actually )?" + _FAIL_VERB + r"\W+" + _GAP + _CONDITION,
        r"(?:did|does|do) (?:absolutely )?nothing (?:for|to|about) " + _GAP + _CONDITION,
        r"no (?:difference|change|improvement|effect) (?:in|on|to|for|with) " + _GAP + _CONDITION,
        _CONDITION + r"\W+" + _GAP + r"(?:still there|remained|stayed the same|(?:are|is|were|was) still|"
        + _NEG + r" (?:change|improve|fade|go away|budge|clear|disappear|get better))",
        r"same " + _CONDITION,
    ],
    "skin_reaction": [
        r"(broke|breaking|broken) (me )?out",
        r"(gave|give|gives|giving|caused|causes|causing|got|get|getting) (me )?"
        r"(a |an |some |more |new |tiny |small )?(breakouts?|pimples|zits|acne|bumps|rash(es)?|hives|redness|irritation)",
        r"(new|more) (breakouts?|pimples|zits)",
        r"(made|makes|turned|left) (my )?(skin|face|cheeks|eyes) (\w+ )?(red|blotchy|swollen|puffy)",
        r"red (bumps|patches|blotches|rash)",
        r"cystic",
        r"rash(es)?",
        r"itch(y|ing|iness)",
        r"burn(s|ed|ing)?",
        r"sting(s|ing)?",
        r"irritat(ed|ion|ing)",
        r"allergic",
        r"reaction",
        r"clogged( my)? pores",
        r"hives",
        r"(?<!anti-)(?<!anti )inflam(ed|mation|matory)",
        r"purg(e|ed|es|ing)",
    ],
    "skin_type_mismatch": [
        r"not (?:\w+ ){0,2}for (?:my |those with |people with |anyone with |someone with |us )?"
        r"(?:very |super |extremely )?" + _SKIN + r"(?:[- ]skin(?:ned)?| skin types?)?",
        r"(?:too|way too|so) (?:heavy|rich|thick|greasy|oily|drying|harsh|strong) for (?:my )?"
        r"(?:\w+ )?" + _SKIN + r"(?: skin)?",
        r"(?:avoid|stay away|skip(?: this)?|steer clear|beware)(?: \w+){0,3} (?:if you have|with|for) "
        r"(?:\w+ )?" + _SKIN + r" skin",
        r"(?:wouldnt|would not|dont|do not|cant|cannot) recommend (?:\w+ ){0,2}(?:for|to) "
        r"(?:anyone with |people with |those with |someone with )?(?:\w+ )?" + _SKIN + r"(?: skin)?",
        r"my " + _SKIN + r" skin (?:hated|did not like|didnt like|could not handle|couldnt handle)",
    ],
    "dryness": [  # "not (moisturizing|hydrating)" moved to no_effect (failed claim, raw match)
        r"drying",
        r"dri(ed|es) (me |my skin |my face )?out",
        r"(so|too|more|very) dry(?! skin)",
        r"drier",
        r"flak(y|ing|iness)",
        r"feels? tight",
        r"tightness",
    ],
    "texture": [
        r"pill(s|ed|ing)",
        r"sticky",
        r"tacky",
        r"greasy",
        r"sits on (top of )?(my )?skin",
        r"sits on top",
        r"film",
        r"patchy",
        r"residue",
        r"gritty",
        r"grainy",
        r"pasty",
        r"chalky",
        r"(too|so|very|super|way too) heavy",
        r"heavy (feeling|on (my )?(skin|face))",
    ],
    "scent": FACTORS["scent"],
    "value": FACTORS["value"],
    "hype": FACTORS["hype"],
    "color_finish": FACTORS["color_finish"] + [
        r"(too )?(dark|light|orange|yellow|pink|gr[ae]y) for (my )?(fair|pale|light|olive|tan|"
        r"dark|deep|medium|brown) (skin|complexion|skin ?tone)",
    ],
    "packaging": FACTORS["packaging"],
    "underfill": [
        r"half (empty|full)",
        r"(only |barely )?half(way)? (of the |the )?(jar|tube|bottle|container|pot)",
        r"(came|arrived|was already|is already|opened it and it was)( almost| nearly| completely| half)? empty",
        r"(almost|nearly|completely|totally|half) empty (jar|tube|bottle|container|pot)",
        r"empty (on|upon) arrival",
        r"(mostly|all|just|only|full of) air",
        r"(only|just) (to )?get(ting)? air",
        r"barely any product",
        r"under ?fill(ed)?",
    ],
    "tool_defect": [
        r"batter(y|ies)",
        r"(wont|doesnt|didnt|does not|did not|would not|wouldnt) (turn on|charge|hold (a )?charge)",
        r"stopped (working|charging|turning on)",
        r"charg(er|ing (port|cable))",
        r"rust(y|ed|s)?",
        r"defective",
        r"malfunction(s|ed|ing)?",
        r"(device|tool|roller|handle|head|attachment|wand|brush head) (broke|snapped|cracked|fell (off|apart)|came (off|apart))",
        r"fell apart",
        r"bluetooth",
    ],
    "ethics_sustainability": [
        r"cruelty[- ]?free",
        r"(tested|tests|testing) on animals",
        r"animal test(ing|ed|s)?",
        r"vegan",
        r"micro ?(plastics?|beads?)",
        r"polyethylene",
        r"plastic (waste|ingredients?|pollution|beads)",
        r"(not |non[- ]?)?recyclable",
        r"recycl(e|ed|ing)",
        r"environment(al|ally)?",
        r"sustainab(le|ility)",
        r"reef[- ]safe",
        r"(excess|so much|too much|wasteful) (packaging|plastic|waste)",
    ],
    "reformulation": FACTORS["reformulation"],
    "logistics": FACTORS["logistics"],
    "return_intent": FACTORS["return_intent"],
}

# Same negatable families as v1; new families carry their own negation or are not flipped by it.
NEGATABLE_V2 = set(NEGATABLE)

# Patterns matched on the UNMASKED text even in NEGATABLE families (they contain the negation).
RAW_PATTERNS_V2: dict[str, list[str]] = {
    "texture": [
        r"(doesnt|didnt|does not|did not|wont|never) (absorb|sink in|soak in|blend)",
    ],
    "color_finish": [
        r"(doesnt|didnt|does not|did not) (match|work for) my (skin ?tone|complexion|shade|skin color)",
        r"(no|limited|poor|small|tiny) shade (range|options|selection)",
    ],
}

# ----------------------------------------------------------------------------- engine
# A negation cue and the (up to) 3 following words are masked before matching.
_NEGATION = re.compile(
    r"\b(?:no|not|never|without|zero|nor|didnt|doesnt|dont|wont|isnt|wasnt|arent|"
    r"havent|hasnt|cant|cannot)\b(?:\W+\w+){1,3}"
)
_FREE_OF = re.compile(r"\b\w+[- ]free\b")  # "fragrance free", "oil-free"


def _compile(patterns: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b")


_VERSIONS = {
    1: (FACTORS, NEGATABLE, {}),
    2: (FACTORS_V2, NEGATABLE_V2, RAW_PATTERNS_V2),
}
_COMPILED_BY_VERSION: dict[int, dict[str, tuple[re.Pattern, re.Pattern | None]]] = {
    v: {name: (_compile(pats), _compile(raw[name]) if name in raw else None)
        for name, pats in factors.items()}
    for v, (factors, _, raw) in _VERSIONS.items()
}
_COMPILED = {name: rx for name, (rx, _) in _COMPILED_BY_VERSION[1].items()}  # v1, backward compat


def factor_names(version: int = 1) -> list[str]:
    """Factor families of a lexicon version, in display order."""
    return list(_VERSIONS[version][0])


def normalize(text: pd.Series) -> pd.Series:
    """Lowercase and drop apostrophes so "didn't" / "didn’t" / "didnt" match the same pattern."""
    return (
        text.fillna("")
        .str.lower()
        .str.replace("\u2019", "'", regex=False)
        .str.replace("'", "", regex=False)
    )


def mask_negations(norm: pd.Series) -> pd.Series:
    """Remove negated spans so "no redness" / "not sticky" do not count as complaints."""
    return norm.str.replace(_FREE_OF, " ", regex=True).str.replace(_NEGATION, " ", regex=True)


def tag_factors(text: pd.Series, handle_negation: bool = True, version: int = 1) -> pd.DataFrame:
    """Boolean DataFrame (one column per factor) aligned on text.index."""
    _, negatable, _ = _VERSIONS[version]
    norm = normalize(text)
    masked = mask_negations(norm) if handle_negation else norm
    out = {}
    with warnings.catch_warnings():  # pandas warns about capture groups; we only test for a match
        warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
        for name, (rx, raw_rx) in _COMPILED_BY_VERSION[version].items():
            hit = (masked if name in negatable else norm).str.contains(rx)
            if raw_rx is not None:
                hit = hit | norm.str.contains(raw_rx)
            out[name] = hit
    return pd.DataFrame(out, index=text.index)


def factor_lists(text: pd.Series, handle_negation: bool = True, version: int = 1) -> list[list[str]]:
    """Factors found in each text, as lists of names (same order as `text`)."""
    tags = tag_factors(text, handle_negation=handle_negation, version=version)
    cols = list(tags.columns)
    return [[c for c, hit in zip(cols, row) if hit] for row in tags.to_numpy()]


def match_snippet(
    text: str,
    factor: str,
    width: int = 60,
    handle_negation: bool = True,
    version: int = 1,
) -> str | None:
    """Context around the first match of `factor` in `text` (for spot-checking), or None."""
    _, negatable, _ = _VERSIONS[version]
    rx, raw_rx = _COMPILED_BY_VERSION[version][factor]
    norm = normalize(pd.Series([text])).iloc[0]
    s = norm
    if handle_negation and factor in negatable:
        s = mask_negations(pd.Series([norm])).iloc[0]
    m = rx.search(s)
    if m is None and raw_rx is not None:
        s, m = norm, raw_rx.search(norm)
    if m is None:
        return None
    left = s[max(0, m.start() - width):m.start()]
    right = s[m.end():m.end() + width]
    return f"...{left}[{m.group(0)}]{right}..."