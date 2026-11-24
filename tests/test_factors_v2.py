"""Regression cases for the factor lexicon v2 (step 3). v1 cases live in test_ml.py."""
import pandas as pd
import pytest

from src.ml.factors import FACTORS_V1, factor_lists, factor_names, tag_factors

NEW_FAMILIES = ["skin_type_mismatch", "condition_not_treated", "tool_defect",
                "underfill", "ethics_sustainability"]

#(text, factor, expected)
CASES_V2 = [
    #Skin_type_mismatch
    ("Not for oily skin!! It sits on top and feels heavy.", "skin_type_mismatch", True),
    ("Way too rich for my combination skin.", "skin_type_mismatch", True),
    ("I would not recommend this to anyone with sensitive skin.", "skin_type_mismatch", True),
    ("Great for oily skin, my new favorite.", "skin_type_mismatch", False),
    #Condition_not_treated
    ("Does absolutely nothing for my redness, and it broke me out.", "condition_not_treated", True),
    ("2 months later, same dark spots.", "condition_not_treated", True),
    ("It didn't help with my acne at all.", "condition_not_treated", True),
    ("My dark circles are still there after a month.", "condition_not_treated", True),
    ("The biggest difference was the redness reduction.", "condition_not_treated", False),
    #Skin_reaction v2: caused reactions only
    ("Does absolutely nothing for my redness, and it broke me out.", "skin_reaction", True),
    ("This gave me tiny bumps all over my forehead.", "skin_reaction", True),
    ("The biggest difference was the redness reduction.", "skin_reaction", False),
    ("It did nothing for my breakouts.", "skin_reaction", False),
    ("No breakouts, no irritation.", "skin_reaction", False),
    #Tool_defect
    ("The metal got rusty after two weeks.", "tool_defect", True),
    ("Stopped working after a month and won't charge.", "tool_defect", True),
    ("It broke me out terribly.", "tool_defect", False),
    #Underfill
    ("I tried to use the dropper only to get air!", "underfill", True),
    ("The bottle arrived half empty.", "underfill", True),
    ("The jar is mostly air, barely any product.", "underfill", True),
    ("Once the bottle was empty I did not repurchase.", "underfill", False),
    #Ethics_sustainability
    ("Disappointed that this is not cruelty free.", "ethics_sustainability", True),
    ("It contains polyethylene microbeads that go down the drain.", "ethics_sustainability", True),
    ("Packaging is not recyclable, deal breaker.", "ethics_sustainability", True),
    #Extended families
    ("Weird gritty texture.", "texture", True),
    ("It doesn't absorb, just sits there.", "texture", True),   # raw pattern (dead in v1)
    ("Not heavy at all, lovely texture.", "texture", False),
    ("It doesn't hydrate my skin.", "no_effect", True),
    ("Way too dark for my fair skin.", "color_finish", True),
    ("It doesn't match my skin tone.", "color_finish", True),
]


@pytest.mark.parametrize("text,factor,expected", CASES_V2)
def test_lexicon_V2_cases(text, factor, expected):
    tags = tag_factors(pd.Series([text]), handle_negation=True, version=2)
    assert bool(tags.loc[0, factor]) is expected, text


def test_V1_is_default_and_unchanged():
    assert factor_names() == list(FACTORS_V1)
    cols = tag_factors(pd.Series(["x"])).columns.tolist()
    assert cols == list(FACTORS_V1)
    assert not set(NEW_FAMILIES) & set(cols)


def test_v1_negated_patterns_are_masked():
    #Documents the v1 limitation fixed by RAW_PATTERNS_V2
    s = pd.Series(["It doesnt absorb at all."])
    assert not tag_factors(s, version=1).loc[0, "texture"]
    assert tag_factors(s, version=2).loc[0, "texture"]


def test_v2_families():
    names = factor_names(2)
    assert set(NEW_FAMILIES) <= set(names)
    assert set(FACTORS_V1) <= set(names)


def  test_factor_lists_aligned():
    out = factor_lists(pd.Series(["smells awful", "", "not for oily skin"], index=[10, 3, 7]), version=2)
    assert out == [["scent"], [], ["skin_type_mismatch"]]