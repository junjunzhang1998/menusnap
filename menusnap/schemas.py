"""Pydantic models: the structured outputs the LLM must return, and MenuSnap's own data.

Models sent to Gemini as response_format avoid dict-typed fields (Gemini's schema support for
free-form objects is limited); everything is lists of small objects.
"""

from typing import Literal

from pydantic import BaseModel, Field

# --- parse ------------------------------------------------------------------------------------


class ParsedDish(BaseModel):
    name_original: str = Field(description="The dish name exactly as written on the menu, in its original language/script.")
    name_en: str = Field(description="English name of the dish (translate if the menu is not in English).")
    description: str = Field(default="", description="Menu description if printed, else empty string. Never invent one.")
    price: float | None = Field(default=None, description="Price as printed, as a number. null if no price is printed for this dish.")


class GoalsMentioned(BaseModel):
    max_kcal: float | None = None
    min_protein_g: float | None = None
    budget: float | None = None
    preferences: list[str] = Field(default_factory=list, description="Short English phrases, e.g. 'no pork', 'spicy', 'vegetarian'.")
    meal_style: str | None = None


class ParsedMenu(BaseModel):
    dishes: list[ParsedDish]
    currency: str | None = Field(default=None, description="Currency symbol or code if printed, e.g. '$'.")
    legible: bool = Field(description="false if the image or text is too unclear to read dish names reliably.")
    issues: list[str] = Field(default_factory=list, description="What was unclear, e.g. 'prices cut off', 'blurry bottom half'.")
    goals: GoalsMentioned = Field(default_factory=GoalsMentioned, description="Nutrition goals or preferences the user wrote, if any.")


class Dish(BaseModel):
    """A menu dish after parsing; ids are assigned by code (d1, d2, ...), never by the LLM."""

    id: str
    name_original: str
    name_en: str
    description: str = ""
    price: float | None = None


MealStyle = Literal["any", "solo", "sharing", "light"]
PortionProfile = Literal["small", "regular", "large"]


class Goals(BaseModel):
    """What the user asked for. portion_profile is not a goal but travels with the goals so every
    stage (estimate, optimize, generate, verify) uses the same order-size assumption."""

    max_kcal: float | None = None
    min_protein_g: float | None = None
    budget: float | None = None
    preferences: list[str] = Field(default_factory=list)
    meal_style: MealStyle = "any"
    portion_profile: PortionProfile = "regular"


# --- estimate (LLM matcher) -------------------------------------------------------------------


class MatchDecision(BaseModel):
    dish_id: str = Field(description="The menu dish id, e.g. 'd3'.")
    kb_id: str = Field(description="The id of the best candidate, or 'none' if no candidate is the same dish.")
    caveat: str = Field(default="", description="Short note if the menu dish differs from the candidate (e.g. 'vegetarian version').")


class MatchDecisions(BaseModel):
    matches: list[MatchDecision]


# --- generate ---------------------------------------------------------------------------------


class OrderLine(BaseModel):
    dish_id: str
    portion: Literal["half", "full"]


class ClaimedTotals(BaseModel):
    kcal_low: float
    kcal_high: float
    protein_low_g: float
    protein_high_g: float
    cost: float | None = Field(description="Total cost if every ordered dish has a price, else null.")


GoalClaim = Literal["meets", "likely", "fails", "no_goal"]


class Claims(BaseModel):
    kcal_cap: GoalClaim = Field(description="Status of the kcal cap: meets, likely or fails; no_goal if no cap was set.")
    protein_goal: GoalClaim = Field(description="Status of the protein goal: meets, likely or fails; no_goal if none was set.")
    within_budget: Literal["yes", "no", "unconfirmed", "no_budget"]
    overall: Literal["meets", "likely", "fails"] = Field(description="The order's status: the worst status of its goals.")


class GeneratorOutput(BaseModel):
    chosen_option: int | None = Field(default=None, description="Rank of the option you picked (1-based), if options were given.")
    order: list[OrderLine]
    claimed_totals: ClaimedTotals
    claims: Claims
    summary: str = Field(description="One sentence: what to order.")
    explanation: str = Field(description="1-2 short sentences (under 50 words) on why this order fits; the page already shows the numbers.")
    uncertainty_note: str = Field(description="One short sentence on what is estimated and what is unknown.")


# --- verify (LLM critic) ----------------------------------------------------------------------


class CriticVerdict(BaseModel):
    approve: bool
    issues: list[str] = Field(default_factory=list)
    revision_instructions: str = ""
