"""Pydantic schemas: the LLM's structured-output contract and the pipeline's result records."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------- #
# Schema the LLM must fill (sent as strict JSON Schema, validated by Pydantic) #
# --------------------------------------------------------------------------- #


SourceType = Literal[
    "team_or_about_page", "leadership_statement", "press_or_funding_post", "structured_data",
    "testimonial_or_customer", "investor_or_advisor", "other",
]


class TeamMember(BaseModel):
    name: str = Field(description="Full name of the person exactly as written on the page.")
    role: Optional[str] = Field(None, description="Job title / role at THIS company, e.g. 'Co-founder & CEO'.")
    linkedin_url: Optional[str] = Field(
        None, description="LinkedIn profile URL only if it appears in the provided content."
    )
    source_type: SourceType = Field(
        "other",
        description="Where the person appears. Use testimonial_or_customer for anyone quoted as a customer "
        "or user (a quote followed by a name and title), investor_or_advisor for investors/angels.",
    )
    evidence: str = Field(
        "",
        description="Short verbatim snippet (max ~25 words) from the content that shows this person's role "
        "at THIS company.",
    )

    @field_validator("linkedin_url")
    @classmethod
    def _only_linkedin(cls, v: Optional[str]) -> Optional[str]:
        if v and "linkedin.com/" not in v.lower():
            return None
        return v or None


class CompanyExtraction(BaseModel):
    """What the LLM returns for one company."""

    company_name: str = Field(description="The company's name.")
    company_overview: str = Field(
        description="Exactly two sentences describing what the company does and its core product."
    )
    target_audience: str = Field(
        description="Who the product is built for (the ICP), e.g. 'Developers building backend applications'."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Generic/public email addresses that appear verbatim in the content (contact@, sales@, support@...).",
    )
    key_people: list[TeamMember] = Field(
        default_factory=list,
        description="Founders, executives and leadership named in the content. Never invent people.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="0.0-1.0: how complete and well-supported by the source content this extraction is.",
    )
    confidence_reason: str = Field(description="One short sentence justifying the confidence score.")

    @field_validator("contact_emails")
    @classmethod
    def _dedupe_emails(cls, v: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for e in v:
            e = e.strip().lower()
            if "@" in e and "." in e.split("@")[-1]:
                seen.setdefault(e, None)
        return list(seen)


class NavigationChoice(BaseModel):
    """LLM output for the agentic link-selection step."""

    reasoning: str = Field(description="One short sentence on why these pages were chosen.")
    urls: list[str] = Field(description="The most useful URLs to visit, best first, chosen from the candidate list.")


# --------------------------------------------------------------------------- #
# Pipeline output records                                                     #
# --------------------------------------------------------------------------- #


class PageResult(BaseModel):
    url: str
    status: Optional[int] = None
    ok: bool = False
    fetched_with: Optional[str] = None  # "playwright" | "httpx"
    title: Optional[str] = None
    chars_raw_html: int = 0
    chars_clean: int = 0
    error: Optional[str] = None


class UsageStats(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class EnrichmentResult(BaseModel):
    domain: str
    status: str = "pending"  # success | partial | failed
    data: Optional[CompanyExtraction] = None
    pages: list[PageResult] = Field(default_factory=list)
    sources: dict[str, list[str]] = Field(
        default_factory=dict, description="Where non-LLM signals (emails, LinkedIn URLs) came from."
    )
    usage: UsageStats = Field(default_factory=UsageStats)
    token_savings: dict[str, int | float] = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list, description="Human-readable log of the agent's decisions.")
    errors: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    model: Optional[str] = None
