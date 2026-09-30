"""Pydantic schemas for the Misconception System.

Defines schemas for:
- Controlled taxonomy items (Misconception, MisconceptionRelation, MisconceptionExample)
- Graph traversal / neighbor representation
- Student misconception belief tracking & evidence logging
- Validation and summary reporting
"""
from __future__ import annotations

import enum
import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MisconceptionSeverity(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    FOUNDATIONAL = "foundational"


class MisconceptionSource(str, enum.Enum):
    CURATED_MATHEMATICAL = "curated_mathematical"
    EEDI_DERIVED = "eedi_derived"
    EMPIRICAL_OBSERVATION = "empirical_observation"


class RelationType(str, enum.Enum):
    RELATED_TO = "related_to"
    PREREQUISITE_GAP = "prerequisite_gap"
    GENERALIZATION_OF = "generalization_of"
    SPECIAL_CASE_OF = "special_case_of"
    ANALOGOUS_TO = "analogous_to"


class StudentMisconceptionStatus(str, enum.Enum):
    SUSPECTED = "suspected"        # belief < 0.4
    ACTIVE = "active"              # 0.4 <= belief < 0.75
    CONFIRMED = "confirmed"        # belief >= 0.75
    REMEDIATED = "remediated"      # explicitly resolved


class MisconceptionExample(BaseModel):
    """Concrete problem context illustrating the manifestation of a misconception."""
    problem_statement: str = Field(..., min_length=5, description="The mathematical problem presented to the student")
    correct_answer: str = Field(..., min_length=1, description="The mathematically correct solution and reasoning")
    student_answer: str = Field(..., min_length=1, description="The erroneous answer resulting from the misconception")
    explanation_of_flaw: str = Field(..., min_length=5, description="Why this error reflects the specific misconception")
    sample_distractor: str | None = Field(
        default=None,
        description="Option key or distractor value designed to catch this misconception in a multiple-choice item",
    )


class MisconceptionRelation(BaseModel):
    """Directed or bidirectional relationship between two misconceptions in the Misconception Graph."""
    target_id: str = Field(..., description="Target misconception ID (e.g., M004)")
    relation_type: RelationType = Field(default=RelationType.RELATED_TO, description="Semantic relation type")
    description: str | None = Field(default=None, description="Explanation of how the misconceptions are related")

    @field_validator("target_id")
    @classmethod
    def validate_target_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.match(r"^M\d{3,}$", v):
            raise ValueError(f"Invalid target misconception ID format '{v}'. Expected format 'M001', 'M002', etc.")
        return v


class MisconceptionBase(BaseModel):
    """Core entity definition for a controlled misconception in the taxonomy."""
    id: str = Field(..., description="Stable unique identifier, e.g. M001")
    name: str = Field(..., min_length=3, description="Concise descriptive title of the misconception")
    topic: str = Field(..., min_length=2, description="Top-level math domain (e.g., percentages, fractions)")
    subtopic: str | None = Field(default=None, description="Specific subtopic (e.g., percentage_change)")
    description: str = Field(..., min_length=10, description="In-depth conceptual explanation of the misunderstanding")
    common_error_pattern: str = Field(
        ..., min_length=5, description="Systematic rule or procedural flaw applied incorrectly by the student"
    )
    example: MisconceptionExample = Field(..., description="Exemplar problem demonstrating the error")
    diagnostic_strategy: str = Field(
        ..., min_length=10, description="Guidance on how questions and distractors can isolate this misconception"
    )
    severity: MisconceptionSeverity = Field(
        default=MisconceptionSeverity.MEDIUM, description="Impact level on subsequent mathematical learning"
    )
    source: MisconceptionSource = Field(
        default=MisconceptionSource.CURATED_MATHEMATICAL,
        description="Origin of this misconception entry (distinguishes expert-curated vs Eedi-derived)",
    )
    associated_concepts: list[str] = Field(
        default_factory=list,
        description="Knowledge graph concept tags associated with this misconception (e.g. ['percentages.increase'])",
    )
    external_mappings: dict[str, Any] = Field(
        default_factory=dict,
        description="External identifiers (e.g. {'eedi_misconception_id': '1042'}) for future dataset alignment",
    )
    related_misconceptions: list[MisconceptionRelation] = Field(
        default_factory=list,
        description="Graph edges to other related misconceptions",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("id")
    @classmethod
    def validate_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.match(r"^M\d{3,}$", v):
            raise ValueError(f"Invalid misconception ID '{v}'. Must match format M001, M002, etc.")
        return v

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class MisconceptionNeighbor(BaseModel):
    """A neighboring misconception node in the graph with the connecting relation."""
    misconception: MisconceptionBase
    relation_type: RelationType
    description: str | None = None


# ── Student Misconception State & Evidence Schemas ──

class StudentMisconceptionState(BaseModel):
    """Current probabilistic belief state of a student holding a specific misconception."""
    student_id: str = Field(..., description="Unique student identifier")
    misconception_id: str = Field(..., description="Misconception ID")
    belief: float = Field(..., ge=0.0, le=1.0, description="Posterior probability [0.0, 1.0] that student has this misconception")
    evidence_count: int = Field(default=0, ge=0, description="Number of independent observations recorded")
    status: StudentMisconceptionStatus = Field(default=StudentMisconceptionStatus.SUSPECTED)
    last_observed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of most recent evidence observation",
    )

    model_config = ConfigDict(from_attributes=True)


class MisconceptionEvidenceCreate(BaseModel):
    """Payload to record new evidence observed from a student's answer or reasoning step."""
    student_id: str = Field(..., description="Identifier of the student")
    misconception_id: str = Field(..., description="Misconception ID being evidenced")
    observed_error: str = Field(..., min_length=3, description="Description or value of the observed student mistake")
    source_question_id: str | None = Field(
        default=None, description="ID of the question or assessment item where error was observed"
    )
    reasoning_step: str | None = Field(
        default=None,
        description="For future reasoning verifiers: the earliest incorrect step index or text",
    )
    confidence_delta: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional manual belief override or explicit evidence strength",
    )

    @field_validator("misconception_id")
    @classmethod
    def validate_id(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.match(r"^M\d{3,}$", v):
            raise ValueError(f"Invalid misconception ID '{v}'")
        return v


class MisconceptionEvidenceResponse(BaseModel):
    """Response returned when new misconception evidence is recorded."""
    evidence_id: str
    student_id: str
    misconception_id: str
    observed_error: str
    source_question_id: str | None = None
    reasoning_step: str | None = None
    prior_belief: float
    posterior_belief: float
    recorded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class StudentMisconceptionProfile(BaseModel):
    """Full misconception diagnostic report for a student."""
    student_id: str
    states: list[StudentMisconceptionState]
    total_tracked: int
    suspected_count: int
    active_count: int
    confirmed_count: int


class TaxonomyValidationReport(BaseModel):
    """Result of full integrity validation on the taxonomy."""
    total_misconceptions: int
    topics: list[str]
    is_valid: bool
    duplicate_ids: list[str]
    invalid_relations: list[str]
    errors: list[str]


class MisconceptionCreate(BaseModel):
    """Payload to create and place a new misconception into the graph."""
    id: str | None = Field(default=None, description="Optional ID. If omitted, next sequential ID will be assigned.")
    name: str = Field(..., min_length=3)
    topic: str = Field(..., min_length=2)
    subtopic: str | None = None
    description: str = Field(..., min_length=10)
    common_error_pattern: str = Field(..., min_length=5)
    example: MisconceptionExample
    diagnostic_strategy: str = Field(..., min_length=5)
    severity: MisconceptionSeverity = MisconceptionSeverity.MEDIUM
    source: MisconceptionSource = MisconceptionSource.EMPIRICAL_OBSERVATION
    associated_concepts: list[str] = Field(default_factory=list)
    related_misconceptions: list[MisconceptionRelation] = Field(default_factory=list)


class DiagnosticQuizOption(BaseModel):
    key: str
    text: str
    is_correct: bool
    targets_misconception_id: str | None = None
    explanation: str | None = None


class DiagnosticQuizQuestion(BaseModel):
    id: str
    topic: str
    question_text: str
    options: list[DiagnosticQuizOption]
    solution_explanation: str


class ChatDiagnoseRequest(BaseModel):
    """Request sent to the Gemini / AI chatbot to analyze student reasoning and place misconceptions."""
    problem_statement: str
    correct_answer: str
    student_answer: str
    student_explanation: str
    api_key: str | None = None


class ChatDiagnoseResponse(BaseModel):
    """AI diagnosis explaining the student flaw and proposing graph placement."""
    ai_response: str
    matches_existing_id: str | None = None
    confidence: float = 0.85
    proposed_new_misconception: MisconceptionBase | None = None
    placement_rationale: str | None = None
    auto_placed_node_id: str | None = None
    auto_placed_in_graph: bool = False

