"""FastAPI route handlers for the Misconception System."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import DbSession
from app.schemas.misconception import (
    ChatDiagnoseRequest,
    ChatDiagnoseResponse,
    DiagnosticQuizOption,
    DiagnosticQuizQuestion,
    MisconceptionBase,
    MisconceptionCreate,
    MisconceptionEvidenceCreate,
    MisconceptionEvidenceResponse,
    MisconceptionNeighbor,
    StudentMisconceptionProfile,
    StudentMisconceptionState,
    TaxonomyValidationReport,
)
from app.services.gemini_diagnostics import diagnose_student_reasoning
from app.services.misconception import MisconceptionService, get_misconception_service

router = APIRouter()



def get_service() -> MisconceptionService:
    return get_misconception_service()


ServiceDep = Annotated[MisconceptionService, Depends(get_service)]


@router.get(
    "",
    response_model=list[MisconceptionBase],
    summary="List all misconceptions with optional filtering",
)
def list_misconceptions(
    service: ServiceDep,
    topic: str | None = Query(None, description="Filter by topic (e.g., percentages, fractions)"),
    severity: str | None = Query(None, description="Filter by severity (low, medium, high, foundational)"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
) -> list[MisconceptionBase]:
    """Retrieve a paginated list of controlled misconceptions, optionally filtered by topic and severity."""
    return service.list_misconceptions(topic=topic, severity=severity, skip=skip, limit=limit)


@router.get(
    "/search",
    response_model=list[MisconceptionBase],
    summary="Search misconceptions by keyword",
)
def search_misconceptions(
    service: ServiceDep,
    q: str = Query(..., min_length=1, description="Keywords to match in name, description, or patterns"),
    topic: str | None = Query(None, description="Optional topic filter"),
    limit: int = Query(20, ge=1, le=100),
) -> list[MisconceptionBase]:
    """Perform fuzzy keyword search across the controlled misconception taxonomy."""
    return service.search_misconceptions(query=q, topic=topic, limit=limit)


@router.get(
    "/topics",
    response_model=list[str],
    summary="List all available taxonomy topics",
)
def get_topics(service: ServiceDep) -> list[str]:
    """Retrieve list of distinct mathematical topics present in the taxonomy."""
    return service.get_topics()


@router.get(
    "/validate",
    response_model=TaxonomyValidationReport,
    summary="Validate taxonomy integrity",
)
def validate_taxonomy(service: ServiceDep) -> TaxonomyValidationReport:
    """Run full graph integrity checks (ID uniqueness, dangling targets, field presence)."""
    return service.validate_taxonomy()


@router.get(
    "/{misconception_id}",
    response_model=MisconceptionBase,
    summary="Get single misconception by ID",
)
def get_misconception(
    misconception_id: str,
    service: ServiceDep,
) -> MisconceptionBase:
    """Fetch details of a specific misconception by its stable identifier (e.g., M001)."""
    item = service.get_misconception(misconception_id)
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Misconception with ID '{misconception_id}' not found",
        )
    return item


@router.get(
    "/{misconception_id}/related",
    response_model=list[MisconceptionNeighbor],
    summary="Get related misconceptions in the graph",
)
def get_related_misconceptions(
    misconception_id: str,
    service: ServiceDep,
) -> list[MisconceptionNeighbor]:
    """Traverse incoming and outgoing graph edges to find semantically related misconceptions."""
    item = service.get_misconception(misconception_id)
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Misconception with ID '{misconception_id}' not found",
        )
    return service.get_related_misconceptions(misconception_id)


# ── Student Misconception State & Evidence Endpoints ──

@router.post(
    "/evidence",
    response_model=MisconceptionEvidenceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record student misconception diagnostic evidence",
)
def record_evidence(
    payload: MisconceptionEvidenceCreate,
    service: ServiceDep,
    db: DbSession,
) -> MisconceptionEvidenceResponse:
    """Record an observed error or reasoning step for a student, updating their Bayesian misconception belief."""
    try:
        _, evidence_resp = service.record_evidence(payload, db=db)
        return evidence_resp
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.get(
    "/students/{student_id}",
    response_model=list[StudentMisconceptionState],
    summary="Get student misconception states",
)
def get_student_states(
    student_id: str,
    service: ServiceDep,
    db: DbSession,
    misconception_id: str | None = Query(None, description="Optional specific misconception ID"),
) -> list[StudentMisconceptionState]:
    """Retrieve all current misconception belief probabilities for a student."""
    return service.get_student_states(student_id=student_id, misconception_id=misconception_id, db=db)


@router.get(
    "/students/{student_id}/profile",
    response_model=StudentMisconceptionProfile,
    summary="Get student comprehensive diagnostic profile",
)
def get_student_profile(
    student_id: str,
    service: ServiceDep,
    db: DbSession,
) -> StudentMisconceptionProfile:
    """Retrieve a complete summary of suspected, active, and confirmed misconceptions for a learner."""
    return service.get_student_profile(student_id=student_id, db=db)


@router.post(
    "",
    response_model=MisconceptionBase,
    status_code=status.HTTP_201_CREATED,
    summary="Add a new misconception to the graph",
)
def create_misconception(
    payload: MisconceptionCreate,
    service: ServiceDep,
) -> MisconceptionBase:
    """Insert and place a new misconception into the controlled taxonomy and graph."""
    try:
        return service.create_misconception(payload)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.post(
    "/diagnose-chat",
    response_model=ChatDiagnoseResponse,
    summary="AI chatbot to diagnose student reasoning and propose graph placement",
)
async def diagnose_student_chat(
    payload: ChatDiagnoseRequest,
) -> ChatDiagnoseResponse:
    """Analyze student quiz mistake and reasoning using Gemini AI, matching to existing nodes or proposing new graph placement."""
    return await diagnose_student_reasoning(payload)


SAMPLE_QUIZ_QUESTIONS = [
    DiagnosticQuizQuestion(
        id="Q1",
        topic="percentages",
        question_text="A store increases the price of a ₹200 jacket by 25%. What is the new price of the jacket?",
        options=[
            DiagnosticQuizOption(key="A", text="₹250", is_correct=True, explanation="Correct: 200 + (0.25 * 200) = 200 + 50 = ₹250"),
            DiagnosticQuizOption(key="B", text="₹50", is_correct=False, targets_misconception_id="M001", explanation="Calculated 25% of 200 = 50 and reported the increment instead of total price."),
            DiagnosticQuizOption(key="C", text="₹225", is_correct=False, explanation="Directly added 25 to 200 without percentage scaling."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="To calculate '25% more than ₹200', find 25% of 200 (₹50) and add it to the ₹200 base price to get ₹250."
    ),
    DiagnosticQuizQuestion(
        id="Q2",
        topic="fractions",
        question_text="Evaluate the sum of these fractions: 1/3 + 1/4",
        options=[
            DiagnosticQuizOption(key="A", text="7/12", is_correct=True, explanation="Correct: Common denominator 12 gives 4/12 + 3/12 = 7/12"),
            DiagnosticQuizOption(key="B", text="2/7", is_correct=False, targets_misconception_id="M011", explanation="Added numerators (1+1=2) and denominators (3+4=7) independently."),
            DiagnosticQuizOption(key="C", text="2/12", is_correct=False, explanation="Multiplied denominators (3*4=12) but simply added numerators."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Fractions with unlike denominators must be converted to common denominators before adding: 4/12 + 3/12 = 7/12."
    ),
    DiagnosticQuizQuestion(
        id="Q3",
        topic="algebra",
        question_text="Expand and simplify: (x + 5)²",
        options=[
            DiagnosticQuizOption(key="A", text="x² + 10x + 25", is_correct=True, explanation="Correct: x² + 2(x)(5) + 5² = x² + 10x + 25"),
            DiagnosticQuizOption(key="B", text="x² + 25", is_correct=False, targets_misconception_id="M023", explanation="Distributed exponent over addition: (a+b)² = a² + b² (omitted cross term)."),
            DiagnosticQuizOption(key="C", text="2x + 10", is_correct=False, explanation="Multiplied terms by 2 instead of squaring."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="(x + 5)² = (x + 5)(x + 5) = x² + 5x + 5x + 25 = x² + 10x + 25."
    ),
    DiagnosticQuizQuestion(
        id="Q4",
        topic="linear_equations",
        question_text="Solve for x: 3(x + 2) = 18",
        options=[
            DiagnosticQuizOption(key="A", text="x = 4", is_correct=True, explanation="Correct: 3x + 6 = 18 -> 3x = 12 -> x = 4"),
            DiagnosticQuizOption(key="B", text="x = 16/3", is_correct=False, targets_misconception_id="M018", explanation="Incomplete distribution: wrote 3x + 2 = 18 -> 3x = 16 -> x = 16/3."),
            DiagnosticQuizOption(key="C", text="x = 6", is_correct=False, explanation="Divided 18 by 3 to get 6, but forgot the +2 term."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Distribute 3 to both terms inside parentheses: 3x + 6 = 18. Subtract 6: 3x = 12. Divide by 3: x = 4."
    ),
    DiagnosticQuizQuestion(
        id="Q5",
        topic="percentages",
        question_text="A stock's value rises by 10% on Monday, and then rises by another 10% on Tuesday. What is the total percent increase from the initial value?",
        options=[
            DiagnosticQuizOption(key="A", text="21%", is_correct=True, explanation="Correct: Compounding gives 1.10 × 1.10 = 1.21, which represents a 21% net increase."),
            DiagnosticQuizOption(key="B", text="20%", is_correct=False, targets_misconception_id="M004", explanation="Simply added the percentages (10% + 10% = 20%) without accounting for compound base change."),
            DiagnosticQuizOption(key="C", text="100%", is_correct=False, explanation="Multiplied percentages directly as 10 × 10 = 100%."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Successive percentage increases compound: 100 -> 110 -> 121, meaning the total increase is 21%."
    ),
    DiagnosticQuizQuestion(
        id="Q6",
        topic="ratios_and_proportions",
        question_text="Divide ₹100 between Alice and Bob in the ratio 2 : 3. How much does Alice receive?",
        options=[
            DiagnosticQuizOption(key="A", text="₹40", is_correct=True, explanation="Correct: Alice receives 2/(2+3) = 2/5 of ₹100 = ₹40."),
            DiagnosticQuizOption(key="B", text="₹50", is_correct=False, targets_misconception_id="M007", explanation="Assumed equal split or confused part:part ratio with half:half fractions."),
            DiagnosticQuizOption(key="C", text="₹66.67", is_correct=False, explanation="Multiplied ₹100 by 2/3 instead of dividing by the sum of parts (5)."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="The total ratio parts are 2 + 3 = 5. Each part is ₹100 / 5 = ₹20. Alice gets 2 parts: 2 × ₹20 = ₹40."
    ),
    DiagnosticQuizQuestion(
        id="Q7",
        topic="basic_arithmetic",
        question_text="Evaluate the expression: 6 + 2 × 3",
        options=[
            DiagnosticQuizOption(key="A", text="12", is_correct=True, explanation="Correct: By BODMAS/PEMDAS, multiplication takes precedence over addition: 6 + (2 × 3) = 6 + 6 = 12."),
            DiagnosticQuizOption(key="B", text="24", is_correct=False, targets_misconception_id="M040", explanation="Evaluated strictly left-to-right without operator precedence: (6 + 2) × 3 = 8 × 3 = 24."),
            DiagnosticQuizOption(key="C", text="18", is_correct=False, explanation="Multiplied all numbers: 6 × 3 = 18."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Multiplication must be performed before addition: 2 × 3 = 6, and 6 + 6 = 12."
    ),
    DiagnosticQuizQuestion(
        id="Q8",
        topic="probability",
        question_text="A fair coin is flipped 5 times and lands on Heads every single time. What is the probability that the 6th flip lands on Tails?",
        options=[
            DiagnosticQuizOption(key="A", text="1/2 (50%)", is_correct=True, explanation="Correct: Each coin toss is an independent event; past outcomes do not alter future probabilities."),
            DiagnosticQuizOption(key="B", text="Greater than 50% ('Tails is due')", is_correct=False, targets_misconception_id="M029", explanation="Gambler's fallacy: believing that independent random streaks must self-correct in the short run."),
            DiagnosticQuizOption(key="C", text="1/64 (Less than 2%)", is_correct=False, explanation="Confused the probability of a specific sequence with the conditional probability of a single toss."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Coins have no memory. The probability of landing Tails on any fair coin toss is always 1/2 (50%)."
    ),
    DiagnosticQuizQuestion(
        id="Q9",
        topic="algebra",
        question_text="Evaluate: -3²",
        options=[
            DiagnosticQuizOption(key="A", text="-9", is_correct=True, explanation="Correct: Exponentiation has higher precedence than unary negation: -3² = -(3²) = -9."),
            DiagnosticQuizOption(key="B", text="+9", is_correct=False, targets_misconception_id="M027", explanation="Confused -3² with (-3)², assuming negative base without enclosing parentheses."),
            DiagnosticQuizOption(key="C", text="-6", is_correct=False, explanation="Multiplied -3 by 2 instead of squaring."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Without parentheses, the exponent applies only to the base 3: -(3 × 3) = -9. In contrast, (-3)² = +9."
    ),
    DiagnosticQuizQuestion(
        id="Q10",
        topic="fractions",
        question_text="Evaluate the division of fractions: 2/3 ÷ 4/5",
        options=[
            DiagnosticQuizOption(key="A", text="10/12 (5/6)", is_correct=True, explanation="Correct: Multiply by the reciprocal of the divisor: 2/3 × 5/4 = 10/12 = 5/6."),
            DiagnosticQuizOption(key="B", text="12/10 (6/5)", is_correct=False, targets_misconception_id="M012", explanation="Inverted the wrong fraction (the dividend instead of the divisor): 3/2 × 4/5 = 12/10."),
            DiagnosticQuizOption(key="C", text="8/15", is_correct=False, targets_misconception_id="M013", explanation="Multiplied straight across as if it were fraction multiplication: (2×4)/(3×5) = 8/15."),
            DiagnosticQuizOption(key="D", text="Other / I have a different answer or working", is_correct=False, explanation="Custom reasoning to diagnose with AI chatbot."),
        ],
        solution_explanation="Dividing by a fraction is equivalent to multiplying by its reciprocal: 2/3 ÷ 4/5 = 2/3 × 5/4 = 10/12 = 5/6."
    ),
]


@router.get(
    "/quiz/sample",
    response_model=list[DiagnosticQuizQuestion],
    summary="Get sample diagnostic math quiz questions",
)
def get_sample_quiz() -> list[DiagnosticQuizQuestion]:
    """Retrieve sample quantitative aptitude quiz items equipped with misconception-targeted distractors."""
    return SAMPLE_QUIZ_QUESTIONS

