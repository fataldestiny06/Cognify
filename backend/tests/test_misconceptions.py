"""Unit and integration tests for the Cognify Misconception System.

Verifies:
- Taxonomy integrity: unique IDs, required fields, valid topics, valid graph edges
- Schema validation: rejection of invalid IDs, out-of-bound beliefs, missing fields
- Service functionality: get, list, filter, search, graph neighbor traversal
- Student state & Bayesian belief update: 0.20 -> ~0.47 -> ~0.81 trajectory
- Database persistence: SQLite session recording for states and evidence logs
- REST API: FastAPI endpoints under /misconceptions
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Generator
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_db
from app.api.routes import misconceptions as misconceptions_routes
from app.core.database import Base
from app.models.misconception import MisconceptionEvidenceRecord, StudentMisconception
from app.schemas.misconception import (
    MisconceptionBase,
    MisconceptionEvidenceCreate,
    MisconceptionExample,
    MisconceptionRelation,
    MisconceptionSeverity,
    MisconceptionSource,
    RelationType,
    StudentMisconceptionState,
    StudentMisconceptionStatus,
)
from app.services.misconception import (
    DEFAULT_TAXONOMY_PATH,
    MisconceptionService,
    TaxonomyRepository,
    get_taxonomy_repository,
)


# ── Fixtures ──

@pytest.fixture(scope="module")
def taxonomy_repo() -> TaxonomyRepository:
    """Load the canonical taxonomy repository."""
    return get_taxonomy_repository()


@pytest.fixture()
def service(taxonomy_repo: TaxonomyRepository) -> MisconceptionService:
    """Create an isolated MisconceptionService instance for testing."""
    return MisconceptionService(repo=taxonomy_repo)


@pytest.fixture()
def sqlite_db() -> Generator[Session, None, None]:
    """Temp file-backed SQLite database session with misconception tables created."""
    import tempfile
    fd, path_str = tempfile.mkstemp(prefix="cognify-test-misconceptions-", suffix=".db")
    import os
    os.close(fd)
    db_path = Path(path_str)

    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionTesting = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionTesting()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()
        try:
            db_path.unlink(missing_ok=True)
        except OSError:
            pass



@pytest.fixture()
def test_client(sqlite_db: Session) -> TestClient:
    """FastAPI TestClient with overridden DB session."""
    app = FastAPI(title="Cognify Test App")
    app.include_router(misconceptions_routes.router, prefix="/api/v1/misconceptions")

    def override_get_db():
        yield sqlite_db

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


# ── 1. Taxonomy Integrity Tests ──

class TestTaxonomyIntegrity:
    """Verify the canonical taxonomy meets all schema, uniqueness, and relational constraints."""

    def test_canonical_file_exists_and_contains_entries(self):
        assert DEFAULT_TAXONOMY_PATH.exists(), f"Taxonomy file missing at {DEFAULT_TAXONOMY_PATH}"
        with open(DEFAULT_TAXONOMY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) >= 30, f"Expected at least 30 misconceptions, found {len(data)}"

    def test_all_misconception_ids_are_unique(self, taxonomy_repo: TaxonomyRepository):
        validation = taxonomy_repo.validate_integrity()
        assert len(validation.duplicate_ids) == 0, f"Duplicate IDs detected: {validation.duplicate_ids}"
        assert validation.is_valid, f"Taxonomy validation failed: {validation.errors}"

    def test_all_required_fields_present_and_non_empty(self, taxonomy_repo: TaxonomyRepository):
        all_items = taxonomy_repo.list_all(limit=1000)
        for m in all_items:
            assert m.id.startswith("M"), f"Misconception ID must start with M: {m.id}"
            assert len(m.name) >= 3
            assert len(m.topic) >= 2
            assert len(m.description) >= 10
            assert len(m.common_error_pattern) >= 5
            assert len(m.diagnostic_strategy) >= 10
            assert m.example is not None
            assert len(m.example.problem_statement) >= 5
            assert len(m.example.correct_answer) >= 1
            assert len(m.example.student_answer) >= 1
            assert len(m.example.explanation_of_flaw) >= 5

    def test_all_topics_are_valid_and_expected_domains_covered(self, taxonomy_repo: TaxonomyRepository):
        topics = taxonomy_repo.get_topics()
        expected_topics = {
            "percentages",
            "ratios_and_proportions",
            "fractions",
            "linear_equations",
            "algebra",
            "probability",
            "number_series",
            "basic_arithmetic",
        }
        for topic in expected_topics:
            assert topic in topics, f"Expected topic '{topic}' missing from taxonomy"

    def test_all_relationship_references_are_valid_ids(self, taxonomy_repo: TaxonomyRepository):
        validation = taxonomy_repo.validate_integrity()
        assert len(validation.invalid_relations) == 0, f"Dangling references: {validation.invalid_relations}"


# ── 2. Pydantic Schema & Controlled Vocabulary Tests ──

class TestMisconceptionSchemas:
    """Verify input validation and strict schema enforcement."""

    def test_valid_misconception_creation(self):
        m = MisconceptionBase(
            id="M100",
            name="Test Misconception",
            topic="percentages",
            description="A detailed test description of the misconception.",
            common_error_pattern="Pattern description here.",
            example=MisconceptionExample(
                problem_statement="What is 10% of 50?",
                correct_answer="5",
                student_answer="500",
                explanation_of_flaw="Multiplied instead of divided by 100.",
                sample_distractor="500",
            ),
            diagnostic_strategy="Provide multiplied options.",
            severity=MisconceptionSeverity.HIGH,
            source=MisconceptionSource.CURATED_MATHEMATICAL,
        )
        assert m.id == "M100"
        assert m.topic == "percentages"

    def test_invalid_misconception_id_rejected(self):
        with pytest.raises(ValidationError):
            MisconceptionBase(
                id="invalid_id",  # Missing 'M' prefix and digits
                name="Invalid ID Test",
                topic="algebra",
                description="A test description.",
                common_error_pattern="Pattern here.",
                example=MisconceptionExample(
                    problem_statement="Test?",
                    correct_answer="1",
                    student_answer="2",
                    explanation_of_flaw="Flaw here.",
                ),
                diagnostic_strategy="Strategy here.",
            )

    def test_invalid_relation_target_id_rejected(self):
        with pytest.raises(ValidationError):
            MisconceptionRelation(target_id="BAD_TARGET", relation_type=RelationType.RELATED_TO)

    def test_invalid_student_belief_bounds(self):
        # Belief must be between 0.0 and 1.0
        with pytest.raises(ValidationError):
            StudentMisconceptionState(
                student_id="S001",
                misconception_id="M001",
                belief=1.5,  # Exceeds 1.0
                evidence_count=1,
            )

        with pytest.raises(ValidationError):
            StudentMisconceptionState(
                student_id="S001",
                misconception_id="M001",
                belief=-0.1,  # Below 0.0
                evidence_count=1,
            )


# ── 3. Service Layer Tests ──

class TestMisconceptionService:
    """Verify service operations: retrieval, filtering, search, and graph traversal."""

    def test_get_existing_misconception(self, service: MisconceptionService):
        m = service.get_misconception("M001")
        assert m is not None
        assert m.id == "M001"
        assert "percentage" in m.name.lower()

    def test_get_nonexistent_misconception_returns_none(self, service: MisconceptionService):
        m = service.get_misconception("M999")
        assert m is None

    def test_list_misconceptions_with_topic_filter(self, service: MisconceptionService):
        pct_items = service.list_misconceptions(topic="percentages")
        assert len(pct_items) >= 5
        for item in pct_items:
            assert item.topic == "percentages"

    def test_list_misconceptions_with_severity_filter(self, service: MisconceptionService):
        foundational = service.list_misconceptions(severity="foundational")
        assert len(foundational) > 0
        for item in foundational:
            assert item.severity == MisconceptionSeverity.FOUNDATIONAL

    def test_search_misconceptions(self, service: MisconceptionService):
        # Search for PEMDAS / order of operations error
        results = service.search_misconceptions("order of operations precedence")
        assert len(results) > 0
        assert any(r.id == "M040" for r in results)

        # Search for coin toss / gambler's fallacy
        results_coin = service.search_misconceptions("gambler independent coin")
        assert len(results_coin) > 0
        assert any(r.id == "M029" for r in results_coin)

    def test_get_related_misconceptions_graph_neighbors(self, service: MisconceptionService):
        # M001 has outgoing edges to M002 and M004
        neighbors = service.get_related_misconceptions("M001")
        neighbor_ids = [n.misconception.id for n in neighbors]
        assert "M002" in neighbor_ids
        assert "M004" in neighbor_ids

        # Reverse lookup: M002 should see M001 in its neighborhood
        m002_neighbors = service.get_related_misconceptions("M002")
        m002_neighbor_ids = [n.misconception.id for n in m002_neighbors]
        assert "M001" in m002_neighbor_ids


# ── 4. Student Evidence & Bayesian Belief Updates ──

class TestStudentMisconceptionTracking:
    """Verify evidence logging and probabilistic belief update progression."""

    def test_recording_evidence_rejects_invalid_misconception_id(self, service: MisconceptionService):
        payload = MisconceptionEvidenceCreate(
            student_id="S001",
            misconception_id="M999",
            observed_error="Some error",
        )
        with pytest.raises(ValueError, match="Unknown misconception ID"):
            service.record_evidence(payload)

    def test_bayesian_belief_update_progression(self, service: MisconceptionService):
        """Test the specified progression: 0.20 initial -> ~0.47 second error -> ~0.81 third error."""
        student_id = "test_student_42"
        mid = "M001"

        # Observation 1: Initial suspicion
        ev1 = MisconceptionEvidenceCreate(
            student_id=student_id,
            misconception_id=mid,
            observed_error="Selected 30 instead of 180 for 20% more than 150",
            source_question_id="Q101",
            reasoning_step="Step 1: Computed 150 * 0.20 = 30",
        )
        state1, log1 = service.record_evidence(ev1)
        assert state1.student_id == student_id
        assert state1.misconception_id == mid
        assert state1.belief == 0.20
        assert state1.evidence_count == 1
        assert state1.status == StudentMisconceptionStatus.SUSPECTED

        # Observation 2: Second matching error
        ev2 = MisconceptionEvidenceCreate(
            student_id=student_id,
            misconception_id=mid,
            observed_error="Selected 40 for 10% more than 400",
            source_question_id="Q102",
        )
        state2, log2 = service.record_evidence(ev2)
        assert state2.evidence_count == 2
        assert 0.45 <= state2.belief <= 0.48  # Expecting ~0.467 -> rounded 0.47
        assert state2.status == StudentMisconceptionStatus.ACTIVE
        assert log2.prior_belief == 0.20

        # Observation 3: Third matching error
        ev3 = MisconceptionEvidenceCreate(
            student_id=student_id,
            misconception_id=mid,
            observed_error="Selected 15 for 25% more than 60",
            source_question_id="Q103",
        )
        state3, log3 = service.record_evidence(ev3)
        assert state3.evidence_count == 3
        assert state3.belief >= 0.75
        assert state3.status == StudentMisconceptionStatus.CONFIRMED

        # Student diagnostic profile summary
        profile = service.get_student_profile(student_id=student_id)
        assert profile.total_tracked == 1
        assert profile.confirmed_count == 1

    def test_database_persistence_mode(self, service: MisconceptionService, sqlite_db: Session):
        """Test persisting state and evidence logs directly in SQLite."""
        student_id = "student_db_test"
        mid = "M011"

        ev = MisconceptionEvidenceCreate(
            student_id=student_id,
            misconception_id=mid,
            observed_error="Added 1/2 + 1/3 = 2/5",
            source_question_id="FRAC_01",
        )
        state, log = service.record_evidence(ev, db=sqlite_db)
        assert state.belief == 0.20

        # Query database directly
        db_state = sqlite_db.query(StudentMisconception).filter_by(student_id=student_id).first()
        assert db_state is not None
        assert db_state.misconception_id == mid
        assert db_state.belief == 0.20

        db_evidence = sqlite_db.query(MisconceptionEvidenceRecord).filter_by(student_id=student_id).all()
        assert len(db_evidence) == 1
        assert db_evidence[0].source_question_id == "FRAC_01"


# ── 5. REST API Endpoint Tests ──

class TestMisconceptionAPIEndpoints:
    """Verify HTTP responses from FastAPI routes."""

    def test_api_list_misconceptions(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 30

    def test_api_filter_by_topic(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions?topic=algebra")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 5
        assert all(item["topic"] == "algebra" for item in data)

    def test_api_get_by_id_success(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions/M001")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "M001"
        assert "percentage" in data["topic"]

    def test_api_get_by_id_not_found(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions/M999")
        assert response.status_code == 404

    def test_api_get_related_misconceptions(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions/M001/related")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 2

    def test_api_search_misconceptions(self, test_client: TestClient):
        response = test_client.get("/api/v1/misconceptions/search?q=fraction")
        assert response.status_code == 200
        data = response.json()
        assert len(data) > 0
        assert any("fraction" in item["topic"] or "fraction" in item["description"].lower() for item in data)

    def test_api_record_evidence_and_fetch_student_state(self, test_client: TestClient):
        payload = {
            "student_id": "api_student_01",
            "misconception_id": "M006",
            "observed_error": "Added 4 to second ratio term instead of multiplying",
            "source_question_id": "Q_RATIO_01",
        }
        post_resp = test_client.post("/api/v1/misconceptions/evidence", json=payload)
        assert post_resp.status_code == 201
        evidence_data = post_resp.json()
        assert evidence_data["student_id"] == "api_student_01"
        assert evidence_data["misconception_id"] == "M006"
        assert evidence_data["prior_belief"] == 0.20

        # Fetch student state
        get_resp = test_client.get("/api/v1/misconceptions/students/api_student_01")
        assert get_resp.status_code == 200
        states = get_resp.json()
        assert len(states) == 1
        assert states[0]["misconception_id"] == "M006"
        assert states[0]["belief"] == 0.20

        # Fetch student profile
        prof_resp = test_client.get("/api/v1/misconceptions/students/api_student_01/profile")
        assert prof_resp.status_code == 200
        profile = prof_resp.json()
        assert profile["total_tracked"] == 1
        assert profile["suspected_count"] == 1
