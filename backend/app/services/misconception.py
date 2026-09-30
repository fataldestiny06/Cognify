"""Misconception service layer and taxonomy graph repository.

Handles:
- Loading, indexing, and validating the controlled misconception taxonomy
- Graph navigation (related misconceptions, prerequisite gaps, generalizations)
- Search across misconceptions
- Student misconception probabilistic belief updating (Bayesian evidence tracking)
- In-memory and SQLAlchemy persistent storage
"""
from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.misconception import MisconceptionEvidenceRecord, StudentMisconception
from app.schemas.misconception import (
    MisconceptionBase,
    MisconceptionCreate,
    MisconceptionEvidenceCreate,
    MisconceptionEvidenceResponse,
    MisconceptionNeighbor,
    MisconceptionRelation,
    RelationType,
    StudentMisconceptionProfile,
    StudentMisconceptionState,
    StudentMisconceptionStatus,
    TaxonomyValidationReport,
)

DEFAULT_TAXONOMY_PATH = Path(__file__).parent.parent / "data" / "misconceptions_taxonomy.json"

# Bayesian update constants
INITIAL_PRIOR_BELIEF = 0.20
DEFAULT_LIKELIHOOD_RATIO = 3.5  # Matching error observation weight
MIN_BELIEF = 0.01
MAX_BELIEF = 0.99


class TaxonomyRepository:
    """In-memory indexed repository for the controlled misconception taxonomy."""

    def __init__(self, file_path: str | Path | None = None) -> None:
        self.file_path = Path(file_path or DEFAULT_TAXONOMY_PATH)
        self._misconceptions: dict[str, MisconceptionBase] = {}
        self._by_topic: dict[str, list[MisconceptionBase]] = {}
        self._graph: dict[str, list[MisconceptionRelation]] = {}
        self._reverse_graph: dict[str, list[tuple[str, MisconceptionRelation]]] = {}
        self.load()

    def load(self) -> None:
        """Load and parse the taxonomy JSON file into memory."""
        self._misconceptions.clear()
        self._by_topic.clear()
        self._graph.clear()
        self._reverse_graph.clear()

        if not self.file_path.exists():
            return

        with open(self.file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        for item in raw_data:
            model = MisconceptionBase.model_validate(item)
            mid = model.id.upper()
            self._misconceptions[mid] = model

            # Index by topic
            topic = model.topic.lower()
            if topic not in self._by_topic:
                self._by_topic[topic] = []
            self._by_topic[topic].append(model)

            # Build graph adjacency
            self._graph[mid] = model.related_misconceptions
            for rel in model.related_misconceptions:
                target_mid = rel.target_id.upper()
                if target_mid not in self._reverse_graph:
                    self._reverse_graph[target_mid] = []
                self._reverse_graph[target_mid].append((mid, rel))

    def get(self, misconception_id: str) -> MisconceptionBase | None:
        """Retrieve a single misconception by stable ID (case-insensitive)."""
        return self._misconceptions.get(misconception_id.strip().upper())

    def list_all(
        self,
        topic: str | None = None,
        severity: str | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> list[MisconceptionBase]:
        """List misconceptions with optional filtering and pagination."""
        if topic:
            normalized_topic = topic.strip().lower().replace(" ", "_")
            items = self._by_topic.get(normalized_topic, [])
        else:
            items = list(self._misconceptions.values())

        if severity:
            norm_severity = severity.strip().lower()
            items = [m for m in items if m.severity.value.lower() == norm_severity]

        return items[skip : skip + limit]

    def search(
        self,
        query: str,
        topic: str | None = None,
        limit: int = 20,
    ) -> list[MisconceptionBase]:
        """Keyword search across name, description, error pattern, and concepts."""
        tokens = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 1]
        if not tokens:
            return []

        candidates = self.list_all(topic=topic, limit=1000)
        scored: list[tuple[float, MisconceptionBase]] = []

        for m in candidates:
            score = 0.0
            name_lower = m.name.lower()
            desc_lower = m.description.lower()
            pattern_lower = m.common_error_pattern.lower()
            problem_lower = m.example.problem_statement.lower()
            flaw_lower = m.example.explanation_of_flaw.lower()
            concepts_joined = " ".join(m.associated_concepts).lower()

            for token in tokens:
                if token in m.id.lower():
                    score += 10.0
                if token in name_lower:
                    score += 5.0
                if token in concepts_joined:
                    score += 4.0
                if token in pattern_lower:
                    score += 3.0
                if token in desc_lower:
                    score += 2.0
                if token in flaw_lower or token in problem_lower:
                    score += 1.0

            if score > 0.0:
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def get_neighbors(self, misconception_id: str) -> list[MisconceptionNeighbor]:
        """Return all adjacent misconceptions with semantic relation types."""
        mid = misconception_id.strip().upper()
        if mid not in self._misconceptions:
            return []

        neighbors: list[MisconceptionNeighbor] = []
        seen_targets: set[tuple[str, str]] = set()

        # Direct outgoing edges
        for rel in self._graph.get(mid, []):
            target = self.get(rel.target_id)
            if target and (rel.target_id, rel.relation_type.value) not in seen_targets:
                neighbors.append(
                    MisconceptionNeighbor(
                        misconception=target,
                        relation_type=rel.relation_type,
                        description=rel.description,
                    )
                )
                seen_targets.add((rel.target_id, rel.relation_type.value))

        # Reverse incoming edges
        for source_id, rel in self._reverse_graph.get(mid, []):
            source = self.get(source_id)
            if source and (source_id, rel.relation_type.value) not in seen_targets:
                # Invert relation semantics if appropriate
                inverse_rel = rel.relation_type
                if rel.relation_type == RelationType.SPECIAL_CASE_OF:
                    inverse_rel = RelationType.GENERALIZATION_OF
                elif rel.relation_type == RelationType.GENERALIZATION_OF:
                    inverse_rel = RelationType.SPECIAL_CASE_OF

                neighbors.append(
                    MisconceptionNeighbor(
                        misconception=source,
                        relation_type=inverse_rel,
                        description=rel.description or f"Incoming relation from {source_id}",
                    )
                )
                seen_targets.add((source_id, inverse_rel.value))

        return neighbors

    def get_topics(self) -> list[str]:
        """Return all available distinct topic names."""
        return sorted(list(self._by_topic.keys()))

    def get_next_id(self) -> str:
        """Find the next sequential M-id (e.g. M046)."""
        max_num = 0
        for mid in self._misconceptions.keys():
            if mid.startswith("M") and mid[1:].isdigit():
                max_num = max(max_num, int(mid[1:]))
        return f"M{max_num + 1:03d}"

    def create(self, payload: MisconceptionCreate, persist_to_disk: bool = True) -> MisconceptionBase:
        """Dynamically add a new misconception node and wire its edges into the graph."""
        mid = (payload.id or self.get_next_id()).strip().upper()
        if mid in self._misconceptions:
            raise ValueError(f"Misconception with ID '{mid}' already exists")

        model_dict = payload.model_dump()
        model_dict["id"] = mid
        model = MisconceptionBase.model_validate(model_dict)

        self._misconceptions[mid] = model
        topic = model.topic.lower()
        if topic not in self._by_topic:
            self._by_topic[topic] = []
        self._by_topic[topic].append(model)

        # Build graph edges
        self._graph[mid] = model.related_misconceptions
        for rel in model.related_misconceptions:
            target_mid = rel.target_id.upper()
            if target_mid not in self._reverse_graph:
                self._reverse_graph[target_mid] = []
            self._reverse_graph[target_mid].append((mid, rel))

        # Save to disk if taxonomy file exists
        if persist_to_disk and self.file_path.exists():
            try:
                all_dump = [m.model_dump() for m in self._misconceptions.values()]
                with open(self.file_path, "w", encoding="utf-8") as f:
                    json.dump(all_dump, f, indent=2)
            except Exception as e:
                print(f"Warning: could not persist taxonomy to disk: {e}")

        return model


    def validate_integrity(self) -> TaxonomyValidationReport:
        """Validate integrity constraints across the entire taxonomy."""
        errors: list[str] = []
        duplicate_ids: list[str] = []
        invalid_relations: list[str] = []

        seen_ids: set[str] = set()
        for mid, m in self._misconceptions.items():
            if mid in seen_ids:
                duplicate_ids.append(mid)
            seen_ids.add(mid)

            # Check relation targets
            for rel in m.related_misconceptions:
                target_mid = rel.target_id.upper()
                if target_mid not in self._misconceptions:
                    invalid_relations.append(
                        f"{mid} references nonexistent target '{rel.target_id}'"
                    )

        if duplicate_ids:
            errors.append(f"Found duplicate IDs: {duplicate_ids}")
        if invalid_relations:
            errors.extend(invalid_relations)

        is_valid = len(errors) == 0
        return TaxonomyValidationReport(
            total_misconceptions=len(self._misconceptions),
            topics=self.get_topics(),
            is_valid=is_valid,
            duplicate_ids=duplicate_ids,
            invalid_relations=invalid_relations,
            errors=errors,
        )


# Global default taxonomy repository
_taxonomy_repo: TaxonomyRepository | None = None


def get_taxonomy_repository() -> TaxonomyRepository:
    """Singleton provider for the taxonomy repository."""
    global _taxonomy_repo
    if _taxonomy_repo is None:
        _taxonomy_repo = TaxonomyRepository()
    return _taxonomy_repo


class MisconceptionService:
    """Service handling misconception queries, graph traversal, and student belief tracking."""

    def __init__(self, repo: TaxonomyRepository | None = None) -> None:
        self.repo = repo or get_taxonomy_repository()
        # In-memory storage for test runs or environments without DB sessions
        self._in_memory_states: dict[tuple[str, str], StudentMisconceptionState] = {}
        self._in_memory_evidence: list[dict[str, Any]] = []

    def get_misconception(self, misconception_id: str) -> MisconceptionBase | None:
        """Fetch a misconception by ID."""
        return self.repo.get(misconception_id)

    def list_misconceptions(
        self,
        topic: str | None = None,
        severity: str | None = None,
        skip: int = 0,
        limit: int = 100,
    ) -> list[MisconceptionBase]:
        """List misconceptions with filtering."""
        return self.repo.list_all(topic=topic, severity=severity, skip=skip, limit=limit)

    def search_misconceptions(
        self,
        query: str,
        topic: str | None = None,
        limit: int = 20,
    ) -> list[MisconceptionBase]:
        """Search misconceptions by keywords."""
        return self.repo.search(query=query, topic=topic, limit=limit)

    def get_related_misconceptions(self, misconception_id: str) -> list[MisconceptionNeighbor]:
        """Retrieve neighboring misconceptions in the graph."""
        return self.repo.get_neighbors(misconception_id)

    def get_topics(self) -> list[str]:
        """Return available math topics."""
        return self.repo.get_topics()

    def validate_taxonomy(self) -> TaxonomyValidationReport:
        """Run taxonomy validation."""
        return self.repo.validate_integrity()

    def create_misconception(self, payload: MisconceptionCreate) -> MisconceptionBase:
        """Create and place a new misconception into the graph."""
        return self.repo.create(payload)


    @staticmethod
    def _compute_bayesian_update(
        prior_belief: float,
        likelihood_ratio: float = DEFAULT_LIKELIHOOD_RATIO,
    ) -> float:
        """Update probability using odds form of Bayes theorem.

        Odds_post = Odds_prior * LR
        P_post = Odds_post / (1 + Odds_post)
        """
        p = min(max(prior_belief, 0.001), 0.999)
        prior_odds = p / (1.0 - p)
        post_odds = prior_odds * likelihood_ratio
        posterior = post_odds / (1.0 + post_odds)
        return round(min(max(posterior, MIN_BELIEF), MAX_BELIEF), 4)

    @staticmethod
    def _determine_status(belief: float) -> StudentMisconceptionStatus:
        """Classify belief probability into diagnostic status."""
        if belief < 0.40:
            return StudentMisconceptionStatus.SUSPECTED
        elif belief < 0.75:
            return StudentMisconceptionStatus.ACTIVE
        else:
            return StudentMisconceptionStatus.CONFIRMED

    def record_evidence(
        self,
        payload: MisconceptionEvidenceCreate,
        db: Session | None = None,
    ) -> tuple[StudentMisconceptionState, MisconceptionEvidenceResponse]:
        """Record diagnostic evidence from a student error and update probabilistic belief.

        If a database session is provided, updates are committed to the DB.
        Otherwise, updates are stored in the service's memory store.
        """
        mid = payload.misconception_id.strip().upper()
        misconception = self.repo.get(mid)
        if not misconception:
            raise ValueError(f"Unknown misconception ID '{mid}'")

        student_id = payload.student_id.strip()
        now = datetime.now(timezone.utc)

        if db is not None:
            # ── Database persistence mode ──
            stmt = select(StudentMisconception).where(
                StudentMisconception.student_id == student_id,
                StudentMisconception.misconception_id == mid,
            )
            state_rec = db.scalars(stmt).first()

            if state_rec is None:
                prior_belief = INITIAL_PRIOR_BELIEF
                if payload.confidence_delta is not None:
                    posterior_belief = payload.confidence_delta
                else:
                    posterior_belief = INITIAL_PRIOR_BELIEF

                evidence_count = 1
                new_status = self._determine_status(posterior_belief).value

                state_rec = StudentMisconception(
                    id=uuid.uuid4(),
                    student_id=student_id,
                    misconception_id=mid,
                    belief=posterior_belief,
                    evidence_count=evidence_count,
                    status=new_status,
                    last_observed_at=now,
                )
                db.add(state_rec)
            else:
                prior_belief = state_rec.belief
                if payload.confidence_delta is not None:
                    posterior_belief = min(max(prior_belief + payload.confidence_delta, MIN_BELIEF), MAX_BELIEF)
                else:
                    posterior_belief = self._compute_bayesian_update(prior_belief)

                evidence_count = state_rec.evidence_count + 1
                state_rec.belief = posterior_belief
                state_rec.evidence_count = evidence_count
                state_rec.status = self._determine_status(posterior_belief).value
                state_rec.last_observed_at = now

            # Log evidence record
            evidence_id = uuid.uuid4()
            evidence_rec = MisconceptionEvidenceRecord(
                id=evidence_id,
                student_id=student_id,
                misconception_id=mid,
                source_question_id=payload.source_question_id,
                observed_error=payload.observed_error,
                reasoning_step=payload.reasoning_step,
                prior_belief=prior_belief,
                posterior_belief=posterior_belief,
                confidence_delta=payload.confidence_delta,
                created_at=now,
            )
            db.add(evidence_rec)
            db.commit()
            db.refresh(state_rec)

            state_schema = StudentMisconceptionState(
                student_id=state_rec.student_id,
                misconception_id=state_rec.misconception_id,
                belief=state_rec.belief,
                evidence_count=state_rec.evidence_count,
                status=StudentMisconceptionStatus(state_rec.status),
                last_observed_at=state_rec.last_observed_at,
            )
            evidence_schema = MisconceptionEvidenceResponse(
                evidence_id=str(evidence_id),
                student_id=student_id,
                misconception_id=mid,
                observed_error=payload.observed_error,
                source_question_id=payload.source_question_id,
                reasoning_step=payload.reasoning_step,
                prior_belief=prior_belief,
                posterior_belief=posterior_belief,
                recorded_at=now,
            )
            return state_schema, evidence_schema

        else:
            # ── In-memory mode ──
            key = (student_id, mid)
            existing = self._in_memory_states.get(key)

            if existing is None:
                prior_belief = INITIAL_PRIOR_BELIEF
                if payload.confidence_delta is not None:
                    posterior_belief = payload.confidence_delta
                else:
                    posterior_belief = INITIAL_PRIOR_BELIEF
                evidence_count = 1
            else:
                prior_belief = existing.belief
                if payload.confidence_delta is not None:
                    posterior_belief = min(max(prior_belief + payload.confidence_delta, MIN_BELIEF), MAX_BELIEF)
                else:
                    posterior_belief = self._compute_bayesian_update(prior_belief)
                evidence_count = existing.evidence_count + 1

            status = self._determine_status(posterior_belief)
            state_schema = StudentMisconceptionState(
                student_id=student_id,
                misconception_id=mid,
                belief=posterior_belief,
                evidence_count=evidence_count,
                status=status,
                last_observed_at=now,
            )
            self._in_memory_states[key] = state_schema

            evidence_id = str(uuid.uuid4())
            evidence_schema = MisconceptionEvidenceResponse(
                evidence_id=evidence_id,
                student_id=student_id,
                misconception_id=mid,
                observed_error=payload.observed_error,
                source_question_id=payload.source_question_id,
                reasoning_step=payload.reasoning_step,
                prior_belief=prior_belief,
                posterior_belief=posterior_belief,
                recorded_at=now,
            )
            self._in_memory_evidence.append(evidence_schema.model_dump())
            return state_schema, evidence_schema

    def get_student_states(
        self,
        student_id: str,
        misconception_id: str | None = None,
        db: Session | None = None,
    ) -> list[StudentMisconceptionState]:
        """Fetch all tracked misconception states for a student."""
        student_id = student_id.strip()
        mid = misconception_id.strip().upper() if misconception_id else None

        if db is not None:
            stmt = select(StudentMisconception).where(StudentMisconception.student_id == student_id)
            if mid:
                stmt = stmt.where(StudentMisconception.misconception_id == mid)
            records = db.scalars(stmt).all()
            return [
                StudentMisconceptionState(
                    student_id=r.student_id,
                    misconception_id=r.misconception_id,
                    belief=r.belief,
                    evidence_count=r.evidence_count,
                    status=StudentMisconceptionStatus(r.status),
                    last_observed_at=r.last_observed_at,
                )
                for r in records
            ]
        else:
            results = []
            for (sid, m_id), state in self._in_memory_states.items():
                if sid == student_id:
                    if mid is None or m_id == mid:
                        results.append(state)
            return results

    def get_student_profile(
        self,
        student_id: str,
        db: Session | None = None,
    ) -> StudentMisconceptionProfile:
        """Generate a complete diagnostic summary profile for a student."""
        states = self.get_student_states(student_id=student_id, db=db)
        suspected = sum(1 for s in states if s.status == StudentMisconceptionStatus.SUSPECTED)
        active = sum(1 for s in states if s.status == StudentMisconceptionStatus.ACTIVE)
        confirmed = sum(1 for s in states if s.status == StudentMisconceptionStatus.CONFIRMED)

        return StudentMisconceptionProfile(
            student_id=student_id,
            states=states,
            total_tracked=len(states),
            suspected_count=suspected,
            active_count=active,
            confirmed_count=confirmed,
        )


_service_instance: MisconceptionService | None = None


def get_misconception_service() -> MisconceptionService:
    """Singleton provider for MisconceptionService."""
    global _service_instance
    if _service_instance is None:
        _service_instance = MisconceptionService()
    return _service_instance
