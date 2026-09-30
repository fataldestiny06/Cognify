/**
 * Misconception API types – mirrors backend app/schemas/misconception.py
 */

export type MisconceptionSeverity = 'low' | 'medium' | 'high' | 'foundational'
export type MisconceptionSource =
  | 'curated_mathematical'
  | 'eedi_derived'
  | 'empirical_observation'
export type RelationType =
  | 'related_to'
  | 'prerequisite_gap'
  | 'generalization_of'
  | 'special_case_of'
  | 'analogous_to'
export type StudentMisconceptionStatus = 'suspected' | 'active' | 'confirmed' | 'remediated'

export interface MisconceptionExample {
  problem_statement: string
  correct_answer: string
  student_answer: string
  explanation_of_flaw: string
  sample_distractor: string | null
}

export interface MisconceptionRelation {
  target_id: string
  relation_type: RelationType
  description: string | null
}

export interface Misconception {
  id: string
  name: string
  topic: string
  subtopic: string | null
  description: string
  common_error_pattern: string
  example: MisconceptionExample
  diagnostic_strategy: string
  severity: MisconceptionSeverity
  source: MisconceptionSource
  associated_concepts: string[]
  external_mappings: Record<string, unknown>
  related_misconceptions: MisconceptionRelation[]
}

export interface MisconceptionNeighbor {
  misconception: Misconception
  relation_type: RelationType
  description: string | null
}

export interface StudentMisconceptionState {
  student_id: string
  misconception_id: string
  belief: number
  evidence_count: number
  status: StudentMisconceptionStatus
  last_observed_at: string
}
