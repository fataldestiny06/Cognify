# Cognify — Misconception System (Step 1)

This document describes the design and implementation of the **Misconception System** for **Cognify**, an adaptive learning platform for quantitative aptitude and school-level mathematics.

---

## 1. What is a Misconception?

A **misconception** is an incorrect, systematic belief or faulty mental model that leads a learner to produce erroneous reasoning in a predictable way. 

It is fundamentally different from a simple slip or calculation typo:
- **Calculation slip:** Student knows the procedure but computes $7 \times 8 = 54$.
- **Misconception:** Student systematically believes that $(a + b)^2 = a^2 + b^2$, or that moving $+7$ across the equals sign in $x + 7 = 15$ leaves $+7$ on the other side.

---

## 2. Why a Misconception is Separate from a Skill / Topic

| Concept | What it answers | Example |
| :--- | :--- | :--- |
| **Topic / Skill** | "What area is being tested?" | `Percentages`, `Linear Equations` |
| **Knowledge Graph** | "What concepts depend on what?" | `Common Denominator` $\rightarrow$ `Fraction Addition` |
| **Knowledge Tracing (e.g. AKT / BKT)** | "How much does the student know?" | `Probability mastery = 0.72` |
| **Misconception System** | **"What specific misunderstanding caused this student's error?"** | `M001: Confuses 'percentage of' with 'percentage more than'` |

Simply stating *"The student is weak at percentages"* does not allow an adaptive tutor to prescribe targeted remediation. Identifying `M001` immediately reveals that the student omitted the reference base and needs practice distinguishing comparative phrases.

---

## 3. How Misconception IDs Work (Controlled Taxonomy)

To prevent LLMs and downstream question generators from hallucinating unstructured error tags (e.g. `"student forgot how fractions work"`), the taxonomy uses a **strict controlled vocabulary**:

- **Format:** `M` followed by 3 or more digits (e.g., `M001`, `M002`, ..., `M045`).
- **Immutability:** Once assigned, an ID remains permanently stable.
- **Controlled Metadata:** Every misconception includes:
  - `id`: Stable ID
  - `name`: Descriptive title
  - `topic`: Mathematical domain (e.g., `percentages`, `fractions`, `algebra`)
  - `subtopic`: Specific area (e.g., `percentage_change`, `laws_of_exponents`)
  - `description`: Detailed explanation of the flawed mental model
  - `common_error_pattern`: Procedural/algebraic error representation
  - `example`: Concrete problem statement, correct answer, student answer, flaw explanation, sample distractor
  - `diagnostic_strategy`: Guidance on isolating this error from other mistakes
  - `severity`: Impact rating (`foundational`, `high`, `medium`, `low`)
  - `source`: Provenance tag (`curated_mathematical`, `eedi_derived`, `empirical_observation`)
  - `associated_concepts`: Knowledge graph concept tags
  - `related_misconceptions`: Graph edges with relation types (`related_to`, `special_case_of`, `generalization_of`, `prerequisite_gap`, `analogous_to`)
  - `external_mappings`: Map for linking external datasets (e.g. Eedi misconception IDs)

---

## 4. Initial Controlled Taxonomy (45 Misconceptions)

The initial curated taxonomy covers 45 distinct mathematical misconceptions across 8 quantitative aptitude domains:

1. **Percentages (`M001`–`M005`):**
   - `M001`: Confuses "percentage of" with "percentage more than"
   - `M002`: Base reversal in percentage change
   - `M003`: Percentage point versus percent change confusion
   - `M004`: Direct addition of successive percentage changes
   - `M005`: Incorrect denominator base in profit and loss calculations

2. **Ratios and Proportions (`M006`–`M010`):**
   - `M006`: Additive reasoning in proportional situations
   - `M007`: Confuses part-to-part ratio with part-to-whole fraction
   - `M008`: Direct proportion assumed for inverse proportion
   - `M009`: Inverting terms in unit rate calculation
   - `M010`: Failure to scale common term in compound ratios

3. **Fractions (`M011`–`M016`):**
   - `M011`: Independent numerator-denominator addition ($a/b + c/d = (a+c)/(b+d)$)
   - `M012`: Inverting wrong operand in fraction division
   - `M013`: Cross-multiplication misapplied to fraction multiplication
   - `M014`: Whole number magnitude heuristic applied to fractions ($1/8 > 1/4$)
   - `M015`: Simplification by subtraction rather than division
   - `M016`: Mixed number component-wise multiplication

4. **Linear Equations (`M017`–`M022`):**
   - `M017`: Sign change omission during term transposition
   - `M018`: Incomplete distribution of coefficient across parentheses
   - `M019`: Dividing only one term when isolating variable
   - `M020`: Operational view of the equals sign
   - `M021`: Negative sign misdistribution over parentheses
   - `M022`: Disregarding unitary coefficient of variables (treating $-x$ as $+x$ or $0$)

5. **Algebra (`M023`–`M028`):**
   - `M023`: Exponent distribution over addition ($(a+b)^2 = a^2 + b^2$)
   - `M024`: Inappropriate cancellation of terms in rational expressions
   - `M025`: Multiplying exponents when multiplying powers with identical bases
   - `M026`: Variable treated as shorthand label rather than variable quantity
   - `M027`: Negative base exponentiation precedence confusion ($-3^2$ vs $(-3)^2$)
   - `M028`: Linear scaling assumed for quadratic functions

6. **Probability (`M029`–`M034`):**
   - `M029`: Gambler's fallacy and law of averages misattribution
   - `M030`: Conjunction fallacy in compound events ($P(A \cap B) > P(A)$)
   - `M031`: Ignoring sampling without replacement
   - `M032`: Equiprobability bias across unequal combinatorial outcomes
   - `M033`: Confuses probability with odds ratio
   - `M034`: Conditionality reversal ($P(A|B) = P(B|A)$)

7. **Number Series (`M035`–`M039`):**
   - `M035`: Premature pattern termination in sequences
   - `M036`: Assuming constant arithmetic difference for geometric sequences
   - `M037`: Confuses term value with term position index
   - `M038`: Overlooking alternating polarity in dual series
   - `M039`: Ignoring second-order difference in quadratic sequences

8. **Basic Arithmetic (`M040`–`M045`):**
   - `M040`: Strict left-to-right evaluation ignoring operator precedence
   - `M041`: Subtraction commutativity error ($a - b = b - a$)
   - `M042`: Division by zero evaluated as zero or identity
   - `M043`: Decimal length heuristic in number comparison ($0.125 > 0.5$)
   - `M044`: Universal magnification misconception (multiplication always enlarges)
   - `M045`: Smaller-from-larger digit subtraction error (borrowing omission)

---

## 5. Do We Need Questions for Quizzes in Step 1?

**No, full quiz questions and item banks are NOT implemented in Step 1.**

- In **Step 1**, we establish the **taxonomy entity, graph relations, service layer, and student state interface**.
- Each misconception in the taxonomy includes an **exemplar problem context and diagnostic distractor specification** (`example.problem_statement`, `example.student_answer`, `example.sample_distractor`, and `diagnostic_strategy`).
- In **Step 2 (Question Generation + Distractor Design)**, Cognify will use these diagnostic strategies and sample distractors to generate full multiple-choice assessment items where each distractor maps directly to a specific misconception ID.

---

## 6. How the Future Reasoning Verifier Will Connect

When the reasoning verifier is introduced in a future step, it will operate as an error localization pipeline:

```text
Student Solution / Scratchpad
             │
             ▼
[Step Verifier]
Find earliest mathematically incorrect step
             │
             ▼
[Error Classifier]
Extract error signature (e.g. "dropped minus sign inside parentheses")
             │
             ▼
[Taxonomy Matcher]
Map signature to controlled ID -> M021
             │
             ▼
[Misconception Service]
POST /api/v1/misconceptions/evidence
{
  "student_id": "S123",
  "misconception_id": "M021",
  "observed_error": "Wrote 10 - (x - 4) = 6 - x",
  "reasoning_step": "Step 2",
  "source_question_id": "ALG_042"
}
             │
             ▼
[Bayesian Belief Update]
Posterior belief adjusted from 0.20 -> 0.47
```

---

## 7. How Future Question Generation Will Reference Misconceptions

In Step 2, the question generator will query the misconception taxonomy to create diagnostic items:

1. Query topic or skill: `GET /api/v1/misconceptions?topic=percentages`
2. Select target misconception: `M001`
3. Generate multiple choice item:
   - Correct Option: Base value increased by percentage ($150 + 30 = 180$)
   - **Distractor A (targeted to M001):** Raw percentage of base ($30$)
   - Distractor B: Common arithmetic slip ($170$)
   - Distractor C: Inverted base calculation ($125$)
4. When a student chooses Distractor A, Cognify records evidence directly against `M001`.

---

## 8. Probabilistic Student Belief Updates

Misconceptions are not binary flags; they are continuous beliefs $P(\text{Misconception} \mid \text{Evidence}) \in [0.0, 1.0]$:

### Bayesian Odds Formulation
$$\text{Odds}_{\text{post}} = \text{Odds}_{\text{prior}} \times \text{LR}$$
$$P_{\text{post}} = \frac{\text{Odds}_{\text{post}}}{1 + \text{Odds}_{\text{post}}}$$

- **Prior Suspicion:** $P_0 = 0.20$
- **Observation 1:** Student chooses matching diagnostic distractor $\rightarrow P_1 \approx 0.47$ (`active`)
- **Observation 2:** Student makes another matching error $\rightarrow P_2 \approx 0.81$ (`confirmed`)

### Diagnostic Status Classification
- **Suspected:** $P < 0.40$
- **Active:** $0.40 \le P < 0.75$
- **Confirmed:** $P \ge 0.75$
- **Remediated:** Explicitly verified as resolved through remediation items

---

## 9. API Reference

All routes are mounted at `/api/v1/misconceptions`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/misconceptions` | List all misconceptions (filter by `topic`, `severity`) |
| `GET` | `/misconceptions/{id}` | Get single misconception details |
| `GET` | `/misconceptions/{id}/related` | Get adjacent misconceptions in graph |
| `GET` | `/misconceptions/search?q=...` | Fuzzy keyword search |
| `GET` | `/misconceptions/topics` | List available taxonomy topics |
| `GET` | `/misconceptions/validate` | Verify taxonomy integrity |
| `POST` | `/misconceptions/evidence` | Record student error evidence & update belief |
| `GET` | `/misconceptions/students/{id}` | Get student misconception states |
| `GET` | `/misconceptions/students/{id}/profile`| Get student diagnostic profile |
