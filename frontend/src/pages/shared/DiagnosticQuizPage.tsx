import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useNavigate } from 'react-router-dom'
import {
  CheckCircle2,
  XCircle,
  Sparkles,
  Network,
  Bot,
  ArrowRight,
  TrendingUp,
  RotateCcw,
  Trophy,
  BrainCircuit,
} from 'lucide-react'
import Card from '../../components/ui/Card'
import Badge from '../../components/ui/Badge'
import Button from '../../components/ui/Button'
import { misconceptionsApi } from '../../api/client'
import { useAuthStore } from '../../store/authStore'
import type { Misconception } from '../../types'

interface QuizOption {
  key: string
  text: string
  is_correct: boolean
  targets_misconception_id?: string
  explanation?: string
}

interface QuizQuestion {
  id: string
  topic: string
  question_text: string
  options: QuizOption[]
  solution_explanation: string
}

interface ChatDiagnosticResult {
  ai_response: string
  matches_existing_id: string | null
  confidence: number
  placement_rationale?: string
  proposed_new_misconception?: Misconception
  auto_placed_node_id?: string | null
  auto_placed_in_graph?: boolean
}

interface QuestionResult {
  questionId: string
  topic: string
  isCorrect: boolean
  selectedOption: string
  misconceptionId?: string
  autoPlacedNodeId?: string | null
}

export default function DiagnosticQuizPage() {
  const user = useAuthStore((s) => s.user)
  const navigate = useNavigate()
  const base = `/${user?.role ?? 'student'}`

  const [questions, setQuestions] = useState<QuizQuestion[]>([])
  const [loading, setLoading] = useState(true)
  const [currentIndex, setCurrentIndex] = useState(0)
  const [selectedOption, setSelectedOption] = useState<string | null>(null)
  const [studentExplanation, setStudentExplanation] = useState('')

  // Evaluation states
  const [submitted, setSubmitted] = useState(false)
  const [evaluating, setEvaluating] = useState(false)
  const [chatResult, setChatResult] = useState<ChatDiagnosticResult | null>(null)

  // Quiz history & completion state
  const [results, setResults] = useState<QuestionResult[]>([])
  const [isFinished, setIsFinished] = useState(false)

  // Fetch sample quiz on mount
  useEffect(() => {
    async function loadQuiz() {
      try {
        const data = await misconceptionsApi.getSampleQuiz()
        setQuestions(data)
      } catch (err) {
        console.error('Failed to load sample quiz:', err)
      } finally {
        setLoading(false)
      }
    }
    loadQuiz()
  }, [])

  const currentQ = questions[currentIndex]

  function handleSelectOption(key: string) {
    if (submitted) return
    setSelectedOption(key)
    setChatResult(null)
  }

  async function handleSubmitAnswer() {
    if (!currentQ || !selectedOption) return
    setSubmitted(true)
    setEvaluating(true)

    const chosen = currentQ.options.find((o) => o.key === selectedOption)
    const isCorrect = !!chosen?.is_correct
    const isCustomOrIncorrect = !isCorrect || chosen?.key === 'D' || studentExplanation.trim().length > 0

    let autoPlacedId: string | null = null

    try {
      // 1. If it targets a known misconception, log evidence to backend
      if (chosen?.targets_misconception_id) {
        await misconceptionsApi.recordEvidence({
          student_id: user?.id || 'demo_student',
          misconception_id: chosen.targets_misconception_id,
          observed_error: `Selected option ${chosen.key}: ${chosen.text}`,
          source_question_id: currentQ.id,
        })
      }

      // 2. Run Gemini AI Diagnostic Chatbot (uses server-side Gemini 2.5 Flash)
      if (isCustomOrIncorrect) {
        const diag = await misconceptionsApi.diagnoseChat({
          problem_statement: currentQ.question_text,
          correct_answer: currentQ.options.find((o) => o.is_correct)?.text || '',
          student_answer: chosen?.text || selectedOption,
          student_explanation: studentExplanation,
        })
        setChatResult(diag)
        if (diag.auto_placed_in_graph && diag.auto_placed_node_id) {
          autoPlacedId = diag.auto_placed_node_id
        }
      }

      // Record result
      setResults((prev) => [
        ...prev,
        {
          questionId: currentQ.id,
          topic: currentQ.topic,
          isCorrect,
          selectedOption,
          misconceptionId: chosen?.targets_misconception_id,
          autoPlacedNodeId: autoPlacedId,
        },
      ])
    } catch (err) {
      console.error('Diagnostic error:', err)
    } finally {
      setEvaluating(false)
    }
  }

  function handleNextQuestion() {
    if (currentIndex >= questions.length - 1) {
      setIsFinished(true)
      return
    }
    setSelectedOption(null)
    setStudentExplanation('')
    setSubmitted(false)
    setChatResult(null)
    setCurrentIndex((prev) => prev + 1)
  }

  function handleRestartQuiz() {
    setCurrentIndex(0)
    setSelectedOption(null)
    setStudentExplanation('')
    setSubmitted(false)
    setChatResult(null)
    setResults([])
    setIsFinished(false)
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary" />
      </div>
    )
  }

  if (isFinished) {
    const totalCorrect = results.filter((r) => r.isCorrect).length
    const scorePct = Math.round((totalCorrect / questions.length) * 100)
    const diagnosedMisconceptions = Array.from(
      new Set(results.map((r) => r.misconceptionId).filter(Boolean)),
    )
    const newlyPlacedNodes = Array.from(
      new Set(results.map((r) => r.autoPlacedNodeId).filter(Boolean)),
    )

    return (
      <motion.div
        initial={{ opacity: 0, scale: 0.98 }}
        animate={{ opacity: 1, scale: 1 }}
        className="max-w-2xl mx-auto space-y-6 text-center py-6"
      >
        <Card className="p-8 border border-[var(--border-default)] space-y-6">
          <div className="mx-auto w-16 h-16 rounded-full bg-primary/10 border border-primary/20 flex items-center justify-center">
            <Trophy className="h-8 w-8 text-primary" />
          </div>

          <div>
            <h2 className="text-2xl font-bold text-[var(--text-primary)]">
              Quiz Completed!
            </h2>
            <p className="text-sm text-[var(--text-tertiary)] mt-1">
              You answered all 10 diagnostic questions. Here is your psychometric breakdown:
            </p>
          </div>

          {/* Score Highlight */}
          <div className="grid grid-cols-2 gap-4 max-w-sm mx-auto">
            <div className="bg-[var(--bg-tertiary)] p-4 rounded-xl border border-[var(--border-default)]">
              <span className="text-3xl font-extrabold text-[var(--text-primary)]">
                {totalCorrect}/{questions.length}
              </span>
              <p className="text-xs text-[var(--text-tertiary)] mt-1 font-medium">
                Correct Answers ({scorePct}%)
              </p>
            </div>
            <div className="bg-[var(--bg-tertiary)] p-4 rounded-xl border border-[var(--border-default)]">
              <span className="text-3xl font-extrabold text-primary">
                {diagnosedMisconceptions.length + newlyPlacedNodes.length}
              </span>
              <p className="text-xs text-[var(--text-tertiary)] mt-1 font-medium">
                Misconceptions Isolated
              </p>
            </div>
          </div>

          {/* Diagnosed Misconceptions */}
          {diagnosedMisconceptions.length > 0 && (
            <div className="text-left bg-[var(--bg-secondary)] p-4 rounded-xl border border-[var(--border-default)] space-y-2">
              <h4 className="text-xs font-bold text-[var(--text-tertiary)] uppercase tracking-wider flex items-center gap-1.5">
                <BrainCircuit className="h-3.5 w-3.5 text-amber-500" />
                Detected Known Misconceptions:
              </h4>
              <div className="flex flex-wrap gap-2">
                {diagnosedMisconceptions.map((mid) => (
                  <Badge key={mid} variant="warning" size="md">
                    {mid}
                  </Badge>
                ))}
              </div>
            </div>
          )}

          {/* Newly Placed Nodes */}
          {newlyPlacedNodes.length > 0 && (
            <div className="text-left bg-emerald-500/5 p-4 rounded-xl border border-emerald-500/30 space-y-2">
              <h4 className="text-xs font-bold text-emerald-400 uppercase tracking-wider flex items-center gap-1.5">
                <Network className="h-3.5 w-3.5" />
                Automatically Placed into Misconception Graph:
              </h4>
              <p className="text-xs text-[var(--text-secondary)]">
                The Gemini AI analyzed your novel reasoning and automatically created permanent nodes in the graph:
              </p>
              <div className="flex flex-wrap gap-2">
                {newlyPlacedNodes.map((nid) => (
                  <Badge key={nid} variant="success" size="md">
                    Node {nid}
                  </Badge>
                ))}
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-3 pt-4 border-t border-[var(--border-default)]">
            <Button variant="secondary" onClick={handleRestartQuiz} className="w-full sm:w-auto">
              <RotateCcw className="h-4 w-4 mr-1.5" /> Retake Quiz
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                const target = newlyPlacedNodes[0] || diagnosedMisconceptions[0] || 'M001'
                navigate(`${base}/misconceptions?selected=${target}`)
              }}
              className="w-full sm:w-auto"
            >
              <Network className="h-4 w-4 mr-1.5" /> Explore Updated Misconception Graph
            </Button>
          </div>
        </Card>
      </motion.div>
    )
  }

  if (!currentQ) {
    return <div>No quiz questions available.</div>
  }

  const chosenOption = currentQ.options.find((o) => o.key === selectedOption)
  const isLastQuestion = currentIndex === questions.length - 1

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      {/* Top Header */}
      <div>
        <div className="flex items-center gap-2">
          <h2 className="text-2xl font-bold text-[var(--text-primary)]">
            Diagnostic Math Quiz
          </h2>
          <Badge variant="primary" size="sm">
            10 Questions
          </Badge>
        </div>
        <p className="text-sm text-[var(--text-tertiary)] mt-1">
          Answer the questions below. If you have custom working or an alternative approach, type it in to let the Gemini AI diagnose your reasoning and automatically update the graph.
        </p>
      </div>

      {/* Question Card */}
      <Card className="border border-[var(--border-default)] p-6 space-y-6">
        {/* Progress Bar & Topic */}
        <div className="flex items-center justify-between gap-4 border-b border-[var(--border-default)] pb-4">
          <div className="flex items-center gap-2.5">
            <span className="px-2.5 py-1 rounded-md text-xs font-bold bg-primary text-white shadow-sm tracking-wide">
              Question {currentIndex + 1} of {questions.length}
            </span>
            <Badge variant="info" size="sm" className="capitalize font-medium">
              {currentQ.topic.replace(/_/g, ' ')}
            </Badge>
          </div>

          <div className="flex items-center gap-1">
            {questions.map((_, i) => (
              <span
                key={i}
                className={`h-2 w-2 rounded-full transition-all ${
                  i === currentIndex
                    ? 'w-5 bg-primary'
                    : i < currentIndex
                    ? 'bg-primary/50'
                    : 'bg-[var(--bg-tertiary)]'
                }`}
              />
            ))}
          </div>
        </div>

        {/* Question Text */}
        <h3 className="text-lg font-semibold text-[var(--text-primary)] leading-relaxed">
          {currentQ.question_text}
        </h3>

        {/* Options Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          {currentQ.options.map((opt) => {
            const isSelected = selectedOption === opt.key
            let borderClass = 'border-[var(--border-default)] hover:border-primary/50'

            if (submitted) {
              if (opt.is_correct) {
                borderClass = 'border-emerald-500 bg-emerald-500/10 text-emerald-400'
              } else if (isSelected && !opt.is_correct) {
                borderClass = 'border-rose-500 bg-rose-500/10 text-rose-400'
              }
            } else if (isSelected) {
              borderClass = 'border-primary ring-1 ring-primary bg-primary/5'
            }

            return (
              <button
                key={opt.key}
                type="button"
                onClick={() => handleSelectOption(opt.key)}
                className={`flex items-start gap-3 p-3.5 rounded-xl border text-left transition-all ${borderClass}`}
              >
                <span
                  className={`h-6 w-6 rounded-lg text-xs font-bold flex items-center justify-center shrink-0 transition-colors ${
                    isSelected
                      ? 'bg-primary text-white'
                      : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)]'
                  }`}
                >
                  {opt.key}
                </span>
                <span className="text-sm font-medium text-[var(--text-primary)]">
                  {opt.text}
                </span>
              </button>
            )
          })}
        </div>

        {/* Student Reasoning Textarea */}
        <div className="space-y-1.5 pt-2">
          <label className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider">
            Optional: Explain your working or thought process:
          </label>
          <textarea
            rows={2}
            value={studentExplanation}
            onChange={(e) => setStudentExplanation(e.target.value)}
            disabled={submitted}
            placeholder="e.g. 'I simplified 6 + 2 first to get 8, then multiplied by 3...'"
            className="w-full bg-[var(--bg-secondary)] border border-[var(--border-default)] rounded-lg p-3 text-xs text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-primary disabled:opacity-60"
          />
        </div>

        {/* Controls */}
        <div className="flex items-center justify-between pt-2">
          <Button
            variant="primary"
            onClick={handleSubmitAnswer}
            disabled={!selectedOption || submitted || evaluating}
          >
            {evaluating ? 'Gemini AI Analyzing...' : 'Submit Answer'}
          </Button>

          {submitted && (
            <Button variant="secondary" onClick={handleNextQuestion}>
              {isLastQuestion ? 'See Quiz Results' : 'Next Question'}{' '}
              <ArrowRight className="h-4 w-4 ml-1" />
            </Button>
          )}
        </div>
      </Card>

      {/* AI Diagnostic Output */}
      <AnimatePresence>
        {submitted && (
          <motion.div
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="space-y-4"
          >
            {chosenOption?.is_correct ? (
              <Card className="border border-emerald-500/30 bg-emerald-500/5 p-4 flex items-start gap-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <h4 className="text-sm font-bold text-emerald-400">
                    Correct Solution!
                  </h4>
                  <p className="text-xs text-[var(--text-secondary)]">
                    {currentQ.solution_explanation}
                  </p>
                </div>
              </Card>
            ) : (
              <Card className="border border-primary/30 bg-[var(--bg-secondary)] p-5 space-y-4 shadow-sm">
                <div className="flex items-center justify-between border-b border-[var(--border-default)] pb-3">
                  <div className="flex items-center gap-2">
                    <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center">
                      <Bot className="h-4 w-4 text-primary" />
                    </div>
                    <div>
                      <h4 className="text-sm font-bold text-[var(--text-primary)]">
                        Gemini Misconception Diagnosis
                      </h4>
                      <p className="text-[11px] text-[var(--text-tertiary)]">
                        Powered by Google Gemini 2.5 Flash
                      </p>
                    </div>
                  </div>

                  {chosenOption?.targets_misconception_id && (
                    <Badge variant="warning" size="sm">
                      Matches {chosenOption.targets_misconception_id}
                    </Badge>
                  )}
                </div>

                {evaluating ? (
                  <div className="flex items-center gap-2 text-xs text-[var(--text-tertiary)] py-4">
                    <Sparkles className="h-4 w-4 animate-spin text-primary" />
                    Analyzing error pattern with Gemini AI...
                  </div>
                ) : chatResult ? (
                  <div className="space-y-3 text-xs">
                    <div className="bg-[var(--bg-tertiary)] p-3 rounded-lg border border-[var(--border-default)] text-[var(--text-secondary)] leading-relaxed">
                      {chatResult.ai_response}
                    </div>

                    {/* Matched existing node */}
                    {chatResult.matches_existing_id && (
                      <div className="flex items-center justify-between bg-primary/10 border border-primary/20 p-3 rounded-lg">
                        <div className="flex items-center gap-2">
                          <TrendingUp className="h-4 w-4 text-primary" />
                          <span className="font-semibold text-[var(--text-primary)]">
                            Bayesian Belief Updated for {chatResult.matches_existing_id}
                          </span>
                        </div>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => navigate(`${base}/misconceptions?selected=${chatResult.matches_existing_id}`)}
                          className="text-xs"
                        >
                          View in Graph <ArrowRight className="h-3.5 w-3.5 ml-1" />
                        </Button>
                      </div>
                    )}

                    {/* Novel node automatically placed into graph */}
                    {chatResult.auto_placed_in_graph && chatResult.auto_placed_node_id && (
                      <div className="border border-emerald-500/40 bg-emerald-500/10 p-3.5 rounded-xl space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-emerald-400 flex items-center gap-1.5">
                            <Network className="h-4 w-4" />
                            ✓ Automatically Placed in Misconception Graph as {chatResult.auto_placed_node_id}
                          </span>
                          <Badge variant="success" size="sm">
                            {chatResult.proposed_new_misconception?.topic || 'math'}
                          </Badge>
                        </div>
                        <p className="text-[var(--text-secondary)]">
                          {chatResult.placement_rationale}
                        </p>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => navigate(`${base}/misconceptions?selected=${chatResult.auto_placed_node_id}`)}
                          className="text-xs mt-1"
                        >
                          Inspect {chatResult.auto_placed_node_id} in Graph{' '}
                          <ArrowRight className="h-3.5 w-3.5 ml-1" />
                        </Button>
                      </div>
                    )}
                  </div>
                ) : null}
              </Card>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
