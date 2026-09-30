import { useEffect, useRef, useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useSearchParams } from 'react-router-dom'
import {
  Network,
  Search,
  Sparkles,
  ArrowRight,
  ExternalLink,
  Layers,
  BookOpen,
  CheckCircle2,
  XCircle,
  HelpCircle,
  TrendingUp,
} from 'lucide-react'
import Card from '../../components/ui/Card'
import Badge from '../../components/ui/Badge'
import Button from '../../components/ui/Button'
import Input from '../../components/ui/Input'
import { misconceptionsApi } from '../../api/client'
import type { Misconception, MisconceptionNeighbor } from '../../types'
import { useAuthStore } from '../../store/authStore'

const TOPIC_COLORS: Record<string, string> = {
  percentages: '#f97316',
  ratios_and_proportions: '#8b5cf6',
  fractions: '#06b6d4',
  linear_equations: '#22c55e',
  algebra: '#ec4899',
  probability: '#eab308',
  number_series: '#14b8a6',
  basic_arithmetic: '#f43f5e',
}

const SEVERITY_VARIANTS: Record<string, 'danger' | 'warning' | 'info' | 'default'> = {
  foundational: 'danger',
  high: 'warning',
  medium: 'info',
  low: 'default',
}

interface GraphNode extends Misconception {
  x: number
  y: number
  vx: number
  vy: number
  radius: number
}

export default function MisconceptionsPage() {
  const user = useAuthStore((s) => s.user)
  const [searchParams] = useSearchParams()
  const initialSelectedId = searchParams.get('selected') || 'M001'

  const [misconceptions, setMisconceptions] = useState<Misconception[]>([])
  const [loading, setLoading] = useState(true)
  const [selectedTopic, setSelectedTopic] = useState<string>('all')
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedId)
  const [related, setRelated] = useState<MisconceptionNeighbor[]>([])
  const [viewMode, setViewMode] = useState<'graph' | 'list'>('graph')
  const [simulatedBelief, setSimulatedBelief] = useState<number | null>(null)
  const [simulating, setSimulating] = useState(false)

  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const simulationRef = useRef<number | null>(null)
  const nodesRef = useRef<GraphNode[]>([])

  // Fetch all misconceptions on mount
  useEffect(() => {
    let mounted = true
    async function load() {
      try {
        const data = await misconceptionsApi.list({ limit: 200 })
        if (mounted) {
          setMisconceptions(data)
          const targetFromUrl = searchParams.get('selected')
          if (targetFromUrl && data.some((m) => m.id === targetFromUrl)) {
            setSelectedId(targetFromUrl)
          }
          setLoading(false)
        }
      } catch (err) {
        console.error('Failed to load misconceptions:', err)
        if (mounted) setLoading(false)
      }
    }
    load()
    return () => {
      mounted = false
    }
  }, [searchParams])

  // Fetch related misconceptions when selectedId changes
  useEffect(() => {
    if (!selectedId) {
      setRelated([])
      return
    }
    let mounted = true
    async function loadRelated() {
      try {
        const data = await misconceptionsApi.getRelated(selectedId)
        if (mounted) setRelated(data)
      } catch {
        if (mounted) setRelated([])
      }
    }
    loadRelated()
    return () => {
      mounted = false
    }
  }, [selectedId])

  // Filtered list based on search and topic
  const filteredMisconceptions = useMemo(() => {
    return misconceptions.filter((m) => {
      const matchTopic = selectedTopic === 'all' || m.topic === selectedTopic
      const matchSearch =
        !searchQuery ||
        m.id.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.description.toLowerCase().includes(searchQuery.toLowerCase()) ||
        m.common_error_pattern.toLowerCase().includes(searchQuery.toLowerCase())
      return matchTopic && matchSearch
    })
  }, [misconceptions, selectedTopic, searchQuery])

  // Unique topics
  const topics = useMemo(() => {
    const set = new Set<string>()
    misconceptions.forEach((m) => set.add(m.topic))
    return Array.from(set).sort()
  }, [misconceptions])

  const selectedItem = useMemo(() => {
    return misconceptions.find((m) => m.id === selectedId) || null
  }, [misconceptions, selectedId])

  const [hoveredId, setHoveredId] = useState<string | null>(null)

  // 1. Calculate static force layout once when misconceptions data loads
  useEffect(() => {
    if (misconceptions.length === 0) return

    const canvas = canvasRef.current
    const width = canvas?.parentElement?.clientWidth || 750
    const height = 550

    // Group misconceptions by topic for natural regional clustering
    const topicGroups: Record<string, Misconception[]> = {}
    misconceptions.forEach((m) => {
      if (!topicGroups[m.topic]) topicGroups[m.topic] = []
      topicGroups[m.topic].push(m)
    })

    const topicList = Object.keys(topicGroups)
    const cx = width / 2
    const cy = height / 2
    const clusterRadius = Math.min(width, height) * 0.33

    const initialNodes: GraphNode[] = []

    topicList.forEach((t, tIdx) => {
      const angle = (2 * Math.PI * tIdx) / topicList.length - Math.PI / 2
      const groupCenterX = cx + clusterRadius * Math.cos(angle)
      const groupCenterY = cy + clusterRadius * Math.sin(angle)
      const groupMembers = topicGroups[t]

      groupMembers.forEach((m, mIdx) => {
        const spread = Math.min(width, height) * 0.09
        const memberAngle = (2 * Math.PI * mIdx) / groupMembers.length
        const radius = m.severity === 'foundational' ? 14 : m.severity === 'high' ? 11 : 9
        initialNodes.push({
          ...m,
          x: groupCenterX + spread * Math.cos(memberAngle),
          y: groupCenterY + spread * Math.sin(memberAngle),
          vx: 0,
          vy: 0,
          radius,
        })
      })
    })

    // Edges
    const edges: [string, string][] = []
    misconceptions.forEach((m) => {
      m.related_misconceptions.forEach((rel) => {
        edges.push([m.id, rel.target_id])
      })
    })

    const nodeMap = new Map<string, GraphNode>()
    initialNodes.forEach((n) => nodeMap.set(n.id, n))

    // Run force simulation synchronously for 220 iterations to fully relax
    for (let iter = 0; iter < 220; iter++) {
      // Repulsion between all nodes
      for (let i = 0; i < initialNodes.length; i++) {
        for (let j = i + 1; j < initialNodes.length; j++) {
          const a = initialNodes[i]
          const b = initialNodes[j]
          const dx = a.x - b.x
          const dy = a.y - b.y
          const dist = Math.sqrt(dx * dx + dy * dy) || 1
          if (dist < 160) {
            const force = (160 - dist) / dist
            const fx = dx * force * 0.04
            const fy = dy * force * 0.04
            a.vx += fx
            a.vy += fy
            b.vx -= fx
            b.vy -= fy
          }
        }
      }

      // Edge attraction
      edges.forEach(([src, tgt]) => {
        const a = nodeMap.get(src)
        const b = nodeMap.get(tgt)
        if (!a || !b) return
        const dx = b.x - a.x
        const dy = b.y - a.y
        const dist = Math.sqrt(dx * dx + dy * dy) || 1
        const force = (dist - 65) * 0.018
        const fx = (dx / dist) * force
        const fy = (dy / dist) * force
        a.vx += fx
        a.vy += fy
        b.vx -= fx
        b.vy -= fy
      })

      // Soft centering gravity
      initialNodes.forEach((n) => {
        n.vx += (cx - n.x) * 0.003
        n.vy += (cy - n.y) * 0.003
        n.vx *= 0.82
        n.vy *= 0.82
        n.x += n.vx
        n.y += n.vy
        n.x = Math.max(28, Math.min(width - 28, n.x))
        n.y = Math.max(28, Math.min(height - 28, n.y))
      })
    }

    nodesRef.current = initialNodes
  }, [misconceptions])

  // 2. High-performance, stable canvas renderer (zero movement on click/selection)
  useEffect(() => {
    if (viewMode !== 'graph' || loading || nodesRef.current.length === 0) return

    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const width = canvas.parentElement?.clientWidth || 700
    const height = 550
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = height * dpr
    canvas.style.width = `${width}px`
    canvas.style.height = `${height}px`
    ctx.scale(dpr, dpr)

    ctx.clearRect(0, 0, width, height)

    const nodes = nodesRef.current
    const nodeMap = new Map<string, GraphNode>()
    nodes.forEach((n) => nodeMap.set(n.id, n))

    const activeIds = new Set(filteredMisconceptions.map((m) => m.id))

    // Determine focus
    const focusId = hoveredId || selectedId
    const connectedToFocus = new Set<string>()
    if (focusId) {
      connectedToFocus.add(focusId)
    }

    // Build edges list
    const edges: [string, string][] = []
    misconceptions.forEach((m) => {
      m.related_misconceptions.forEach((rel) => {
        edges.push([m.id, rel.target_id])
        if (focusId && (m.id === focusId || rel.target_id === focusId)) {
          connectedToFocus.add(m.id)
          connectedToFocus.add(rel.target_id)
        }
      })
    })

    // Draw edges
    edges.forEach(([src, tgt]) => {
      const a = nodeMap.get(src)
      const b = nodeMap.get(tgt)
      if (!a || !b) return

      const isFocusedEdge = focusId && (a.id === focusId || b.id === focusId)
      const matchesFilter = activeIds.has(src) && activeIds.has(tgt)

      ctx.beginPath()
      ctx.moveTo(a.x, a.y)
      ctx.lineTo(b.x, b.y)

      if (isFocusedEdge) {
        ctx.strokeStyle = '#6366f1'
        ctx.lineWidth = 2.4
      } else if (matchesFilter) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)'
        ctx.lineWidth = 1
      } else {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.06)'
        ctx.lineWidth = 0.6
      }
      ctx.stroke()
    })

    // Draw nodes
    nodes.forEach((n) => {
      const isSelected = n.id === selectedId
      const isHovered = n.id === hoveredId
      const isConnected = connectedToFocus.has(n.id)
      const isFiltered = activeIds.has(n.id)
      const color = TOPIC_COLORS[n.topic] || '#94a3b8'

      ctx.save()

      let alpha = 1
      if (!isFiltered) alpha = 0.15
      else if (focusId && !isConnected) alpha = 0.35
      ctx.globalAlpha = alpha

      if (isSelected || isHovered) {
        ctx.shadowColor = color
        ctx.shadowBlur = 22
      }

      ctx.beginPath()
      ctx.arc(n.x, n.y, isSelected ? n.radius + 3 : isHovered ? n.radius + 2 : n.radius, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()

      ctx.lineWidth = isSelected ? 3 : isHovered ? 2 : 1.5
      ctx.strokeStyle = isSelected || isHovered ? '#ffffff' : 'rgba(0, 0, 0, 0.25)'
      ctx.stroke()

      // ID Label
      if (isSelected || isHovered || isConnected || isFiltered) {
        ctx.font = isSelected || isHovered ? 'bold 11px sans-serif' : '10px sans-serif'
        ctx.fillStyle = isSelected || isHovered ? '#ffffff' : 'rgba(255, 255, 255, 0.85)'
        ctx.textAlign = 'center'
        ctx.fillText(n.id, n.x, n.y + n.radius + 12)
      }

      ctx.restore()
    })
  }, [viewMode, loading, misconceptions, filteredMisconceptions, selectedId, hoveredId])

  // Mouse event listeners: hover and click
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || viewMode !== 'graph') return

    function handleMouseMove(e: MouseEvent) {
      const rect = canvas!.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const hit = nodesRef.current.find((n) => {
        const dx = mx - n.x
        const dy = my - n.y
        return dx * dx + dy * dy <= (n.radius + 6) * (n.radius + 6)
      })
      if (hit) {
        canvas!.style.cursor = 'pointer'
        setHoveredId(hit.id)
      } else {
        canvas!.style.cursor = 'default'
        setHoveredId(null)
      }
    }

    function handleClick(e: MouseEvent) {
      const rect = canvas!.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const hit = nodesRef.current.find((n) => {
        const dx = mx - n.x
        const dy = my - n.y
        return dx * dx + dy * dy <= (n.radius + 6) * (n.radius + 6)
      })
      if (hit) {
        setSelectedId(hit.id)
        setSimulatedBelief(null)
      }
    }

    canvas.addEventListener('mousemove', handleMouseMove)
    canvas.addEventListener('click', handleClick)

    return () => {
      canvas.removeEventListener('mousemove', handleMouseMove)
      canvas.removeEventListener('click', handleClick)
    }
  }, [viewMode])

  // Handle live error observation simulation
  async function handleSimulateEvidence() {
    if (!selectedId) return
    setSimulating(true)
    try {
      const res = await misconceptionsApi.recordEvidence({
        student_id: user?.id || 'live_preview_student',
        misconception_id: selectedId,
        observed_error: `Selected diagnostic distractor for ${selectedItem?.name}`,
        source_question_id: 'PREVIEW_TEST_01',
      })
      setSimulatedBelief(res.posterior_belief)
    } catch (err) {
      console.error(err)
    } finally {
      setSimulating(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-2xl font-bold text-[var(--text-primary)]">
              Misconception Knowledge Graph
            </h2>
            <Badge variant="primary" size="sm">
              45 Nodes
            </Badge>
          </div>
          <p className="text-sm text-[var(--text-tertiary)] mt-1">
            Controlled mathematical misconception taxonomy with interconnected error patterns and Bayesian belief tracking.
          </p>
        </div>

        {/* View Mode Switcher */}
        <div className="flex items-center gap-1 bg-[var(--bg-tertiary)] p-1 rounded-lg border border-[var(--border-default)] shrink-0 self-start sm:self-auto">
          <button
            onClick={() => setViewMode('graph')}
            className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
              viewMode === 'graph'
                ? 'bg-[var(--bg-secondary)] text-[var(--text-primary)] shadow-sm'
                : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
            }`}
          >
            <Network className="h-3.5 w-3.5" />
            Graph View
          </button>
          <button
            onClick={() => setViewMode('list')}
            className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
              viewMode === 'list'
                ? 'bg-[var(--bg-secondary)] text-[var(--text-primary)] shadow-sm'
                : 'text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Taxonomy List
          </button>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <Card padding={false} className="p-3">
        <div className="flex flex-col md:flex-row items-stretch md:items-center gap-3">
          <div className="relative flex-1">
            <Input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by ID (M001), error rule, or keyword..."
              className="pl-9"
            />
            <Search className="h-4 w-4 text-[var(--text-tertiary)] absolute left-3 top-1/2 -translate-y-1/2" />
          </div>

          {/* Topic Pills */}
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1 md:pb-0 scrollbar-none">
            <button
              onClick={() => setSelectedTopic('all')}
              className={`px-2.5 py-1 text-xs rounded-full border transition-all shrink-0 ${
                selectedTopic === 'all'
                  ? 'bg-primary/10 border-primary text-[var(--text-primary)] font-semibold'
                  : 'border-[var(--border-default)] text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
              }`}
            >
              All Topics
            </button>
            {topics.map((t) => (
              <button
                key={t}
                onClick={() => setSelectedTopic(t)}
                className={`flex items-center gap-1.5 px-2.5 py-1 text-xs rounded-full border transition-all shrink-0 ${
                  selectedTopic === t
                    ? 'border-transparent text-white font-semibold'
                    : 'border-[var(--border-default)] text-[var(--text-tertiary)] hover:text-[var(--text-primary)]'
                }`}
                style={{
                  backgroundColor:
                    selectedTopic === t
                      ? TOPIC_COLORS[t] || '#6366f1'
                      : 'transparent',
                }}
              >
                <span
                  className="w-1.5 h-1.5 rounded-full"
                  style={{
                    backgroundColor: TOPIC_COLORS[t] || '#6366f1',
                  }}
                />
                {t.replace(/_/g, ' ')}
              </button>
            ))}
          </div>
        </div>
      </Card>

      {/* Main Content Area: Graph Canvas + Inspector Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Visual Graph or List */}
        <div className="lg:col-span-7 xl:col-span-8 space-y-4">
          {viewMode === 'graph' ? (
            <Card padding={false} className="overflow-hidden border border-[var(--border-default)] bg-[var(--bg-secondary)]">
              {/* Header outside the graph canvas */}
              <div className="px-4 py-2.5 border-b border-[var(--border-default)] bg-[var(--bg-tertiary)]/40 flex items-center justify-between text-xs text-[var(--text-tertiary)]">
                <span className="font-semibold text-[var(--text-secondary)] uppercase tracking-wider text-[11px]">
                  Interactive Force Network
                </span>
                <span className="text-[11px] text-[var(--text-tertiary)] hidden sm:inline">
                  Click any node to inspect details & connections
                </span>
              </div>

              <canvas
                ref={canvasRef}
                className="w-full block"
              />

              {/* Legend bar */}
              <div className="p-3 border-t border-[var(--border-default)] bg-[var(--bg-tertiary)]/40 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-tertiary)]">
                <div className="flex items-center gap-3">
                  <span className="flex items-center gap-1">
                    <span className="w-2.5 h-2.5 rounded-full bg-red-500" /> Foundational
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-amber-500" /> High
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-1.5 h-1.5 rounded-full bg-blue-500" /> Medium
                  </span>
                </div>
                <span>Showing {filteredMisconceptions.length} of {misconceptions.length} nodes</span>
              </div>
            </Card>
          ) : (
            /* Card List View */
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-h-[600px] overflow-y-auto pr-1">
              {filteredMisconceptions.map((m) => {
                const isSelected = m.id === selectedId
                const topicColor = TOPIC_COLORS[m.topic] || '#6366f1'
                return (
                  <Card
                    key={m.id}
                    hover
                    onClick={() => {
                      setSelectedId(m.id)
                      setSimulatedBelief(null)
                    }}
                    className={`cursor-pointer transition-all border ${
                      isSelected
                        ? 'border-primary ring-1 ring-primary bg-primary/5'
                        : 'border-[var(--border-default)]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span
                        className="text-xs font-bold px-2 py-0.5 rounded text-white"
                        style={{ backgroundColor: topicColor }}
                      >
                        {m.id}
                      </span>
                      <Badge variant={SEVERITY_VARIANTS[m.severity] || 'default'} size="sm">
                        {m.severity}
                      </Badge>
                    </div>
                    <h4 className="font-semibold text-sm text-[var(--text-primary)] line-clamp-1">
                      {m.name}
                    </h4>
                    <p className="text-xs text-[var(--text-tertiary)] mt-1 line-clamp-2">
                      {m.description}
                    </p>
                  </Card>
                )
              })}
            </div>
          )}
        </div>

        {/* Right Column: Node Inspector & Diagnostic Detail Panel */}
        <div className="lg:col-span-5 xl:col-span-4 space-y-4">
          <AnimatePresence mode="wait">
            {selectedItem ? (
              <motion.div
                key={selectedItem.id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.2 }}
                className="space-y-4"
              >
                <Card className="border border-[var(--border-default)]">
                  {/* Item Header */}
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2">
                        <span
                          className="text-sm font-bold px-2 py-0.5 rounded text-white"
                          style={{
                            backgroundColor:
                              TOPIC_COLORS[selectedItem.topic] || '#6366f1',
                          }}
                        >
                          {selectedItem.id}
                        </span>
                        <Badge
                          variant={
                            SEVERITY_VARIANTS[selectedItem.severity] || 'default'
                          }
                          size="sm"
                        >
                          {selectedItem.severity}
                        </Badge>
                      </div>
                      <h3 className="text-lg font-bold text-[var(--text-primary)] mt-2">
                        {selectedItem.name}
                      </h3>
                      <span className="text-xs text-[var(--text-tertiary)] capitalize">
                        {selectedItem.topic.replace(/_/g, ' ')} • {selectedItem.subtopic?.replace(/_/g, ' ')}
                      </span>
                    </div>
                  </div>

                  {/* Conceptual Explanation */}
                  <div className="mt-4 pt-3 border-t border-[var(--border-default)] space-y-3">
                    <div>
                      <h5 className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider mb-1">
                        Conceptual Flaw
                      </h5>
                      <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
                        {selectedItem.description}
                      </p>
                    </div>

                    <div>
                      <h5 className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider mb-1">
                        Common Error Pattern
                      </h5>
                      <div className="bg-[var(--bg-tertiary)] p-2.5 rounded-lg border border-[var(--border-default)] font-mono text-xs text-[var(--text-primary)]">
                        {selectedItem.common_error_pattern}
                      </div>
                    </div>
                  </div>

                  {/* Concrete Problem Example */}
                  <div className="mt-4 pt-3 border-t border-[var(--border-default)] space-y-2">
                    <h5 className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider flex items-center gap-1.5">
                      <BookOpen className="h-3.5 w-3.5" /> Exemplar Problem
                    </h5>

                    <div className="bg-[var(--bg-secondary)] p-3 rounded-lg border border-[var(--border-default)] text-xs space-y-2">
                      <p className="font-medium text-[var(--text-primary)]">
                        "{selectedItem.example.problem_statement}"
                      </p>

                      <div className="flex items-start gap-2 text-emerald-600 dark:text-emerald-400">
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                        <div>
                          <span className="font-semibold">Correct:</span> {selectedItem.example.correct_answer}
                        </div>
                      </div>

                      <div className="flex items-start gap-2 text-rose-600 dark:text-rose-400">
                        <XCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                        <div>
                          <span className="font-semibold">Student Answer:</span> {selectedItem.example.student_answer}
                        </div>
                      </div>

                      {selectedItem.example.sample_distractor && (
                        <div className="mt-1 pt-1.5 border-t border-[var(--border-default)] flex items-center justify-between text-[11px] text-[var(--text-tertiary)]">
                          <span>Targeted Quiz Distractor:</span>
                          <span className="font-mono px-1.5 py-0.5 rounded bg-[var(--bg-tertiary)] text-[var(--text-primary)] font-bold">
                            {selectedItem.example.sample_distractor}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Connected Misconceptions Graph Edges */}
                  <div className="mt-4 pt-3 border-t border-[var(--border-default)] space-y-2">
                    <h5 className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider">
                      Connected Nodes in Graph ({related.length})
                    </h5>
                    {related.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {related.map((rel) => (
                          <button
                            key={rel.misconception.id}
                            onClick={() => {
                              setSelectedId(rel.misconception.id)
                              setSimulatedBelief(null)
                            }}
                            className="flex items-center gap-1.5 px-2 py-1 bg-[var(--bg-tertiary)] hover:bg-primary/10 border border-[var(--border-default)] hover:border-primary/30 rounded text-xs transition-all"
                          >
                            <span className="font-bold text-primary">
                              {rel.misconception.id}
                            </span>
                            <span className="text-[var(--text-secondary)] truncate max-w-[130px]">
                              {rel.misconception.name}
                            </span>
                            <ArrowRight className="h-3 w-3 text-[var(--text-tertiary)]" />
                          </button>
                        ))}
                      </div>
                    ) : (
                      <p className="text-xs text-[var(--text-tertiary)]">
                        No direct connections recorded.
                      </p>
                    )}
                  </div>

                  {/* Live Bayesian Belief Tracker Simulator */}
                  <div className="mt-4 pt-3 border-t border-[var(--border-default)] space-y-2">
                    <div className="flex items-center justify-between">
                      <h5 className="text-xs font-semibold text-[var(--text-tertiary)] uppercase tracking-wider flex items-center gap-1.5">
                        <TrendingUp className="h-3.5 w-3.5 text-primary" /> Belief Tracker
                      </h5>
                      {simulatedBelief !== null && (
                        <span className="text-xs font-bold text-primary">
                          {(simulatedBelief * 100).toFixed(1)}% Belief
                        </span>
                      )}
                    </div>

                    <p className="text-[11px] text-[var(--text-tertiary)]">
                      Simulate observing this mistake in a quiz to see the probabilistic belief update in real-time.
                    </p>

                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={handleSimulateEvidence}
                      disabled={simulating}
                      className="w-full text-xs"
                    >
                      <Sparkles className="h-3.5 w-3.5 mr-1 text-primary" />
                      {simulating
                        ? 'Updating Bayesian Posterior...'
                        : 'Simulate Error Observation'}
                    </Button>
                  </div>
                </Card>
              </motion.div>
            ) : (
              <Card className="text-center py-12 text-[var(--text-tertiary)]">
                <HelpCircle className="h-8 w-8 mx-auto mb-2 opacity-50" />
                Select any misconception to inspect its error pattern
              </Card>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
