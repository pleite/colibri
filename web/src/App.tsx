import { useEffect, useMemo, useRef, useState } from "react"
import {
  Activity,
  ArrowUp,
  BrainCircuit,
  ChevronDown,
  ChevronRight,
  CircleStop,
  Cpu,
  Feather,
  KeyRound,
  Link2,
  LoaderCircle,
  MessageSquareText,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { defaultApiEndpoint, getHealth, getSession, listModels, readSessionId, cancelSession, replaceSessionMessages, restoreSession, sessionStorageKey, streamChat, usageMetrics, writeSessionId, type ChatMessage, type ChatSession, type HealthResponse, type StreamChatResult, type TokenUsage } from "@/lib/api"
import { activeRequests, createMessageId, shouldAutoScrollToBottom, supportsCacheSlots } from "@/lib/runtime"
import { persistPublicSettings, stored } from "@/lib/storage"
import { cn } from "@/lib/utils"

const message = (role: ChatMessage["role"], content: string): ChatMessage => ({ id: createMessageId(), role, content })

const metricDescriptions: Record<string, string> = {
  "Prompt tokens": "Tokens consumed by the conversation provided to the model.",
  "Completion tokens": "Tokens generated in the assistant response so far or in the completed response.",
  "Total tokens": "Prompt and completion tokens combined.",
  "Context used / limit": "Current context usage compared with the model's context window.",
  "Queue wait": "Time spent waiting for an inference slot before generation began.",
  "Client elapsed": "Time elapsed on this page since generation began or was restored.",
  "TTFT": "Time to first generated token, when reported by the engine.",
  "Prompt encoding": "Time spent encoding the prompt before inference.",
  "Prefill boundary (not kernel-only)": "End-to-end prefill boundary timing; this is not kernel-only time.",
  "Engine total": "Total generation time reported by the inference engine.",
  "Decode stream": "Time spent decoding and streaming generated tokens.",
  "Decode rate": "Generated tokens per second, when reported by the engine.",
  "Finish reason": "Why the model stopped generating, such as stop, length, or interruption.",
}

function ReasoningPanel({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="reasoning-panel">
      <button
        type="button"
        className="reasoning-toggle"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
        <BrainCircuit className="size-3.5" />
        <span>Thinking</span>
      </button>
      {open && <pre className="reasoning-body">{text}</pre>}
    </div>
  )
}

export default function App() {
  const [baseUrl, setBaseUrl] = useState(() => stored(localStorage, "colibri.baseUrl", defaultApiEndpoint(window.location.hostname)))
  const [apiKey, setApiKey] = useState("")
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState(() => stored(localStorage, "colibri.model", "glm-5.2-colibri"))
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(512)
  const [thinking, setThinking] = useState(false)
  const [cacheSlot, setCacheSlot] = useState(0)
  const [conversations, setConversations] = useState<Record<number, ChatMessage[]>>({ 0: [] })
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState("")
  const [lastRun, setLastRun] = useState<StreamChatResult | null>(null)
  const [draft, setDraft] = useState("")
  const [loading, setLoading] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [elapsedMs, setElapsedMs] = useState(0)
  const [generation, setGeneration] = useState<ChatSession["generation"] | null>(null)
  const [liveUsage, setLiveUsage] = useState<TokenUsage | null>(null)
  const [statsVisible, setStatsVisible] = useState(true)
  const [connecting, setConnecting] = useState(false)
  const [connected, setConnected] = useState(false)
  const [hydrated, setHydrated] = useState(false)
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [sessionEndpoint, setSessionEndpoint] = useState("")
  const [error, setError] = useState("")
  const abortRef = useRef<AbortController | null>(null)
  const probeRef = useRef<AbortController | null>(null)
  const sessionSaveRef = useRef<Promise<void>>(Promise.resolve())
  const sessionSaveTimer = useRef<number | null>(null)
  const clearInProgress = useRef(false)
  const localStreamActive = useRef(false)
  const serverGenerationActive = useRef(false)
  const generationStartedAt = useRef<number | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const conversationRef = useRef<HTMLDivElement>(null)
  const wasNearBottom = useRef(true)
  const messages = conversations[cacheSlot] || []
  const kvSlots = Math.max(1, health?.kv_slots || 1)
  const greedyOnly = health?.capabilities?.greedy_only === true
  const contextWindow = health?.context_window
  const maxOutputTokens = Math.max(1, Math.min(4096, health?.max_output_tokens ?? 4096))
  const active = activeRequests(health)
  const capacity = health?.scheduler?.capacity || kvSlots
  const failures = health?.scheduler ? health.scheduler.rejected + health.scheduler.timed_out + health.scheduler.cancelled : 0

  const updateMessages = (next: ChatMessage[] | ((current: ChatMessage[]) => ChatMessage[])) =>
    setConversations((current) => ({
      ...current,
      [cacheSlot]: typeof next === "function" ? next(current[cacheSlot] || []) : next,
    }))

  const trackConversationScroll = () => {
    const container = conversationRef.current
    if (!container) return
    wasNearBottom.current = shouldAutoScrollToBottom(container.scrollHeight, container.scrollTop, container.clientHeight)
  }

  useEffect(() => {
    persistPublicSettings(localStorage, baseUrl, model)
  }, [baseUrl, model])

  useEffect(() => {
    setConnected(false)
    setHydrated(false)
    setSessionId(null)
    setSessionEndpoint("")
    setHealth(null)
    setHealthError("")
  }, [baseUrl, apiKey])

  useEffect(() => {
    if (!connected || !hydrated || !sessionId || loading || clearing || generation?.status === "running" || sessionEndpoint !== sessionStorageKey(baseUrl)) return
    const timer = window.setTimeout(() => {
      if (sessionSaveTimer.current === timer) sessionSaveTimer.current = null
      const save = async () => {
        await replaceSessionMessages(baseUrl, apiKey, sessionId, messages)
      }
      sessionSaveRef.current = sessionSaveRef.current
        .catch(() => undefined)
        .then(save)
        .catch((cause) => setError(cause instanceof Error ? `Could not save chat session: ${cause.message}` : "Could not save chat session."))
    }, 350)
    sessionSaveTimer.current = timer
    return () => {
      window.clearTimeout(timer)
      if (sessionSaveTimer.current === timer) sessionSaveTimer.current = null
    }
  }, [apiKey, baseUrl, clearing, connected, generation?.status, hydrated, loading, messages, sessionEndpoint, sessionId])

  useEffect(() => () => {
    probeRef.current?.abort()
    abortRef.current?.abort()
  }, [])

  useEffect(() => {
    const startedAt = generationStartedAt.current
    if (!loading || startedAt === null) return
    const updateElapsed = () => setElapsedMs(performance.now() - startedAt)
    updateElapsed()
    const timer = window.setInterval(updateElapsed, 100)
    return () => window.clearInterval(timer)
  }, [loading])

  useEffect(() => {
    if (!connected || !hydrated || !sessionId || generation?.status !== "running") return
    let disposed = false
    const pollSession = async () => {
      try {
        const session = await getSession(baseUrl, apiKey, sessionId)
        if (disposed || !session) return
        setGeneration(session.generation)
        serverGenerationActive.current = session.generation.status === "running"
        setLiveUsage(session.generation.metrics)
        if (!localStreamActive.current) setConversations((current) => ({ ...current, [cacheSlot]: session.messages }))
        if (session.generation.status === "running") {
          if (!localStreamActive.current) setLoading(true)
        } else {
          setCancelling(false)
          if (generationStartedAt.current !== null) setElapsedMs(performance.now() - generationStartedAt.current)
          generationStartedAt.current = null
          if (!localStreamActive.current) setLoading(false)
        }
      } catch {
        // Keep the last known generation state and retry on the next poll.
      }
    }
    void pollSession()
    const timer = window.setInterval(() => void pollSession(), 1000)
    return () => { disposed = true; window.clearInterval(timer) }
  }, [apiKey, baseUrl, cacheSlot, connected, generation?.status, hydrated, sessionId])

  useEffect(() => {
    setMaxTokens((current) => Math.min(current, maxOutputTokens))
  }, [maxOutputTokens])

  useEffect(() => {
    if (!connected) return
    let disposed = false
    const poll = async () => {
      if (document.visibilityState === "hidden") return
      try {
        const result = await getHealth(baseUrl, apiKey)
        if (!disposed) { setHealth(result); setHealthError("") }
      } catch (cause) {
        if (!disposed) setHealthError(cause instanceof Error ? cause.message : "Runtime metrics unavailable")
      }
    }
    const timer = window.setInterval(() => void poll(), 5000)
    return () => { disposed = true; window.clearInterval(timer) }
  }, [apiKey, baseUrl, connected])

  useEffect(() => {
    if (cacheSlot >= kvSlots) setCacheSlot(0)
  }, [cacheSlot, kvSlots])

  useEffect(() => setLastRun(null), [cacheSlot])

  useEffect(() => {
    const container = conversationRef.current
    if (!container || !wasNearBottom.current) return
    container.scrollTo({ top: container.scrollHeight, behavior: "smooth" })
  }, [messages])

  const connect = async () => {
    probeRef.current?.abort()
    const controller = new AbortController()
    probeRef.current = controller
    setConnecting(true)
    setConnected(false)
    setHydrated(false)
    setSessionId(null)
    setSessionEndpoint("")
    setError("")
    try {
      const found = await listModels(baseUrl, apiKey, controller.signal)
      setModels(found)
      if (found.length && !found.includes(model)) setModel(found[0])
      const key = sessionStorageKey(baseUrl)
      const storedSessionId = readSessionId(localStorage, baseUrl)
      const session = await restoreSession(baseUrl, apiKey, storedSessionId, controller.signal)
      writeSessionId(localStorage, baseUrl, session.id)
      setSessionId(session.id)
      setSessionEndpoint(key)
      setConversations((current) => ({ ...current, [cacheSlot]: session.messages }))
      setGeneration(session.generation)
      serverGenerationActive.current = session.generation.status === "running"
      setLiveUsage(Object.keys(session.generation.metrics).length ? session.generation.metrics : null)
      if (session.generation.status === "running") {
        generationStartedAt.current = performance.now()
        setElapsedMs(0)
        setLoading(true)
      } else {
        generationStartedAt.current = null
        setElapsedMs(session.generation.metrics.engine_total_ms ?? 0)
        setLoading(false)
      }
      setHydrated(true)
      try {
        setHealth(await getHealth(baseUrl, apiKey, controller.signal))
        setHealthError("")
      } catch (cause) {
        if (!controller.signal.aborted) {
          setHealth(null)
          setHealthError(cause instanceof Error ? cause.message : "Runtime metrics unavailable")
        }
      }
      if (!controller.signal.aborted) setConnected(true)
    } catch (cause) {
      if (controller.signal.aborted) return
      setConnected(false)
      setHydrated(false)
      setError(cause instanceof Error ? cause.message : "Could not reach the server.")
    } finally {
      if (probeRef.current === controller) { probeRef.current = null; setConnecting(false) }
    }
  }

  useEffect(() => {
    void connect()
    // Restore the server-backed chat as soon as the page opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const clearConversation = async () => {
    if (clearInProgress.current || serverGenerationActive.current || generation?.status === "running" || loading || !connected || !hydrated || !sessionId) return
    clearInProgress.current = true
    setClearing(true)
    setError("")
    if (sessionSaveTimer.current !== null) {
      window.clearTimeout(sessionSaveTimer.current)
      sessionSaveTimer.current = null
    }
    try {
      await sessionSaveRef.current.catch(() => undefined)
      await replaceSessionMessages(baseUrl, apiKey, sessionId, [])
      updateMessages([])
      setGeneration({ status: "idle", metrics: {}, finish_reason: null, updated_at: Date.now() / 1000 })
      setLiveUsage(null)
      setLastRun(null)
      setElapsedMs(0)
    } catch (cause) {
      setError(cause instanceof Error ? `Could not clear chat session: ${cause.message}` : "Could not clear chat session.")
    } finally {
      clearInProgress.current = false
      setClearing(false)
    }
  }

  const stopGeneration = async () => {
    if (!sessionId || !serverGenerationActive.current || cancelling) return
    setError("")
    setCancelling(true)
    try {
      await cancelSession(baseUrl, apiKey, sessionId)
    } catch (cause) {
      setCancelling(false)
      setError(cause instanceof Error ? `Could not stop generation: ${cause.message}` : "Could not stop generation.")
    }
  }

  const canSend = useMemo(() => Boolean(draft.trim() && model && connected && hydrated && !loading && !clearing && !serverGenerationActive.current && generation?.status !== "running"), [clearing, connected, draft, generation?.status, hydrated, loading, model])

  const send = async () => {
    const content = draft.trim()
    if (!content || clearInProgress.current || serverGenerationActive.current || generation?.status === "running" || loading || !connected || !hydrated) return
    const user = message("user", content)
    const assistant = message("assistant", "")
    const history = [...messages, user]
    setDraft("")
    setError("")
    setLastRun(null)
    setLiveUsage(null)
    serverGenerationActive.current = true
    setGeneration({ status: "running", metrics: {}, finish_reason: null, updated_at: Date.now() / 1000 })
    updateMessages([...history, assistant])
    generationStartedAt.current = performance.now()
    localStreamActive.current = true
    setElapsedMs(0)
    setLoading(true)
    const controller = new AbortController()
    abortRef.current = controller
    try {
      const result = await streamChat({
        baseUrl,
        apiKey,
        model,
        messages: history,
        temperature: greedyOnly ? 0 : temperature,
        maxTokens: Math.min(maxTokens, maxOutputTokens),
        greedyOnly,
        enableThinking: thinking,
        cacheSlot: supportsCacheSlots(health) ? cacheSlot : undefined,
        signal: controller.signal,
        onDelta: (delta) =>
          updateMessages((current) => current.map((item) =>
            item.id === assistant.id ? { ...item, content: item.content + delta } : item,
          )),
        onReasoningDelta: (delta) =>
          updateMessages((current) => current.map((item) =>
            item.id === assistant.id
              ? { ...item, reasoningContent: (item.reasoningContent ?? "") + delta }
              : item,
          )),
        onUsageUpdate: (usage) => {
          setLiveUsage((current) => ({ ...(current ?? {}), ...usage }))
          setGeneration((current) => current ? { ...current, metrics: { ...current.metrics, ...usage } } : current)
        },
      })
      const elapsed = generationStartedAt.current === null ? elapsedMs : performance.now() - generationStartedAt.current
      setElapsedMs(elapsed)
      setLastRun(result)
      setLiveUsage(result.usage)
      serverGenerationActive.current = false
      setGeneration((current) => current ? {
        ...current,
        status: result.finishReason === "cancelled" ? "cancelled" : "completed",
        metrics: result.usage ?? current.metrics,
        finish_reason: result.finishReason,
      } : current)
      setCancelling(false)
      setConnected(true)
    } catch (cause) {
      // A cookie-bound generation continues server-side if this SSE stream is interrupted.
      serverGenerationActive.current = true
      if (!controller.signal.aborted) {
        setError(cause instanceof Error ? cause.message : "Generation stream disconnected; checking server session…")
      }
    } finally {
      if (generationStartedAt.current !== null) setElapsedMs(performance.now() - generationStartedAt.current)
      generationStartedAt.current = null
      localStreamActive.current = false
      abortRef.current = null
      setLoading(serverGenerationActive.current)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><Feather className="size-5" /></div>
          <div><h1>colibrì</h1><p>local giant, tiny footprint</p></div>
        </div>

        <section className="side-section">
          <div className="section-title"><Link2 className="size-3.5" /> Connection</div>
          <label>API endpoint<Input value={baseUrl} onChange={(event) => setBaseUrl(event.target.value)} /></label>
          <label>API key<div className="relative"><KeyRound className="field-icon" /><Input className="pl-9" type="password" value={apiKey} placeholder="optional" onChange={(event) => setApiKey(event.target.value)} /></div><span className="field-help">Kept in memory only · sent to this endpoint</span></label>
          <Button type="button" variant="secondary" onClick={connect} disabled={connecting}>
            {connecting ? <LoaderCircle className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
            Probe server
          </Button>
          <div className={cn("connection-state", connected && "connected")} aria-live="polite"><span />{connected ? "Engine reachable" : "Not connected"}</div>
        </section>

        <section className="side-section runtime-section" aria-live="polite">
          <div className="section-title"><Activity className="size-3.5" /> Runtime</div>
          {health?.context_window ? <div className="context-window"><span>Context window</span><strong>{health.context_window.toLocaleString()} tokens</strong></div> : null}
          {health?.scheduler ? <>
            <div className="runtime-grid">
              <div><span>Active</span><strong>{active}<small> / {capacity}</small></strong></div>
              <div><span>Queued</span><strong>{health.scheduler.queued}<small> / {health.scheduler.max_queue}</small></strong></div>
              <div><span>Completed</span><strong>{health.scheduler.completed}</strong></div>
              <div><span>Failures</span><strong>{failures}</strong></div>
            </div>
            <div className="runtime-foot"><span className="runtime-dot" /> Scheduler online <code>{kvSlots} KV</code></div>
          </> : <p className="runtime-unavailable">{connected ? (healthError || "Runtime metrics unavailable") : "Probe the server to inspect runtime state."}</p>}
        </section>

        <section className="side-section">
          <div className="section-title"><SlidersHorizontal className="size-3.5" /> Inference</div>
          <label>Model<select value={model} onChange={(event) => setModel(event.target.value)}>{models.length ? models.map((id) => <option key={id}>{id}</option>) : <option>{model}</option>}</select></label>
          {health?.kv_slots && health.kv_slots > 1 ? <label>KV session<select value={cacheSlot} onChange={(event) => setCacheSlot(Number(event.target.value))} disabled={loading}>
            {Array.from({ length: kvSlots }, (_, slot) => <option key={slot} value={slot}>Session {slot + 1}</option>)}
          </select><span className="field-help">Isolated context · conversation follows the selected slot</span></label> : null}
          <label><span className="label-line"><span>Temperature</span><code>{greedyOnly ? "greedy-only · 0" : temperature.toFixed(1)}</code></span><input className="range" type="range" min="0" max="2" step="0.1" value={greedyOnly ? 0 : temperature} disabled={greedyOnly} onChange={(event) => setTemperature(Number(event.target.value))} />{greedyOnly ? <span className="field-help">Greedy-only engine · temperature fixed at 0</span> : null}</label>
          <label>Max output tokens (up to {maxOutputTokens.toLocaleString()})<Input type="number" min={1} max={maxOutputTokens} value={maxTokens} onChange={(event) => { const value = Number(event.target.value); if (Number.isFinite(value)) setMaxTokens(Math.min(maxOutputTokens, Math.max(1, Math.round(value)))) }} /></label>
          <button type="button" className={cn("toggle-row", thinking && "active")} aria-pressed={thinking} onClick={() => setThinking((value) => !value)}>
            <span><BrainCircuit className="size-4" /> Reasoning</span><i><b /></i>
          </button>
        </section>

        <div className="sidebar-foot"><Cpu className="size-3.5" /><span>OpenAI-compatible transport</span></div>
      </aside>

      <main className="chat-panel">
        <header className="topbar">
          <div><span className="eyebrow">ACTIVE MODEL</span><strong>{model}</strong></div>
          <div className="top-actions">{loading ? <Badge>{`generating · ${(elapsedMs / 1000).toFixed(1)} s`}</Badge> : null}{lastRun?.queueWaitMs != null ? <Badge>queue {Math.round(lastRun.queueWaitMs)}ms</Badge> : null}<Badge><Activity className="size-3" /> slot {cacheSlot + 1}</Badge><Button variant="ghost" size="sm" onClick={() => void clearConversation()} disabled={!messages.length || loading || clearing || serverGenerationActive.current || generation?.status === "running" || !connected || !hydrated}><Trash2 className="size-3.5" />{clearing ? "Clearing…" : "Clear"}</Button></div>
        </header>

        <div ref={conversationRef} className="conversation" onScroll={trackConversationScroll}>
          {!messages.length ? (
            <div className="empty-state">
              <div className="orb"><Feather /></div>
              <span className="eyebrow">COLIBRÌ ENGINE</span>
              <h2>Ask the giant.<br /><em>Keep the machine yours.</em></h2>
              <p>Connect to a local colibrì server and stream responses directly from your hardware. Nothing leaves the endpoint you choose.</p>
              <div className="suggestions">
                {["Explain how expert routing works", "Write a small C benchmark", "Compare RAM and VRAM caching"].map((item) => <button key={item} onClick={() => setDraft(item)}>{item}<ArrowUp className="size-3.5 rotate-45" /></button>)}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((item) => (
                <article key={item.id} className={cn("message", item.role)}>
                  <div className="avatar">{item.role === "user" ? "Y" : <Feather className="size-4" />}</div>
                  <div>
                    <div className="message-meta">{item.role === "user" ? "You" : "colibrì"}</div>
                    {item.reasoningContent ? <ReasoningPanel text={item.reasoningContent} /> : null}
                    {(() => {
                      const showTyping = item.role === "assistant" && !item.content && !item.reasoningContent
                      return <div className="message-body">{item.content || (showTyping ? <span className="typing" aria-label="Generating"><i /><i /><i /></span> : null)}</div>
                    })()}
                  </div>
                </article>
              ))}
              {(liveUsage || lastRun?.usage || (generation && generation.status !== "idle")) ? <section className="run-metrics" aria-label="Generation statistics">
                <div className="run-metrics-heading">
                  <div className="section-title">{generation?.status === "running" ? "Generation in progress" : "Generation statistics"}</div>
                  <button type="button" className="stats-toggle" aria-expanded={statsVisible} onClick={() => setStatsVisible((visible) => !visible)}>
                    {statsVisible ? "Hide stats" : "Show stats"}
                  </button>
                </div>
                {statsVisible ? <dl className="stats-grid" aria-label="Generation usage and timing statistics">
                  {usageMetrics(liveUsage ?? lastRun?.usage ?? {}, elapsedMs, contextWindow).map(({ label, value }, index) => {
                    const description = metricDescriptions[label]
                    const tooltipId = `metric-help-${index}`
                    return <div key={label}>
                      <dt>
                        <span>{label}</span>
                        {description ? <span className="metric-help-wrap"><button type="button" className="metric-help" aria-label={`About ${label}`} aria-describedby={tooltipId} title={description}>i</button><span className="metric-tooltip" role="tooltip" id={tooltipId}>{description}</span></span> : null}
                      </dt>
                      <dd>{value}</dd>
                    </div>
                  })}
                  {generation?.finish_reason ? <div>
                    <dt><span>Finish reason</span><span className="metric-help-wrap"><button type="button" className="metric-help" aria-label="About finish reason" aria-describedby="metric-help-finish" title={metricDescriptions["Finish reason"]}>i</button><span className="metric-tooltip" role="tooltip" id="metric-help-finish">{metricDescriptions["Finish reason"]}</span></span></dt>
                    <dd>{generation.finish_reason}</dd>
                  </div> : null}
                </dl> : null}
              </section> : null}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        <div className="composer-wrap">
          {error && <div className="error-banner" role="alert">{error}</div>}
          <div className="composer">
            <Textarea value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="Message colibrì…" onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send() } }} />
            <div className="composer-foot"><span><MessageSquareText className="size-3.5" /> Enter to send · Shift+Enter for newline</span>{loading ? <Button variant="destructive" size="icon" aria-label={cancelling ? "Stopping generation" : "Stop generation"} title={cancelling ? "Waiting for the server to stop generation" : "Stop this server-side generation"} disabled={cancelling} onClick={() => void stopGeneration()}>{cancelling ? <LoaderCircle className="size-4 animate-spin" /> : <CircleStop className="size-4" />}</Button> : <Button size="icon" aria-label="Send message" disabled={!canSend} onClick={() => void send()}><ArrowUp className="size-4" /></Button>}</div>
          </div>
        </div>
      </main>
    </div>
  )
}
