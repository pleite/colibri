export type ChatRole = "system" | "user" | "assistant"

export interface ChatMessage {
  id: string
  role: ChatRole
  content: string
  reasoningContent?: string
}

interface OpenAIError {
  error?: { message?: string }
}

export interface SchedulerHealth {
  active: boolean | number
  capacity?: number
  queued: number
  max_queue: number
  queue_timeout_seconds: number
  admitted: number
  completed: number
  rejected: number
  timed_out: number
  cancelled: number
}

export interface HealthResponse {
  status: string
  scheduler?: SchedulerHealth
  kv_slots?: number
  model_family?: string
  context_window?: number
  max_output_tokens?: number
  capabilities?: { greedy_only?: boolean; sampling_supported?: boolean }
}

export interface TokenUsage {
  prompt_tokens?: number
  completion_tokens?: number
  total_tokens?: number
  context_window?: number
  context_used_tokens?: number
  queue_wait_ms?: number
  prompt_encoding_ms?: number
  ttft_ms?: number | null
  prefill_boundary_ms?: number | null
  prefill_timing_kind?: string
  engine_total_ms?: number | null
  decode_stream_ms?: number | null
  tokens_per_second?: number | null
}

export interface UsageMetric {
  label: string
  value: string
}

export function defaultApiEndpoint(hostname: string) {
  const host = hostname.includes(":") && !hostname.startsWith("[") ? `[${hostname}]` : hostname
  return `http://${host}:8000/v1`
}

export function usageMetrics(usage: TokenUsage, clientElapsedMs: number, contextWindow?: number): UsageMetric[] {
  const milliseconds = (value: number | null | undefined) => value == null ? "—" : `${value.toFixed(1)} ms`
  const window = usage.context_window ?? contextWindow
  return [
    { label: "Prompt tokens", value: String(usage.prompt_tokens ?? "—") },
    { label: "Completion tokens", value: String(usage.completion_tokens ?? "—") },
    { label: "Total tokens", value: String(usage.total_tokens ?? "—") },
    { label: "Context used / limit", value: `${usage.context_used_tokens ?? usage.total_tokens ?? "—"} / ${window ?? "unknown"}` },
    { label: "Queue wait", value: milliseconds(usage.queue_wait_ms) },
    { label: "Client elapsed", value: milliseconds(clientElapsedMs) },
    { label: "TTFT", value: milliseconds(usage.ttft_ms) },
    { label: "Prompt encoding", value: milliseconds(usage.prompt_encoding_ms) },
    { label: "Prefill boundary (not kernel-only)", value: milliseconds(usage.prefill_boundary_ms) },
    { label: "Engine total", value: milliseconds(usage.engine_total_ms) },
    { label: "Decode stream", value: milliseconds(usage.decode_stream_ms) },
    { label: "Decode rate", value: usage.tokens_per_second == null ? "—" : `${usage.tokens_per_second.toFixed(2)} tokens/s` },
  ]
}

export interface StreamChatResult {
  finishReason: string | null
  usage: TokenUsage | null
  requestId: string | null
  queueWaitMs: number | null
}

export function endpoint(baseUrl: string, path: string) {
  return `${baseUrl.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`
}

export function serverEndpoint(baseUrl: string, path: string) {
  return endpoint(baseUrl.replace(/\/v1\/?$/, ""), path)
}

function headers(apiKey: string) {
  return {
    "Content-Type": "application/json",
    ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
  }
}

async function responseError(response: Response) {
  const fallback = `${response.status} ${response.statusText}`
  try {
    const body = (await response.json()) as OpenAIError
    return body.error?.message || fallback
  } catch {
    return fallback
  }
}

export async function listModels(baseUrl: string, apiKey: string, signal?: AbortSignal) {
  const response = await fetch(endpoint(baseUrl, "models"), { headers: headers(apiKey), signal, credentials: "include" })
  if (!response.ok) throw new Error(await responseError(response))
  const body = (await response.json()) as { data?: Array<{ id: string }> }
  return (body.data || []).map((model) => model.id)
}

export async function getHealth(baseUrl: string, apiKey = "", signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(serverEndpoint(baseUrl, "health"), { headers: headers(apiKey), signal, credentials: "include" })
  if (!response.ok) throw new Error(await responseError(response))
  return (await response.json()) as HealthResponse
}

export interface ChatSession {
  id: string
  messages: ChatMessage[]
  generation: {
    status: "idle" | "running" | "completed" | "cancelled" | "interrupted"
    metrics: TokenUsage
    finish_reason: string | null
    updated_at: number
  }
}

function normalizedSession(value: { id: string; messages: ChatMessage[]; generation?: ChatSession["generation"] }): ChatSession {
  return {
    ...value,
    generation: value.generation ?? {
      status: "idle",
      metrics: {} as TokenUsage,
      finish_reason: null,
      updated_at: 0,
    },
  }
}

export function sessionStorageKey(baseUrl: string) {
  return `colibri.sessionId:${endpoint(baseUrl, "sessions")}`
}

export function readSessionId(storage: Pick<Storage, "getItem">, baseUrl: string) {
  try { return storage.getItem(sessionStorageKey(baseUrl)) } catch { return null }
}

export function writeSessionId(storage: Pick<Storage, "setItem">, baseUrl: string, sessionId: string) {
  try { storage.setItem(sessionStorageKey(baseUrl), sessionId) } catch { /* restricted storage mode */ }
}

export async function getSession(baseUrl: string, apiKey: string, sessionId: string,
                                 signal?: AbortSignal): Promise<ChatSession | null> {
  const response = await fetch(endpoint(baseUrl, `sessions/${encodeURIComponent(sessionId)}`), {
    headers: headers(apiKey),
    signal,
    credentials: "include",
  })
  if (response.status === 404) return null
  if (!response.ok) throw new Error(await responseError(response))
  return normalizedSession(await response.json() as { id: string; messages: ChatMessage[]; generation?: ChatSession["generation"] })
}

export async function cancelSession(baseUrl: string, apiKey: string, sessionId: string,
                                    signal?: AbortSignal): Promise<void> {
  const response = await fetch(endpoint(baseUrl, `sessions/${encodeURIComponent(sessionId)}/cancel`), {
    method: "POST",
    headers: headers(apiKey),
    body: "{}",
    signal,
    credentials: "include",
  })
  if (!response.ok) throw new Error(await responseError(response))
}

export async function createSession(baseUrl: string, apiKey: string,
                                    signal?: AbortSignal): Promise<ChatSession> {
  const response = await fetch(endpoint(baseUrl, "sessions"), {
    method: "POST",
    headers: headers(apiKey),
    body: "{}",
    signal,
    credentials: "include",
  })
  if (!response.ok) throw new Error(await responseError(response))
  return normalizedSession(await response.json() as { id: string; messages: ChatMessage[]; generation?: ChatSession["generation"] })
}

export async function restoreSession(baseUrl: string, apiKey: string, sessionId: string | null,
                                     signal?: AbortSignal): Promise<ChatSession> {
  if (sessionId) {
    const existing = await getSession(baseUrl, apiKey, sessionId, signal)
    if (existing) return existing
  }
  return createSession(baseUrl, apiKey, signal)
}

export async function replaceSessionMessages(baseUrl: string, apiKey: string, sessionId: string,
                                             messages: ChatMessage[], signal?: AbortSignal) {
  const url = endpoint(baseUrl, `sessions/${encodeURIComponent(sessionId)}`)
  const init: RequestInit = {
    method: "POST",
    headers: headers(apiKey),
    credentials: "include",
    body: JSON.stringify({
      messages: messages.map(({ id, role, content, reasoningContent }) => ({
        id, role, content, ...(reasoningContent === undefined ? {} : { reasoningContent }),
      })),
    }),
    signal,
  }
  const retryDelays = [500, 1500]
  let response: Response
  for (let attempt = 0; ; attempt += 1) {
    try {
      response = await fetch(url, init)
      break
    } catch (error) {
      if (signal?.aborted || attempt >= retryDelays.length) throw error
      await new Promise<void>((resolve) => setTimeout(resolve, retryDelays[attempt]))
    }
  }
  if (!response.ok) throw new Error(await responseError(response))
  return normalizedSession(await response.json() as { id: string; messages: ChatMessage[]; generation?: ChatSession["generation"] })
}

export function extractSSE(buffer: string) {
  const frames = buffer.split(/\r?\n\r?\n/)
  const rest = frames.pop() || ""
  const data = frames.flatMap((frame) =>
    frame
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart()),
  )
  return { data, rest }
}

export interface StreamChatOptions {
  baseUrl: string
  apiKey: string
  model: string
  messages: ChatMessage[]
  temperature: number
  maxTokens: number
  greedyOnly?: boolean
  enableThinking: boolean
  cacheSlot?: number
  signal: AbortSignal
  onDelta: (text: string) => void
  onReasoningDelta?: (text: string) => void
  onUsageUpdate?: (usage: TokenUsage) => void
}

export async function streamChat(options: StreamChatOptions): Promise<StreamChatResult> {
  const response = await fetch(endpoint(options.baseUrl, "chat/completions"), {
    method: "POST",
    headers: headers(options.apiKey),
    signal: options.signal,
    credentials: "include",
    body: JSON.stringify({
      model: options.model,
      messages: options.messages.map(({ role, content }) => ({ role, content })),
      ...(options.greedyOnly ? { temperature: 0 } : { temperature: options.temperature }),
      max_completion_tokens: options.maxTokens,
      enable_thinking: options.enableThinking,
      ...(options.cacheSlot === undefined ? {} : { cache_slot: options.cacheSlot }),
      stream: true,
      stream_options: { include_usage: true },
    }),
  })
  if (!response.ok) throw new Error(await responseError(response))
  if (!response.body) throw new Error("The server returned an empty stream.")

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let finishReason: string | null = null
  let usage: TokenUsage | null = null

  const consume = (data: string) => {
    if (data === "[DONE]") return
    const event = JSON.parse(data) as {
      choices?: Array<{ delta?: { content?: string; reasoning_content?: string }; finish_reason?: string | null }>
      usage?: TokenUsage | null
    }
    const choice = event.choices?.[0]
    const text = choice?.delta?.content
    const reasoning = choice?.delta?.reasoning_content
    if (text) options.onDelta(text)
    if (reasoning && options.onReasoningDelta) options.onReasoningDelta(reasoning)
    if (choice?.finish_reason) finishReason = choice.finish_reason
    if (event.usage) {
      usage = event.usage
      options.onUsageUpdate?.(event.usage)
    }
  }

  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    const parsed = extractSSE(buffer)
    buffer = parsed.rest
    parsed.data.forEach(consume)
    if (done) break
  }

  const queueWaitHeader = response.headers.get("x-colibri-queue-wait-ms")
  const parsedQueueWait = queueWaitHeader === null ? null : Number(queueWaitHeader)
  return {
    finishReason,
    usage,
    requestId: response.headers.get("x-request-id"),
    queueWaitMs: parsedQueueWait !== null && Number.isFinite(parsedQueueWait) ? parsedQueueWait : null,
  }
}
