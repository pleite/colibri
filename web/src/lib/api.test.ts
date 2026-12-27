import { afterEach, describe, expect, it, vi } from "vitest"

import { cancelSession, defaultApiEndpoint, extractSSE, getHealth, readSessionId, replaceSessionMessages, restoreSession, serverEndpoint, sessionStorageKey, streamChat, usageMetrics, writeSessionId, type TokenUsage } from "./api"

afterEach(() => vi.unstubAllGlobals())

describe("server-backed chat sessions", () => {
  it("uses one stable local-storage key for a normalized API endpoint", () => {
    expect(sessionStorageKey("http://localhost:8000/v1/")).toBe(
      sessionStorageKey("http://localhost:8000/v1"),
    )
    expect(sessionStorageKey("http://localhost:8000/v1")).not.toBe(
      sessionStorageKey("http://other:8000/v1"),
    )
  })

  it("requests cancellation through the cookie-bound server session after a reload", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("{}", { status: 202 }))
    vi.stubGlobal("fetch", fetchMock)
    await cancelSession("http://localhost:8000/v1", "", "session/one")
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/v1/sessions/session%2Fone/cancel",
      expect.objectContaining({ method: "POST", body: "{}", credentials: "include" }),
    )
  })

  it("stores and restores a session ID through the endpoint-specific key", () => {
    const values = new Map<string, string>()
    const storage = {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => { values.set(key, value) },
    }
    expect(readSessionId(storage, "http://localhost:8000/v1/")).toBeNull()
    writeSessionId(storage, "http://localhost:8000/v1", "session-1")
    expect(readSessionId(storage, "http://localhost:8000/v1/")).toBe("session-1")
    expect(readSessionId(storage, "http://other:8000/v1")).toBeNull()
  })

  it("restores an existing session without creating another", async () => {
    const session = { id: "session-1", messages: [{ id: "m1", role: "user", content: "Hi" }] }
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(session)))
    vi.stubGlobal("fetch", fetchMock)
    await expect(restoreSession("http://localhost:8000/v1", "secret", "session-1"))
      .resolves.toEqual({ ...session, generation: { status: "idle", metrics: {}, finish_reason: null, updated_at: 0 } })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/v1/sessions/session-1", expect.objectContaining({
      headers: expect.objectContaining({ Authorization: "Bearer secret" }),
      credentials: "include",
    }))
  })

  it("creates a session when none is stored or the stored session is missing", async () => {
    const created = { id: "new-id", messages: [] }
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response("{}", { status: 404 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(created), { status: 201 }))
    vi.stubGlobal("fetch", fetchMock)
    await expect(restoreSession("http://localhost:8000/v1", "", "old-id"))
      .resolves.toEqual({ ...created, generation: { status: "idle", metrics: {}, finish_reason: null, updated_at: 0 } })
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock.mock.calls[1][0]).toBe("http://localhost:8000/v1/sessions")
    expect(fetchMock.mock.calls[1][1]).toMatchObject({ method: "POST", body: "{}" })
    expect(fetchMock.mock.calls[1][1]?.headers).not.toHaveProperty("Authorization")
  })

  it("replaces messages while sending only the session transcript fields", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ id: "s", messages: [] })))
    vi.stubGlobal("fetch", fetchMock)
    const message = { id: "m1", role: "assistant" as const, content: "partial",
      reasoningContent: "thinking", extra: "ignored" }
    await replaceSessionMessages("http://localhost:8000/v1", "", "s", [message])
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/v1/sessions/s", expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ messages: [{ id: "m1", role: "assistant", content: "partial", reasoningContent: "thinking" }] }),
    }))
  })

  it("retries a transient session save failure", async () => {
    const fetchMock = vi.fn()
      .mockRejectedValueOnce(new TypeError("Load failed"))
      .mockResolvedValueOnce(new Response(JSON.stringify({ id: "s", messages: [] })))
    vi.stubGlobal("fetch", fetchMock)
    await replaceSessionMessages("http://localhost:8000/v1", "", "s", [])
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it("does not create a replacement session when restoration fails for a non-404", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("unauthorized", { status: 401 }))
    vi.stubGlobal("fetch", fetchMock)
    await expect(restoreSession("http://localhost:8000/v1", "bad-key", "stored-id"))
      .rejects.toThrow(/^401/)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
})

describe("extractSSE", () => {
  it("keeps an incomplete frame for the next network chunk", () => {
    const parsed = extractSSE('data: {"choices":[]}\n\ndata: {"cho')
    expect(parsed.data).toEqual(['{"choices":[]}'])
    expect(parsed.rest).toBe('data: {"cho')
  })

  it("supports CRLF and multiple data frames", () => {
    const parsed = extractSSE("data: one\r\n\r\ndata: two\r\n\r\n")
    expect(parsed.data).toEqual(["one", "two"])
    expect(parsed.rest).toBe("")
  })
})

describe("default API endpoint", () => {
  it.each([
    ["192.168.1.129", "http://192.168.1.129:8000/v1"],
    ["100.64.0.3", "http://100.64.0.3:8000/v1"],
    ["::1", "http://[::1]:8000/v1"],
  ])("derives the API URL from browser host %s", (hostname, expected) => {
    expect(defaultApiEndpoint(hostname)).toBe(expected)
  })
})

describe("runtime API", () => {
  it.each([
    ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/health"],
    ["https://example.test/api/v1/", "https://example.test/api/health"],
    ["https://example.test/api", "https://example.test/api/health"],
  ])("resolves the health endpoint outside the OpenAI v1 prefix", (baseUrl, expected) => {
    expect(serverEndpoint(baseUrl, "health")).toBe(expected)
  })

  it("reads the health capabilities and context settings", async () => {
    const health = {
      status: "ok",
      scheduler: { active: true },
      model_family: "ergo",
      context_window: 65536,
      max_output_tokens: 1024,
      capabilities: { greedy_only: true, sampling_supported: false },
    }
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(health)))
    vi.stubGlobal("fetch", fetchMock)

    await expect(getHealth("http://localhost:8000/v1/", "secret")).resolves.toMatchObject(health)
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/health", expect.objectContaining({
      headers: expect.objectContaining({ Authorization: "Bearer secret" }),
    }))
  })
})

describe("chat request extensions", () => {
  const completedStream = () => new Response("data: [DONE]\n\n", {
    headers: { "content-type": "text/event-stream" },
  })

  async function requestBody(cacheSlot?: number, greedyOnly = false) {
    const fetchMock = vi.fn().mockResolvedValue(completedStream())
    vi.stubGlobal("fetch", fetchMock)
    await streamChat({
      baseUrl: "http://localhost:8000/v1",
      apiKey: "",
      model: "test-model",
      messages: [],
      temperature: 0.8,
      maxTokens: 8,
      greedyOnly,
      enableThinking: false,
      cacheSlot,
      signal: new AbortController().signal,
      onDelta: () => undefined,
    })
    return JSON.parse(fetchMock.mock.calls[0][1].body as string) as Record<string, unknown>
  }

  it("keeps sampling settings for generic OpenAI-compatible backends", async () => {
    expect(await requestBody()).toMatchObject({ temperature: 0.8, max_completion_tokens: 8 })
    expect(await requestBody()).not.toHaveProperty("top_p")
  })

  it("forces temperature to zero for greedy-only engines", async () => {
    const body = await requestBody(undefined, true)
    expect(body).toMatchObject({ temperature: 0, max_completion_tokens: 8, stream_options: { include_usage: true } })
    expect(body).not.toHaveProperty("top_p")
    expect(body).not.toHaveProperty("top_k")
  })

  it("parses and formats extended usage for the generation metrics display", async () => {
    const usage: TokenUsage = {
      prompt_tokens: 14,
      completion_tokens: 6,
      total_tokens: 20,
      context_window: 65536,
      context_used_tokens: 20,
      queue_wait_ms: 9.2,
      prompt_encoding_ms: 3.5,
      ttft_ms: 53.4,
      prefill_boundary_ms: 43.2,
      prefill_timing_kind: "prefill_boundary_not_kernel_only",
      engine_total_ms: 100,
      decode_stream_ms: 56.8,
      tokens_per_second: 70.42,
    }
    const partialUsage: TokenUsage = {
      prompt_tokens: 14,
      completion_tokens: 1,
      total_tokens: 15,
      context_window: 65536,
      context_used_tokens: 15,
      queue_wait_ms: 9.2,
      prompt_encoding_ms: 3.5,
      ttft_ms: 53.4,
      prefill_boundary_ms: 43.2,
      prefill_timing_kind: "prefill_boundary_not_kernel_only",
      engine_total_ms: null,
      decode_stream_ms: null,
      tokens_per_second: null,
    }
    const usageUpdates: TokenUsage[] = []
    const fetchMock = vi.fn().mockResolvedValue(new Response(
      `data: ${JSON.stringify({ choices: [], usage: partialUsage })}\n\n` +
      `data: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`,
      { headers: { "content-type": "text/event-stream", "x-colibri-queue-wait-ms": "9" } },
    ))
    vi.stubGlobal("fetch", fetchMock)
    const result = await streamChat({
      baseUrl: "http://localhost:8000/v1",
      apiKey: "",
      model: "ergo-model",
      messages: [],
      temperature: 0,
      maxTokens: 8,
      greedyOnly: true,
      enableThinking: false,
      signal: new AbortController().signal,
      onDelta: () => undefined,
      onUsageUpdate: (value) => usageUpdates.push(value),
    })

    expect(result.usage).toEqual(usage)
    expect(usageUpdates).toEqual([partialUsage, usage])
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ credentials: "include" })
    expect(usageMetrics(result.usage!, 1200, 65536)).toEqual([
      { label: "Prompt tokens", value: "14" },
      { label: "Completion tokens", value: "6" },
      { label: "Total tokens", value: "20" },
      { label: "Context used / limit", value: "20 / 65536" },
      { label: "Queue wait", value: "9.2 ms" },
      { label: "Client elapsed", value: "1200.0 ms" },
      { label: "TTFT", value: "53.4 ms" },
      { label: "Prompt encoding", value: "3.5 ms" },
      { label: "Prefill boundary (not kernel-only)", value: "43.2 ms" },
      { label: "Engine total", value: "100.0 ms" },
      { label: "Decode stream", value: "56.8 ms" },
      { label: "Decode rate", value: "70.42 tokens/s" },
    ])
  })

  it("omits cache_slot for a generic OpenAI-compatible backend", async () => {
    expect(await requestBody()).not.toHaveProperty("cache_slot")
  })

  it("sends cache_slot zero when colibrì advertises KV slots", async () => {
    expect(await requestBody(0)).toMatchObject({ cache_slot: 0 })
  })
})
