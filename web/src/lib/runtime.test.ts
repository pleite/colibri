import { afterEach, describe, expect, it, vi } from "vitest"

import type { HealthResponse } from "./api"
import { activeRequests, createMessageId, shouldAutoScrollToBottom, supportsCacheSlots } from "./runtime"

afterEach(() => vi.unstubAllGlobals())

const healthWithActive = (active: boolean | number): HealthResponse => ({
  status: "ok",
  scheduler: {
    active,
    queued: 0,
    max_queue: 0,
    queue_timeout_seconds: 0,
    admitted: 0,
    completed: 0,
    rejected: 0,
    timed_out: 0,
    cancelled: 0,
  },
})

describe("runtime capability normalization", () => {
  it.each([
    [true, 1],
    [false, 0],
    [3, 3],
    [0, 0],
  ] as const)("normalizes scheduler.active %s to %d", (active, expected) => {
    expect(activeRequests(healthWithActive(active))).toBe(expected)
  })

  it("treats missing scheduler metrics as idle", () => {
    expect(activeRequests({ status: "ok" })).toBe(0)
    expect(activeRequests(null)).toBe(0)
  })

  it("only enables cache slots when the health response advertises them", () => {
    expect(supportsCacheSlots({ status: "ok", kv_slots: 4 })).toBe(true)
    expect(supportsCacheSlots({ status: "ok" })).toBe(false)
    expect(supportsCacheSlots(null)).toBe(false)
  })
})

describe("conversation auto-scroll policy", () => {
  it("follows live output only when the reader is already near the bottom", () => {
    expect(shouldAutoScrollToBottom(2000, 1230, 700)).toBe(true)
    expect(shouldAutoScrollToBottom(2000, 800, 700)).toBe(false)
  })
})

describe("message ID generation", () => {
  it("uses crypto.randomUUID when available", () => {
    vi.stubGlobal("crypto", { randomUUID: vi.fn(() => "uuid-123") })
    expect(createMessageId()).toBe("uuid-123")
  })

  it("generates distinct IDs without crypto.randomUUID", () => {
    vi.stubGlobal("crypto", {})
    const first = createMessageId()
    const second = createMessageId()

    expect(first).toMatch(/^msg-[\w-]+$/)
    expect(second).toMatch(/^msg-[\w-]+$/)
    expect(second).not.toBe(first)
  })
})
