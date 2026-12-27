import type { HealthResponse } from "./api"

export function createMessageId(): string {
  const randomUUID = globalThis.crypto?.randomUUID
  if (typeof randomUUID === "function") return randomUUID.call(globalThis.crypto)
  return `msg-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
}

export function shouldAutoScrollToBottom(scrollHeight: number, scrollTop: number, clientHeight: number, threshold = 72): boolean {
  return scrollHeight - scrollTop - clientHeight < threshold
}

export function activeRequests(health: HealthResponse | null): number {
  return Number(health?.scheduler?.active || 0)
}

export function supportsCacheSlots(health: HealthResponse | null): boolean {
  return typeof health?.kv_slots === "number" && health.kv_slots > 0
}
