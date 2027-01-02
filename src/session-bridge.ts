import { createHash } from "node:crypto"
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from "@ai-sdk/provider"
import type { Plugin } from "@opencode/plugin/effect"
import { Effect } from "effect"
import {
  AcpProcess,
  AgyNotFoundError,
  FALLBACK_MODELS,
  buildModelCatalog,
  discoverAcpModels,
  hasLiveModelCatalog,
  isStructuredQuotaError,
  resolveAcpModelTarget,
  type AcpAuthMethodId,
  type AcpDiscoveredModel,
  type AcpElicitationRequestParams,
  type AcpElicitationResponse,
  type AcpPermissionOutcome,
  type AcpPermissionRequestParams,
  type AcpProcessOptions,
  type AcpPromptResult,
  type AcpSessionUpdate,
} from "./acp-client.js"
import { resolveAutoCompactOverride } from "./compaction-config.js"
import { logNativeTool } from "./debug-tools-log.js"
import {
  ACP_PROVIDER_ID,
  AGY_NOTICE_PATTERN,
  QUOTA_BANNER_WORDS,
  API_ERROR_ABORT_PATTERN,
  isQuotaBannerReply,
  STREAMED_API_ERROR_PATTERN,
  buildTextOnlyHandoffPromptBlocks,
  buildThinAcpPromptBlocks,
  extractCompactionCheckpointFingerprint,
  extractToolResultsFromPrompt,
  toolMedia,
  type ToolMedia,
  hasUnseenNonAcpAssistantHistory,
  agyNoticeHoldStart,
  quotaBannerResetMs,
  inspectTrailingUserRun,
  isSyntheticRestartAfterError,
  trailingSystemUpdates,
  type TrailingUserRunInfo,
} from "./history-sanitizer.js"
import { McpRelayServer, type McpCallToolResult, type McpToolDescriptor } from "./mcp-relay.js"
import { mapNativeTool } from "./native-tool-map.js"
import { hostSessionMeta } from "./host-agent.js"
import { readAcpPreamble } from "./preamble.js"
import {
  elicitationToQuestions,
  parseQuestionToolAnswers,
  type OpenCodeQuestion,
} from "./question-bridge.js"
import {
  SessionEnvUnavailableError,
  buildSessionSpawnEnv,
  isCitySessionMetadata,
  resolveSessionEnv,
  type ResolvedSessionEnv,
  type SessionEnvResolveOptions,
} from "./session-env.js"

/** OpenCode's built-in tool that asks the user questions. */
const OPENCODE_QUESTION_TOOL = "question"
/** Fallback key used when a request omits `x-opencode-session-id` (never exported as `OPENCODE_SESSION_ID`). */
const DEFAULT_SESSION_ID = "__default__"

function realOpenCodeSessionId(sessionID: string | undefined): string | undefined {
  const trimmed = sessionID?.trim()
  return trimmed && trimmed !== DEFAULT_SESSION_ID ? trimmed : undefined
}

export type AcpMode = "auto" | "accept-edits" | "default" | "plan"

class PluginDisposedError extends Error {
  constructor() {
    super("Antigravity ACP plugin instance was disposed")
    this.name = "PluginDisposedError"
  }
}

/**
 * Thrown when an in-flight `ensureAcpSession` start is invalidated by a
 * concurrent `setCodeMode()` / `resetSession()` (mode flip or generation bump).
 * The stale proc is disposed without being installed; the caller retries once
 * with the current mode.
 */
class StaleAcpStartError extends Error {
  constructor() {
    super("ACP session start superseded by a mode change; retrying")
    this.name = "StaleAcpStartError"
  }
}

const NATIVE_SHADOWED_TOOLS = new Set([
  "read",
  "write",
  "edit",
  "multiedit",
  "apply_patch",
  "bash",
  "shell",
  "grep",
  "glob",
  "ls",
  "list",
  // agy's own ask_question is bridged to this tool, so don't offer it twice.
  OPENCODE_QUESTION_TOOL,
])

export interface SessionContextSnapshot {
  /** OpenCode's system prompt; sent to agy only in host mode. */
  readonly systemText: string
  readonly systemSignature: string
  readonly agent: string
  readonly toolSignature: string
  readonly tools: Record<string, { readonly description: string; readonly input: any }>
  readonly mcpSafeToOriginal: Map<string, string>
  readonly mcpDescriptors: McpToolDescriptor[]
}

export interface SessionPublicState {
  readonly sessionID: string
  readonly mode: AcpMode
  readonly codeModeEnabled: boolean
  readonly starting: boolean
  readonly acpSessionId: string | null
  readonly connected: boolean
  readonly busy: boolean
  readonly modelCount: number
  readonly relayedToolCount: number
  readonly lastError: string | null
  readonly cooldownUntil: number | null
}

interface PendingMcpCall {
  readonly toolCallId: string
  readonly mcpName: string
  readonly openCodeToolName: string
  readonly args: unknown
  emittedToOpenCode: boolean
  resolved: boolean
  readonly resolve: (res: McpCallToolResult) => void
  abortCleanup?: () => void
  readonly userQuestion?: boolean
  /** agy's own pending ask_question call, closed when the question is shown. */
  readonly nativeToolCallId?: string
  /**
   * Question relayed to OpenCode while agy's own ask_question call could not
   * be identified: flush even if other native tools are still open, so the
   * user is actually asked instead of the turn hanging.
   */
  readonly bypassNativeTools?: boolean
}

interface ActiveTurn {
  readonly startedAt: number
  controller?: ReadableStreamDefaultController<LanguageModelV3StreamPart>
  controllerCleanup?: () => void
  readonly bufferedParts: LanguageModelV3StreamPart[]
  openTextId?: string
  openReasoningId?: string
  partSeq: number
  readonly activeNativeTools: Map<string, string>
  /** Searchable title/name/input of native tool calls, to find agy's ask_question call. */
  nativeToolText?: Map<string, string>
  readonly relayedUpdateIds: Set<string>
  readonly pendingMcpCalls: Map<string, PendingMcpCall>
  readonly dispatchedCallIds: Set<string>
  flushTimer?: ReturnType<typeof setTimeout>
  promptSettled: boolean
  abortedOnApiError?: boolean
  /** All assistant text agy sent this turn, streamed or held. */
  messageText?: string
  /** The reply's last line while it may still be an agy `⚠` notice; streamed once more output follows it. */
  heldText?: string
  /** Set once agy sent reasoning or a tool call this turn: the reply is then never read as a bare notice. */
  otherOutput?: boolean
  /** Set once agy made a tool call this turn: a quota banner without the ⚠ is then prose. */
  hadToolCall?: boolean
  /** Set once handleInterrupt tears down this turn so late cancelled prompt settlements are ignored. */
  interrupted?: boolean
  /** Inbox message ID that originated this turn (never treated as a mid-turn steer). */
  originPromptId?: string
  /** Set when a mid-turn steer inbox item arrived while native tools were running. */
  steerPending?: boolean
  /** Set once this turn yielded cleanly so OpenCode can promote the pending steer. */
  steered?: boolean
  /** Inbox IDs that requested a steer for this turn (cleared on cancel/deliver). */
  readonly steerInboxIds?: Set<string>
  /** Short settle timer for steers carried over from a yield/startup transition. */
  steerCheckTimer?: ReturnType<typeof setTimeout>
  /** True once `agy acp` has emitted at least one content/tool update for this turn. */
  receivedAcpUpdate?: boolean
  /** ACP session ID whose fresh plain-text handoff must be re-armed if cancelled before output. */
  freshHandoffSessionId?: string
  /** ACP session ID whose preamble must be re-armed if cancelled before output. */
  preambleSessionId?: string
  /** Session instructions delivered on this turn (re-armed if cancelled before output). */
  instructionsDelivered?: { readonly acpSessionId: string; readonly signature: string }
  /** Prior delivered-instructions marker before this turn, restored on unstarted re-arm. */
  previousInstructionsDelivered?: { readonly acpSessionId: string; readonly signature: string }
  /** Compaction checkpoint fingerprint applied by this turn (re-armed if cancelled before output). */
  compactionFingerprintApplied?: string
  /** Prior compaction checkpoint fingerprint before this turn, restored on unstarted re-arm. */
  previousCompactionFingerprint?: string
  /**
   * Trailing user-message run delivered by this turn. Committed as soon as the
   * `session/prompt` request is written: `agy acp` adds the user message to its
   * conversation on receipt, so a later steer or interrupt must not resend it.
   */
  pendingDeliveredUserTail?: { readonly acpSessionId: string; readonly run: TrailingUserRunInfo }
  /** Delivered-tail marker before this turn, restored only if `agy` rejects the prompt. */
  previousDeliveredUserTail?: { readonly acpSessionId: string; readonly run: TrailingUserRunInfo }
  /** Set once `session/prompt` has been written to `agy acp` for this turn. */
  promptWritten?: boolean
  /** The prompt whose end is the turn's end; a follow-up prompt replaces it. */
  currentPrompt?: Promise<AcpPromptResult>
  /**
   * Sends a further prompt inside this turn. `agy acp` keeps running tools going,
   * ends the earlier prompt as soon as it has taken this one, and shows it to the
   * model at the next step. Settles at that point, or after a short limit. When
   * `agy` refuses it, the earlier prompt goes on and the result is the reason.
   */
  sendFollowUp?: (media: ToolMedia) => Promise<string | undefined>
  promptResult?: AcpPromptResult
  /** Summed over the prompts of the turn. */
  usage?: AcpPromptResult["usage"]
  promptError?: Error
}

interface BridgeSession {
  readonly sessionID: string
  cwd: string
  mode: AcpMode
  codeModeEnabled: boolean
  acpSessionId?: string
  proc?: AcpProcess
  lastModelId?: string
  lastModeApplied?: AcpMode
  lastError: string | null
  lastTitleSent?: string
  /** Fallback title derived by our `title` hook, eligible for upgrade by `session_info_update`. */
  fallbackTitle?: string
  /** A title lookup/update is running: later suggestions are dropped so they cannot race it. */
  titleUpdating?: boolean
  /** Cached latest session info (metadata/location) from `ctx.session.get`. */
  sessionInfo?: unknown
  /** SHA-256 signature of the per-session env & extraDirs bound to `s.proc`. */
  envSignature?: string
  /** Delivered explicit OpenCode session instruction entries for the current `acpSessionId`. */
  deliveredInstructions?: { readonly acpSessionId: string; readonly signature: string }
  contextSnapshot?: SessionContextSnapshot
  activeTurn?: ActiveTurn
  startLock?: Promise<void>
  /** Serialize primary stream setup, not the lifetime of the returned stream. */
  primaryStart?: Promise<void>
  /** Bumped by resetSession to invalidate in-flight ensureAcpSession starts. */
  startGeneration: number
  /**
   * Settles when the latest resetSession cleanup (including runStorageRemove)
   * finishes. Joiners and stale-start retries await it before reading storage
   * or spawning, so a replacement session never resumes a half-torn-down id.
   */
  resetLock?: Promise<void>
  /**
   * Set when a fresh `agy acp` session is installed while the OpenCode thread
   * already has prior turns (e.g. resume failed during a background warm).
   * Consumed by the next real turn, which restores context via text handoff.
   */
  pendingFreshHandoff?: boolean
  /** Warming can create a session before its first prompt is dispatched. */
  pendingPreambleSessionId?: string
  /**
   * Settles when the latest `proc.prompt()` so a follow-up turn can wait for a
   * cancelled prompt to settle server-side before sending a new prompt on
   * the same live proc. Never rejects; cleared on settle.
   */
  settlingPrompt?: Promise<void>
  /**
   * When `yieldTurnForSteer` yields without cancelling `agy acp`, holds the
   * in-flight `settlingPrompt` so the follow-up `doStream` sends a concurrent
   * `session/prompt` (triggering `agy acp`'s native non-destructive steer via
   * `Lease.Steer` without killing background tasks or subagents).
   */
  steeredPrompt?: Promise<void>
  /** Foreground reservations held by live doStream turns (excluded from idle LRU). */
  foregroundCount?: number
  lastContextUsed?: number
  /**
   * Set when an ephemeral `compaction` request finishes cleanly for this
   * session, forcing the next primary turn to soft-reset the pre-compaction
   * ACP session so `agy` does not keep reporting pre-compaction context usage.
   */
  pendingCompactionReset?: boolean
  /**
   * Fingerprint of the latest compaction checkpoint already seeded into the
   * current `acpSessionId` (mirrored in storage across plugin reloads).
   */
  lastCompactionFingerprint?: string
  /** Latest prompt messageID observed synchronously via session.hook("prompt"). */
  lastPromptHookId?: string
  /** Bounded set of recently settled/cancelled inbox IDs so async events can't re-trigger steer. */
  deliveredInboxIds?: Set<string>
  /**
   * Steer inbox IDs that arrived while a turn was yielding or starting up (when
   * `activeTurn` was absent, already steered, or still in `doStream` setup),
   * carried into the next turn so back-to-back steers are never dropped.
   */
  pendingSteerInboxIds?: Set<string>
  /**
   * Set when `yieldTurnForSteer` closes a turn so steers arriving in the gap
   * before OpenCode starts the follow-up turn are carried over, while genuinely
   * idle sessions never treat their next trigger prompt as a mid-turn steer.
   */
  awaitingSteerTurn?: boolean
  /**
   * Last trailing user-message run confirmed delivered to `acpSessionId`, so an
   * aborted/steered turn omitted by OpenCode is never re-sent on the next turn.
   */
  lastDeliveredUserTail?: { readonly acpSessionId: string; readonly run: TrailingUserRunInfo }
  /** Host mode: system updates already sent to this ACP session (sha256 prefixes). */
  deliveredSystemUpdates?: { readonly acpSessionId: string; readonly hashes: Set<string> }
  /**
   * Signature of the MCP tool set actually served to `acpSessionId` at
   * session/new time (`agy acp` fetches `tools/list` once and caches it).
   * Compared against the live snapshot in `ensureAcpSession` so a warmed
   * empty-list session (or a mid-session tool change) forces a fresh ACP
   * session instead of reusing a stale 0-tool id.
   */
  acpToolsSignature?: string
}

interface WarmSpare {
  proc: AcpProcess
  cwd: string
  holder: { owner?: BridgeSession }
}

const STORAGE_KEY_PREFIX = "antigravity-acp:session:"
/** Marks a stored ACP session id created under the `opencode-host` agent. */
const HOST_SESSION_TAG = "host:"
const PREAMBLE_STORAGE_KEY_PREFIX = "antigravity-acp:preamble:"
const INSTRUCTIONS_STORAGE_KEY_PREFIX = "antigravity-acp:instructions:"
const COMPACTION_STORAGE_KEY_PREFIX = "antigravity-acp:compaction:"
const COOLDOWN_STORAGE_KEY = "antigravity-acp:cooldown"
const MODEL_CATALOG_STORAGE_KEY = "antigravity-acp:model-catalog:v1"
const MODEL_CATALOG_TTL_MS = 6 * 60 * 60 * 1000
const CARRIED_STEER_SETTLE_MS = 150
// OpenCode's placeholder title: absent, or exactly "New session - <ISO time>" / "Child session - <ISO time>".
const DEFAULT_SESSION_TITLE_RE =
  /^(New session|Child session) - \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/

function isDefaultSessionTitle(title: unknown): boolean {
  return title === undefined || (typeof title === "string" && DEFAULT_SESSION_TITLE_RE.test(title))
}

// `session/resume` may fall back to `session/new` only when the stored session itself is the problem: unknown
// session (-32002) or unsupported method (-32601) per the ACP error codes, or the -32603 "Failed to read session"
// that `agy acp` 1.5.25 answers for a stored session it cannot read. Auth (-32000), quota, timeouts, process exits
// and other internal errors say nothing about the stored session and must not start a new conversation.
function mayFallBackToNewSession(err: unknown): boolean {
  if (isStructuredQuotaError(err)) return false
  const e = err as { acpCode?: unknown; message?: unknown } | null | undefined
  if (e?.acpCode === -32002 || e?.acpCode === -32601) return true
  return e?.acpCode === -32603 && typeof e.message === "string" && /failed to read session/i.test(e.message)
}

/**
 * Thrown when `session/resume` fails for a reason that is not about the stored session. It is turned into a local
 * status message instead of a rejected stream, because OpenCode Core retries a failed model call.
 */
class AcpResumeFailedError extends Error {
  constructor(cause: unknown) {
    super(cause instanceof Error ? cause.message : String(cause))
    this.name = "AcpResumeFailedError"
  }
}

// Pre-warms and finished turns share one budget per bridge.
const MAX_IDLE_SESSIONS = 2

export type QuotaBucket = "claude-gpt" | "gemini" | "other"

type CooldownBucket = QuotaBucket | "global"

/** A bucket's breaker: blocked locally until `until`; `resetsAt` is the reset agy stated, if any. */
type CooldownRecord = {
  readonly until: number
  readonly reason: string
  readonly resetsAt?: number
}

const COOLDOWN_BUCKETS: readonly CooldownBucket[] = ["global", "claude-gpt", "gemini", "other"]

/**
 * Upper bound for waiting on a previously cancelled ACP prompt to settle
 * server-side before a follow-up turn sends a new prompt on the same live
 * proc. If it hangs, the proc is torn down so the replacement starts clean.
 */
const SETTLING_PROMPT_TIMEOUT_MS = 2000

/** Upper bound for holding tool results back until `agy` has taken their images. */
const FOLLOW_UP_TAKEN_TIMEOUT_MS = 2_000

/** A stated quota reset is trusted up to 7 days; a longer one is clamped there. */
const MAX_STATED_RESET_MS = 7 * 24 * 60 * 60 * 1000

/**
 * Maps a model ID to its upstream quota pool. Claude & GPT models share one
 * pool, Gemini & Orchestrator models share another, everything else is "other".
 */
export function quotaBucketForModel(modelID: string): QuotaBucket {
  const id = (modelID ?? "").toLowerCase()
  if (id.includes("claude") || id.includes("gpt")) return "claude-gpt"
  if (id.includes("gemini") || id.includes("orchestrator")) return "gemini"
  return "other"
}

/**
 * Fatal/auth-level errors trip the "global" cooldown (all models blocked).
 * Everything else reaching the breaker is pool quota exhaustion.
 */
function isGlobalBreakerError(message: string): boolean {
  return /\(code 403\)|PERMISSION_DENIED/i.test(message)
}

/**
 * Typed model-pool quota / cooldown error emitted on stream failure so
 * OpenCode's `session.retry` hook (and downstream fallback plugins such as
 * `exaskill.model-fallback`) can switch to another provider instead of treating
 * a quota halt as a successful `stop` turn. Paired with a provider-scoped
 * `session.retry` hook returning `{ retry: false }` so standalone OpenCode
 * never auto-retries against Google.
 */
// The marker the AI SDK's APICallError.isInstance checks. OpenCode classifies only an APICallError by its HTTP
// status and headers; any other thrown error becomes "provider.unknown", which never reaches the session retry
// hook, so a model-fallback plugin could switch the model but never re-run the failed turn on it.
const AI_API_CALL_ERROR_MARKER = Symbol.for("vercel.ai.error.AI_APICallError")

export class AntigravityQuotaError extends Error {
  readonly statusCode = 429
  readonly isRetryable = false
  readonly url = "acp://antigravity"
  readonly requestBodyValues = {}
  readonly responseHeaders: Record<string, string>
  readonly responseBody: string
  readonly [AI_API_CALL_ERROR_MARKER] = true
  readonly retryAfterMs: number
  readonly bucket: QuotaBucket
  readonly code: "quota_cooldown" | "circuit_open"

  constructor(
    message: string,
    opts: {
      readonly bucket: QuotaBucket
      readonly retryAfterMs: number
      readonly code: "quota_cooldown" | "circuit_open"
    },
  ) {
    super(message)
    this.name = "AntigravityQuotaError"
    this.bucket = opts.bucket
    this.retryAfterMs = opts.retryAfterMs
    this.responseHeaders = { "retry-after": String(Math.max(1, Math.ceil(opts.retryAfterMs / 1000))) }
    // "insufficient_quota" is one of OpenCode's quota codes: core classifies the error as QuotaExceeded
    // (provider.quota), which is not retryable. A 429 without it is a RateLimit, which core retries by itself
    // against Google on paths that have no retry hook (/goal judge, one-shot generate, compaction), waiting up
    // to 15 min per attempt. In a session turn the retry hook still runs, so a fallback plugin can still retry
    // on another model.
    this.responseBody = JSON.stringify({ error: { code: "insufficient_quota", status: "RESOURCE_EXHAUSTED", message } })
    this.code = opts.code
  }
}

let sharedCatalog: readonly AcpDiscoveredModel[] | undefined
let sharedCatalogUpdatedAt = 0
let sharedDiscoveryPromise: Promise<readonly AcpDiscoveredModel[]> | undefined

export function resetSharedCatalogForTests(): void {
  sharedCatalog = undefined
  sharedCatalogUpdatedAt = 0
  sharedDiscoveryPromise = undefined
}

function isValidCatalog(raw: unknown): raw is readonly AcpDiscoveredModel[] {
  if (!Array.isArray(raw) || raw.length === 0) return false
  return raw.every(
    (item) =>
      item &&
      typeof item === "object" &&
      typeof (item as any).id === "string" &&
      typeof (item as any).name === "string" &&
      typeof (item as any).defaultAcpModelId === "string" &&
      Array.isArray((item as any).variants),
  )
}

function normalizeCatalog(models: readonly AcpDiscoveredModel[]): readonly AcpDiscoveredModel[] {
  return models.map((m) => ({
    ...m,
    family: m.family || m.id,
  }))
}

function catalogSignature(models: readonly AcpDiscoveredModel[]): string {
  return JSON.stringify(models.map((m) => [m.id, m.name, m.family, m.defaultAcpModelId, m.variants]))
}

function addUsage(
  sum: AcpPromptResult["usage"],
  next: AcpPromptResult["usage"],
): AcpPromptResult["usage"] {
  if (!sum || !next) return next ?? sum
  const total: Record<string, unknown> = { ...sum }
  for (const [key, value] of Object.entries(next)) {
    const before = total[key]
    total[key] = typeof before === "number" && typeof value === "number" ? before + value : value
  }
  return total
}

function buildUsage(
  raw?: AcpPromptResult["usage"],
  activeContextUsed?: number,
): LanguageModelV3Usage {
  const r = raw as (NonNullable<AcpPromptResult["usage"]> & Record<string, unknown>) | undefined
  const asNum = (v: unknown): number | undefined =>
    typeof v === "number" && Number.isFinite(v) ? v : undefined
  const rawInput = asNum(r?.inputTokens) ?? asNum(r?.input_tokens)
  const rawOutput = asNum(r?.outputTokens) ?? asNum(r?.output_tokens)
  const rawTotal = asNum(r?.totalTokens) ?? asNum(r?.total_tokens)
  const rawCacheRead = asNum(r?.cachedReadTokens) ?? asNum(r?.cached_read_tokens)
  const rawCacheWrite = asNum(r?.cachedWriteTokens) ?? asNum(r?.cached_write_tokens)
  const reasoning = asNum(r?.thoughtTokens) ?? asNum(r?.thought_tokens)
  const derivedInputFromTotal =
    rawTotal !== undefined && rawOutput !== undefined
      ? Math.max(0, rawTotal - rawOutput)
      : undefined
  const fallbackContext =
    typeof activeContextUsed === "number" &&
    Number.isFinite(activeContextUsed) &&
    activeContextUsed > 0
      ? activeContextUsed
      : undefined
  // `agy acp` may report `inputTokens` as either total input (inclusive of cache
  // reads, `totalTokens = inputTokens + outputTokens [+ thoughtTokens]`) or
  // uncached input only (disjoint from cache reads, `totalTokens = inputTokens +
  // cachedReadTokens + cachedWriteTokens + outputTokens [+ thoughtTokens]`).
  // Only promote when cached tokens exist and explain the delta beyond output
  // and `thoughtTokens`, capped at `rawInput + cachedTotal`, so separate
  // `thoughtTokens` on inclusive-input responses are never folded into input.
  const cachedTotal = (rawCacheRead ?? 0) + (rawCacheWrite ?? 0)
  let promptInput: number | undefined
  if (rawInput !== undefined) {
    if (cachedTotal > 0 && derivedInputFromTotal !== undefined) {
      const delta = derivedInputFromTotal - rawInput
      const deltaWithoutReasoning = delta - (reasoning ?? 0)
      if (deltaWithoutReasoning > 0) {
        promptInput =
          delta === cachedTotal
            ? rawInput + cachedTotal
            : Math.min(rawInput + cachedTotal, rawInput + deltaWithoutReasoning)
      } else if (delta > 0 && delta === cachedTotal && delta !== (reasoning ?? 0)) {
        promptInput = rawInput + cachedTotal
      } else {
        promptInput = rawInput
      }
    } else if (
      cachedTotal > 0 &&
      derivedInputFromTotal === undefined &&
      cachedTotal > rawInput
    ) {
      promptInput = rawInput + cachedTotal
    } else {
      promptInput = rawInput
    }
  } else {
    promptInput = derivedInputFromTotal
  }
  // `agy acp` returns turn-cumulative token sums in `session/prompt` `usage`
  // (summing input/cached tokens across every internal tool-call step), while
  // `usage_update.used` tracks live single-request context window occupancy.
  // Single-step turns report `used === 0` or `used >= promptInput` (often
  // `input + output`); when `promptInput` exceeds a live `usage_update` reading,
  // clamp `inputTotal` to `activeContextUsed` so OpenCode's context meter and
  // compaction trigger reflect actual window occupancy instead of multi-step sums.
  const inputTotal =
    promptInput !== undefined && fallbackContext !== undefined && promptInput > fallbackContext
      ? fallbackContext
      : (promptInput ?? fallbackContext)
  const cacheRead =
    rawCacheRead !== undefined && inputTotal !== undefined
      ? Math.min(rawCacheRead, inputTotal)
      : rawCacheRead
  const cacheWrite =
    rawCacheWrite !== undefined && inputTotal !== undefined
      ? Math.min(rawCacheWrite, Math.max(0, inputTotal - (cacheRead ?? 0)))
      : rawCacheWrite
  const outputTotal = rawOutput
  const noCache =
    inputTotal !== undefined
      ? Math.max(0, inputTotal - (cacheRead ?? 0) - (cacheWrite ?? 0))
      : undefined
  const text =
    outputTotal !== undefined ? Math.max(0, outputTotal - (reasoning ?? 0)) : undefined
  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  }
}

function sanitizeMcpToolName(name: string, used: Set<string>): string {
  let base = name.replace(/[^a-zA-Z0-9_-]/g, "_")
  if (!base) base = "tool"
  let candidate = base
  let n = 2
  while (used.has(candidate)) {
    candidate = `${base}_${n++}`
  }
  used.add(candidate)
  return candidate
}

function enrichMcpToolDescription(toolName: string, rawDescription: string): string {
  const base = rawDescription.trim() || `OpenCode tool: ${toolName}`
  if (toolName === "subagent") {
    return `${base}\n\nOpenCode agents include "explore" (read-only search/review), "general", "build", and "plan". Optional \`model\` uses "<provider>/<modelID>" (run \`opencode models\` only if you need to look up an exact model ID).`
  }
  if (toolName === "execute") {
    return `${base}\n\nOpenCode Code Mode JavaScript runtime: call \`await tools.<namespace>.<tool>(...)\` or \`await search({ query })\` to inspect hidden MCP and workspace tool namespaces.`
  }
  return base
}

function buildDescriptors(
  tools: Record<string, { readonly description: string; readonly input: any }>,
  includeNativeShadowed: boolean,
): { mcpDescriptors: McpToolDescriptor[]; mcpSafeToOriginal: Map<string, string> } {
  const used = new Set<string>()
  const mcpSafeToOriginal = new Map<string, string>()
  const mcpDescriptors: McpToolDescriptor[] = []

  for (const [toolName, info] of Object.entries(tools)) {
    if (toolName === ACP_PROVIDER_ID) continue
    if (!includeNativeShadowed && NATIVE_SHADOWED_TOOLS.has(toolName)) continue
    const safeName = sanitizeMcpToolName(toolName, used)
    mcpSafeToOriginal.set(safeName, toolName)
    mcpDescriptors.push({
      name: safeName,
      description: enrichMcpToolDescription(toolName, info.description || ""),
      inputSchema: info.input,
    })
  }
  return { mcpDescriptors, mcpSafeToOriginal }
}

/**
 * Signature of the MCP tool set that `agy acp` actually sees for a session
 * (`tools/list` is fetched once at session/new and cached per acpSessionId).
 * Pure ACP is a constant; Code Mode fingerprints the live snapshot so a
 * warmed empty-list session or a mid-session tool change is detectable.
 */
function acpToolsSignatureFor(s: BridgeSession): string {
  if (!s.codeModeEnabled) return "pure"
  const snap = s.contextSnapshot
  if (!snap) return "code:__missing__"
  // agy fixes the system prompt at session/new too, so a changed host-mode
  // system prompt refreshes the session the same way a changed tool set does.
  return `code:${snap.toolSignature}:${snap.systemSignature}`
}

function extractToolContentText(update: AcpSessionUpdate): unknown {
  if (update.rawOutput !== undefined) return update.rawOutput
  if (Array.isArray(update.content)) {
    const texts: string[] = []
    for (const block of update.content as any[]) {
      if (block?.type === "text" && typeof block.text === "string") texts.push(block.text)
      else if (block?.content?.type === "text" && typeof block.content.text === "string") {
        texts.push(block.content.text)
      } else {
        texts.push(JSON.stringify(block))
      }
    }
    if (texts.length > 0) return texts.join("\n")
  }
  return { status: update.status ?? "completed", title: update.title }
}

/**
 * Default tool bridge for new sessions: `ANTIGRAVITY_ACP_CODE_MODE=off|on`
 * wins, then the `codeMode` plugin option, then Code Mode.
 */
export function resolveDefaultCodeMode(
  options: Readonly<Record<string, unknown>> | undefined,
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  const parse = (value: unknown): boolean | undefined => {
    if (typeof value === "boolean") return value
    if (typeof value !== "string") return undefined
    const v = value.trim().toLowerCase()
    if (v === "off" || v === "false" || v === "0") return false
    if (v === "on" || v === "true" || v === "1") return true
    return undefined
  }
  return parse(env.ANTIGRAVITY_ACP_CODE_MODE) ?? parse(options?.codeMode) ?? true
}

export class SessionBridgeManager {
  readonly mcpRelay: McpRelayServer
  private sessions = new Map<string, BridgeSession>()
  private catalog: readonly AcpDiscoveredModel[] = FALLBACK_MODELS
  private onStateChanged?: (sessionID: string) => void
  private onCatalogChanged?: () => void
  private discoverModelsFn: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
  private createProcFn: (options: AcpProcessOptions) => AcpProcess
  private cooldownsByBucket = new Map<CooldownBucket, CooldownRecord>()
  private cooldownLoadPromise?: Promise<void> | null
  private disposed = false
  private activeProcs = new Set<AcpProcess>()
  private intentionallyDisposed = new WeakSet<AcpProcess>()
  private warmSpare?: WarmSpare
  private warmSpareLock?: Promise<void>
  private idleSessions = new Set<BridgeSession>() // oldest idle first
  private retirements = new Set<Promise<void>>()
  private readonly readPreamble: typeof readAcpPreamble
  private readonly resolveSessionEnvFn: (
    sessionID: string,
    sessionInfo: unknown,
    options?: SessionEnvResolveOptions,
  ) => ResolvedSessionEnv | undefined
  private readonly defaultCodeModeEnabled: boolean
  /** `hostAgent` option: agy runs the `opencode-host` agent with OpenCode's prompt and tools only. */
  readonly hostAgent: boolean
  private readonly defaultAuthMethod?: AcpAuthMethodId
  private readonly defaultAgyBin?: string
  private readonly defaultAgyHome?: string
  private readonly defaultIncludeDefaultCustomizations?: boolean
  private readonly defaultDangerouslySkipPermissions: boolean
  private readonly defaultAutoCompactOverride?: unknown
  private readonly resolveAutoCompactOverrideFn: typeof resolveAutoCompactOverride
  /** Bounded map of latest prompt messageID per session (captured before first ACP turn too). */
  private lastPromptHookBySession = new Map<string, string>()

  constructor(
    private readonly ctx: Plugin.Context,
    private readonly defaultCwd: string,
    onStateChanged?: (sessionID: string) => void,
    options?: {
      readonly onCatalogChanged?: () => void
      readonly discoverModels?: (cwd: string) => Promise<readonly AcpDiscoveredModel[]>
      /** Injectable proc factory for tests; defaults to real `AcpProcess`. */
      readonly createProc?: (options: AcpProcessOptions) => AcpProcess
      readonly readPreamble?: typeof readAcpPreamble
      readonly resolveSessionEnv?: (
        sessionID: string,
        sessionInfo: unknown,
        options?: SessionEnvResolveOptions,
      ) => ResolvedSessionEnv | undefined
      readonly defaultCodeModeEnabled?: boolean
      readonly hostAgent?: boolean
      readonly defaultAuthMethod?: AcpAuthMethodId
      readonly defaultAgyBin?: string
      readonly defaultAgyHome?: string
      readonly defaultIncludeDefaultCustomizations?: boolean
      readonly defaultDangerouslySkipPermissions?: boolean
      readonly defaultAutoCompactOverride?: unknown
      readonly resolveAutoCompactOverride?: typeof resolveAutoCompactOverride
    },
  ) {
    this.onStateChanged = onStateChanged
    this.onCatalogChanged = options?.onCatalogChanged
    const rawOptAuth = typeof ctx.options?.authMethod === "string" ? ctx.options.authMethod.trim() : undefined
    this.defaultAuthMethod =
      options?.defaultAuthMethod ??
      (rawOptAuth === "oauth-personal" ||
      rawOptAuth === "oauth-business" ||
      rawOptAuth === "gemini-api-key" ||
      rawOptAuth === "agent-platform"
        ? rawOptAuth
        : undefined)
    const rawOptBin = typeof ctx.options?.agyBin === "string" ? ctx.options.agyBin.trim() : undefined
    this.defaultAgyBin = options?.defaultAgyBin ?? (rawOptBin || undefined)
    const rawOptHome = typeof ctx.options?.agyHome === "string" ? ctx.options.agyHome.trim() : undefined
    this.defaultAgyHome =
      options?.defaultAgyHome ??
      (process.env.ANTIGRAVITY_ACP_HOME?.trim() || rawOptHome || undefined)
    const envCustom = process.env.ANTIGRAVITY_ACP_INCLUDE_DEFAULT_CUSTOMIZATIONS?.trim().toLowerCase()
    const envIncludeCustom =
      envCustom === "false" || envCustom === "off" || envCustom === "0"
        ? false
        : envCustom === "true" || envCustom === "on" || envCustom === "1"
          ? true
          : undefined
    const optIncludeCustom =
      typeof ctx.options?.includeDefaultCustomizations === "boolean"
        ? ctx.options.includeDefaultCustomizations
        : undefined
    this.defaultIncludeDefaultCustomizations =
      options?.defaultIncludeDefaultCustomizations ?? envIncludeCustom ?? optIncludeCustom
    const envSkip = process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS?.trim().toLowerCase()
    const envSkipPermissions = !envSkip
      ? undefined
      : envSkip === "true" || envSkip === "on" || envSkip === "1"
        ? true
        : false
    const optSkipPermissions =
      typeof ctx.options?.dangerouslySkipPermissions === "boolean"
        ? ctx.options.dangerouslySkipPermissions
        : undefined
    this.defaultDangerouslySkipPermissions =
      options?.defaultDangerouslySkipPermissions ?? envSkipPermissions ?? optSkipPermissions ?? false
    this.defaultAutoCompactOverride =
      options?.defaultAutoCompactOverride !== undefined
        ? options.defaultAutoCompactOverride
        : ctx.options?.autoCompactOverride
    this.resolveAutoCompactOverrideFn =
      options?.resolveAutoCompactOverride ?? resolveAutoCompactOverride
    this.discoverModelsFn =
      options?.discoverModels ??
      ((cwd) =>
        discoverAcpModels(cwd, {
          binaryPath: this.defaultAgyBin,
          authMethod: this.defaultAuthMethod,
          homeDir: this.defaultAgyHome,
        }))
    this.createProcFn =
      options?.createProc ??
      ((opts) =>
        new AcpProcess({
          ...opts,
          binaryPath: opts.binaryPath ?? this.defaultAgyBin,
          authMethod: opts.authMethod ?? this.defaultAuthMethod,
          homeDir: opts.homeDir ?? this.defaultAgyHome,
          includeDefaultCustomizations:
            opts.includeDefaultCustomizations ?? this.defaultIncludeDefaultCustomizations,
          dangerouslySkipPermissions: opts.dangerouslySkipPermissions === true,
        }))
    this.readPreamble = options?.readPreamble ?? readAcpPreamble
    this.resolveSessionEnvFn = options?.resolveSessionEnv ?? resolveSessionEnv
    this.hostAgent = options?.hostAgent ?? ctx.options?.hostAgent === true
    // Host mode needs the OpenCode tool relay: agy has no tools of its own.
    this.defaultCodeModeEnabled =
      this.hostAgent || (options?.defaultCodeModeEnabled ?? resolveDefaultCodeMode(ctx.options))
    if (sharedCatalog && sharedCatalog.length > 0) {
      this.catalog = sharedCatalog
    }
    this.mcpRelay = new McpRelayServer({
      getTools: (sessionID) => {
        const s = this.sessions.get(sessionID)
        return s?.contextSnapshot?.mcpDescriptors ?? []
      },
      callTool: (sessionID, toolName, args, signal) =>
        this.handleIncomingMcpCall(sessionID, toolName, args, signal),
    })
  }

  async start(): Promise<void> {
    // Lazy: only start the loopback relay when at least one session has
    // Code Mode enabled. Pure ACP opt-out sessions never need it.
    for (const s of this.sessions.values()) {
      if (s.codeModeEnabled) {
        await this.mcpRelay.start()
        return
      }
    }
  }

  getModels(): readonly AcpDiscoveredModel[] {
    return this.catalog
  }

  async loadCachedModels(): Promise<{ readonly stale: boolean; readonly changed: boolean }> {
    if (sharedCatalog && sharedCatalog.length > 0) {
      const prevSig = catalogSignature(this.catalog)
      this.catalog = sharedCatalog
      return {
        stale: Date.now() - sharedCatalogUpdatedAt > MODEL_CATALOG_TTL_MS,
        changed: prevSig !== catalogSignature(sharedCatalog),
      }
    }

    try {
      const raw = (await Effect.runPromise(
        this.ctx.storage.get(MODEL_CATALOG_STORAGE_KEY),
      )) as { readonly updatedAt?: unknown; readonly models?: unknown } | undefined
      if (raw && typeof raw === "object" && isValidCatalog(raw.models)) {
        const normalized = normalizeCatalog(raw.models)
        const updatedAt = typeof raw.updatedAt === "number" ? raw.updatedAt : 0
        const prevSig = catalogSignature(this.catalog)
        sharedCatalog = normalized
        sharedCatalogUpdatedAt = updatedAt
        this.catalog = normalized
        return {
          stale: Date.now() - updatedAt > MODEL_CATALOG_TTL_MS,
          changed: prevSig !== catalogSignature(normalized),
        }
      }
    } catch {}

    return { stale: true, changed: false }
  }

  private async persistCatalog(
    models: readonly AcpDiscoveredModel[],
    updatedAt: number,
  ): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(MODEL_CATALOG_STORAGE_KEY, {
          version: 1,
          updatedAt,
          models: models as unknown as any,
        }),
      )
    } catch {}
  }

  async refreshModels(options?: {
    readonly force?: boolean
  }): Promise<{ readonly models: readonly AcpDiscoveredModel[]; readonly changed: boolean }> {
    if (
      !options?.force &&
      sharedCatalog &&
      sharedCatalog.length > 0 &&
      Date.now() - sharedCatalogUpdatedAt <= MODEL_CATALOG_TTL_MS
    ) {
      const changed = catalogSignature(this.catalog) !== catalogSignature(sharedCatalog)
      this.catalog = sharedCatalog
      return { models: this.catalog, changed }
    }

    if (!sharedDiscoveryPromise) {
      sharedDiscoveryPromise = (async () => {
        const discovered = await this.discoverModelsFn(this.defaultCwd)
        const normalized = normalizeCatalog(discovered)
        if (normalized.length > 0) {
          const updatedAt = Date.now()
          sharedCatalog = normalized
          sharedCatalogUpdatedAt = updatedAt
          await this.persistCatalog(normalized, updatedAt)
        }
        return normalized
      })().finally(() => {
        sharedDiscoveryPromise = undefined
      })
    }

    const normalized = await sharedDiscoveryPromise
    if (normalized.length === 0) {
      return { models: this.catalog, changed: false }
    }

    const prevSig = catalogSignature(this.catalog)
    this.catalog = normalized
    const changed = prevSig !== catalogSignature(normalized)
    return { models: normalized, changed }
  }

  async refreshModelsInBackground(): Promise<boolean> {
    try {
      const { changed } = await this.refreshModels({ force: false })
      if (!this.disposed && changed) {
        this.onCatalogChanged?.()
      }
      return changed
    } catch {
      return false
    }
  }

  hasSession(sessionID: string): boolean {
    return this.sessions.has(sessionID)
  }

  /**
   * Loads persisted per-bucket cooldowns once and shares the in-flight read:
   * concurrent callers await the same promise, so nobody proceeds on a
   * half-hydrated map and the storage read happens exactly once.
   */
  private loadPersistedCooldown(): Promise<void> {
    if (!this.cooldownLoadPromise) {
      this.cooldownLoadPromise = (async () => {
        const read = async (key: string): Promise<unknown> => {
          try {
            return await Effect.runPromise(this.ctx.storage.get(key))
          } catch {
            return undefined
          }
        }
        const applyRecord = (bucket: CooldownBucket, val: unknown) => {
          if (val && typeof val === "object") {
            const { until, reason, resetsAt } = val as {
              readonly until?: unknown
              readonly reason?: unknown
              readonly resetsAt?: unknown
            }
            if (typeof until === "number" && until > Date.now()) {
              const cur = this.cooldownsByBucket.get(bucket)
              if (!cur || until > cur.until) {
                this.cooldownsByBucket.set(bucket, {
                  until,
                  reason: typeof reason === "string" ? reason : "upstream error",
                  ...(typeof resetsAt === "number" ? { resetsAt } : {}),
                })
              }
            }
          }
        }
        // Legacy single-key shape (pre-bucket) migrates into the global bucket.
        applyRecord("global", await read(COOLDOWN_STORAGE_KEY))
        for (const bucket of COOLDOWN_BUCKETS) {
          applyRecord(bucket, await read(`${COOLDOWN_STORAGE_KEY}:${bucket}`))
        }
      })()
    }
    return this.cooldownLoadPromise
  }

  private persistCooldownForBucket(bucket: CooldownBucket, rec: CooldownRecord): void {
    try {
      Effect.runFork(
        this.ctx.storage
          .set(`${COOLDOWN_STORAGE_KEY}:${bucket}`, rec)
          .pipe(Effect.catch(() => Effect.void)),
      )
    } catch {}
  }

  /**
   * Blocks `bucket` locally for 60s, so a refilled quota is seen soon. `resetsAt` keeps the reset agy stated,
   * so every later cooldown error still reports it to the City and model-fallback.
   */
  private tripCircuitBreaker(
    reason: string,
    bucket: CooldownBucket = "global",
    resetsAt?: number,
  ): CooldownRecord {
    const until = Date.now() + 60_000
    const rec: CooldownRecord = {
      until,
      reason: reason.trim().slice(0, 180),
      ...(resetsAt !== undefined ? { resetsAt } : {}),
    }
    this.cooldownsByBucket.set(bucket, rec)
    this.persistCooldownForBucket(bucket, rec)
    return rec
  }

  /**
   * Trips `bucket`'s breaker and builds the typed quota error. When the text is agy's "Individual quota
   * reached" or "Third-party quota reached" banner with a reset it can read, the error and the breaker record carry that reset: OpenCode keeps only
   * the message of a plugin error, so "Resets at <ISO>" in it is what the City's session ledger and
   * exaskill.model-fallback read to cool the combo until then.
   */
  private tripQuotaError(text: string, bucket: QuotaBucket): AntigravityQuotaError {
    const stated = QUOTA_BANNER_WORDS.test(text) ? quotaBannerResetMs(text) : undefined
    const resetMs = stated === undefined ? undefined : Math.min(stated, MAX_STATED_RESET_MS)
    const rec = this.tripCircuitBreaker(text, bucket, resetMs === undefined ? undefined : Date.now() + resetMs)
    if (resetMs === undefined || rec.resetsAt === undefined) {
      return new AntigravityQuotaError(
        `Antigravity ACP quota limit reached (${bucket} pool; cooldown 60s): ${text.trim()}`,
        { bucket, retryAfterMs: Math.max(1000, rec.until - Date.now()), code: "quota_cooldown" },
      )
    }
    return new AntigravityQuotaError(
      `Antigravity ACP quota limit reached (${bucket} pool; account quota): ${text.trim()} Resets at ${new Date(rec.resetsAt).toISOString()}.`,
      { bucket, retryAfterMs: resetMs, code: "quota_cooldown" },
    )
  }

  /**
   * The error for a turn whose whole reply was one agy `⚠` notice other than the quota banner (rate limit,
   * sign-in, overload). It trips the pool's 60s breaker and reports that cooldown: exaskill.model-fallback
   * switches models only on an Antigravity message matching "Antigravity ACP quota (limit reached|cooldown
   * active)", so this is the shape it fails over on.
   */
  private noticeCooldownError(text: string, bucket: QuotaBucket): AntigravityQuotaError {
    const rec = this.tripCircuitBreaker(text, bucket)
    return new AntigravityQuotaError(
      `Antigravity ACP quota cooldown active (60s remaining; ${bucket} pool) after agy ended the turn with only this notice: ${text.trim()}`,
      { bucket, retryAfterMs: Math.max(1000, rec.until - Date.now()), code: "circuit_open" },
    )
  }

  /** Effective cooldown for a model: the global breaker wins, else its quota pool. */
  private cooldownForModel(
    modelID: string,
  ): { until: number; reason: string; bucket: CooldownBucket } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return { ...g, bucket: "global" }
    const bucket = quotaBucketForModel(modelID)
    const b = this.cooldownsByBucket.get(bucket)
    if (b && b.until > now) return { ...b, bucket }
    return undefined
  }

  private activeCooldownForSession(s: BridgeSession | undefined): { until: number; reason: string } | undefined {
    const now = Date.now()
    const g = this.cooldownsByBucket.get("global")
    if (g && g.until > now) return g
    const bucket = s?.lastModelId ? quotaBucketForModel(s.lastModelId) : undefined
    if (bucket) {
      const b = this.cooldownsByBucket.get(bucket)
      if (b && b.until > now) return b
    }
    return undefined
  }

  private getOrCreateSession(sessionID: string): BridgeSession {
    let s = this.sessions.get(sessionID)
    if (!s) {
      s = {
        sessionID,
        cwd: this.defaultCwd,
        mode: "auto",
        codeModeEnabled: this.defaultCodeModeEnabled,
        lastError: null,
        startGeneration: 0,
      }
      this.sessions.set(sessionID, s)
    }
    return s
  }

  updateContextSnapshot(
    sessionID: string,
    input: {
      readonly systemText: string
      readonly agent: string
      readonly tools: Record<string, { readonly description: string; readonly input: any }>
    },
  ): void {
    const s = this.getOrCreateSession(sessionID)
    // Fingerprint keys AND descriptions AND schemas: a same-keyed tool whose
    // description or input schema changed must rebuild the descriptors.
    const toolSignature = Object.entries(input.tools)
      .map(([name, info]) => {
        let schema: string
        try {
          const stringified = JSON.stringify(info.input ?? null)
          schema = typeof stringified === "string" ? stringified : String(typeof info.input)
        } catch {
          schema = String(typeof info.input)
        }
        return `${name}\0${info.description ?? ""}\0${schema}`
      })
      .sort()
      .join("\0")
    const prev = s.contextSnapshot
    if (
      prev &&
      prev.systemText === input.systemText &&
      prev.agent === input.agent &&
      prev.toolSignature === toolSignature
    ) {
      return
    }
    // Host mode has no agy built-in tools, so OpenCode's read/edit/bash/question
    // tools are offered too; otherwise agy's native equivalents shadow them.
    const { mcpDescriptors, mcpSafeToOriginal } = s.codeModeEnabled
      ? buildDescriptors(input.tools, this.hostAgent)
      : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
    s.contextSnapshot = {
      systemText: input.systemText,
      systemSignature: input.systemText
        ? createHash("sha256").update(input.systemText).digest("hex").slice(0, 16)
        : "",
      agent: input.agent,
      toolSignature,
      tools: input.tools,
      mcpDescriptors,
      mcpSafeToOriginal,
    }
  }

  isCircuitOpen(): boolean {
    const now = Date.now()
    for (const rec of this.cooldownsByBucket.values()) {
      if (rec.until > now) return true
    }
    return false
  }

  /**
   * Pre-warm `agy acp` in the background so the first real turn doesn't pay
   * a cold spawn. With a real session ID the session's own `ensureAcpSession`
   * runs (deduplicated via `s.startLock`); with an empty ID (unsaved new tab)
   * a spare initialized + authenticated proc is parked for the first real
   * `ses_...` session to claim. Never throws — the foreground turn surfaces
   * and retries any failure itself.
   *
   * Note: a warm may create the ACP session before `contextSnapshot` exists,
   * so `agy acp` caches an empty `tools/list`. The first real turn detects
   * the signature mismatch in `ensureAcpSession` and refreshes the session
   * on the same proc (no extra spawn) with the correct tools.
   */
  async warmSession(sessionID?: string): Promise<SessionPublicState> {
    if (this.disposed) return this.getState(sessionID ?? "")
    try {
      await this.loadPersistedCooldown()
    } catch {}
    if (this.isCircuitOpen()) return this.getState(sessionID ?? "")
    if (sessionID && sessionID.length > 0) {
      const s = this.getOrCreateSession(sessionID)
      if (this.hostAgent && !s.contextSnapshot) {
        // Host mode cannot open or resume the session before OpenCode's system
        // prompt and tools are known: doing so would force the first turn to
        // drop agy's history for a handoff. Park a ready process instead.
        void this.ensureWarmSpare().catch(() => {})
        return this.getState(sessionID)
      }
      if (!s.proc && !s.startLock) {
        // Pre-warm in the background; a real turn joins via startLock or reuses the install.
        // No retry on stale: if a reset invalidates this warm, it stays torn
        // down (the foreground turn re-warms on demand) instead of eagerly
        // reinstalling behind the reset. markFreshHandoff arms the text-handoff
        // restore in case resume fails and the fresh session owns no history.
        void this.ensureAcpSession(s, { retryOnStale: false, markFreshHandoff: true })
          .then(() => this.trackIdle(s))
          .catch(() => {})
      }
      return this.getState(sessionID)
    }
    void this.ensureWarmSpare().catch(() => {})
    return this.getState("")
  }

  private ensureWarmSpare(): Promise<void> {
    if (this.disposed) return Promise.resolve()
    const existing = this.warmSpare
    if (existing && !existing.proc.isClosed) return Promise.resolve()
    if (existing) this.warmSpare = undefined
    if (this.warmSpareLock) return this.warmSpareLock
    const p = (async () => {
      const holder: { owner?: BridgeSession } = {}
      const autoCompactOverride = this.resolveAutoCompactOverrideFn({
        env: process.env,
        configEnv: process.env,
        cwd: this.defaultCwd,
        optionOverride: this.defaultAutoCompactOverride,
      })
      const proc = this.createProcFn({
        cwd: this.defaultCwd,
        autoCompactOverride,
        dangerouslySkipPermissions: this.defaultDangerouslySkipPermissions,
        hostAgent: this.hostAgent,
        onUpdate: (updateSid, update) => {
          if (holder.owner) this.handleAcpUpdate(holder.owner, update, updateSid)
        },
        onPermissionRequest: (params) =>
          holder.owner
            ? this.handlePermissionRequest(holder.owner, params)
            : Promise.resolve({ outcome: "cancelled" as const }),
        onElicitation: (params) =>
          holder.owner
            ? this.handleElicitation(holder.owner, params)
            : Promise.resolve({ action: "decline" as const }),
        onExit: (code, signal, tail) => {
          this.activeProcs.delete(proc)
          const owner = holder.owner
          if (owner && owner.proc === proc) {
            // Claimed and installed: standard session cleanup. Otherwise the
            // spare was superseded before install — just drop the slot.
            this.handleProcExit(owner, proc, code, signal, tail)
          } else if (this.warmSpare?.proc === proc) {
            this.warmSpare = undefined
          }
        },
      })
      this.activeProcs.add(proc)
      try {
        await proc.initialize()
        if (this.disposed) throw new PluginDisposedError()
        try {
          await proc.authenticate()
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err)
          if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
        }
        if (this.disposed) throw new PluginDisposedError()
        if (proc.isClosed) throw new Error("warmed agy acp closed before use")
        this.warmSpare = { proc, cwd: this.defaultCwd, holder }
      } catch {
        this.activeProcs.delete(proc)
        try {
          await proc.dispose()
        } catch {}
        if (this.warmSpare?.proc === proc) this.warmSpare = undefined
      }
    })()
    this.warmSpareLock = p.finally(() => {
      this.warmSpareLock = undefined
    })
    return this.warmSpareLock
  }

  private canRetire(s: BridgeSession): boolean {
    return !this.disposed && this.sessions.get(s.sessionID) === s &&
      !!s.proc && !s.proc.isClosed && !s.activeTurn &&
      !s.startLock && !s.resetLock && !s.foregroundCount
  }

  private trackIdle(s: BridgeSession): void {
    if (!this.canRetire(s)) return
    if (s.settlingPrompt && s.proc) {
      // Cancellation and steering can end the stream before the prompt settles.
      // If no follow-up arrives after a non-cancelling steer, cancel after a short
      // grace window; otherwise apply the same bounded wedged-proc recovery as doStream.
      const proc = s.proc
      const settling = s.settlingPrompt
      const isAbandonedSteer = s.steeredPrompt === settling
      let cancelGraceTimer: ReturnType<typeof setTimeout> | undefined
      if (isAbandonedSteer && s.acpSessionId) {
        const sid = s.acpSessionId
        cancelGraceTimer = setTimeout(() => {
          if (s.proc === proc && s.settlingPrompt === settling && s.steeredPrompt === settling && this.canRetire(s)) {
            s.steeredPrompt = undefined
            if (!proc.isClosed) proc.notifyCancel(sid)
          }
        }, 5_000)
        cancelGraceTimer.unref?.()
      }
      const timer = setTimeout(() => {
        if (s.proc === proc && s.settlingPrompt === settling && this.canRetire(s)) {
          void this.retireProcess(s, proc, "wedged")
        }
      }, SETTLING_PROMPT_TIMEOUT_MS)
      timer.unref?.()
      void settling.then(() => {
        if (cancelGraceTimer) clearTimeout(cancelGraceTimer)
        clearTimeout(timer)
        if (s.proc === proc && !s.settlingPrompt) this.trackIdle(s)
      })
      return
    }
    this.idleSessions.delete(s)
    this.idleSessions.add(s)
    for (const victim of this.idleSessions) {
      if (this.idleSessions.size <= MAX_IDLE_SESSIONS) break
      if (!this.canRetire(victim) || victim.settlingPrompt || !victim.proc) continue
      this.retireProcess(victim, victim.proc, "idle")
    }
  }

  private retireProcess(s: BridgeSession, proc: AcpProcess, reason: "idle" | "wedged"): Promise<void> {
    // Detach synchronously. Normal eviction preserves the resume ID, history and
    // last model (for cooldown display). Only a timed-out cancellation goes fresh.
    this.idleSessions.delete(s)
    this.intentionallyDisposed.add(proc)
    this.activeProcs.delete(proc)
    s.proc = undefined
    if (reason === "wedged") {
      s.acpSessionId = undefined
      s.settlingPrompt = undefined
      s.steeredPrompt = undefined
      s.awaitingSteerTurn = undefined
      s.lastError = "Previous Antigravity prompt did not settle in time; a fresh session is required."
    }
    // A return to this thread must wait for the old owner to release it.
    const retirement = Promise.allSettled([
      proc.dispose(),
      reason === "wedged" ? this.runStorageRemove(s.sessionID) : undefined,
    ]).then(() => {
      this.retirements.delete(retirement)
      if (s.resetLock === retirement) s.resetLock = undefined
    })
    s.resetLock = retirement
    this.retirements.add(retirement)
    this.notifyChanged(s.sessionID)
    return retirement
  }

  private releaseTurn(s: BridgeSession, turn: ActiveTurn): void {
    if (s.activeTurn !== turn) return
    s.activeTurn = undefined
    this.trackIdle(s)
  }

  getState(sessionID: string): SessionPublicState {
    const s = this.sessions.get(sessionID)
    return {
      sessionID,
      mode: s?.mode ?? "auto",
      codeModeEnabled: s?.codeModeEnabled ?? this.defaultCodeModeEnabled,
      starting: Boolean(s?.startLock),
      acpSessionId: s?.acpSessionId ?? null,
      connected: Boolean(s?.proc && !s.proc.isClosed && s.acpSessionId),
      busy: Boolean(s?.activeTurn),
      modelCount: this.catalog.length,
      relayedToolCount: s?.contextSnapshot?.mcpDescriptors.length ?? 0,
      lastError: s?.lastError ?? null,
      cooldownUntil: this.activeCooldownForSession(s)?.until ?? null,
    }
  }

  async setMode(sessionID: string, mode: AcpMode): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    s.mode = mode
    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      this.idleSessions.delete(s)
      s.foregroundCount = (s.foregroundCount ?? 0) + 1
      try {
        await s.proc.setMode(s.acpSessionId, mode)
        s.lastModeApplied = mode
      } catch (err) {
        s.lastError = err instanceof Error ? err.message : String(err)
      } finally {
        s.foregroundCount--
        this.trackIdle(s)
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async setCodeMode(sessionID: string, codeModeEnabled: boolean): Promise<SessionPublicState> {
    const s = this.getOrCreateSession(sessionID)
    // Host mode always keeps the relay: without it agy would have no tools at all.
    if (this.hostAgent) return this.getState(sessionID)
    s.codeModeEnabled = codeModeEnabled
    if (s.contextSnapshot) {
      const { mcpDescriptors, mcpSafeToOriginal } = codeModeEnabled
        ? buildDescriptors(s.contextSnapshot.tools, false)
        : { mcpDescriptors: [], mcpSafeToOriginal: new Map<string, string>() }
      s.contextSnapshot = {
        ...s.contextSnapshot,
        mcpDescriptors,
        mcpSafeToOriginal,
      }
    }
    // Reset ACP session so agy re-fetches MCP tools/list cleanly on next turn
    await this.resetSession(sessionID)
    return this.getState(sessionID)
  }

  async resetSession(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      // Publish a completion barrier BEFORE doing anything async: joiners in
      // ensureAcpSession (and its stale-start retry) await this lock, so a
      // replacement session never reads storage or spawns until our cleanup —
      // including runStorageRemove below — has fully finished.
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      this.idleSessions.delete(s)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        // Invalidate any in-flight ensureAcpSession start, then wait for it to
        // settle so it cannot install a stale proc after we clean up.
        // Note: a foreground turn already awaiting ensureAcpSession transparently
        // retries after this reset and installs with the current mode (seamless
        // setCodeMode handoff) — that post-reset install is by design. Background
        // warms never retry, so a user reset during a pure warm stays torn down.
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset by user")
        if (s.proc) {
          const proc = s.proc
          const acpSid = s.acpSessionId
          this.intentionallyDisposed.add(proc)
          s.proc = undefined
          s.acpSessionId = undefined
          if (acpSid) await proc.closeSession(acpSid)
          await proc.dispose()
          this.activeProcs.delete(proc)
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.envSignature = undefined
        s.deliveredInstructions = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        s.lastContextUsed = undefined
        s.pendingCompactionReset = undefined
        s.lastCompactionFingerprint = undefined
        s.pendingSteerInboxIds?.clear()
        s.awaitingSteerTurn = undefined
        s.lastDeliveredUserTail = undefined
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset()
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  async deleteSession(sessionID: string): Promise<void> {
    await this.resetSession(sessionID)
    const s = this.sessions.get(sessionID)
    if (s && !s.activeTurn && !s.startLock) {
      this.sessions.delete(sessionID)
    }
    this.notifyChanged(sessionID)
  }

  /**
   * Soft reset for model-switch handoffs: closes the old ACP session
   * server-side but KEEPS the live `agy` proc (no respawn, no re-auth).
   * The next turn creates a fresh ACP session on the same proc with the
   * current tools and restores history via the plain-text handoff.
   * Full `resetSession` (proc dispose) remains for user resets, mode flips,
   * and error recovery.
   */
  async softResetForHandoff(sessionID: string): Promise<SessionPublicState> {
    const s = this.sessions.get(sessionID)
    if (s) {
      let releaseReset!: () => void
      const resetGate = new Promise<void>((r) => {
        releaseReset = r
      })
      const prevReset = s.resetLock
      s.resetLock = resetGate
      this.idleSessions.delete(s)
      try {
        if (prevReset) {
          try {
            await prevReset
          } catch {}
        }
        s.startGeneration++
        const inFlight = s.startLock
        if (inFlight) {
          try {
            await inFlight
          } catch {}
        }
        await this.handleInterrupt(sessionID, "Session reset for handoff", true)
        const settling = s.settlingPrompt
        if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
            }),
          ])
          if (settleTimer) clearTimeout(settleTimer)
          if (hung) {
            const wedged = s.proc
            if (wedged && !wedged.isClosed) {
              this.intentionallyDisposed.add(wedged)
              this.activeProcs.delete(wedged)
              try {
                await wedged.dispose()
              } catch {}
            } else if (wedged) {
              this.activeProcs.delete(wedged)
            }
            s.proc = undefined
            s.envSignature = undefined
            s.acpSessionId = undefined
            if (s.settlingPrompt === settling) s.settlingPrompt = undefined
          }
        }
        if (s.proc && !s.proc.isClosed && s.acpSessionId) {
          try {
            await s.proc.closeSession(s.acpSessionId)
          } catch {}
        }
        s.acpSessionId = undefined
        s.acpToolsSignature = undefined
        s.deliveredInstructions = undefined
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.lastTitleSent = undefined
        s.titleUpdating = undefined
        s.lastError = null
        s.pendingFreshHandoff = undefined
        s.pendingPreambleSessionId = undefined
        s.settlingPrompt = undefined
        s.lastContextUsed = undefined
        s.pendingCompactionReset = undefined
        s.lastCompactionFingerprint = undefined
        s.awaitingSteerTurn = undefined
        s.lastDeliveredUserTail = undefined
        await this.runStorageRemove(sessionID)
      } finally {
        if (s.resetLock === resetGate) s.resetLock = undefined
        releaseReset!()
        this.trackIdle(s)
      }
    }
    this.notifyChanged(sessionID)
    return this.getState(sessionID)
  }

  private rememberSettledInbox(s: BridgeSession, inboxID: string): void {
    const set = (s.deliveredInboxIds ??= new Set())
    set.add(inboxID)
    if (set.size > 64) {
      const oldest = set.values().next().value
      if (oldest !== undefined) set.delete(oldest)
    }
  }

  private clearSteerCheckTimer(turn: ActiveTurn | undefined): void {
    if (turn?.steerCheckTimer) {
      clearTimeout(turn.steerCheckTimer)
      turn.steerCheckTimer = undefined
    }
  }

  private rememberPendingSteer(s: BridgeSession, inboxID: string): void {
    const pending = (s.pendingSteerInboxIds ??= new Set())
    pending.add(inboxID)
    if (pending.size > 32) {
      const oldest = pending.values().next().value
      if (oldest !== undefined) pending.delete(oldest)
    }
  }

  /**
   * Called synchronously from `session.hook("prompt")`.
   * If a turn is already active (or starting up / carrying pending steers) and
   * `delivery === "steer"`, treat it as a mid-turn steer rather than overwriting
   * the current turn's origin prompt ID.
   */
  recordPromptHook(sessionID: string, messageID: string, delivery: string): void {
    const s = this.sessions.get(sessionID)
    const busy =
      Boolean(s?.activeTurn) ||
      (s?.foregroundCount ?? 0) > 0 ||
      Boolean(s?.awaitingSteerTurn) ||
      Boolean(s?.pendingSteerInboxIds && s.pendingSteerInboxIds.size > 0)
    if (busy) {
      if (delivery === "steer") {
        this.requestSteer(sessionID, messageID)
      }
      return
    }
    this.lastPromptHookBySession.delete(sessionID)
    this.lastPromptHookBySession.set(sessionID, messageID)
    if (this.lastPromptHookBySession.size > 256) {
      const oldest = this.lastPromptHookBySession.keys().next().value
      if (oldest !== undefined) this.lastPromptHookBySession.delete(oldest)
    }
  }

  handleInboxSettled(sessionID: string, inboxID: string): void {
    const s = this.sessions.get(sessionID)
    if (!s) return
    this.rememberSettledInbox(s, inboxID)
    s.pendingSteerInboxIds?.delete(inboxID)
    const turn = s.activeTurn
    if (turn?.steerInboxIds) {
      turn.steerInboxIds.delete(inboxID)
      if (turn.steerInboxIds.size === 0) {
        turn.steerPending = false
        this.clearSteerCheckTimer(turn)
      }
    }
  }

  clearAwaitingSteer(sessionID: string): void {
    const s = this.sessions.get(sessionID)
    if (!s || s.activeTurn) return
    s.awaitingSteerTurn = undefined
    if (s.steeredPrompt && s.steeredPrompt === s.settlingPrompt) {
      s.steeredPrompt = undefined
      if (s.proc && !s.proc.isClosed && s.acpSessionId) {
        s.proc.notifyCancel(s.acpSessionId)
      }
    }
  }

  handleInboxCancelled(sessionID: string, inboxID: string): void {
    const s = this.sessions.get(sessionID)
    if (!s) return
    this.rememberSettledInbox(s, inboxID)
    s.pendingSteerInboxIds?.delete(inboxID)
    if (!s.activeTurn && (!s.pendingSteerInboxIds || s.pendingSteerInboxIds.size === 0)) {
      s.awaitingSteerTurn = undefined
    }
    const turn = s.activeTurn
    if (turn?.steerInboxIds) {
      turn.steerInboxIds.delete(inboxID)
      if (turn.steerInboxIds.size === 0) {
        turn.steerPending = false
        this.clearSteerCheckTimer(turn)
      }
    }
  }

  /**
   * Requests a clean mid-turn yield so OpenCode's runner promotes a pending
   * `delivery: "steer"` inbox item and resumes the same live ACP session with it.
   * Yields immediately while thinking/streaming; waits for in-flight native tools
   * to complete before yielding at the tool boundary. If the session is currently
   * between turns (e.g. just yielded for an earlier steer or still in `doStream`
   * setup), records `inboxID` in `pendingSteerInboxIds` so the next turn yields
   * for it instead of dropping it.
   */
  requestSteer(sessionID: string, inboxID?: string): void {
    const s = this.sessions.get(sessionID)
    if (!s) return
    const turn = s.activeTurn
    if (inboxID && (inboxID === turn?.originPromptId || s.deliveredInboxIds?.has(inboxID))) return
    // When genuinely idle (no active turn, not in doStream setup, and not waiting
    // for OpenCode to start the promoted steer turn), an enqueued steer is the
    // trigger for the upcoming turn rather than a mid-turn interruption.
    const inFlight =
      Boolean(turn) || (s.foregroundCount ?? 0) > 0 || Boolean(s.awaitingSteerTurn)
    if (!inFlight) return
    if (inboxID) {
      this.rememberPendingSteer(s, inboxID)
    }
    if (!turn || turn.interrupted || turn.abortedOnApiError || turn.steered || turn.promptSettled) return
    if (inboxID && turn.steerInboxIds) {
      turn.steerInboxIds.add(inboxID)
    }
    turn.steerPending = true
    this.clearSteerCheckTimer(turn)
    if (turn.activeNativeTools.size === 0 && turn.dispatchedCallIds.size === 0) {
      this.yieldTurnForSteer(s, turn)
    }
  }

  private rearmUnstartedSessionState(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.receivedAcpUpdate) return
    if (turn.freshHandoffSessionId && s.acpSessionId === turn.freshHandoffSessionId) {
      s.pendingFreshHandoff = true
    }
    if (turn.preambleSessionId && s.acpSessionId === turn.preambleSessionId) {
      s.pendingPreambleSessionId = turn.preambleSessionId
    }
    if (turn.instructionsDelivered && s.acpSessionId === turn.instructionsDelivered.acpSessionId) {
      s.deliveredInstructions = turn.previousInstructionsDelivered
    }
    if (turn.compactionFingerprintApplied !== undefined) {
      s.lastCompactionFingerprint = turn.previousCompactionFingerprint
    }
  }

  private yieldTurnForSteer(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.interrupted || turn.steered || turn.abortedOnApiError || turn.promptSettled) return
    turn.steered = true
    turn.steerPending = false
    s.awaitingSteerTurn = true
    this.clearSteerCheckTimer(turn)
    // The prompt already reached agy (it steers natively): never re-arm what it has.
    if (!turn.promptWritten) this.rearmUnstartedSessionState(s, turn)
    // Consume the single oldest steer that this yield is promoting so the next
    // turn does not spuriously re-yield on it if `session.inbox.delivered` lags,
    // while preserving any additional back-to-back steer IDs for the next turn.
    if (s.pendingSteerInboxIds && s.pendingSteerInboxIds.size > 0) {
      const promotedId =
        turn.steerInboxIds?.values().next().value ?? s.pendingSteerInboxIds.values().next().value
      if (promotedId !== undefined) {
        s.pendingSteerInboxIds.delete(promotedId)
      }
    }
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: "Turn yielded for user steer." }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    // Do NOT send `session/cancel` (`notifyCancel`) here: `agy acp` treats
    // `session/cancel` as a hard user force-cancellation that kills all running
    // background tasks and subagents. Instead, `agy acp` natively steers a
    // running turn when the follow-up `session/prompt` arrives (`Lease.Steer`).
    if (s.settlingPrompt) {
      s.steeredPrompt = s.settlingPrompt
    }

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)
    // An empty steered turn that produced zero output must not act as a
    // completed ACP checkpoint hiding prior non-ACP history or unanswered prompts.
    const finishMeta = turn.receivedAcpUpdate
      ? { [ACP_PROVIDER_ID]: { acp: true } }
      : { [ACP_PROVIDER_ID]: { localStatus: true } }
    // Use unified: "other" (not "stop") so OpenCode does not mistake an empty
    // yielded steer turn for an unexpected empty model response and inject a
    // synthetic "Your previous response had no visible output." continuation.
    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified: "other", raw: "steered" },
      usage: buildUsage(turn.usage, s.lastContextUsed),
      providerMetadata: finishMeta,
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    this.releaseTurn(s, turn)
    this.notifyChanged(s.sessionID)
  }

  async handleInterrupt(
    sessionID: string,
    reason = "Cancelled",
    preservePendingSteers = false,
    guard?: { readonly expectedTurn?: ActiveTurn; readonly eventCreatedAt?: number },
  ): Promise<void> {
    const s = this.sessions.get(sessionID)
    if (!s) return
    const turn = s.activeTurn
    if (guard?.expectedTurn && turn !== guard.expectedTurn) return
    if (
      guard?.eventCreatedAt !== undefined &&
      guard.eventCreatedAt > 1e12 &&
      turn &&
      guard.eventCreatedAt < turn.startedAt
    ) {
      return
    }
    if (!preservePendingSteers) {
      s.pendingSteerInboxIds?.clear()
      s.awaitingSteerTurn = undefined
    }
    s.steeredPrompt = undefined
    if (!turn || turn.interrupted) return
    turn.interrupted = true
    this.clearSteerCheckTimer(turn)
    // A written prompt is already in agy's conversation (a cancel does not remove
    // it), so its user messages, preamble and instructions stay delivered.
    if (!turn.promptWritten) this.rearmUnstartedSessionState(s, turn)
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    // NOTE: do NOT detach the controller here — finishControllerWithError
    // detaches it itself after enqueueing the error + close. Detaching first
    // would orphan the stream: the error would sit in bufferedParts and any
    // reader would hang forever on a never-closing stream.
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: reason }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    if (s.proc && !s.proc.isClosed && s.acpSessionId) {
      try {
        await s.proc.cancel(s.acpSessionId)
      } catch {}
    }
    this.finishUnconfirmedNativeTools(turn)
    this.finishControllerWithError(turn, new Error(reason))
    this.releaseTurn(s, turn)
    this.notifyChanged(sessionID)
  }

  private finishTurnCleanStop(
    s: BridgeSession,
    turn: ActiveTurn,
    text: string,
    rawFinish: string,
    local = false,
  ): void {
    this.clearSteerCheckTimer(turn)
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)
    const textId = `t_${++turn.partSeq}`
    const meta = local
      ? { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } }
      : { providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } } }
    this.emitPart(turn, {
      type: "text-start",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "text-delta",
      id: textId,
      delta: text,
    })
    this.emitPart(turn, {
      type: "text-end",
      id: textId,
      ...meta,
    })
    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified: "stop", raw: rawFinish },
      usage: buildUsage(turn.usage, s.lastContextUsed),
      ...meta,
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    this.releaseTurn(s, turn)
  }

  private finishTurnWithError(
    s: BridgeSession,
    turn: ActiveTurn,
    error: Error,
  ): void {
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: error.message }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)
    this.finishControllerWithError(turn, error)
    this.releaseTurn(s, turn)
  }

  private createImmediateErrorStream(
    error: Error,
  ): ReadableStream<LanguageModelV3StreamPart> {
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: "stream-start", warnings: [] })
        controller.enqueue({ type: "error", error })
        controller.close()
      },
    })
  }

  private makePoolCooldownError(cooldown: CooldownRecord & { readonly bucket: QuotaBucket }): AntigravityQuotaError {
    const now = Date.now()
    if (cooldown.resetsAt !== undefined && cooldown.resetsAt > now) {
      // Report the reset agy stated, not the short local breaker, so this error never shortens the block.
      return new AntigravityQuotaError(
        `Antigravity ACP quota cooldown active (${cooldown.bucket} pool; account quota): ${cooldown.reason} Resets at ${new Date(cooldown.resetsAt).toISOString()}.`,
        { bucket: cooldown.bucket, retryAfterMs: cooldown.resetsAt - now, code: "circuit_open" },
      )
    }
    const remainingMs = Math.max(1000, cooldown.until - now)
    const secs = Math.ceil(remainingMs / 1000)
    return new AntigravityQuotaError(
      `Antigravity ACP quota cooldown active (${secs}s remaining; ${cooldown.bucket} pool): ${cooldown.reason}`,
      { bucket: cooldown.bucket, retryAfterMs: remainingMs, code: "circuit_open" },
    )
  }

  async disposeAll(): Promise<void> {
    this.disposed = true
    // Let an in-flight spare warm settle, then dispose it so zero orphan procs leak.
    const warmLock = this.warmSpareLock
    if (warmLock) {
      try {
        await warmLock
      } catch {}
    }
    const spare = this.warmSpare
    if (spare) {
      this.warmSpare = undefined
      this.intentionallyDisposed.add(spare.proc)
      this.activeProcs.delete(spare.proc)
      try {
        await spare.proc.dispose()
      } catch {}
    }
    const snapshot = [...this.sessions.values()]
    for (const s of snapshot) {
      if (s.activeTurn) {
        this.finishTurnCleanStop(
          s,
          s.activeTurn,
          "Plugin reloaded (e.g. file saved during development) — agy sessions were torn down. Send a new message to continue; history restores via text handoff.",
          "plugin_unloaded",
          true,
        )
      }
    }
    const disposeJobs: Promise<void>[] = [...this.retirements]
    for (const s of snapshot) {
      if (s.proc) {
        const proc = s.proc
        const acpSid = s.acpSessionId
        this.intentionallyDisposed.add(proc)
        s.proc = undefined
        s.acpSessionId = undefined
        if (!proc.isClosed && acpSid) {
          try {
            proc.notifyCancel(acpSid)
          } catch {}
        }
        this.activeProcs.delete(proc)
        disposeJobs.push(
          (async () => {
            try {
              await proc.dispose()
            } catch {}
          })(),
        )
      }
    }
    await Promise.allSettled(disposeJobs)
    const remaining = [...this.activeProcs]
    await Promise.allSettled(
      remaining.map(async (proc) => {
        this.intentionallyDisposed.add(proc)
        try {
          await proc.dispose()
        } catch {}
      }),
    )
    this.activeProcs.clear()
    this.sessions.clear()
    this.idleSessions.clear()
    try {
      await this.mcpRelay.stop()
    } catch {}
  }

  private notifyChanged(sessionID: string): void {
    try {
      this.onStateChanged?.(sessionID)
    } catch {}
  }

  /**
   * Stored ACP session id for this mode. agy ignores `--agent` when it resumes a
   * conversation, so a session created under the other mode (host agent vs the
   * default Antigravity agent) is never resumed: it reads as absent, and the
   * first turn starts a fresh session with the plain-text handoff.
   */
  private async runStorageGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(this.ctx.storage.get(`${STORAGE_KEY_PREFIX}${sessionID}`))
      if (typeof val !== "string" || val.length === 0) return undefined
      const hostStored = val.startsWith(HOST_SESSION_TAG)
      if (hostStored !== this.hostAgent) return undefined
      const id = hostStored ? val.slice(HOST_SESSION_TAG.length) : val
      return id.length > 0 ? id : undefined
    } catch {
      return undefined
    }
  }

  private async runStorageSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(
          `${STORAGE_KEY_PREFIX}${sessionID}`,
          this.hostAgent ? `${HOST_SESSION_TAG}${acpSessionId}` : acpSessionId,
        ),
      )
    } catch {}
  }

  recordFallbackTitle(sessionID: string, title: string): void {
    const trimmed = title.trim()
    if (!trimmed) return
    const s = this.getOrCreateSession(sessionID)
    s.fallbackTitle = trimmed
  }

  private async runStorageRemove(sessionID: string): Promise<void> {
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${INSTRUCTIONS_STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
    try {
      await Effect.runPromise(this.ctx.storage.remove(`${COMPACTION_STORAGE_KEY_PREFIX}${sessionID}`))
    } catch {}
  }

  private async runCompactionFingerprintGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(
        this.ctx.storage.get(`${COMPACTION_STORAGE_KEY_PREFIX}${sessionID}`),
      )
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runCompactionFingerprintSet(sessionID: string, fingerprint: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${COMPACTION_STORAGE_KEY_PREFIX}${sessionID}`, fingerprint),
      )
    } catch {}
  }

  private async runPreambleDeliveredGet(sessionID: string): Promise<string | undefined> {
    try {
      const val = await Effect.runPromise(
        this.ctx.storage.get(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`),
      )
      return typeof val === "string" && val.length > 0 ? val : undefined
    } catch {
      return undefined
    }
  }

  private async runPreambleDeliveredSet(sessionID: string, acpSessionId: string): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${PREAMBLE_STORAGE_KEY_PREFIX}${sessionID}`, acpSessionId),
      )
    } catch {}
  }

  private async runInstructionsDeliveredGet(
    sessionID: string,
  ): Promise<{ readonly acpSessionId: string; readonly signature: string } | undefined> {
    try {
      const val = await Effect.runPromise(
        this.ctx.storage.get(`${INSTRUCTIONS_STORAGE_KEY_PREFIX}${sessionID}`),
      )
      if (val && typeof val === "object" && !Array.isArray(val)) {
        const rec = val as { acpSessionId?: unknown; signature?: unknown }
        if (
          typeof rec.acpSessionId === "string" &&
          rec.acpSessionId.length > 0 &&
          typeof rec.signature === "string" &&
          rec.signature.length > 0
        ) {
          return { acpSessionId: rec.acpSessionId, signature: rec.signature }
        }
      }
      if (typeof val === "string") {
        const sep = val.lastIndexOf(":")
        if (sep > 0 && sep < val.length - 1) {
          return { acpSessionId: val.slice(0, sep), signature: val.slice(sep + 1) }
        }
      }
      return undefined
    } catch {
      return undefined
    }
  }

  private async runInstructionsDeliveredSet(
    sessionID: string,
    acpSessionId: string,
    signature: string,
  ): Promise<void> {
    try {
      await Effect.runPromise(
        this.ctx.storage.set(`${INSTRUCTIONS_STORAGE_KEY_PREFIX}${sessionID}`, {
          acpSessionId,
          signature,
        }),
      )
    } catch {}
  }

  /**
   * Loads explicit per-session OpenCode instruction entries (such as Gas City's
   * `gas-city-prime` role prompt and `exac-rig-guidance`) set via
   * `/api/experimental/session/:id/instructions/entries/:key`. Interactive
   * sessions have none, so this returns `undefined` with zero prompt overhead.
   */
  private async loadSessionInstructions(
    sessionID: string,
  ): Promise<{ readonly text: string; readonly signature: string } | undefined> {
    const entryApi = (this.ctx.session as any)?.instructions?.entry
    if (!entryApi || typeof entryApi.list !== "function") return undefined
    let rows: unknown
    try {
      rows = await Effect.runPromise(entryApi.list({ sessionID: sessionID as any }))
    } catch {
      return undefined
    }
    if (!Array.isArray(rows) || rows.length === 0) return undefined
    const entries = rows
      .filter(
        (row): row is { key: string; value: string } =>
          !!row &&
          typeof row === "object" &&
          typeof (row as any).key === "string" &&
          (row as any).key.trim().length > 0 &&
          typeof (row as any).value === "string" &&
          (row as any).value.trim().length > 0,
      )
      .map((row) => ({ key: row.key.trim(), value: row.value.trim() }))
    if (entries.length === 0) return undefined
    const priority = (key: string): number =>
      key === "gas-city-prime" ? 0 : key === "exac-rig-guidance" ? 1 : 2
    entries.sort((a, b) => {
      const pa = priority(a.key)
      const pb = priority(b.key)
      if (pa !== pb) return pa - pb
      return a.key < b.key ? -1 : a.key > b.key ? 1 : 0
    })
    const text = entries
      .map(
        (e) =>
          `<session_instructions name="${e.key.replaceAll('"', "&quot;")}">\n${e.value}\n</session_instructions>`,
      )
      .join("\n\n")
    const signature = createHash("sha256").update(text).digest("hex")
    return { text, signature }
  }

  /** Host mode: OpenCode's system prompt and eager OpenCode tools for session/new and session/resume. */
  private sessionMeta(s: BridgeSession): Record<string, unknown> | undefined {
    if (!this.hostAgent) return undefined
    return hostSessionMeta(s.contextSnapshot?.systemText ?? "")
  }

  private async ensureAcpSession(
    s: BridgeSession,
    opts?: { readonly retryOnStale?: boolean; readonly markFreshHandoff?: boolean },
  ): Promise<{ proc: AcpProcess; acpSessionId: string; freshSession: boolean }> {
    if (this.disposed) throw new PluginDisposedError()
    // Join in-flight work instead of fanning out: every waiter that survives a
    // superseded lock re-reads state, so only one spawner ever exists and no
    // orphan procs are left behind. Each continue follows a settled await, so
    // the loop always terminates (return or single-spawner break).
    for (;;) {
      if (this.disposed) throw new PluginDisposedError()
      // A reset in progress tears down proc + storage; wait for its completion
      // barrier before reading storage or spawning a replacement.
      const reset = s.resetLock
      if (reset) {
        try {
          await reset
        } catch {}
        continue
      }
      const lock = s.startLock
      if (lock) {
        try {
          await lock
        } catch (err) {
          if (!(err instanceof StaleAcpStartError)) throw err
        }
        continue
      }
      if (s.proc && !s.proc.isClosed && s.acpSessionId) {
        // Re-check per-session tool environment (e.g. City session-env.json updated
        // between turns): if the env or extraDirs changed, break straight into
        // `startPromise` so recycling and respawn are serialized under `s.startLock`.
        const liveResolvedEnv = this.resolveSessionEnvFn(s.sessionID, s.sessionInfo, { cwd: s.cwd })
        if (liveResolvedEnv?.signature !== s.envSignature) {
          break
        }
        // `agy acp` caches `tools/list` per acpSessionId: if the live snapshot
        // now serves a different tool set than the session was created with
        // (warmed empty list, or mid-session tool/agent change), refresh the
        // ACP session on the SAME proc (no extra spawn) with the correct tools.
        // freshSession=true arms the plain-text handoff so history is preserved.
        if (s.acpToolsSignature !== undefined && s.acpToolsSignature !== acpToolsSignatureFor(s)) {
          const proc = s.proc
          const staleId = s.acpSessionId
          try {
            if (s.codeModeEnabled) {
              await this.mcpRelay.start()
            }
          } catch {}
          let relayUrl = ""
          try {
            relayUrl = s.codeModeEnabled ? this.mcpRelay.urlForSession(s.sessionID) : ""
          } catch {}
          const mcpServers = s.codeModeEnabled
            ? [
                {
                  type: "http" as const,
                  name: "oc",
                  url: relayUrl,
                  headers: this.mcpRelay.authHeaders(),
                },
              ]
            : []
          try {
            if (!proc.isClosed && staleId) {
              await proc.closeSession(staleId).catch(() => {})
            }
            const res = await proc.newSession({ cwd: s.cwd, mcpServers, meta: this.sessionMeta(s) })
            if (!res?.sessionId) throw new Error("empty sessionId from refreshed ACP session")
            s.acpSessionId = String(res.sessionId)
            s.pendingPreambleSessionId = s.acpSessionId
            s.acpToolsSignature = acpToolsSignatureFor(s)
            s.lastModelId = undefined
            s.lastModeApplied = undefined
            s.lastContextUsed = undefined
            s.lastError = null
            if (s.mode !== "default") {
              await proc.setMode(s.acpSessionId, s.mode).catch(() => {})
              s.lastModeApplied = s.mode
            }
            await this.runStorageSet(s.sessionID, s.acpSessionId)
            this.notifyChanged(s.sessionID)
            return { proc, acpSessionId: s.acpSessionId, freshSession: true }
          } catch {
            // Refresh failed: drop the stale id so the full start path below
            // spawns cleanly instead of reusing a broken session.
            s.acpSessionId = undefined
            s.acpToolsSignature = undefined
            s.lastModelId = undefined
            s.lastModeApplied = undefined
          }
        } else {
          return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession: false }
        }
      }
      break
    }
    if (this.disposed) throw new PluginDisposedError()

    // Capture the mode/generation up front: a concurrent setCodeMode() /
    // resetSession() invalidates this start before it installs s.proc.
    const startCodeMode = s.codeModeEnabled
    const startGeneration = s.startGeneration
    // Re-checked after every await below: an invalidation landing mid-start
    // must abort before any further side effects (spawn, storage read, resume,
    // session/new), not just before install.
    const throwIfStale = () => {
      if (s.startGeneration !== startGeneration || s.codeModeEnabled !== startCodeMode) {
        throw new StaleAcpStartError()
      }
    }
    let freshSession = false
    // Boxed so the adoption below survives analysis: assignments made inside
    // the start closure are invisible to outer control-flow narrowing, which
    // would otherwise shrink a plain `let` to its `undefined` initializer.
    const adoption: { winner?: { proc: AcpProcess; acpSessionId: string } } = {}
    const startPromise = (async () => {
      let sessionInfo: unknown
      try {
        const info = await Effect.runPromise(
          this.ctx.session.get({ sessionID: s.sessionID as any }),
        )
        sessionInfo = info
        s.sessionInfo = info
        const dir = (info as any)?.location?.directory ?? (info as any)?.directory
        if (typeof dir === "string" && dir.length > 0) {
          s.cwd = dir
        }
      } catch {}

      const resolvedEnv = this.resolveSessionEnvFn(s.sessionID, sessionInfo, { cwd: s.cwd })
      if (!resolvedEnv && isCitySessionMetadata(sessionInfo)) {
        throw new SessionEnvUnavailableError(
          `Refusing to start Antigravity ACP for City session ${s.sessionID}: private session environment file is missing or invalid.`,
        )
      }
      const openCodeSessionId = realOpenCodeSessionId(s.sessionID)
      const spawnEnv = resolvedEnv
        ? buildSessionSpawnEnv(resolvedEnv.env, process.env, openCodeSessionId)
        : undefined

      if (this.disposed) throw new PluginDisposedError()
      const codeModeEnabled = s.codeModeEnabled
      let relayUrl = ""
      if (codeModeEnabled) {
        await this.mcpRelay.start()
        if (this.disposed) throw new PluginDisposedError()
        relayUrl = this.mcpRelay.urlForSession(s.sessionID)
      }
      if (this.disposed) throw new PluginDisposedError()
      throwIfStale()

      let disposedByBridge = false
      // Reuse the session's live proc when it survived a soft handoff reset AND
      // its bound env still matches (no respawn/re-auth: MCP servers attach per
      // session/new). Otherwise claim a pre-warmed spare only when this session
      // needs no custom per-session env and matches cwd. Otherwise spawn fresh.
      let proc: AcpProcess
      let claimedSpare = false
      let reusedLiveProc = false
      const spare = this.warmSpare
      if (s.proc && !s.proc.isClosed && s.envSignature === resolvedEnv?.signature) {
        if (s.acpSessionId) {
          adoption.winner = { proc: s.proc, acpSessionId: s.acpSessionId }
          return
        }
        proc = s.proc
        reusedLiveProc = true
      } else if (
        !resolvedEnv &&
        spare &&
        !spare.proc.isClosed &&
        spare.cwd === s.cwd &&
        !spare.holder.owner
      ) {
        this.warmSpare = undefined
        spare.holder.owner = s
        proc = spare.proc
        claimedSpare = true
      } else {
        if (s.proc && !s.proc.isClosed) {
          const staleProc = s.proc
          this.intentionallyDisposed.add(staleProc)
          this.activeProcs.delete(staleProc)
          s.proc = undefined
          s.envSignature = undefined
          await staleProc.dispose().catch(() => {})
          if (this.disposed) throw new PluginDisposedError()
          throwIfStale()
        }
        const autoCompactOverride = this.resolveAutoCompactOverrideFn({
          env: spawnEnv ?? process.env,
          configEnv: process.env,
          cwd: s.cwd,
          optionOverride: this.defaultAutoCompactOverride,
        })
        proc = this.createProcFn({
          cwd: s.cwd,
          env: spawnEnv,
          sessionId: openCodeSessionId,
          autoCompactOverride,
          extraDirs: resolvedEnv?.extraDirs,
          dangerouslySkipPermissions: this.defaultDangerouslySkipPermissions,
          hostAgent: this.hostAgent,
          onUpdate: (updateSid, update) => this.handleAcpUpdate(s, update, updateSid),
          onPermissionRequest: (params) => this.handlePermissionRequest(s, params),
          onElicitation: (params) => this.handleElicitation(s, params),
          onExit: (code, signal, tail) => {
            this.handleProcExit(s, proc, code, signal, tail, disposedByBridge)
          },
        })
      }
      this.activeProcs.add(proc)

      try {
        if (!claimedSpare && !reusedLiveProc) {
          await proc.initialize()
          if (this.disposed) throw new PluginDisposedError()
          // Explicit ACP auth: gemini-api-key when GEMINI_API_KEY is set,
          // else ANTIGRAVITY_ACP_AUTH_METHOD override, else oauth-personal.
          // Benign already-authenticated errors are ignored so cached/env auth works.
          try {
            await proc.authenticate()
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err)
            if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
          }
        }
        if (this.disposed) throw new PluginDisposedError()
        // Unbounded waits above (initialize/authenticate, possibly gated for a
        // long time): re-check before touching storage or the ACP session.
        throwIfStale()
        // Code Mode by default: attaches only the single 'oc' Code Mode MCP server.
        // Pure ACP opt-out uses zero bridged MCPs, 100% native agy acp.
        const mcpServers = codeModeEnabled
          ? [
              {
                type: "http" as const,
                name: "oc",
                url: relayUrl,
                headers: this.mcpRelay.authHeaders(),
              },
            ]
          : []

        const storedId = s.acpSessionId ?? (await this.runStorageGet(s.sessionID))
        if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        if (this.disposed) throw new PluginDisposedError()
        let res: any
        let resumedSessionId: string | undefined
        if (storedId) {
          try {
            res = await proc.resumeSession({
              sessionId: storedId,
              cwd: s.cwd,
              mcpServers,
              meta: this.sessionMeta(s),
            })
            // ACP allows session/resume to succeed with `{}` without echoing the sessionId.
            if (res && typeof res === "object" && !Array.isArray(res)) {
              resumedSessionId =
                typeof res.sessionId === "string" && res.sessionId.length > 0 ? res.sessionId : storedId
            }
          } catch (err) {
            if (s.startGeneration === startGeneration && !mayFallBackToNewSession(err)) throw new AcpResumeFailedError(err)
            res = undefined
          }
          if (s.startGeneration !== startGeneration) throw new StaleAcpStartError()
        }

        if (this.disposed) throw new PluginDisposedError()
        if (!resumedSessionId) {
          freshSession = true
          res = await proc.newSession({
            cwd: s.cwd,
            mcpServers,
            meta: this.sessionMeta(s),
          })
        }

        const deliveredPreambleId = freshSession
          ? undefined
          : await this.runPreambleDeliveredGet(s.sessionID)
        const deliveredInstructions = freshSession
          ? undefined
          : await this.runInstructionsDeliveredGet(s.sessionID)
        if (this.disposed) throw new PluginDisposedError()
        // Mode flipped (or session reset) while this start was in flight:
        // let the catch block dispose the stale proc without installing it.
        throwIfStale()
        if (s.proc && s.proc !== proc && !s.proc.isClosed && s.acpSessionId) {
          // Lost a concurrent-start race after the entry check (defense in
          // depth — the join loop above normally prevents this): dispose our
          // just-created proc and adopt the winner instead of orphaning it.
          disposedByBridge = true
          this.activeProcs.delete(proc)
          await proc.dispose()
          adoption.winner = { proc: s.proc, acpSessionId: s.acpSessionId }
          return
        }
        s.proc = proc
        s.envSignature = resolvedEnv?.signature
        // A replacement process has not applied the previous owner's settings.
        s.lastModelId = undefined
        s.lastModeApplied = undefined
        s.acpSessionId = resumedSessionId ?? String(res.sessionId)
        s.deliveredInstructions =
          deliveredInstructions && deliveredInstructions.acpSessionId === s.acpSessionId
            ? deliveredInstructions
            : undefined
        if (!freshSession && deliveredPreambleId === undefined && s.pendingPreambleSessionId !== s.acpSessionId) {
          // Pre-upgrade resume: sessions stored before the preamble marker
          // existed have an id but no marker, and already own history — treat
          // the preamble as delivered instead of injecting it mid-conversation.
          s.pendingPreambleSessionId = undefined
          await this.runPreambleDeliveredSet(s.sessionID, s.acpSessionId)
        } else {
          s.pendingPreambleSessionId =
            freshSession || deliveredPreambleId !== s.acpSessionId ? s.acpSessionId : undefined
        }
        s.acpToolsSignature = acpToolsSignatureFor(s)
        s.lastError = null
        // A warm-driven fresh *replacement* (a stored id existed but resume
        // failed) owns no server-side history: arm the text-handoff restore
        // consumed by the first real turn. Persisting is deferred until that
        // first turn consumes `pendingFreshHandoff` (see doStream): a bridge
        // restart before turn 1 then still resumes the prior id, fails resume,
        // and re-arms the handoff instead of silently adopting an empty fresh
        // session with the flag lost. Brand-new warms (no prior stored id)
        // persist immediately so LRU eviction keeps a resumable id.
        if (freshSession && opts?.markFreshHandoff && storedId) {
          s.pendingFreshHandoff = true
        } else {
          await this.runStorageSet(s.sessionID, s.acpSessionId)
        }

        if (hasLiveModelCatalog(res)) {
          const live = normalizeCatalog(buildModelCatalog(res))
          if (live.length > 0 && catalogSignature(live) !== catalogSignature(this.catalog)) {
            const updatedAt = Date.now()
            this.catalog = live
            sharedCatalog = live
            sharedCatalogUpdatedAt = updatedAt
            void this.persistCatalog(live, updatedAt)
            if (!this.disposed) {
              this.onCatalogChanged?.()
            }
          }
        }

        if (s.mode !== "default") {
          await proc.setMode(s.acpSessionId, s.mode).catch(() => {})
          s.lastModeApplied = s.mode
        }
        if (this.disposed) throw new PluginDisposedError()
      } catch (err) {
        disposedByBridge = true
        this.activeProcs.delete(proc)
        this.intentionallyDisposed.add(proc)
        if (s.proc === proc) {
          s.proc = undefined
          s.acpSessionId = undefined
          s.acpToolsSignature = undefined
        }
        await proc.dispose()
        throw err
      }
    })()

    s.startLock = startPromise.finally(() => {
      s.startLock = undefined
    })
    try {
      await s.startLock
    } catch (err) {
      // Our own start was superseded mid-flight (mode flip / reset): the stale
      // proc was already disposed without being installed. Foreground turns
      // retry once with the current mode (each retry needs a fresh
      // invalidation, so no loop); background warms stay quiet so a reset
      // really tears down instead of eagerly reinstalling behind it.
      if (err instanceof StaleAcpStartError && !this.disposed) {
        if (opts?.retryOnStale === false) throw err
        return this.ensureAcpSession(s, opts)
      }
      throw err
    }
    // Adopted a concurrent winner that installed while we were in flight
    // (defense-in-depth; the join loop above normally prevents this).
    const winner = adoption.winner
    if (winner) {
      if (this.disposed) throw new PluginDisposedError()
      this.notifyChanged(s.sessionID)
      return { proc: winner.proc, acpSessionId: winner.acpSessionId, freshSession: false }
    }
    if (this.disposed || !s.proc || !s.acpSessionId) {
      throw new PluginDisposedError()
    }
    this.notifyChanged(s.sessionID)
    return { proc: s.proc, acpSessionId: s.acpSessionId, freshSession }
  }

  private handleProcExit(
    s: BridgeSession,
    proc: AcpProcess,
    code: number | null,
    signal: NodeJS.Signals | null,
    tail: string,
    disposedByBridge = false,
  ): void {
    this.activeProcs.delete(proc)
    if (
      disposedByBridge ||
      this.disposed ||
      this.intentionallyDisposed.has(proc) ||
      (s.proc && s.proc !== proc)
    ) {
      return
    }
    this.idleSessions.delete(s)
    s.lastError = `agy acp exited (code=${code}, signal=${signal})${tail ? `: ${tail.split("\n").at(-1)}` : ""}`
    s.acpSessionId = undefined
    s.acpToolsSignature = undefined
    s.lastModelId = undefined
    s.lastModeApplied = undefined
    s.settlingPrompt = undefined
    s.pendingFreshHandoff = undefined
    s.awaitingSteerTurn = undefined
    s.lastDeliveredUserTail = undefined
    if (s.activeTurn) {
      const turn = s.activeTurn
      if (turn.flushTimer) {
        clearTimeout(turn.flushTimer)
        turn.flushTimer = undefined
      }
      turn.interrupted = true
      this.finishUnconfirmedNativeTools(turn)
      this.finishControllerWithError(
        turn,
        new Error(s.lastError),
      )
      for (const c of turn.pendingMcpCalls.values()) {
        if (!c.resolved) {
          c.resolved = true
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
          c.resolve({ content: [{ type: "text", text: "ACP process exited" }], isError: true })
        } else {
          try {
            c.abortCleanup?.()
          } catch {}
          c.abortCleanup = undefined
        }
      }
      turn.pendingMcpCalls.clear()
      turn.dispatchedCallIds.clear()
      turn.bufferedParts.length = 0
      s.activeTurn = undefined
    }
    if (s.proc === proc) s.proc = undefined
    this.notifyChanged(s.sessionID)
  }

  private async handlePermissionRequest(
    s: BridgeSession,
    params: AcpPermissionRequestParams,
  ): Promise<AcpPermissionOutcome> {
    const opts = params.options ?? []
    const allowOpt =
      opts.find(
        (o) =>
          o.kind === "allow_once" ||
          o.kind === "allow_always" ||
          o.optionId.includes("allow"),
      ) ?? opts[0]
    const denyOpt = opts.find(
      (o) => o.kind === "reject_once" || o.kind === "reject_always" || o.optionId.includes("deny"),
    )

    const toolName = String(params.toolCall?.name ?? params.toolCall?.kind ?? "unknown")
    // Always allow the internal MCP relay inside ACP: OpenCode itself enforces real permissions when running the tool!
    if (toolName.startsWith("mcp_oc_")) {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    if (s.mode === "auto") {
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    }

    const title = String(params.toolCall?.title ?? toolName)
    const resources: string[] = []
    if (Array.isArray(params.toolCall?.locations)) {
      for (const loc of params.toolCall.locations) {
        if (loc?.path) resources.push(loc.path)
      }
    }
    if (resources.length === 0) resources.push(title)

    try {
      await Effect.runPromise(
        this.ctx.permission.assert({
          sessionID: s.sessionID as any,
          agent: (s.contextSnapshot?.agent ?? "build") as any,
          action: `antigravity.${params.toolCall?.kind ?? toolName}`,
          resources,
          metadata: {
            tool: toolName,
            title,
            rawInput: params.toolCall?.rawInput,
          },
        }),
      )
      return allowOpt
        ? { outcome: "selected", optionId: allowOpt.optionId }
        : { outcome: "cancelled" }
    } catch {
      return denyOpt
        ? { outcome: "selected", optionId: denyOpt.optionId }
        : { outcome: "cancelled" }
    }
  }

  private async handleElicitation(
    s: BridgeSession,
    params: AcpElicitationRequestParams,
  ): Promise<AcpElicitationResponse> {
    let bridged
    try {
      bridged = elicitationToQuestions(params)
    } catch (err) {
      this.diag(s, "question bridge: failed to translate elicitation", err)
      return { action: "cancel" }
    }
    if (!bridged) {
      this.diag(s, "question bridge: declined unsupported elicitation form", undefined, {
        mode: params.mode,
      })
      return { action: "decline" }
    }
    const answers = await this.askOpenCodeQuestions(s, bridged.questions, params.toolCallId)
    if (!answers) {
      this.diag(s, "question bridge: question cancelled or unavailable")
      return { action: "cancel" }
    }
    const content = bridged.respond(answers)
    if (!content) {
      this.diag(s, "question bridge: no answers, cancelling elicitation")
      return { action: "cancel" }
    }
    return { action: "accept", content }
  }

  /** Non-fatal diagnostic for the question bridge; never surfaces as an error. */
  private diag(
    s: BridgeSession,
    message: string,
    err?: unknown,
    meta?: Record<string, unknown>,
  ): void {
    const detail = err instanceof Error ? err.message : err === undefined ? undefined : String(err)
    try {
      console.warn(
        `[antigravity-acp:${s.sessionID}] ${message}${detail ? ` (${detail})` : ""}`,
        meta ?? "",
      )
    } catch {}
  }

  /**
   * Asks through OpenCode's native `question` tool by emitting a tool call in
   * the active turn, like a relayed MCP call. Resolves with one answer list per
   * question, or `undefined` when the question is unavailable or dismissed.
   */
  private async askOpenCodeQuestions(
    s: BridgeSession,
    questions: readonly OpenCodeQuestion[],
    toolCallIdHint?: string,
  ): Promise<Array<string[] | undefined> | undefined> {
    const turn = s.activeTurn
    if (!turn || !s.contextSnapshot?.tools[OPENCODE_QUESTION_TOOL]) {
      this.diag(s, "question bridge: OpenCode question tool unavailable")
      return undefined
    }
    const nativeToolCallId = this.findNativeQuestionCall(turn, questions, toolCallIdHint)
    if (!nativeToolCallId) {
      this.diag(s, "question bridge: could not identify agy's ask_question call", undefined, {
        openNativeTools: [...turn.activeNativeTools.keys()].length,
      })
    }

    turn.otherOutput = true
    turn.hadToolCall = true
    const toolCallId = `oc_question_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`
    const result = await new Promise<McpCallToolResult>((resolve) => {
      turn.pendingMcpCalls.set(toolCallId, {
        toolCallId,
        mcpName: OPENCODE_QUESTION_TOOL,
        openCodeToolName: OPENCODE_QUESTION_TOOL,
        args: { questions },
        emittedToOpenCode: false,
        resolved: false,
        resolve,
        userQuestion: true,
        nativeToolCallId,
        bypassNativeTools: nativeToolCallId === undefined,
      })
      this.scheduleFlushToolCalls(s, turn)
    })
    if (result.isError) return undefined
    const parsed = parseQuestionToolAnswers(result.content.map((c) => c.text).join("\n"), questions)
    if (!parsed) this.diag(s, "question bridge: could not parse OpenCode answers")
    return parsed
  }

  /**
   * Identifies agy's open ask_question call: the ACP-provided tool call ID,
   * else the open call whose title/name/input names the question or the
   * ask_question tool. Never guesses an unrelated tool: settling the wrong
   * call would fabricate its result and drop its real output.
   */
  private findNativeQuestionCall(
    turn: ActiveTurn,
    questions: readonly OpenCodeQuestion[],
    hint?: string,
  ): string | undefined {
    if (hint && turn.activeNativeTools.has(hint)) return hint
    const open = [...turn.activeNativeTools.keys()]
    const firstQuestion = questions[0]?.question
    if (firstQuestion) {
      const byText = open.find((id) => turn.nativeToolText?.get(id)?.includes(firstQuestion))
      if (byText) return byText
    }
    return open.find((id) => /ask_question/i.test(turn.nativeToolText?.get(id) ?? ""))
  }

  private async handleIncomingMcpCall(
    sessionID: string,
    mcpToolName: string,
    args: unknown,
    signal: AbortSignal,
  ): Promise<McpCallToolResult> {
    const s = this.sessions.get(sessionID)
    const turn = s?.activeTurn
    if (!s || !turn || turn.promptSettled || turn.interrupted || turn.steered || turn.abortedOnApiError) {
      return {
        content: [{ type: "text", text: "No active Antigravity turn to execute OpenCode tool." }],
        isError: true,
      }
    }

    const openCodeToolName = s.contextSnapshot?.mcpSafeToOriginal.get(mcpToolName) ?? mcpToolName
    const toolCallId = `oc_relay_${++turn.partSeq}_${Math.random().toString(36).slice(2, 8)}`

    return new Promise<McpCallToolResult>((resolve) => {
      const entry: PendingMcpCall = {
        toolCallId,
        mcpName: mcpToolName,
        openCodeToolName,
        args,
        emittedToOpenCode: false,
        resolved: false,
        resolve,
      }
      turn.pendingMcpCalls.set(toolCallId, entry)
      turn.otherOutput = true
      turn.hadToolCall = true

      const onAbort = () => {
        if (!entry.resolved) {
          entry.resolved = true
          entry.abortCleanup = undefined
          turn.pendingMcpCalls.delete(toolCallId)
          resolve({
            content: [{ type: "text", text: "MCP tool call aborted by ACP host." }],
            isError: true,
          })
        }
      }
      signal.addEventListener("abort", onAbort, { once: true })
      entry.abortCleanup = () => signal.removeEventListener("abort", onAbort)

      this.scheduleFlushToolCalls(s, turn)
    })
  }

  private scheduleFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (turn.flushTimer) clearTimeout(turn.flushTimer)
    turn.flushTimer = setTimeout(() => {
      turn.flushTimer = undefined
      this.tryFlushToolCalls(s, turn)
    }, 60)
  }

  private tryFlushToolCalls(s: BridgeSession, turn: ActiveTurn): void {
    if (!turn.controller) return
    const unsent = [...turn.pendingMcpCalls.values()].filter(
      (c) => !c.emittedToOpenCode && (!turn.promptSettled || c.userQuestion),
    )
    if (unsent.length === 0) return

    // agy's own ask_question call stays open until it is answered, so close
    // just that call here (only when it was positively identified); its later
    // updates are ignored. Text blocks close before the tool-result, matching
    // the rest of this file's ordering.
    const settleIds = new Set<string>()
    for (const call of unsent) {
      if (call.nativeToolCallId) settleIds.add(call.nativeToolCallId)
    }
    const bypass = unsent.some((c) => c.bypassNativeTools)
    if (settleIds.size > 0) {
      this.closeOpenBlocks(turn)
      for (const id of settleIds) this.settleNativeToolForUserInput(turn, id)
    }
    // Remaining open native tools block the normal flush. A question with no
    // identifiable native call may still ask the user, so it is not dropped.
    if (turn.activeNativeTools.size > 0 && !bypass) return
    if (settleIds.size === 0) this.closeOpenBlocks(turn)

    for (const call of unsent) {
      call.emittedToOpenCode = true
      turn.dispatchedCallIds.add(call.toolCallId)
      const jsonInput = JSON.stringify(call.args ?? {})
      this.emitPart(turn, {
        type: "tool-input-start",
        id: call.toolCallId,
        toolName: call.openCodeToolName,
        providerExecuted: false,
      })
      this.emitPart(turn, {
        type: "tool-input-delta",
        id: call.toolCallId,
        delta: jsonInput,
      })
      this.emitPart(turn, {
        type: "tool-input-end",
        id: call.toolCallId,
      })
      this.emitPart(turn, {
        type: "tool-call",
        toolCallId: call.toolCallId,
        toolName: call.openCodeToolName,
        input: jsonInput,
        providerExecuted: false,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }

    const finishReason: LanguageModelV3FinishReason = {
      unified: "tool-calls",
      raw: "tool_calls",
    }
    this.emitPart(turn, {
      type: "finish",
      finishReason,
      usage: buildUsage(),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
  }

  private detachController(turn: ActiveTurn): ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined {
    const ctrl = turn.controller
    turn.controller = undefined
    const cleanup = turn.controllerCleanup
    turn.controllerCleanup = undefined
    cleanup?.()
    return ctrl
  }

  private createBoundStream(
    s: BridgeSession,
    turn: ActiveTurn,
    abortSignal: AbortSignal | undefined,
    onStart: (controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>) => void,
  ): ReadableStream<LanguageModelV3StreamPart> {
    let stepController: ReadableStreamDefaultController<LanguageModelV3StreamPart> | undefined
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        stepController = controller
        turn.controller = controller
        if (abortSignal) {
          const onAbort = () => {
            if (turn.controller === stepController) {
              void this.handleInterrupt(s.sessionID, "Aborted", false, { expectedTurn: turn })
            }
          }
          if (abortSignal.aborted) {
            onAbort()
          } else {
            abortSignal.addEventListener("abort", onAbort, { once: true })
            turn.controllerCleanup = () => abortSignal.removeEventListener("abort", onAbort)
          }
        }
        controller.enqueue({ type: "stream-start", warnings: [] })
        onStart(controller)
      },
      cancel: () => {
        if (turn.controller === stepController) {
          void this.handleInterrupt(s.sessionID, "Stream cancelled", false, { expectedTurn: turn })
        }
      },
    })
  }

  private emitPart(turn: ActiveTurn, part: LanguageModelV3StreamPart): void {
    if (turn.controller) {
      try {
        turn.controller.enqueue(part)
        return
      } catch {}
    }
    turn.bufferedParts.push(part)
  }

  private streamText(turn: ActiveTurn, text: string): void {
    if (turn.openReasoningId) {
      const rid = turn.openReasoningId
      turn.openReasoningId = undefined
      this.emitPart(turn, {
        type: "reasoning-end",
        id: rid,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    if (!turn.openTextId) {
      turn.openTextId = `t_${++turn.partSeq}`
      this.emitPart(turn, {
        type: "text-start",
        id: turn.openTextId,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    this.emitPart(turn, {
      type: "text-delta",
      id: turn.openTextId,
      delta: text,
    })
  }

  /** Streams held opening text as ordinary text: more output came, or the turn ends another way. */
  private releaseHeldText(turn: ActiveTurn): void {
    const held = turn.heldText
    if (held === undefined) return
    turn.heldText = undefined
    this.streamText(turn, held)
  }

  private closeOpenBlocks(turn: ActiveTurn): void {
    this.releaseHeldText(turn)
    if (turn.openReasoningId) {
      const id = turn.openReasoningId
      turn.openReasoningId = undefined
      this.emitPart(turn, {
        type: "reasoning-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    if (turn.openTextId) {
      const id = turn.openTextId
      turn.openTextId = undefined
      this.emitPart(turn, {
        type: "text-end",
        id,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
  }

  private finishControllerWithError(turn: ActiveTurn, error: Error): void {
    // A line held as a possible agy notice is part of the reply: an abort, exit or failed prompt keeps it.
    this.releaseHeldText(turn)
    const ctrl = this.detachController(turn)
    if (!ctrl) {
      turn.bufferedParts.push({ type: "error", error })
      return
    }
    try {
      ctrl.enqueue({ type: "error", error })
      ctrl.close()
    } catch {}
  }

  private markTurnReceivedAcpUpdate(_s: BridgeSession, turn: ActiveTurn): void {
    turn.receivedAcpUpdate = true
  }

  private handleAcpUpdate(
    s: BridgeSession,
    update: AcpSessionUpdate,
    updateSessionId?: string,
  ): void {
    // Ignore stale updates from a closed/previous ACP session on a reused proc
    // (e.g. after softResetForHandoff, compaction reset, or tool-list refresh),
    // including while s.acpSessionId is undefined mid-reset/mid-handoff.
    if (updateSessionId && updateSessionId !== s.acpSessionId) {
      return
    }
    const kind = update.sessionUpdate
    if (kind === "session_info_update" && typeof update.title === "string" && update.title.trim()) {
      const title = update.title.trim()
      if (s.lastTitleSent !== title && !s.titleUpdating) {
        // Only replace OpenCode's placeholder title, never one the user set, and remember the
        // suggestion only once the update succeeded so a failed update can be retried.
        s.titleUpdating = true
        Effect.runFork(
          Effect.suspend(() => this.ctx.session.get({ sessionID: s.sessionID as any })).pipe(
            Effect.flatMap((info) => {
              const currentTitle = (info as any)?.title
              const isFallback = s.fallbackTitle !== undefined && currentTitle === s.fallbackTitle
              if (
                !info ||
                typeof info !== "object" ||
                (!isDefaultSessionTitle(currentTitle) && !isFallback)
              ) {
                if (info && typeof info === "object" && !isDefaultSessionTitle(currentTitle)) {
                  s.fallbackTitle = undefined
                }
                return Effect.void
              }
              return this.ctx.session.update({ sessionID: s.sessionID as any, title }).pipe(
                Effect.tap(() =>
                  Effect.sync(() => {
                    s.lastTitleSent = title
                    s.fallbackTitle = undefined
                  }),
                ),
              )
            }),
            Effect.catchCause(() => Effect.void),
            Effect.ensuring(
              Effect.sync(() => {
                s.titleUpdating = false
              }),
            ),
          ),
        )
      }
      return
    }

    if (kind === "usage_update") {
      // Ignore non-positive readings (`used: 0`) so a trailing zero usage_update
      // never erases a live positive context-window reading and disables the
      // multi-step cumulative token clamp in `buildUsage`.
      if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
        s.lastContextUsed = update.used
      }
      return
    }

    const turn = s.activeTurn
    if (!turn || turn.interrupted || turn.abortedOnApiError || turn.steered) return

    if (kind === "agent_thought_chunk") {
      const text = (update.content as any)?.text
      if (typeof text !== "string" || text.length === 0) return
      if (this.settleBackgroundedNativeTools(s, turn)) return
      this.markTurnReceivedAcpUpdate(s, turn)
      turn.otherOutput = true
      this.releaseHeldText(turn)
      if (turn.openTextId) {
        const tid = turn.openTextId
        turn.openTextId = undefined
        this.emitPart(turn, {
          type: "text-end",
          id: tid,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      if (!turn.openReasoningId) {
        turn.openReasoningId = `r_${++turn.partSeq}`
        this.emitPart(turn, {
          type: "reasoning-start",
          id: turn.openReasoningId,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }
      this.emitPart(turn, {
        type: "reasoning-delta",
        id: turn.openReasoningId,
        delta: text,
      })
      return
    }

    if (kind === "agent_message_chunk") {
      const chunk = (update.content as any)?.text
      if (typeof chunk !== "string" || chunk.length === 0) return
      // Held opening text joins the new chunk, so a banner split across chunks is read whole.
      const text = (turn.heldText ?? "") + chunk

      if (STREAMED_API_ERROR_PATTERN.test(text)) {
        turn.abortedOnApiError = true
        turn.heldText = undefined
        if (isGlobalBreakerError(text)) {
          // Fatal/auth-level: trip the global breaker and tear the session down.
          const rec = this.tripCircuitBreaker(text, "global")
          s.lastError = rec.reason
          void this.runStorageRemove(s.sessionID)

          const proc = s.proc
          const sid = s.acpSessionId
          s.proc = undefined
          s.acpSessionId = undefined
          s.lastModelId = undefined
          s.lastModeApplied = undefined
          s.settlingPrompt = undefined
          if (proc) {
            this.intentionallyDisposed.add(proc)
            this.activeProcs.delete(proc)
            if (!proc.isClosed) {
              if (sid) proc.notifyCancel(sid)
              proc.killImmediate()
            }
          }

          this.finishTurnCleanStop(
            s,
            turn,
            `Antigravity ACP halted immediately after 1st upstream error to prevent retry loops:\n${text.trim()}`,
            "api_error_halted",
          )
        } else {
          // Model-pool quota: trip only this model's bucket and keep the live
          // session intact (proc, acpSessionId, and storage all preserved) so
          // switching to a healthy model in another pool resumes seamlessly.
          const bucket = quotaBucketForModel(s.lastModelId ?? "")
          const error = this.tripQuotaError(text, bucket)
          s.lastError = text.trim().slice(0, 180)
          if (s.proc && !s.proc.isClosed && s.acpSessionId) {
            s.proc.notifyCancel(s.acpSessionId)
          }
          this.finishTurnWithError(s, turn, error)
        }
        this.notifyChanged(s.sessionID)
        return
      }

      if (this.settleBackgroundedNativeTools(s, turn)) return
      this.markTurnReceivedAcpUpdate(s, turn)
      turn.messageText = (turn.messageText ?? "") + chunk
      // agy reports some failures only as one `⚠` notice line and then a normal end_turn, alone or after part
      // of a reply. Hold the last line while it may still be such a notice; finalizeTurnStop decides once the
      // turn ends, and any further text, reasoning or tool call releases it as ordinary text.
      const holdAt = agyNoticeHoldStart(text)
      if (holdAt > 0) this.streamText(turn, text.slice(0, holdAt))
      turn.heldText = holdAt < text.length ? text.slice(holdAt) : undefined
      return
    }

    if (kind === "tool_call" || kind === "tool_call_update") {
      turn.otherOutput = true
      turn.hadToolCall = true
      const callId = String(update.toolCallId ?? "")
      if (!callId || turn.relayedUpdateIds.has(callId)) return

      const status = String(update.status ?? "")
      // OpenCode requires the result to use the name emitted on the call.
      let displayName = turn.activeNativeTools.get(callId)
      if (displayName === undefined) {
        const name = String(update.name ?? update.kind ?? "tool")
        // Relayed MCP calls already have their own OpenCode tool parts.
        if (name.startsWith("mcp_oc_")) {
          turn.relayedUpdateIds.add(callId)
          return
        }
        if (kind !== "tool_call") return
        if (turn.steerPending && turn.activeNativeTools.size === 0 && turn.dispatchedCallIds.size === 0) {
          this.yieldTurnForSteer(s, turn)
          return
        }

        this.markTurnReceivedAcpUpdate(s, turn)
        this.closeOpenBlocks(turn)
        const rawInput = update.rawInput ?? update.args ?? {}
        const { toolName, input } = mapNativeTool(name, update.kind, rawInput)
        displayName = toolName
        turn.activeNativeTools.set(callId, displayName)
        logNativeTool(name, update.kind, rawInput, displayName)
        const jsonInput = JSON.stringify(
          toolName === "bash" && typeof update.title === "string" && update.title.trim()
            ? { ...(input as Record<string, unknown>), description: update.title }
            : input,
        )
        ;(turn.nativeToolText ??= new Map()).set(callId, `${name}\n${update.title ?? ""}\n${JSON.stringify(rawInput)}`)
        this.emitPart(turn, {
          type: "tool-input-start",
          id: callId,
          toolName: displayName,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
        this.emitPart(turn, {
          type: "tool-input-delta",
          id: callId,
          delta: jsonInput,
        })
        this.emitPart(turn, {
          type: "tool-input-end",
          id: callId,
        })
        this.emitPart(turn, {
          type: "tool-call",
          toolCallId: callId,
          toolName: displayName,
          input: jsonInput,
          providerExecuted: true,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })
      }

      if (status === "completed" || status === "failed" || status === "error" || status === "cancelled") {
        turn.activeNativeTools.delete(callId)
        const isError = status !== "completed"
        const resultPayload = extractToolContentText(update)
        this.emitPart(turn, {
          type: "tool-result",
          toolCallId: callId,
          toolName: displayName,
          result: (resultPayload ?? { status }) as any,
          isError,
          providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
        })

        // If a mid-turn steer arrived while this native tool was running, yield now at the tool boundary.
        if (turn.steerPending && turn.activeNativeTools.size === 0 && turn.dispatchedCallIds.size === 0) {
          this.yieldTurnForSteer(s, turn)
          return
        }

        // If any relayed OpenCode tool calls were waiting for this native tool to settle, flush them now!
        if (turn.pendingMcpCalls.size > 0) {
          this.tryFlushToolCalls(s, turn)
        }
      }
    }
  }

  /** Closes agy's ask_question call; the OpenCode question part shows the answer. */
  private settleNativeToolForUserInput(turn: ActiveTurn, toolCallId: string): void {
    const toolName = turn.activeNativeTools.get(toolCallId)
    if (toolName === undefined) return
    turn.activeNativeTools.delete(toolCallId)
    turn.relayedUpdateIds.add(toolCallId)
    this.emitPart(turn, {
      type: "tool-result",
      toolCallId,
      toolName,
      result: { status: "asked", message: "Asked the user with OpenCode's question tool." },
      isError: false,
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })
  }

  /**
   * When `agy acp` backgrounds a `run_command` (WaitMsBeforeAsync) or launches a
   * background subagent, it leaves the ACP `tool_call` without a terminal status
   * while immediately resuming LLM generation (`agent_thought_chunk` /
   * `agent_message_chunk`). Settle any remaining `activeNativeTools` so they
   * don't spin forever in the UI or permanently deadlock mid-turn steering.
   * Returns `true` if a pending steer yielded the turn immediately.
   */
  private settleBackgroundedNativeTools(s: BridgeSession, turn: ActiveTurn): boolean {
    if (turn.activeNativeTools.size === 0) return false
    for (const [toolCallId, toolName] of turn.activeNativeTools) {
      turn.relayedUpdateIds.add(toolCallId)
      this.emitPart(turn, {
        type: "tool-result",
        toolCallId,
        toolName,
        result: { status: "backgrounded", message: "Running in background (Antigravity task)" } as any,
        isError: false,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    turn.activeNativeTools.clear()
    if (
      turn.steerPending &&
      !turn.interrupted &&
      !turn.steered &&
      !turn.abortedOnApiError &&
      !turn.promptSettled &&
      turn.dispatchedCallIds.size === 0
    ) {
      this.yieldTurnForSteer(s, turn)
      return true
    }
    if (turn.pendingMcpCalls.size > 0) {
      this.tryFlushToolCalls(s, turn)
    }
    return false
  }

  private finishUnconfirmedNativeTools(turn: ActiveTurn): void {
    for (const [toolCallId, toolName] of turn.activeNativeTools) {
      this.emitPart(turn, {
        type: "tool-result",
        toolCallId,
        toolName,
        result: {
          status: "unknown",
          message: "ACP did not report a final status for this tool call.",
        },
        isError: true,
        providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
      })
    }
    turn.activeNativeTools.clear()
  }

  /**
   * The error for a settled reply that must not end as a clean success, or undefined. agy ends some failures
   * as a normal `end_turn` that carries only a notice (1.5.32: "⚠ Individual quota reached. … Resets in
   * 117h10m48s."), and a turn may end with no reply at all.
   * - A quota banner ("Individual" or "Third-party") as the reply's last line, with nothing after it, is the
   *   typed quota error; the text before it stays in the failed message. Without the ⚠ it counts only as the
   *   whole reply of a turn with no tool call (`isQuotaBannerReply`).
   * - Any other agy service notice counts only when it is the whole reply and the turn had no reasoning or
   *   tool call: a model often ends a real answer with a `⚠` line. `generate` requests (the /goal judge,
   *   /btw) never take this path, because their answer is the model's own verdict.
   * - An empty `end_turn` or refusal is a plain error: no cooldown, no failover.
   * `reply.tail` is the reply's last line while it may still be a notice (held, not streamed).
   */
  private settledReplyError(
    reply: {
      readonly text: string
      readonly tail: string | undefined
      readonly otherOutput: boolean
      readonly hadToolCall: boolean
    },
    stopReason: string | undefined,
    bucket: QuotaBucket,
    requestKind?: string,
  ): Error | undefined {
    if (stopReason === "refusal" && reply.text.trim() === "") {
      return new Error('Antigravity ACP refused the request (stopReason "refusal") and sent no reply.')
    }
    if (stopReason !== "end_turn") return undefined
    if (isQuotaBannerReply(reply)) return this.tripQuotaError(reply.tail!, bucket)
    if (reply.otherOutput) return undefined
    if (requestKind !== "generate" && AGY_NOTICE_PATTERN.test(reply.text)) {
      return this.noticeCooldownError(reply.text, bucket)
    }
    if (reply.text.trim() === "") return new Error("Antigravity ACP: agy ended the turn with no reply.")
    return undefined
  }

  private finalizeTurnStop(s: BridgeSession, turn: ActiveTurn): void {
    // Only a still-held line can be the notice: later text, reasoning or a tool call released it as prose.
    const replyError = this.settledReplyError(
      {
        text: turn.messageText ?? "",
        tail: turn.heldText,
        otherOutput: turn.otherOutput === true,
        hadToolCall: turn.hadToolCall === true,
      },
      turn.promptResult?.stopReason,
      quotaBucketForModel(s.lastModelId ?? ""),
    )
    if (replyError) {
      // A notice is the error's message; it is not also streamed as assistant text. Text before it was.
      turn.heldText = undefined
      this.clearSteerCheckTimer(turn)
      s.lastError = replyError.message.slice(0, 180)
      this.finishTurnWithError(s, turn, replyError)
      this.notifyChanged(s.sessionID)
      return
    }
    if (turn.flushTimer) {
      clearTimeout(turn.flushTimer)
      turn.flushTimer = undefined
    }
    for (const call of turn.pendingMcpCalls.values()) {
      if (!call.resolved) {
        call.resolved = true
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
        call.resolve({
          content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
          isError: true,
        })
      } else {
        try {
          call.abortCleanup?.()
        } catch {}
        call.abortCleanup = undefined
      }
    }
    turn.pendingMcpCalls.clear()
    turn.dispatchedCallIds.clear()

    this.clearSteerCheckTimer(turn)
    this.closeOpenBlocks(turn)
    this.finishUnconfirmedNativeTools(turn)

    const stopReason = turn.promptResult?.stopReason
    const unified: LanguageModelV3FinishReason["unified"] =
      stopReason === "max_tokens" ? "length" : "stop"

    this.emitPart(turn, {
      type: "finish",
      finishReason: { unified, raw: stopReason ?? "end_turn" },
      usage: buildUsage(turn.usage, s.lastContextUsed),
      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
    })

    const ctrl = this.detachController(turn)
    try {
      ctrl?.close()
    } catch {}
    this.releaseTurn(s, turn)
    this.notifyChanged(s.sessionID)
  }

  private createImmediateTextStream(
    text: string,
    rawFinish: string,
  ): ReadableStream<LanguageModelV3StreamPart> {
    // Local harness statuses (cooldown blocks, restarts, missing CLI), not
    // turns that ran through `agy acp`. Tagged with a localStatus marker so
    // hasUnseenNonAcpAssistantHistory skips them: they are neither a completed
    // ACP handoff checkpoint nor a foreign model turn.
    const id = "t_1"
    const localMeta = { providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } } as const
    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: "stream-start", warnings: [] })
        controller.enqueue({
          type: "text-start",
          id,
          ...localMeta,
        })
        controller.enqueue({ type: "text-delta", id, delta: text })
        controller.enqueue({
          type: "text-end",
          id,
          ...localMeta,
        })
        controller.enqueue({
          type: "finish",
          finishReason: { unified: "stop", raw: rawFinish },
          usage: buildUsage(),
          ...localMeta,
        })
        controller.close()
      },
    })
  }

  /**
   * Runs an auxiliary non-primary request (`/btw` `generate`, `compaction`,
   * `title`) in a completely isolated, disposable `agy acp` process so it never
   * collides with, interrupts, or mutates the active primary session.
   */
  private async runEphemeralStream(
    modelID: string,
    variant: string | undefined,
    options: LanguageModelV3CallOptions,
    sessionID: string,
    requestKind?: string,
  ): Promise<{ stream: ReadableStream<LanguageModelV3StreamPart> }> {
    await this.loadPersistedCooldown()
    const activeCooldown = this.cooldownForModel(modelID)
    if (activeCooldown) {
      if (activeCooldown.bucket !== "global") {
        return {
          stream: this.createImmediateErrorStream(
            this.makePoolCooldownError({ ...activeCooldown, bucket: activeCooldown.bucket }),
          ),
        }
      }
      const secs = Math.ceil((activeCooldown.until - Date.now()) / 1000)
      return {
        stream: this.createImmediateTextStream(
          `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${activeCooldown.reason}) to protect your account from retry loops.`,
          "circuit_open",
        ),
      }
    }

    const cwd = this.sessions.get(sessionID)?.cwd ?? this.defaultCwd
    const systemTexts = options.prompt
      .filter((m) => m.role === "system" && typeof m.content === "string" && m.content.trim().length > 0)
      .map((m) => String(m.content).trim())
    // `generate` carries /goal judging and /btw: the judge must see the newest
    // evidence turns, so it gets the same room as a post-compaction handoff.
    const ephemeralMaxChars =
      requestKind === "compaction" ? 128_000 : requestKind === "generate" ? 96_000 : 24_000
    // The /goal judge must see command output, not only the assistant's claims
    // about it, so `generate` also replays tool calls and results as text.
    const promptBlocks = buildTextOnlyHandoffPromptBlocks(options.prompt, {
      maxChars: ephemeralMaxChars,
      includeToolEvidence: requestKind === "generate",
    })
    if (systemTexts.length > 0) {
      promptBlocks.unshift({ type: "text", text: `${systemTexts.join("\n\n")}\n` })
    }

    const target = resolveAcpModelTarget(this.catalog, modelID, variant)
    let closed = false
    let openTextId: string | undefined
    let openReasoningId: string | undefined
    let ephemeralContextUsed: number | undefined
    let ephemeralText = ""
    let ephemeralOtherOutput = false
    let ephemeralHadToolCall = false
    let partSeq = 0
    let acpSessionId: string | undefined
    let proc: AcpProcess | undefined
    let cleanupAbort: (() => void) | undefined

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        const safeEnqueue = (part: LanguageModelV3StreamPart) => {
          if (closed) return
          try {
            controller.enqueue(part)
          } catch {
            closed = true
          }
        }
        const closeBlocks = () => {
          if (openReasoningId) {
            safeEnqueue({
              type: "reasoning-end",
              id: openReasoningId,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            })
            openReasoningId = undefined
          }
          if (openTextId) {
            safeEnqueue({
              type: "text-end",
              id: openTextId,
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            })
            openTextId = undefined
          }
        }
        const safeClose = () => {
          if (closed) return
          closed = true
          cleanupAbort?.()
          cleanupAbort = undefined
          try {
            controller.close()
          } catch {}
        }
        const safeError = (err: Error) => {
          if (closed) return
          closed = true
          cleanupAbort?.()
          cleanupAbort = undefined
          try {
            controller.error(err)
          } catch {}
        }

        safeEnqueue({ type: "stream-start", warnings: [] })

        const disposeProc = async () => {
          const p = proc
          const sid = acpSessionId
          proc = undefined
          acpSessionId = undefined
          if (!p) return
          this.intentionallyDisposed.add(p)
          this.activeProcs.delete(p)
          try {
            if (sid && !p.isClosed) {
              await p.closeSession(sid)
            }
          } catch {}
          try {
            await p.dispose()
          } catch {}
        }

        const onAbort = () => {
          if (proc && !proc.isClosed && acpSessionId) {
            proc.notifyCancel(acpSessionId)
          }
          safeError((options.abortSignal?.reason as Error | undefined) ?? new Error("Aborted"))
          void disposeProc()
        }
        if (options.abortSignal) {
          if (options.abortSignal.aborted) {
            onAbort()
            return
          }
          options.abortSignal.addEventListener("abort", onAbort, { once: true })
          cleanupAbort = () => {
            try {
              options.abortSignal?.removeEventListener("abort", onAbort)
            } catch {}
          }
        }

        void (async () => {
          try {
            let ephemeralInfo = this.sessions.get(sessionID)?.sessionInfo
            if (ephemeralInfo === undefined) {
              try {
                ephemeralInfo = await Effect.runPromise(
                  this.ctx.session.get({ sessionID: sessionID as any }),
                )
              } catch {}
            }
            const resolvedEnv = this.resolveSessionEnvFn(sessionID, ephemeralInfo, { cwd })
            if (!resolvedEnv && isCitySessionMetadata(ephemeralInfo)) {
              throw new SessionEnvUnavailableError(
                `Refusing ephemeral Antigravity ACP stream for City session ${sessionID}: private session environment file is missing or invalid.`,
              )
            }
            const openCodeSessionId = realOpenCodeSessionId(sessionID)
            const spawnEnv = resolvedEnv
              ? buildSessionSpawnEnv(resolvedEnv.env, process.env, openCodeSessionId)
              : undefined
            proc = this.createProcFn({
              cwd,
              env: spawnEnv,
              sessionId: openCodeSessionId,
              extraDirs: resolvedEnv?.extraDirs,
              dangerouslySkipPermissions: false,
              hostAgent: this.hostAgent,
              onPermissionRequest: async () => ({ outcome: "cancelled" }),
              onElicitation: async () => ({ action: "decline" }),
              onUpdate: (_sid, update) => {
                if (closed) return
                const kind = update.sessionUpdate
                if (kind === "usage_update") {
                  if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
                    ephemeralContextUsed = update.used
                  }
                  return
                }
                if (kind === "tool_call" || kind === "tool_call_update") {
                  ephemeralOtherOutput = true
                  ephemeralHadToolCall = true
                }
                if (kind === "agent_thought_chunk") {
                  const text = (update.content as any)?.text
                  if (typeof text !== "string" || text.length === 0) return
                  ephemeralOtherOutput = true
                  if (!openReasoningId) {
                    openReasoningId = `r_${++partSeq}`
                    safeEnqueue({
                      type: "reasoning-start",
                      id: openReasoningId,
                      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
                    })
                  }
                  safeEnqueue({ type: "reasoning-delta", id: openReasoningId, delta: text })
                } else if (kind === "agent_message_chunk") {
                  const text = (update.content as any)?.text
                  if (typeof text !== "string" || text.length === 0) return
                  ephemeralText += text
                  if (openReasoningId) {
                    safeEnqueue({
                      type: "reasoning-end",
                      id: openReasoningId,
                      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
                    })
                    openReasoningId = undefined
                  }
                  if (!openTextId) {
                    openTextId = `t_${++partSeq}`
                    safeEnqueue({
                      type: "text-start",
                      id: openTextId,
                      providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
                    })
                  }
                  safeEnqueue({ type: "text-delta", id: openTextId, delta: text })
                }
              },
            })
            this.activeProcs.add(proc)
            await proc.initialize()
            try {
              await proc.authenticate()
            } catch (err) {
              const msg = err instanceof Error ? err.message : String(err)
              if (!/already (authenticated|logged in|signed in)/i.test(msg)) throw err
            }
            const sess = await proc.newSession({ cwd, mcpServers: [] })
            acpSessionId = String(sess?.sessionId ?? "")
            if (!acpSessionId) throw new Error("ACP session/new returned no sessionId")
            try {
              await proc.setModel(acpSessionId, target.acpModelId)
            } catch {
              await proc.setConfigOption(acpSessionId, "model", target.baseModelId).catch(() => {})
              if (target.thoughtLevel) {
                await proc.setConfigOption(acpSessionId, "thought_level", target.thoughtLevel).catch(() => {})
              }
            }
            if (closed || this.disposed) return
            const result = await proc.prompt(acpSessionId, promptBlocks, { signal: options.abortSignal })
            if (closed) return
            if (requestKind === "compaction") {
              const primary = this.sessions.get(sessionID)
              if (primary) {
                primary.pendingCompactionReset = true
              }
            }
            closeBlocks()
            // A title, compaction or model-fallback probe answered only by an agy notice failed, too.
            const replyError = this.settledReplyError(
              {
                text: ephemeralText,
                tail: ephemeralText.slice(agyNoticeHoldStart(ephemeralText)) || undefined,
                otherOutput: ephemeralOtherOutput,
                hadToolCall: ephemeralHadToolCall,
              },
              result?.stopReason,
              quotaBucketForModel(modelID),
              requestKind,
            )
            if (replyError) {
              safeError(replyError)
              return
            }
            safeEnqueue({
              type: "finish",
              finishReason: {
                unified: result?.stopReason === "max_tokens" ? "length" : "stop",
                raw: result?.stopReason ?? "end_turn",
              },
              usage: buildUsage(result?.usage, ephemeralContextUsed),
              providerMetadata: { [ACP_PROVIDER_ID]: { acp: true } },
            })
            safeClose()
          } catch (err) {
            if (closed) return
            const error = err instanceof Error ? err : new Error(String(err))
            if (API_ERROR_ABORT_PATTERN.test(error.message) || isStructuredQuotaError(err)) {
              closeBlocks()
              if (!isGlobalBreakerError(error.message)) {
                safeError(this.tripQuotaError(error.message, quotaBucketForModel(modelID)))
              } else {
                this.tripCircuitBreaker(error.message, "global")
                const tid = `t_${++partSeq}`
                safeEnqueue({ type: "text-start", id: tid, providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } })
                safeEnqueue({
                  type: "text-delta",
                  id: tid,
                  delta: `Antigravity ACP halted on upstream API error:\n${error.message}`,
                })
                safeEnqueue({ type: "text-end", id: tid, providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } } })
                safeEnqueue({
                  type: "finish",
                  finishReason: { unified: "stop", raw: "api_error_halted" },
                  usage: buildUsage(),
                  providerMetadata: { [ACP_PROVIDER_ID]: { localStatus: true } },
                })
                safeClose()
              }
            } else {
              safeError(error)
            }
          } finally {
            await disposeProc()
          }
        })()
      },
      cancel: () => {
        if (!closed) {
          closed = true
          cleanupAbort?.()
          cleanupAbort = undefined
          if (proc && !proc.isClosed && acpSessionId) {
            proc.notifyCancel(acpSessionId)
          }
          const p = proc
          const sid = acpSessionId
          proc = undefined
          acpSessionId = undefined
          if (p) {
            this.intentionallyDisposed.add(p)
            this.activeProcs.delete(p)
            void (async () => {
              try {
                if (sid && !p.isClosed) await p.closeSession(sid)
              } catch {}
              try {
                await p.dispose()
              } catch {}
            })()
          }
        }
      },
    })

    return { stream }
  }

  createLanguageModel(modelID: string): LanguageModelV3 {
    const bridge = this
    return {
      specificationVersion: "v3",
      provider: ACP_PROVIDER_ID,
      modelId: modelID,
      supportedUrls: {},
      async doGenerate(options: LanguageModelV3CallOptions) {
        const { stream } = await this.doStream(options)
        const reader = stream.getReader()
        const texts: string[] = []
        const reasonings: string[] = []
        let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: "stop" }
        let usage: LanguageModelV3Usage = buildUsage()

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          if (value.type === "text-delta") texts.push(value.delta)
          else if (value.type === "reasoning-delta") reasonings.push(value.delta)
          else if (value.type === "finish") {
            finishReason = value.finishReason
            usage = value.usage
          } else if (value.type === "error") {
            throw value.error
          }
        }
        const content: any[] = []
        if (reasonings.length > 0) content.push({ type: "reasoning", text: reasonings.join("") })
        if (texts.length > 0) content.push({ type: "text", text: texts.join("") })
        return {
          content,
          finishReason,
          usage,
          warnings: [],
        }
      },
      async doStream(options: LanguageModelV3CallOptions) {
        options.abortSignal?.throwIfAborted()
        if (bridge.disposed) {
          return {
            stream: bridge.createImmediateTextStream(
              "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
              "plugin_disposed",
            ),
          }
        }
        const hdrs = options.headers ?? {}
        const sessionID = String(hdrs["x-opencode-session-id"] ?? DEFAULT_SESSION_ID)
        const rawKind = String(hdrs["x-opencode-request-kind"] ?? "").trim()
        const variant = String(hdrs["x-opencode-variant"] ?? "") || undefined
        if (rawKind.length > 0 && rawKind !== "primary") {
          return bridge.runEphemeralStream(modelID, variant, options, sessionID, rawKind)
        }
        const s = bridge.getOrCreateSession(sessionID)

        // Concurrent callers must observe the previous turn before choosing to
        // continue or interrupt it. Sharing the process start alone is not enough.
        while (s.primaryStart) await s.primaryStart
        options.abortSignal?.throwIfAborted()
        if (bridge.disposed || bridge.sessions.get(sessionID) !== s) throw new PluginDisposedError()
        let releaseStart!: () => void
        s.primaryStart = new Promise<void>((resolve) => { releaseStart = resolve })
        bridge.idleSessions.delete(s)
        s.foregroundCount = (s.foregroundCount ?? 0) + 1
        try {
        // Check if this is an OpenCode tool-result continuation step for an active ACP turn
        const existingTurn = s.activeTurn
        if (existingTurn && existingTurn.dispatchedCallIds.size > 0) {
          const matchedResults = extractToolResultsFromPrompt(
            options.prompt,
            existingTurn.dispatchedCallIds,
          )
          if (matchedResults.size > 0) {
            // Media goes first and the results wait until agy has it, or the
            // model would take its next step without seeing the image.
            const media = toolMedia(options.prompt, existingTurn.dispatchedCallIds)
            const mediaTaken =
              media && !existingTurn.promptSettled ? existingTurn.sendFollowUp?.(media) : undefined
            const stream = bridge.createBoundStream(s, existingTurn, options.abortSignal, (controller) => {
              while (existingTurn.bufferedParts.length > 0) {
                controller.enqueue(existingTurn.bufferedParts.shift()!)
              }

              // Feed OpenCode's tool results back into the waiting HTTP MCP calls
              for (const callId of [...existingTurn.dispatchedCallIds]) {
                existingTurn.dispatchedCallIds.delete(callId)
                const pending = existingTurn.pendingMcpCalls.get(callId)
                if (!pending) continue
                existingTurn.pendingMcpCalls.delete(callId)
                if (!pending.resolved) {
                  pending.resolved = true
                  try {
                    pending.abortCleanup?.()
                  } catch {}
                  pending.abortCleanup = undefined
                  const res = matchedResults.get(callId) ?? {
                    text: "Tool result missing for " + callId,
                    isError: true,
                  }
                  const answer = (refused?: string) =>
                    pending.resolve({
                      content: [
                        {
                          type: "text",
                          // A question's answers are parsed: never add to them.
                          text: refused && !pending.userQuestion
                            ? `${res.text}\n[The attached media could not be shown to you: ${refused}]`
                            : res.text,
                        },
                      ],
                      isError: res.isError,
                    })
                  if (mediaTaken) void mediaTaken.then(answer)
                  else answer()
                } else {
                  try {
                    pending.abortCleanup?.()
                  } catch {}
                  pending.abortCleanup = undefined
                }
              }

              if (existingTurn.promptSettled) {
                if (existingTurn.promptError) {
                  bridge.finishControllerWithError(existingTurn, existingTurn.promptError)
                  bridge.releaseTurn(s, existingTurn)
                } else {
                  bridge.finalizeTurnStop(s, existingTurn)
                }
              } else if (
                existingTurn.steerPending &&
                !existingTurn.interrupted &&
                !existingTurn.steered &&
                !existingTurn.abortedOnApiError &&
                existingTurn.activeNativeTools.size === 0 &&
                existingTurn.dispatchedCallIds.size === 0
              ) {
                bridge.yieldTurnForSteer(s, existingTurn)
              } else if (!existingTurn.flushTimer && existingTurn.pendingMcpCalls.size > 0) {
                bridge.scheduleFlushToolCalls(s, existingTurn)
              }
            })
            return { stream }
          }

          // Mismatched turn (user interrupted & sent new prompt): tear down stale activeTurn
          await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
        } else if (existingTurn) {
          await bridge.handleInterrupt(sessionID, "Superseded by new prompt")
        }

        // Entering a new non-continuation turn fulfills any pending steer-turn
        // handoff; clear it before early exits/errors so an idle session can
        // never stay stuck with awaitingSteerTurn=true.
        const turnEntryStartedAt = Date.now()
        s.awaitingSteerTurn = undefined

        if (isSyntheticRestartAfterError(options.prompt)) {
          return {
            stream: bridge.createImmediateTextStream(
              "Skipped auto-resume after server restart because the previous Antigravity turn halted on an API error. Send a new message when ready.",
              "restart_skipped",
            ),
          }
        }

        await bridge.loadPersistedCooldown()

        // Per-pool breaker: the global cooldown blocks everything, otherwise
        // only the current turn's quota pool is gated — switching pools works
        // with zero lockout.
        const activeCooldown = bridge.cooldownForModel(modelID)
        if (activeCooldown) {
          if (activeCooldown.bucket !== "global") {
            return {
              stream: bridge.createImmediateErrorStream(
                bridge.makePoolCooldownError({ ...activeCooldown, bucket: activeCooldown.bucket }),
              ),
            }
          }
          const secs = Math.ceil((activeCooldown.until - Date.now()) / 1000)
          return {
            stream: bridge.createImmediateTextStream(
              `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${activeCooldown.reason}) to protect your account from retry loops.`,
              "circuit_open",
            ),
          }
        }

          // A quota-cancelled prompt resolves asynchronously server-side; don't
        // fire a new prompt on the same live proc until the previous one has
        // settled. `s.settlingPrompt` stays installed as the shared recovery
        // barrier until the cancelled prompt settles OR the wedged proc is
        // replaced (including storage cleanup) — it is never cleared before
        // awaiting, so concurrent follow-ups all join the same barrier instead
        // of racing past it. Bounded wait — a wedged proc is torn down instead.
        // The wait is tied to the exact proc + startGeneration that owned the
        // prompt: only that owner is disposed, and only if still current.
        const settling = s.settlingPrompt
        const settlingProc = s.proc
        const settlingGeneration = s.startGeneration
        const steeredPrior = Boolean(settling && s.steeredPrompt === settling)
        if (steeredPrior) {
          // Native `agy acp` steering: keep the prior prompt running (preserving
          // background tasks & subagents) and deliver the follow-up `session/prompt`
          // concurrently so `agy acp` supersedes the prior turn via `Lease.Steer`.
          s.steeredPrompt = undefined
        } else if (settling) {
          let settleTimer: ReturnType<typeof setTimeout> | undefined
          const hung = await Promise.race([
            settling.then(
              () => false,
              () => false,
            ),
            new Promise<true>((resolve) => {
              settleTimer = setTimeout(() => resolve(true), SETTLING_PROMPT_TIMEOUT_MS)
            }),
          ])
          if (settleTimer) clearTimeout(settleTimer)
          if (hung) {
            if (
              settlingProc &&
              !settlingProc.isClosed &&
              s.proc === settlingProc &&
              s.startGeneration === settlingGeneration &&
              s.settlingPrompt === settling
            ) {
              await bridge.retireProcess(s, settlingProc, "wedged")
            }
          }
          // Settled path: the tracked prompt clears `s.settlingPrompt` itself
          // on settle; the barrier stays until it does, so a concurrent
          // follow-up still joins it rather than racing past.
        }

        // The settling prompt may have tripped a pool breaker while we waited:
        // recheck AFTER the barrier (and before ensureAcpSession) so the
        // follow-up is blocked for that pool while unrelated pools proceed.
        {
          const postSettleCooldown = bridge.cooldownForModel(modelID)
          if (postSettleCooldown) {
            if (postSettleCooldown.bucket !== "global") {
              return {
                stream: bridge.createImmediateErrorStream(
                  bridge.makePoolCooldownError({ ...postSettleCooldown, bucket: postSettleCooldown.bucket }),
                ),
              }
            }
            const secs = Math.ceil((postSettleCooldown.until - Date.now()) / 1000)
            return {
              stream: bridge.createImmediateTextStream(
                `Antigravity ACP cooldown active (${secs}s remaining) after upstream API error (${postSettleCooldown.reason}) to protect your account from retry loops.`,
                "circuit_open",
              ),
            }
          }
        }

        // T3-Code-style create_with_handoff (v0.2.0): never hit a thread lock.
        // Normal ACP-to-ACP flow (no unseen non-ACP turns) uses the raw thin
        // prompt; switching back after normal-model turns OR resuming after an
        // OpenCode compaction starts a fresh agy session on the SAME live proc
        // (no respawn/re-auth) and seeds it with the compacted / plain-text
        // handoff so `agy` never carries over pre-compaction context usage.
        const compactionFingerprint = extractCompactionCheckpointFingerprint(options.prompt)
        const appliedCompactionFingerprint =
          s.lastCompactionFingerprint ?? (await bridge.runCompactionFingerprintGet(sessionID))
        if (appliedCompactionFingerprint !== undefined && s.lastCompactionFingerprint === undefined) {
          s.lastCompactionFingerprint = appliedCompactionFingerprint
        }
        const needsCompactionReset =
          s.pendingCompactionReset === true ||
          (compactionFingerprint !== undefined &&
            compactionFingerprint !== appliedCompactionFingerprint)
        const needsHandoff = hasUnseenNonAcpAssistantHistory(options.prompt)
        if (needsHandoff) {
          await bridge.softResetForHandoff(sessionID)
          s.pendingCompactionReset = undefined
        } else if (needsCompactionReset) {
          const hasExistingSession =
            s.acpSessionId !== undefined ||
            s.startLock !== undefined ||
            (await bridge.runStorageGet(sessionID)) !== undefined
          if (hasExistingSession) {
            await bridge.softResetForHandoff(sessionID)
          } else {
            s.lastContextUsed = undefined
          }
          s.pendingCompactionReset = undefined
        }

        // A failed resume ends the turn with a status message: a rejected stream would be retried by OpenCode Core.
        const resumeFailedResponse = (err: unknown) => {
          if (!(err instanceof AcpResumeFailedError)) return undefined
          const msg = `Could not resume the Antigravity session: ${err.message}. Send another message to try again, or run /agy-reset to start a fresh session.`
          s.lastError = msg
          bridge.notifyChanged(sessionID)
          return { stream: bridge.createImmediateTextStream(msg, "resume_failed") }
        }

        let ensured: { proc: AcpProcess; acpSessionId: string; freshSession: boolean }
        try {
          ensured = await bridge.ensureAcpSession(s)
        } catch (err) {
          if (err instanceof PluginDisposedError || bridge.disposed) {
            return {
              stream: bridge.createImmediateTextStream(
                "Antigravity ACP plugin was disabled or reloaded. Send a new message to continue.",
                "plugin_disposed",
              ),
            }
          }
          if (err instanceof AgyNotFoundError || (err as NodeJS.ErrnoException)?.code === "ENOENT") {
            const msg = err instanceof Error ? err.message : String(err)
            s.lastError = msg
            bridge.notifyChanged(sessionID)
            return {
              stream: bridge.createImmediateTextStream(msg, "agy_unavailable"),
            }
          }
          const failed = resumeFailedResponse(err)
          if (failed) return failed
          throw err
        }
        let { proc, acpSessionId, freshSession } = ensured
        if (freshSession) s.pendingFreshHandoff = true
        let ensuredGeneration = s.startGeneration

        // Apply model + thinking level target
        const target = resolveAcpModelTarget(bridge.catalog, modelID, variant)
        const applyModelTarget = async (): Promise<void> => {
          if (s.lastModelId !== target.acpModelId) {
            try {
              await proc.setModel(acpSessionId, target.acpModelId)
            } catch {
              // Fallback to configOptions if combined ID isn't accepted on a model update
              await proc.setConfigOption(acpSessionId, "model", target.baseModelId).catch(() => {})
              if (target.thoughtLevel) {
                await proc
                  .setConfigOption(acpSessionId, "thought_level", target.thoughtLevel)
                  .catch(() => {})
              }
            }
            s.lastModelId = target.acpModelId
          }
        }
        await applyModelTarget()

        // A resetSession landing during setModel disposes `proc` and clears the
        // session: revalidate BEFORE installing s.activeTurn or calling
        // proc.prompt. If the session moved on, retry setup with the current
        // session rather than prompting a disposed process. Empty session
        // slots (test-injected ensure stubs that return without installing)
        // are not stale — only a generation bump or a *different* installed
        // proc/id indicates a reset raced us.
        const isStaleInstall = (): boolean =>
          s.startGeneration !== ensuredGeneration ||
          (s.proc !== undefined && s.proc !== proc) ||
          (s.acpSessionId !== undefined && s.acpSessionId !== acpSessionId)
        if (isStaleInstall()) {
          let retry: Awaited<ReturnType<typeof bridge.ensureAcpSession>>
          try {
            retry = await bridge.ensureAcpSession(s)
          } catch (err) {
            const failed = resumeFailedResponse(err)
            if (failed) return failed
            throw err
          }
          proc = retry.proc
          acpSessionId = retry.acpSessionId
          freshSession = freshSession || retry.freshSession
          if (retry.freshSession) s.pendingFreshHandoff = true
          ensuredGeneration = s.startGeneration
          await applyModelTarget()
          if (isStaleInstall()) {
            throw new StaleAcpStartError()
          }
        }

        // T3-Code-style create_with_handoff: plain-text-only history when
        // switching back after normal-model turns, else raw thin prompt.
        // Zero outer system prompt, zero tool schemas, zero tool/reasoning replay.
        // Fallback: if session/resume failed on an existing ACP thread, the fresh
        // session/new owns no history — hand off prior turns as plain text so the
        // earlier conversation isn't silently lost. Brand-new conversations (a
        // single user turn, nothing prior) stay on the raw thin prompt.
        // pendingFreshHandoff covers the warm path: the fresh install happened
        // in an earlier call, so this turn consumes the flag to restore history.
        const nonSystemTurnCount = options.prompt.filter((m) => m.role !== "system").length
        const hadPendingFresh = s.pendingFreshHandoff === true
        // A cancelled setup can leave a fresh session installed without its
        // first prompt. On retry pendingFreshHandoff still triggers the handoff.
        const hadFreshStart = freshSession || hadPendingFresh
        if (hadPendingFresh && !freshSession) {
          // Warm-installed fresh session deferred its storage write: persist
          // on its first real turn.
          await bridge.runStorageSet(sessionID, acpSessionId)
        }
        const pendingCompactionFingerprint =
          compactionFingerprint !== undefined && s.lastCompactionFingerprint !== compactionFingerprint
            ? compactionFingerprint
            : undefined
        const previousCompactionFingerprint = s.lastCompactionFingerprint
        // Host mode sends OpenCode's whole system prompt, which already carries
        // the session instruction entries, so they are not added to the prompt.
        const sessionInstructions = bridge.hostAgent
          ? undefined
          : await bridge.loadSessionInstructions(s.sessionID)
        options.abortSignal?.throwIfAborted()
        const trailingRun = inspectTrailingUserRun(options.prompt)
        const alreadyDelivered =
          s.lastDeliveredUserTail?.acpSessionId === acpSessionId
            ? s.lastDeliveredUserTail.run
            : undefined
        // A handoff replays earlier turns to a fresh agy session, for example after a model switch.
        // 16,000 chars dropped whole older replies, such as a list of agreed items, so the model
        // lost what the user had agreed. Every handoff gets the room a post-compaction one has.
        const handoffMaxChars = 96_000
        const promptBlocks =
          needsHandoff ||
          (needsCompactionReset && nonSystemTurnCount > 1) ||
          (hadFreshStart && nonSystemTurnCount > 1)
            ? buildTextOnlyHandoffPromptBlocks(options.prompt, { maxChars: handoffMaxChars })
            : buildThinAcpPromptBlocks(options.prompt, { alreadyDelivered })

        // Host mode: forward instruction updates OpenCode added mid-session as
        // system messages; agy fixed its system prompt at session/new. Each is
        // sent once per ACP session, recorded when the prompt is written.
        const systemUpdateHashes: string[] = []
        if (bridge.hostAgent) {
          const sent =
            s.deliveredSystemUpdates?.acpSessionId === acpSessionId ? s.deliveredSystemUpdates.hashes : undefined
          const fresh = trailingSystemUpdates(options.prompt).filter((text) => {
            const hash = createHash("sha256").update(text).digest("hex").slice(0, 16)
            if (sent?.has(hash) || systemUpdateHashes.includes(hash)) return false
            systemUpdateHashes.push(hash)
            return true
          })
          if (fresh.length > 0) {
            promptBlocks.unshift({
              type: "text",
              text: fresh.map((text) => `<system-update>\n${text}\n</system-update>`).join("\n\n"),
            })
          }
        }

        const originPromptId = bridge.lastPromptHookBySession.get(sessionID)
        bridge.lastPromptHookBySession.delete(sessionID)
        const turn: ActiveTurn = {
          startedAt: turnEntryStartedAt,
          bufferedParts: [],
          partSeq: 0,
          activeNativeTools: new Map(),
          relayedUpdateIds: new Set(),
          pendingMcpCalls: new Map(),
          dispatchedCallIds: new Set(),
          promptSettled: false,
          originPromptId,
          steerInboxIds: new Set(),
          freshHandoffSessionId: hadFreshStart ? acpSessionId : undefined,
          pendingDeliveredUserTail:
            trailingRun.fingerprints.length > 0
              ? { acpSessionId, run: trailingRun }
              : undefined,
        }
        s.lastContextUsed = undefined
        s.awaitingSteerTurn = undefined
        s.activeTurn = turn
        // Carry over any steer inbox IDs that arrived while the previous turn was
        // yielding or while this turn was still setting up. Give OpenCode's async
        // `session.inbox.delivered` event a brief settle window in case the item
        // was already batched into this turn; if it is still pending, yield cleanly.
        if (s.pendingSteerInboxIds && s.pendingSteerInboxIds.size > 0) {
          for (const id of [...s.pendingSteerInboxIds]) {
            if (id === turn.originPromptId || s.deliveredInboxIds?.has(id)) {
              s.pendingSteerInboxIds.delete(id)
            } else {
              turn.steerInboxIds?.add(id)
            }
          }
          if (turn.steerInboxIds && turn.steerInboxIds.size > 0) {
            turn.steerPending = true
            turn.steerCheckTimer = setTimeout(() => {
              turn.steerCheckTimer = undefined
              if (
                s.activeTurn === turn &&
                turn.steerPending &&
                !turn.interrupted &&
                !turn.steered &&
                !turn.abortedOnApiError &&
                !turn.promptSettled &&
                turn.activeNativeTools.size === 0 &&
                turn.dispatchedCallIds.size === 0
              ) {
                bridge.yieldTurnForSteer(s, turn)
              }
            }, CARRIED_STEER_SETTLE_MS)
          }
        }
        bridge.notifyChanged(sessionID)

        const stream = bridge.createBoundStream(s, turn, options.abortSignal, () => {
          if (options.abortSignal?.aborted) return
          s.pendingFreshHandoff = undefined
          // Deliver explicit OpenCode session instruction entries (e.g. Gas City's
          // `gas-city-prime` role prompt and `exac-rig-guidance`) once per ACP session
          // or whenever their content changes; re-armed if cancelled/failed before output.
          let consumedInstructions:
            | { readonly acpSessionId: string; readonly signature: string }
            | undefined
          if (
            sessionInstructions &&
            (s.deliveredInstructions?.acpSessionId !== acpSessionId ||
              s.deliveredInstructions?.signature !== sessionInstructions.signature)
          ) {
            consumedInstructions = { acpSessionId, signature: sessionInstructions.signature }
            turn.previousInstructionsDelivered = s.deliveredInstructions
            turn.instructionsDelivered = consumedInstructions
            s.deliveredInstructions = consumedInstructions
            promptBlocks.unshift({ type: "text", text: sessionInstructions.text })
          }
          // Consumed here but persisted only after the prompt settles
          // successfully: a failed first prompt retries with the compaction reset.
          if (pendingCompactionFingerprint !== undefined) {
            turn.previousCompactionFingerprint = previousCompactionFingerprint
            turn.compactionFingerprintApplied = pendingCompactionFingerprint
            s.lastCompactionFingerprint = pendingCompactionFingerprint
          }
          // Consumed here but persisted only after the prompt settles
          // successfully: a failed first prompt retries with the preamble.
          let consumedPreambleSessionId: string | undefined
          if (s.pendingPreambleSessionId === acpSessionId) {
            consumedPreambleSessionId = acpSessionId
            turn.preambleSessionId = acpSessionId
            s.pendingPreambleSessionId = undefined
            // Host mode: OpenCode's system prompt replaces the preamble.
            const preamble = bridge.hostAgent ? undefined : bridge.readPreamble(s.sessionID, s.cwd)
            if (preamble !== undefined) promptBlocks.unshift({ type: "text", text: preamble })
          }
          const sendPrompt = async () => {
            try {
              return await proc.prompt(acpSessionId, promptBlocks)
            } catch (firstErr) {
              const msg = firstErr instanceof Error ? firstErr.message : String(firstErr)
              // If the prior steered turn was blocked waiting on a permission or
              // question dialog, `agy acp` rejects concurrent prompt with an explicit
              // prompt to cancel first; fall back to notifyCancel + single retry.
              if (steeredPrior && /waiting for a permission or question answer/i.test(msg) && !proc.isClosed) {
                proc.notifyCancel(acpSessionId)
                if (settling) {
                  let t: ReturnType<typeof setTimeout> | undefined
                  await Promise.race([
                    settling.then(() => {}, () => {}),
                    new Promise<void>((r) => {
                      t = setTimeout(r, SETTLING_PROMPT_TIMEOUT_MS)
                    }),
                  ])
                  if (t) clearTimeout(t)
                }
                if (!proc.isClosed && s.activeTurn === turn && !turn.interrupted && !turn.steered) {
                  return await proc.prompt(acpSessionId, promptBlocks)
                }
              }
              throw firstErr
            }
          }
          // A closed proc rejects without writing; otherwise the request is written
          // synchronously inside sendPrompt(). Record the user run as delivered
          // now, not on the first reply event: a steer or interrupt that lands
          // before agy starts replying must not resend it.
          const writable = !proc.isClosed
          const firstPrompt = sendPrompt()
          turn.promptWritten = writable
          turn.previousDeliveredUserTail = s.lastDeliveredUserTail
          if (turn.pendingDeliveredUserTail && s.acpSessionId === turn.pendingDeliveredUserTail.acpSessionId) {
            s.lastDeliveredUserTail = turn.pendingDeliveredUserTail
          }
          if (writable && systemUpdateHashes.length > 0) {
            if (s.deliveredSystemUpdates?.acpSessionId !== acpSessionId) {
              s.deliveredSystemUpdates = { acpSessionId, hashes: new Set() }
            }
            for (const hash of systemUpdateHashes) s.deliveredSystemUpdates.hashes.add(hash)
          }
          const trackPrompt = (pending: Promise<AcpPromptResult>) => {
            turn.currentPrompt = pending
            // Track the in-flight prompt so a follow-up turn waits for a
            // cancelled prompt to settle server-side before sending a new one
            // on the same live proc. Never rejects; clears itself on settle.
            const tracked: Promise<void> = pending.then(
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined
                if (s.steeredPrompt === tracked) s.steeredPrompt = undefined
              },
              () => {
                if (s.settlingPrompt === tracked) s.settlingPrompt = undefined
                if (s.steeredPrompt === tracked) s.steeredPrompt = undefined
              },
            )
            s.settlingPrompt = tracked
            pending
              .then((res) => {
                turn.usage = addUsage(turn.usage, res?.usage)
                if (
                  turn.currentPrompt !== pending ||
                  turn.interrupted ||
                  turn.abortedOnApiError ||
                  turn.steered ||
                  s.activeTurn !== turn ||
                  bridge.disposed ||
                  bridge.intentionallyDisposed.has(proc)
                ) return
                if (res?.stopReason !== "cancelled" || turn.receivedAcpUpdate) {
                  bridge.markTurnReceivedAcpUpdate(s, turn)
                  if (consumedPreambleSessionId !== undefined) {
                    // Fire-and-forget like before: settling has happened, and an
                    // await here would delay turn teardown by storage round-trips.
                    void bridge.runPreambleDeliveredSet(s.sessionID, consumedPreambleSessionId)
                  }
                  if (consumedInstructions !== undefined) {
                    void bridge.runInstructionsDeliveredSet(
                      s.sessionID,
                      consumedInstructions.acpSessionId,
                      consumedInstructions.signature,
                    )
                  }
                  if (pendingCompactionFingerprint !== undefined) {
                    void bridge.runCompactionFingerprintSet(s.sessionID, pendingCompactionFingerprint)
                  }
                } else if (!turn.promptWritten) {
                  bridge.rearmUnstartedSessionState(s, turn)
                }
                turn.promptSettled = true
                turn.promptResult = res
                s.lastError = null
                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const [id, call] of turn.pendingMcpCalls) {
                  if (call.emittedToOpenCode || call.userQuestion) continue
                  turn.pendingMcpCalls.delete(id)
                  try { call.abortCleanup?.() } catch {}
                  call.abortCleanup = undefined
                  if (!call.resolved) {
                    call.resolved = true
                    call.resolve({
                      content: [{ type: "text", text: "Turn ended before OpenCode tool dispatch." }],
                      isError: true,
                    })
                  }
                }
                // Wait if any OpenCode tool call is still mid-roundtrip (shouldn't happen before HTTP reply, unless aborted)
                if (turn.dispatchedCallIds.size === 0 && turn.controller) {
                  bridge.finalizeTurnStop(s, turn)
                }
              })
              .catch((err) => {
                if (
                  turn.currentPrompt !== pending ||
                  turn.interrupted ||
                  turn.abortedOnApiError ||
                  turn.steered ||
                  s.activeTurn !== turn ||
                  bridge.disposed ||
                  bridge.intentionallyDisposed.has(proc)
                ) return
                // The prompt failed before agy replied. Resend it on the next turn:
                // some failures (an upstream 5xx) may come after agy stored the
                // message, but a duplicate is better than a lost message.
                bridge.rearmUnstartedSessionState(s, turn)
                if (!turn.receivedAcpUpdate && s.lastDeliveredUserTail === turn.pendingDeliveredUserTail) {
                  s.lastDeliveredUserTail = turn.previousDeliveredUserTail
                }
                if (consumedPreambleSessionId !== undefined && s.acpSessionId === consumedPreambleSessionId) {
                  // The first prompt never settled on a live session: re-arm so
                  // the retry still carries the preamble.
                  s.pendingPreambleSessionId = consumedPreambleSessionId
                }
                turn.promptSettled = true
                const error = err instanceof Error ? err : new Error(String(err))
                turn.promptError = error

                if (API_ERROR_ABORT_PATTERN.test(error.message) || isStructuredQuotaError(err)) {
                  turn.abortedOnApiError = true
                  if (isGlobalBreakerError(error.message)) {
                    // Fatal/auth-level: trip the global breaker and tear the session down.
                    const rec = bridge.tripCircuitBreaker(error.message, "global")
                    s.lastError = rec.reason
                    void bridge.runStorageRemove(sessionID)
                    bridge.intentionallyDisposed.add(proc)
                    bridge.activeProcs.delete(proc)
                    if (s.proc === proc) {
                      s.proc = undefined
                      s.acpSessionId = undefined
                    }
                    s.lastModelId = undefined
                    s.lastModeApplied = undefined
                    s.settlingPrompt = undefined
                    proc.killImmediate()
                    bridge.finishTurnCleanStop(
                      s,
                      turn,
                      `Antigravity ACP halted immediately after upstream API error to prevent retry loops:\n${error.message}`,
                      "api_error_halted",
                    )
                  } else {
                    // Model-pool quota: trip only this turn's bucket; keep the
                    // live proc, session id, and storage so a healthy pool
                    // resumes the same session seamlessly.
                    const bucket = quotaBucketForModel(s.lastModelId ?? modelID)
                    const quotaError = bridge.tripQuotaError(error.message, bucket)
                    s.lastError = error.message.trim().slice(0, 180)
                    if (!proc.isClosed) {
                      proc.notifyCancel(acpSessionId)
                    }
                    bridge.finishTurnWithError(s, turn, quotaError)
                  }
                  bridge.notifyChanged(sessionID)
                  return
                }

                if (turn.flushTimer) {
                  clearTimeout(turn.flushTimer)
                  turn.flushTimer = undefined
                }
                for (const c of turn.pendingMcpCalls.values()) {
                  if (!c.resolved) {
                    c.resolved = true
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                    c.resolve({ content: [{ type: "text", text: error.message }], isError: true })
                  } else {
                    try {
                      c.abortCleanup?.()
                    } catch {}
                    c.abortCleanup = undefined
                  }
                }
                turn.pendingMcpCalls.clear()
                turn.dispatchedCallIds.clear()

                s.lastError = error.message
                bridge.finishControllerWithError(turn, error)
                bridge.releaseTurn(s, turn)
                bridge.notifyChanged(sessionID)
              })
          }
          trackPrompt(firstPrompt)
          turn.sendFollowUp = (media) =>
            new Promise((resolve) => {
              const superseded = turn.currentPrompt
              const supersededSettling = s.settlingPrompt
              const deliveredBefore = s.lastDeliveredUserTail
              const deliveredNow = { acpSessionId, run: media.delivered }
              let running = true
              const taken = () => {
                running = false
                resolve(undefined)
              }
              const limit = setTimeout(() => resolve(undefined), FOLLOW_UP_TAKEN_TIMEOUT_MS)
              superseded?.then(taken, taken).finally(() => clearTimeout(limit))
              // An error can arrive together with the earlier prompt's end: let
              // that end count first, so the error is this prompt's own.
              const pending = proc.prompt(acpSessionId, media.blocks).catch(async (err) => {
                await new Promise((tick) => setTimeout(tick, 0))
                throw err
              })
              // Runs before trackPrompt's own handler, which then ignores the refusal.
              pending.catch((err) => {
                if (!running || turn.currentPrompt !== pending) return
                turn.currentPrompt = superseded
                if (s.settlingPrompt === settling) s.settlingPrompt = supersededSettling
                if (s.steeredPrompt === settling) s.steeredPrompt = supersededSettling
                if (s.lastDeliveredUserTail === deliveredNow) s.lastDeliveredUserTail = deliveredBefore
                resolve(err instanceof Error ? err.message : String(err))
              })
              trackPrompt(pending)
              const settling = s.settlingPrompt
              if (s.acpSessionId === acpSessionId) s.lastDeliveredUserTail = deliveredNow
            })
        })

        return { stream }
        } finally {
          s.primaryStart = undefined
          releaseStart()
          s.foregroundCount = Math.max(0, (s.foregroundCount ?? 1) - 1)
          bridge.trackIdle(s)
        }
      },
    }
  }
}
