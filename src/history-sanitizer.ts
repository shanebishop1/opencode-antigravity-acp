import { createHash } from "node:crypto"
import type {
  LanguageModelV3Prompt,
  LanguageModelV3ToolResultOutput,
} from "@ai-sdk/provider"
import type { AcpContentBlock } from "./acp-client.js"

export const ACP_PROVIDER_ID = "antigravity-acp"

export const UNSAFE_INTERNAL_SIGNATURE = /\bsession_move\b|tools\.opencode\./i

export const API_ERROR_ABORT_PATTERN =
  /API error \(attempt \d+\)|RESOURCE_EXHAUSTED|(?:Individual|Third-party) quota reached|\(code 429\)|\(code 403\)|PERMISSION_DENIED/i

/**
 * Narrower pattern for `agent_message_chunk` prose: only matches agy's own
 * retry-banner lines (e.g. `⚠ API error (attempt 1): ...`), never ordinary
 * assistant prose or code quoting error constants like status codes.
 */
export const STREAMED_API_ERROR_PATTERN = /^\s*(?:⚠\s*)?API error \(attempt \d+\):/i

/**
 * The words that open agy's quota banner. "Individual" is the Gemini pool of the account; "Third-party" is the
 * Claude/GPT pool inside agy. Both are handled the same way.
 */
export const QUOTA_BANNER_WORDS = /(?:Individual|Third-party)\s+quota\s+reached/i

/**
 * agy acp (seen on 1.5.32) reports an exhausted account quota only as one
 * `agent_message_chunk` banner followed by `stopReason: "end_turn"`, with no
 * JSON-RPC error and no structured field:
 * `\n⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 118h6m9s.\n`
 * `⚠ Third-party quota reached. Please switch to Gemini models or upgrade your subscription to increase your limits. Resets in 144h18m10s.`
 * Match only one such line (the ⚠, with or without U+FE0F, is optional here), never prose that merely quotes it
 * or starts a sentence with the same words ("Individual quota reached is what agy prints…"). Whether a line
 * without the ⚠ counts is decided where the reply settles (see `isQuotaBannerReply`).
 */
export const QUOTA_BANNER_PATTERN =
  /^\s*(?:⚠\uFE0F?\s*)?(?:Individual|Third-party)\s+quota\s+reached(?:\s*[.!:][^\n]*)?\s*$/i

/** Whether a line opens with agy's warning sign ⚠ (with or without U+FE0F). */
export function hasAgyWarningSign(line: string): boolean {
  return /^\s*⚠/.test(line)
}

/**
 * Whether a settled reply ends in agy's quota banner. `tail` is the reply's last line. A banner with the ⚠
 * counts anywhere at the end of the reply. A banner without it counts only when it is the whole reply and the
 * turn made no tool call: a model that ends its answer with "Individual quota reached. Resets in 1h." is prose.
 */
export function isQuotaBannerReply(reply: {
  readonly text: string
  readonly tail: string | undefined
  readonly hadToolCall: boolean
}): boolean {
  if (reply.tail === undefined || !QUOTA_BANNER_PATTERN.test(reply.tail)) return false
  if (hasAgyWarningSign(reply.tail)) return true
  return !reply.hadToolCall && reply.text.trim() === reply.tail.trim()
}

/**
 * A whole reply that is one agy `⚠` service notice line (rate limit, sign-in, overload). agy prints its notices
 * with the bare sign U+26A0 (the quota banner and its `⚠ API error` retry banner); a model writing an emoji
 * warning usually adds U+FE0F, so `⚠️` is never read as a notice. The line must also name an agy service
 * condition (quota, rate limit, limit reached, overloaded, sign in, authenticate, try again, unavailable,
 * resource exhausted): a model's own "⚠ Goal not met: tests still fail." or "⚠ Careful: this deletes
 * the branch." is an answer, not a notice. A line that opens with the quota words is decided by
 * QUOTA_BANNER_PATTERN alone ("⚠ Individual quota reached is what agy prints." is prose).
 */
export const AGY_NOTICE_PATTERN =
  /^\s*⚠(?!\uFE0F)\s*(?!(?:Individual|Third-party)\s+quota\s+reached\b)(?=[^\n]*\b(?:quotas?\b|rate[\s_-]?limit|limit\s+reached|overloaded|sign(?:ed)?[\s_-]?in\b|authenticat|try\s+again|unavailable|resource[\s_-]+(?:has\s+been\s+)?exhausted))\S[^\n]*\s*$/i

const BANNER_WORDS = ["individual quota reached", "third-party quota reached"]

/**
 * Whether text that opens a reply may still grow into one agy notice line, so it is held back
 * until more text or the end of the turn decides. Whitespace alone may precede a notice.
 */
export function mayBecomeAgyNotice(text: string): boolean {
  const line = text.trim()
  if (line === "") return true
  if (line.includes("\n")) return false
  if (line.startsWith("⚠")) return true
  const words = line.replace(/\s+/g, " ").toLowerCase()
  return BANNER_WORDS.some((banner) => banner.startsWith(words)) || QUOTA_BANNER_PATTERN.test(line)
}

/**
 * Where the part of reply text that may still become one trailing agy notice line starts: its last non-empty
 * line and the whitespace after it, or `text.length` when that line cannot be a notice. Whitespace-only text
 * before that line is held with it, so a lone notice never streams as a blank reply.
 */
export function agyNoticeHoldStart(text: string): number {
  const start = text.trimEnd().lastIndexOf("\n") + 1
  if (!mayBecomeAgyNotice(text.slice(start))) return text.length
  return text.slice(0, start).trim() === "" ? 0 : start
}


const UNIT_MS: Record<string, number> = { ms: 1, s: 1000, m: 60_000, h: 3_600_000, d: 86_400_000 }
const RESETS_IN = /\bResets\s+in\s+((?:\d+(?:\.\d+)?\s*(?:ms|d|h|m|s)(?![a-z])\s*)+)/i
const RESETS_IN_PART = /(\d+(?:\.\d+)?)\s*(ms|d|h|m|s)(?![a-z])/gi
const RESETS_AT = /\bResets\s+at\s+([^\n]+)/i

/**
 * The reset a quota message states, in ms from `now`, or undefined when it states none that can be read:
 * "Resets in 118h6m9s.", "Resets in 2d3h", "Resets in 9.5s", "Resets in 750ms", or "Resets at <time>"
 * when `Date.parse` reads the time.
 */
export function quotaBannerResetMs(text: string, now = Date.now()): number | undefined {
  const inMatch = RESETS_IN.exec(text)
  if (inMatch) {
    let ms = 0
    for (const [, amount, unit] of inMatch[1].matchAll(RESETS_IN_PART)) {
      ms += Number(amount) * UNIT_MS[unit.toLowerCase()]
    }
    return ms > 0 ? Math.round(ms) : undefined
  }
  const atMatch = RESETS_AT.exec(text)
  if (atMatch) {
    const at = Date.parse(atMatch[1].trim().replace(/\.$/, ""))
    if (Number.isFinite(at) && at > now) return at - now
  }
  return undefined
}

const ALLOWED_INSTRUCTION_KEYS = new Set([
  "core/instructions",
  "core/skill-guidance",
  "core/mcp-guidance",
  "core/codemode",
])

function truncateText(text: string, maxLen = 6000): string {
  if (text.length <= maxLen) return text
  return `${text.slice(0, maxLen)}\n... [truncated ${text.length - maxLen} chars]`
}

function stringifyCompact(value: unknown, maxLen = 2000): string {
  if (typeof value === "string") return truncateText(value, maxLen)
  try {
    return truncateText(JSON.stringify(value), maxLen)
  } catch {
    return truncateText(String(value), maxLen)
  }
}

function summarizeToolResultValue(result: any): string {
  if (!result || typeof result !== "object") return stringifyCompact(result)
  if (result.type === "content" && Array.isArray(result.value)) {
    return result.value
      .map((item: any) =>
        item?.type === "text"
          ? String(item.text ?? "")
          : `[file ${item?.mime ?? ""} ${item?.name ?? ""}]`,
      )
      .join("\n")
  }
  if ("value" in result) return stringifyCompact(result.value, 6000)
  return stringifyCompact(result, 6000)
}

/**
 * Rewrites Antigravity providerExecuted (hosted) tool calls/results into plain text blocks
 * when a non-Antigravity model runs next, preventing Anthropic/OpenAI protocol serializers
 * from rejecting unfamiliar server-executed tool names.
 */
export function sanitizeForNonAcpModel(messages: any[]): void {
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]
    if (!msg || !Array.isArray(msg.content)) continue

    let changed = false
    const nextContent: any[] = []
    // OpenCode strips providerMetadata/providerOptions on cross-provider
    // conversions, so mapped ACP native tools (read/bash/edit/...) arrive as
    // paired providerExecuted tool-call + tool-result parts inside the
    // assistant message without providerMetadata. Collect their IDs so both
    // sides of every inlined hosted pair are rewritten cleanly to plain text.
    const hasOtherProviderMeta = (p: any): boolean => {
      const metaKeys = [
        ...Object.keys(p?.providerMetadata ?? {}),
        ...Object.keys(p?.providerOptions ?? {}),
      ]
      return metaKeys.length > 0 && !metaKeys.includes(ACP_PROVIDER_ID)
    }
    const otherProviderIds = new Set<string>()
    const hostedResultIds = new Set<string>()
    if (msg.role === "assistant") {
      for (const part of msg.content) {
        if (!part || typeof part !== "object") continue
        if (part.type === "tool-call" || part.type === "tool-result") {
          const pid = part.id ?? part.toolCallId
          if (typeof pid === "string" && pid.length > 0 && hasOtherProviderMeta(part)) {
            otherProviderIds.add(pid)
          }
        }
      }
      for (const part of msg.content) {
        if (
          part &&
          typeof part === "object" &&
          part.type === "tool-result" &&
          part.providerExecuted === true &&
          !hasOtherProviderMeta(part)
        ) {
          const pid = part.id ?? part.toolCallId
          if (typeof pid === "string" && pid.length > 0 && !otherProviderIds.has(pid)) {
            hostedResultIds.add(pid)
          }
        }
      }
    }
    for (const part of msg.content) {
      if (!part || typeof part !== "object") {
        nextContent.push(part)
        continue
      }

      if (part.type === "compaction") {
        changed = true
        nextContent.push({
          type: "text",
          text: part.text
            ? `[Prior conversation summary]\n${String(part.text)}`
            : "[Prior conversation checkpoint]",
        })
        continue
      }

      if (part.type === "effort") {
        changed = true
        continue
      }

      if (msg.role === "assistant") {
        const toolName = String(part.name ?? part.toolName ?? "")
        const partId = part.id ?? part.toolCallId
        const otherProvider =
          hasOtherProviderMeta(part) ||
          (typeof partId === "string" && otherProviderIds.has(partId))
        const isHostedMeta =
          Boolean(part.providerMetadata?.[ACP_PROVIDER_ID]) ||
          part.providerOptions?.[ACP_PROVIDER_ID]?.acp === true ||
          toolName.startsWith("acp_")
        const isStrippedHostedPair =
          !otherProvider &&
          (part.type === "tool-result" ||
            (part.type === "tool-call" &&
              typeof partId === "string" &&
              hostedResultIds.has(partId)))
        const isAcpHosted =
          part.providerExecuted === true &&
          (part.type === "tool-call" || part.type === "tool-result") &&
          (isHostedMeta || isStrippedHostedPair)

        if (isAcpHosted) {
          changed = true
          if (part.type === "tool-call") {
            nextContent.push({
              type: "text",
              text: `[Antigravity tool call \`${toolName}\`: ${stringifyCompact(part.input, 1200)}]`,
            })
          } else {
            nextContent.push({
              type: "text",
              text: `[Antigravity tool \`${toolName}\` result: ${summarizeToolResultValue(part.result ?? part.output)}]`,
            })
          }
          continue
        }
      }

      nextContent.push(part)
    }

    if (changed) {
      const merged = mergeAdjacentTextParts(nextContent)
      messages[i] =
        merged.length > 0
          ? { ...msg, content: merged }
          : {
              ...msg,
              content: [{
                type: "text",
                text: msg.role === "assistant" ? "[Antigravity turn completed]" : "[Checkpoint]",
              }],
            }
    }
  }
}

/**
 * Rewrites native compaction parts, effort parts, and provider media refs before
 * OpenCode's AI SDK adapter serializes history into LanguageModelV3Prompt.
 */
export function sanitizeForAcpModel(messages: any[]): void {
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]
    if (!msg || !Array.isArray(msg.content)) continue

    let changed = false
    const nextContent: any[] = []
    for (const part of msg.content) {
      if (!part || typeof part !== "object") {
        nextContent.push(part)
        continue
      }
      if (part.type === "compaction") {
        changed = true
        nextContent.push({
          type: "text",
          text: part.text
            ? `[Prior conversation summary]\n${String(part.text)}`
            : "[Prior conversation checkpoint]",
        })
        continue
      }
      if (part.type === "effort") {
        changed = true
        continue
      }
      if (part.type === "media" && part.media?.source?.type === "ref") {
        changed = true
        nextContent.push({
          type: "text",
          text: `[Provider media ref ${String(part.media.source.provider ?? "")}:${String(part.media.source.id ?? "")}]`,
        })
        continue
      }
      nextContent.push(part)
    }

    if (changed) {
      const merged = mergeAdjacentTextParts(nextContent)
      messages[i] =
        msg.role === "assistant" && merged.length === 0
          ? { ...msg, content: [{ type: "text", text: "[Prior assistant step]" }] }
          : { ...msg, content: merged }
    }
  }
}

function mergeAdjacentTextParts(parts: any[]): any[] {
  const out: any[] = []
  for (const part of parts) {
    const prev = out[out.length - 1]
    if (
      part?.type === "text" &&
      prev?.type === "text" &&
      !part.providerMetadata &&
      !prev.providerMetadata
    ) {
      out[out.length - 1] = {
        ...prev,
        text: `${prev.text}\n${part.text}`,
      }
    } else {
      out.push(part)
    }
  }
  return out
}

export function extractToolResultsFromPrompt(
  prompt: LanguageModelV3Prompt,
  expectedCallIds: ReadonlySet<string>,
): Map<string, { text: string; isError: boolean }> {
  const results = new Map<string, { text: string; isError: boolean }>()
  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i]
    if (msg.role !== "tool" && msg.role !== "assistant") continue
    for (const part of msg.content) {
      if (part.type !== "tool-result") continue
      if (!expectedCallIds.has(part.toolCallId) || results.has(part.toolCallId)) continue
      results.set(part.toolCallId, formatToolResultOutput(part.output))
    }
    if (results.size >= expectedCallIds.size) break
  }
  return results
}

/**
 * OpenCode takes images and other media out of a step's tool results and sends
 * them in one user message right after the results, opened by this line.
 */
const TOOL_MEDIA_INTRO = "Attached media from tool result:"

export interface ToolMedia {
  readonly blocks: AcpContentBlock[]
  /** The words of the messages after the media: they go into the result when `agy` refuses the blocks. */
  readonly words: string
  /** The user messages `agy` has once it took the blocks, so none is sent again. */
  readonly delivered: TrailingUserRunInfo
}

/**
 * That message and the user messages after it, for the results of `callIds`, or
 * `undefined`. OpenCode delivers a background result or a steer that way when it
 * arrives during the step. All must reach `agy` as a prompt: `agy` writes media in MCP results to disk and shows the model
 * only the path.
 */
export function toolMedia(
  prompt: LanguageModelV3Prompt,
  callIds: ReadonlySet<string>,
): ToolMedia | undefined {
  let next = prompt.findLastIndex(
    (msg) =>
      msg.role === "tool" &&
      msg.content.some((part) => part.type === "tool-result" && callIds.has(part.toolCallId)),
  )
  if (next < 0) return undefined
  while (prompt[next]?.role === "tool") next++
  const late = prompt.slice(next).filter((msg) => msg.role === "user")
  if (late.length === 0 || late.length !== prompt.length - next) return undefined
  const blocks: AcpContentBlock[] = []
  const [intro, ...media] = late[0].content
  if (intro?.type === "text" && intro.text === TOOL_MEDIA_INTRO && media.length > 0) {
    late.shift()
    blocks.push({ type: "text", text: "Attached media from the tool results above (not a new message from the user):" })
    for (const part of media) {
      // The name tells the images of one step apart.
      if (part.type === "file" && part.filename) blocks.push({ type: "text", text: part.filename })
      appendUserMessagesBlocks(blocks, [{ role: "user", content: [part] }])
    }
  }
  appendUserMessagesBlocks(blocks, late)
  if (blocks.length === 0) return undefined
  const words = late.flatMap((msg) => msg.content.flatMap((part) => (part.type === "text" ? [part.text] : []))).join("\n")
  return { blocks, words, delivered: inspectTrailingUserRun(prompt) }
}

function formatToolResultOutput(output: LanguageModelV3ToolResultOutput): {
  text: string
  isError: boolean
} {
  switch (output.type) {
    case "text":
      return { text: output.value, isError: false }
    case "json":
      return { text: JSON.stringify(output.value), isError: false }
    case "error-text":
      return { text: output.value, isError: true }
    case "error-json":
      return { text: JSON.stringify(output.value), isError: true }
    case "execution-denied":
      return {
        text: output.reason ? `Tool execution denied: ${output.reason}` : "Tool execution denied",
        isError: true,
      }
    case "content": {
      const text = output.value
        .map((c) => {
          if (c.type === "text") return c.text
          if (c.type === "file-data" || c.type === "image-data") {
            const fname = "filename" in c ? c.filename : undefined
            return `[Attachment ${c.mediaType}${fname ? `: ${fname}` : ""}]`
          }
          if (c.type === "file-url" || c.type === "image-url") {
            return `[Attachment URL: ${c.url}]`
          }
          return "[Attachment]"
        })
        .join("\n")
      return { text, isError: false }
    }
    default:
      return { text: stringifyCompact(output), isError: false }
  }
}

function hasAcpMarker(msg: LanguageModelV3Prompt[number]): boolean {
  if (msg.role !== "assistant") return false
  const msgOpts = (msg as any).providerOptions
  if (msgOpts && ACP_PROVIDER_ID in msgOpts) return true
  const msgMeta = (msg as any).providerMetadata
  if (msgMeta && ACP_PROVIDER_ID in msgMeta) return true
  return (msg.content as any[]).some((part) => {
    if (!part || typeof part !== "object") return false
    const partOpts = (part as any).providerOptions
    if (partOpts && ACP_PROVIDER_ID in partOpts) return true
    const partMeta = (part as any).providerMetadata
    return !!(partMeta && ACP_PROVIDER_ID in partMeta)
  })
}

function formatMessageForCatchUp(msg: LanguageModelV3Prompt[number]): string {
  if (msg.role === "system") return ""
  const chunks: string[] = []
  for (const part of msg.content) {
    if (part.type === "text") {
      if (part.text.trim()) chunks.push(part.text)
    } else if (part.type === "file") {
      chunks.push(`[file ${part.mediaType}${part.filename ? ` ${part.filename}` : ""}]`)
    } else if (part.type === "tool-call") {
      chunks.push(`[tool-call ${part.toolName}(${stringifyCompact(part.input, 800)})]`)
    } else if (part.type === "tool-result") {
      const formatted = formatToolResultOutput(part.output)
      chunks.push(
        `[tool-result ${part.toolName}${formatted.isError ? " ERROR" : ""}: ${truncateText(formatted.text, 2000)}]`,
      )
    }
  }
  if (chunks.length === 0) return ""
  return `[${msg.role.toUpperCase()}]: ${chunks.join("\n")}`
}

function normalizeMediaType(mediaType: unknown): string {
  if (typeof mediaType !== "string") return ""
  return mediaType.split(";")[0].trim().toLowerCase()
}

function fileDataToBase64(data: Uint8Array | string | URL): string | undefined {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64")
  }
  const raw =
    typeof data === "string"
      ? data
      : data instanceof URL && data.protocol === "data:"
        ? data.href
        : undefined
  if (raw !== undefined) {
    // data: URIs carry inline base64 after the marker. The wrapper regex alone
    // is not trusted: the captured payload must itself be valid non-empty
    // base64 (no whitespace, padded length, base64 alphabet only).
    if (raw.startsWith("data:")) {
      const match = /^data:[^,]*;base64,(.*)$/s.exec(raw)
      if (!match) return undefined
      const payload = match[1]
      if (!payload || payload.length === 0) return undefined
      if (/\s/.test(payload)) return undefined
      if (payload.length % 4 !== 0) return undefined
      if (!/^[A-Za-z0-9+/]*={0,2}$/.test(payload)) return undefined
      return payload
    }
    // Raw inline base64 is also accepted (no URL/path/whitespace, valid
    // alphabet, padded length). Anything else — URLs, filesystem paths,
    // plain strings, refs — falls back to an "[Attached file]" placeholder
    // and is never sent as image bytes.
    if (typeof data === "string" && isInlineBase64(raw)) return raw
    return undefined
  }
  return undefined
}

/**
 * Conservative inline-base64 test: standard alphabet only, padded length, a
 * minimum size so short ids/tokens never masquerade as images, and no URL,
 * scheme, or whitespace markers anywhere in the string.
 *
 * Real base64-encoded JPEGs start with `/9j/` — a leading `/` alone must NOT
 * reject them. Only known filesystem path prefixes (`/tmp/`, `/var/`,
 * `/home/`, `/Users/`, `/etc/`, `/usr/`, `/opt/`, `./`, `../`, `~/`) plus
 * backslashes still reject; everything else starting with `/` that matches
 * the base64 alphabet is accepted as inline image bytes.
 */
const KNOWN_PATH_PREFIXES = [
  "/tmp/",
  "/var/",
  "/home/",
  "/Users/",
  "/etc/",
  "/usr/",
  "/opt/",
  "./",
  "../",
  "~/",
] as const

function isInlineBase64(data: string): boolean {
  if (data.length < 32 || data.length % 4 !== 0) return false
  if (/\s/.test(data)) return false
  if (data.includes("://")) return false
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(data)) return false
  if (data.includes("\\")) return false
  for (const prefix of KNOWN_PATH_PREFIXES) {
    if (data.startsWith(prefix)) return false
  }
  // Unix-path-shaped strings like `/workspace/assets/screenshots/abcdef` use
  // only path-safe chars and slashes but are not image bytes. A leading `/`
  // with 2+ path-like segments (`[A-Za-z0-9_.-]+`) and no base64-only markers
  // (`=` padding or `+`) is rejected — except real JPEG base64, which starts
  // with `/9j/` and must keep working.
  if (data.startsWith("/") && !data.startsWith("/9j/")) {
    const rest = data.slice(1)
    if (rest.includes("/")) {
      const segments = data.split("/").filter(Boolean)
      if (
        segments.length >= 2 &&
        segments.every((seg) => /^[A-Za-z0-9_.\-]+$/.test(seg)) &&
        !/[+=]/.test(data)
      ) {
        return false
      }
    }
  }
  return /^[A-Za-z0-9+/]*={0,2}$/.test(data)
}

/**
 * Legacy cross-model catch-up builder (pre-Thin mode).
 * @deprecated Strict Thin ACP Mode must use {@link buildThinAcpPromptBlocks} —
 * non-ACP turns are never replayed upstream (see `hasNonAcpAssistantHistory`).
 * Kept only for backward compatibility; not used by the bridge.
 */
export function buildAcpPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: { readonly forceFullHistory?: boolean },
): AcpContentBlock[] {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }

  let lastAcpIdx = -1
  if (!options?.forceFullHistory) {
    for (let i = nonSystem.length - 1; i >= 0; i--) {
      if (hasAcpMarker(nonSystem[i])) {
        lastAcpIdx = i
        break
      }
    }
  }

  const unseen = nonSystem.slice(lastAcpIdx + 1)
  if (unseen.length === 0) {
    const tail = nonSystem[nonSystem.length - 1]
    const fallback = formatMessageForCatchUp(tail)
    return [{ type: "text", text: fallback || "Continue." }]
  }

  // Last user message is the active turn trigger; everything in `unseen` before it came from other models
  let lastUserIdx = unseen.length - 1
  while (lastUserIdx >= 0 && unseen[lastUserIdx].role !== "user") {
    lastUserIdx--
  }

  const priorMsgs = lastUserIdx > 0 ? unseen.slice(0, lastUserIdx) : lastUserIdx < 0 ? unseen : []
  const currentUserMsg = lastUserIdx >= 0 ? unseen[lastUserIdx] : undefined

  const blocks: AcpContentBlock[] = []
  const catchUpLines = priorMsgs.map(formatMessageForCatchUp).filter(Boolean)
  if (catchUpLines.length > 0) {
    blocks.push({
      type: "text",
      text: `<conversation_context_from_other_models>\n${catchUpLines.join("\n\n")}\n</conversation_context_from_other_models>\n`,
    })
  }

  if (currentUserMsg && currentUserMsg.role === "user") {
    for (const part of currentUserMsg.content) {
      if (part.type === "text") {
        if (part.text.length > 0) {
          blocks.push({ type: "text", text: part.text })
        }
      } else if (part.type === "file") {
        const b64 = fileDataToBase64(part.data)
        if (part.mediaType.startsWith("image/") && b64) {
          blocks.push({ type: "image", data: b64, mimeType: part.mediaType })
        } else {
          blocks.push({
            type: "text",
            text: `[Attached file: ${part.filename ?? "file"} (${part.mediaType})]`,
          })
        }
      }
    }
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

function isEmptyAssistantMessage(msg: LanguageModelV3Prompt[number]): boolean {
  return msg.role === "assistant" && Array.isArray(msg.content) && msg.content.length === 0
}

/**
 * Splits `nonSystem` into prior history and the trailing batch of unanswered
 * `role: "user"` messages since the last substantive assistant/tool turn.
 * Local plugin status replies (`localStatus: true`) and empty assistant turns
 * (e.g. a steered/cancelled turn that emitted zero output) are skipped so
 * unanswered user prompts and attachments before them are never dropped.
 */
function splitTrailingUserMessages(
  nonSystem: readonly LanguageModelV3Prompt[number][],
): {
  priorMsgs: readonly LanguageModelV3Prompt[number][]
  trailingUserMsgs: readonly Extract<LanguageModelV3Prompt[number], { role: "user" }>[]
} {
  let cursor = nonSystem.length
  const collected: Extract<LanguageModelV3Prompt[number], { role: "user" }>[] = []
  while (cursor > 0) {
    const prev = nonSystem[cursor - 1]
    if (prev.role === "user") {
      collected.push(prev)
      cursor--
      continue
    }
    if (isLocalStatusMessage(prev) || isEmptyAssistantMessage(prev)) {
      cursor--
      continue
    }
    break
  }
  if (collected.length === 0) {
    return { priorMsgs: nonSystem, trailingUserMsgs: [] }
  }
  collected.reverse()
  return {
    priorMsgs: nonSystem.slice(0, cursor),
    trailingUserMsgs: collected,
  }
}

function appendUserMessagesBlocks(
  blocks: AcpContentBlock[],
  userMsgs: readonly Extract<LanguageModelV3Prompt[number], { role: "user" }>[],
): void {
  let emittedMessages = 0
  for (const userMsg of userMsgs) {
    const msgBlocks: AcpContentBlock[] = []
    for (const part of userMsg.content) {
      if (part.type === "text") {
        if (part.text.length > 0) {
          msgBlocks.push({ type: "text", text: part.text })
        }
      } else if (part.type === "file") {
        const b64 = fileDataToBase64(part.data)
        const mime = normalizeMediaType(part.mediaType)
        if (mime.startsWith("image/") && b64) {
          msgBlocks.push({ type: "image", data: b64, mimeType: mime })
        } else {
          msgBlocks.push({
            type: "text",
            text: `[Attached file: ${part.filename ?? "file"} (${part.mediaType})]`,
          })
        }
      }
    }
    if (msgBlocks.length === 0) continue
    if (emittedMessages > 0) {
      blocks.push({ type: "text", text: "\n\n" })
    }
    blocks.push(...msgBlocks)
    emittedMessages++
  }
}

export function fingerprintUserMessage(
  msg: Extract<LanguageModelV3Prompt[number], { role: "user" }>,
): string {
  const hash = createHash("sha256")
  for (const part of msg.content) {
    if (part.type === "text") {
      hash.update("T:").update(part.text).update("\0")
    } else if (part.type === "file") {
      const b64 = fileDataToBase64(part.data)
      hash
        .update("F:")
        .update(normalizeMediaType(part.mediaType))
        .update(":")
        .update(part.filename ?? "")
        .update(":")
        .update(b64 ?? String(part.data ?? ""))
        .update("\0")
    } else {
      hash.update("O:").update(stringifyCompact(part, 512)).update("\0")
    }
  }
  return hash.digest("hex").slice(0, 24)
}

/**
 * System messages OpenCode added since the last substantive assistant turn,
 * oldest first: mid-session instruction updates ("Instructions updated: …")
 * for changed instruction entries, date, environment or agent. System messages
 * before the first user/assistant message (the request's own system prompt)
 * are never included. Host mode forwards these to agy as text.
 */
export function trailingSystemUpdates(prompt: LanguageModelV3Prompt): string[] {
  const firstConversation = prompt.findIndex((m) => m.role !== "system")
  if (firstConversation < 0) return []
  const updates: string[] = []
  for (let i = prompt.length - 1; i > firstConversation; i--) {
    const msg = prompt[i]
    if (msg.role === "user") continue
    if (msg.role === "system") {
      const text = typeof msg.content === "string" ? msg.content.trim() : ""
      if (text) updates.push(text)
      continue
    }
    if (isLocalStatusMessage(msg) || isEmptyAssistantMessage(msg)) continue
    break
  }
  return updates.reverse()
}

export interface TrailingUserRunInfo {
  readonly priorCount: number
  readonly fingerprints: readonly string[]
}

export function inspectTrailingUserRun(prompt: LanguageModelV3Prompt): TrailingUserRunInfo {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  const { priorMsgs, trailingUserMsgs } = splitTrailingUserMessages(nonSystem)
  return {
    priorCount: priorMsgs.length,
    fingerprints: trailingUserMsgs.map(fingerprintUserMessage),
  }
}

function dropDeliveredPrefix(
  trailingUserMsgs: readonly Extract<LanguageModelV3Prompt[number], { role: "user" }>[],
  priorCount: number,
  alreadyDelivered?: TrailingUserRunInfo,
): readonly Extract<LanguageModelV3Prompt[number], { role: "user" }>[] {
  if (
    !alreadyDelivered ||
    alreadyDelivered.priorCount !== priorCount ||
    alreadyDelivered.fingerprints.length === 0 ||
    trailingUserMsgs.length <= alreadyDelivered.fingerprints.length
  ) {
    return trailingUserMsgs
  }
  for (let i = 0; i < alreadyDelivered.fingerprints.length; i++) {
    if (fingerprintUserMessage(trailingUserMsgs[i]) !== alreadyDelivered.fingerprints[i]) {
      return trailingUserMsgs
    }
  }
  return trailingUserMsgs.slice(alreadyDelivered.fingerprints.length)
}

/**
 * Thin-client prompt builder (ToS-compliant).
 * Sends ONLY the raw trailing unanswered user prompt(s) since the last
 * substantive assistant/tool turn to `agy acp` with zero injected OpenCode
 * system prompt, zero `<workspace_tools_bridge>` preamble, and zero OpenCode
 * tool/skill serialization. Antigravity owns its own session history via
 * `session/new` / `session/resume` — never replay non-ACP turns.
 */
export function buildThinAcpPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: { readonly alreadyDelivered?: TrailingUserRunInfo },
): AcpContentBlock[] {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }
  const { priorMsgs, trailingUserMsgs } = splitTrailingUserMessages(nonSystem)
  const freshUserMsgs = dropDeliveredPrefix(
    trailingUserMsgs,
    priorMsgs.length,
    options?.alreadyDelivered,
  )
  const blocks: AcpContentBlock[] = []
  appendUserMessagesBlocks(blocks, freshUserMsgs)
  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

/**
 * Detects OpenCode session history produced by non-ACP models.
 * In Thin ACP Mode Antigravity owns its own session history, so a thread that
 * already contains non-ACP assistant turns must not be replayed into `agy acp`
 * — the user should start a fresh session or run `/agy-reset`.
 */
export function hasNonAcpAssistantHistory(prompt: LanguageModelV3Prompt): boolean {
  for (const msg of prompt) {
    if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue
    if (msg.content.length === 0) continue
    if (!hasAcpMarker(msg)) return true
  }
  return false
}

/**
 * Local plugin status/cooldown replies (circuit-open, restart-skip, missing
 * CLI) are emitted by `createImmediateTextStream` with a
 * `{ [ACP_PROVIDER_ID]: { localStatus: true } }` marker. They are neither ACP
 * turns nor foreign model turns and must be skipped when scanning history.
 */
export function isLocalStatusMessage(msg: LanguageModelV3Prompt[number]): boolean {
  const check = (holder: any): boolean => {
    if (!holder || typeof holder !== "object") return false
    const meta = holder.providerMetadata?.[ACP_PROVIDER_ID] ?? holder.providerOptions?.[ACP_PROVIDER_ID]
    return !!meta && typeof meta === "object" && (meta as any).localStatus === true
  }
  if (check(msg)) return true
  if (check((msg as any).providerOptions)) return true
  if (check((msg as any).providerMetadata)) return true
  const content = (msg as any).content
  if (Array.isArray(content)) {
    for (const part of content) {
      if (!part || typeof part !== "object") continue
      if (check(part)) return true
    }
  }
  return false
}

/**
 * T3-Code-style `create_with_handoff` detector.
 * Returns true only when there are UNSEEN non-ACP assistant turns since the
 * last ACP turn (i.e. the user switched to a normal model and back).
 * Normal ACP-to-ACP flow (only ACP assistant turns + latest user) returns false.
 *
 * Local plugin status replies (`localStatus: true`) are skipped entirely:
 * they are neither a completed ACP handoff checkpoint nor a foreign model turn.
 */
export function hasUnseenNonAcpAssistantHistory(prompt: LanguageModelV3Prompt): boolean {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) return false
  let lastAcpIdx = -1
  for (let i = nonSystem.length - 1; i >= 0; i--) {
    const msg = nonSystem[i] as any
    if (isLocalStatusMessage(msg) || isEmptyAssistantMessage(nonSystem[i])) continue
    if (hasAcpMarker(nonSystem[i])) {
      lastAcpIdx = i
      break
    }
  }
  const unseen = nonSystem.slice(lastAcpIdx + 1)
  for (const msg of unseen) {
    if (isLocalStatusMessage(msg as any)) continue
    if (msg.role !== "assistant" || !Array.isArray(msg.content)) continue
    if (msg.content.length === 0) continue
    if (!hasAcpMarker(msg)) return true
  }
  return false
}

export const TEXT_ONLY_HANDOFF_HEADER =
  "Historical conversation context (plain text only; not a new request; native tool/reasoning state is not replayed):"

/** Appended when a single over-budget history line must be cut to fit. */
const HANDOFF_TRUNCATION_MARKER = "\n... [truncated]"

/**
 * Put after the header when the budget dropped or cut any history line, so the model does not
 * read missing context as "nothing happened" (or as proof that it did). Not charged to the
 * budget: it must never push out a line that would otherwise be kept.
 */
export const HANDOFF_OMISSION_NOTICE =
  "Some earlier context was left out to fit; missing context is not evidence either way."

/**
 * Share of the history budget the pinned checkpoint may keep when it would
 * otherwise push the newest turns out. A checkpoint is trimmed (summary kept,
 * newest recent-context kept) only as far as needed, and never below this.
 */
const CHECKPOINT_BUDGET_SHARE = 0.4

/**
 * Share of the history budget always left for lines newer than the pinned
 * checkpoint (or all of their size, if smaller), whatever the checkpoint form.
 */
const NEWER_LINES_BUDGET_SHARE = 0.25

function extractHistoryText(msg: LanguageModelV3Prompt[number]): string {
  const chunks: string[] = []
  for (const part of msg.content) {
    if (!part || typeof part !== "object") continue
    if (part.type === "text" && typeof (part as any).text === "string" && (part as any).text.trim()) {
      chunks.push((part as any).text.trim())
    }
    // Deliberately dropped: file, image, tool-call, tool-result, reasoning,
    // and any other non-text parts (no tool/reasoning replay, no attachments).
  }
  return escapeForgedLineStarts(chunks.join("\n").trim())
}

/** Header used instead of TEXT_ONLY_HANDOFF_HEADER when tool evidence is replayed. */
export const TOOL_EVIDENCE_HANDOFF_HEADER =
  'Historical conversation context (plain text only; not a new request; recorded tool calls and results appear as [Tool call] and [Tool result] lines, and each further line of their bodies starts with "| "; reasoning is not replayed):'

/**
 * A body line that starts like a real history line (`[Historical user]: …`,
 * `[Tool result bash]: …`). Such a line start inside a body is escaped with a
 * leading backslash, so text or tool output cannot forge a line that looks
 * like a recorded turn, tool call or tool result.
 */
const FORGED_LINE_START = /^\s*\[(?:Historical|Tool) /

function escapeForgedLineStart(line: string): string {
  return FORGED_LINE_START.test(line) ? `\\${line}` : line
}

function escapeForgedLineStarts(text: string): string {
  return text.split("\n").map(escapeForgedLineStart).join("\n")
}

/** Prefixes every line of a tool body after the first with "| ". */
function indentToolBody(body: string): string {
  return body.split("\n").join("\n| ")
}

const REDACTED = "[redacted]"

/**
 * Light redaction of credentials in tool input and output sent to the judge.
 * Each match is replaced with "[redacted]"; for `key = value` pairs, URL
 * passwords and `Bearer <token>` only the secret part is replaced.
 *
 * Every pattern runs in linear time on any input: a match can start only at a
 * literal anchor (a token prefix, "Bearer", "://", a keyword) or at the start
 * of a token run (the lookbehinds), each quantifier is a single character
 * class that the next part of the pattern cannot also match, and the keyword
 * prefix is bounded. Do not add nested or overlapping quantifiers here.
 */
const SECRET_PATTERNS: readonly [RegExp, string][] = [
  [/(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}/g, REDACTED],
  [/(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}/g, REDACTED],
  [/(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}/g, REDACTED],
  [/(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}/g, REDACTED],
  [/(?<![A-Za-z0-9_-])xox[abprs]-[A-Za-z0-9-]{10,}/g, REDACTED],
  [/(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])/g, REDACTED],
  // JWT: three base64url segments, the first a JSON header ("eyJ").
  [/(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}/g, REDACTED],
  // At least 16 token characters, so prose such as "Bearer authentication" is kept.
  [/(\bBearer[ \t]{1,16})[A-Za-z0-9._~+/=-]{16,}/gi, `$1${REDACTED}`],
  // scheme://user:pass@ keeps the user.
  [/(:\/\/[^\s:/@]{1,256}:)[^\s/@]{1,256}@/g, `$1${REDACTED}@`],
  // key = value, key: value, "key": "value". A TypeScript annotation such as
  // `token: string` is not a value.
  [
    /\b([A-Za-z0-9_]{0,63}?(?:password|passwd|token|secret|api[_-]?key|access[_-]?key)\b\\?["']?[ \t]{0,16}[:=][ \t]{0,16}\\?["']?)(?!\[redacted\]|(?:string|number|boolean|bigint|symbol|any|unknown|never|void|object|null|undefined)\b)[^\s,;)"'}\]\\]+/gi,
    `$1${REDACTED}`,
  ],
]

const PEM_MARKER = /-----(BEGIN|END) [A-Z0-9 ]{0,40}PRIVATE KEY-----/g
const PEM_END = /-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----/
/** Most key body lines removed after a BEGIN line with no END line nearby. */
const PEM_MAX_BODY_LINES = 100

/** A line that looks like part of a PEM key body: base64, padding, or an encryption header. */
function isPemBodyLine(line: string): boolean {
  const t = line.trim()
  return (
    t === "" ||
    /^[A-Za-z0-9+/=]{16,}$/.test(t) ||
    /^[A-Za-z0-9+/]{1,15}={1,2}$/.test(t) ||
    /^(?:Proc-Type|DEK-Info):/.test(t)
  )
}

/**
 * Replaces private-key blocks with "[redacted]", one line at a time.
 * - A BEGIN marker is redacted through the next END marker only when that END
 *   is on the same line, or within PEM_MAX_BODY_LINES lines and every line
 *   between them, and the text before END on its line, looks like key body.
 *   A log that merely names both markers keeps the lines between them.
 * - Otherwise BEGIN is a lone marker: the rest of its line and the key-body
 *   lines after it are removed (at most PEM_MAX_BODY_LINES), so later output
 *   such as "exit code 0" stays.
 * - An END marker whose BEGIN was cut away takes the key-body lines before it;
 *   other text before it on its line is kept.
 */
function redactPrivateKeys(text: string): string {
  if (!text.includes("PRIVATE KEY-----")) return text
  const lines = text.split("\n")
  const endLines: number[] = []
  // Whether the text before the first END marker on an END line looks like key body.
  const endPrefixIsBody = new Map<number, boolean>()
  // nonBodyBefore[k]: how many of lines[0..k-1] do not look like key body.
  const nonBodyBefore = new Array<number>(lines.length + 1)
  nonBodyBefore[0] = 0
  lines.forEach((line, i) => {
    const end = line.includes("PRIVATE KEY-----") ? PEM_END.exec(line) : null
    if (end) {
      endLines.push(i)
      endPrefixIsBody.set(i, isPemBodyLine(line.slice(0, end.index)))
    }
    nonBodyBefore[i + 1] = nonBodyBefore[i] + (isPemBodyLine(line) ? 0 : 1)
  })
  let endPtr = 0
  const out: string[] = []
  let mode: "none" | "toEnd" | "body" = "none"
  let bodyLines = 0
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (mode === "body") {
      if (bodyLines < PEM_MAX_BODY_LINES && isPemBodyLine(line)) {
        bodyLines++
        continue
      }
      mode = "none"
    }
    if (!line.includes("PRIVATE KEY-----")) {
      if (mode === "none") out.push(line)
      continue
    }
    const startedInBlock = mode === "toEnd"
    let kept = ""
    let cursor = 0
    const markers = [...line.matchAll(PEM_MARKER)]
    let lastEndAt = -1
    for (const m of markers) if (m[1] === "END") lastEndAt = m.index ?? 0
    for (const m of markers) {
      const at = m.index ?? 0
      if (m[1] === "BEGIN" && mode === "none") {
        kept += line.slice(cursor, at) + REDACTED
        cursor = at + m[0].length
        if (lastEndAt > at) {
          // An END later on this line closes the block.
          mode = "toEnd"
          continue
        }
        while (endPtr < endLines.length && endLines[endPtr] <= i) endPtr++
        const nextEnd = endLines[endPtr]
        const spanIsKeyBody =
          nextEnd !== undefined &&
          nextEnd - i <= PEM_MAX_BODY_LINES &&
          nonBodyBefore[nextEnd] - nonBodyBefore[i + 1] === 0 &&
          endPrefixIsBody.get(nextEnd) === true
        mode = spanIsKeyBody ? "toEnd" : "body"
        bodyLines = 0
        if (mode === "body") break
      } else if (m[1] === "END" && mode === "toEnd") {
        cursor = at + m[0].length
        mode = "none"
      } else if (m[1] === "END" && mode === "none") {
        // The BEGIN line was cut away: drop the key body before this END line.
        if (kept === "" && cursor === 0) {
          let popped = 0
          while (popped < PEM_MAX_BODY_LINES && out.length > 0 && out[out.length - 1].trim() !== "" && isPemBodyLine(out[out.length - 1])) {
            out.pop()
            popped++
          }
        }
        const before = line.slice(cursor, at)
        kept += (isPemBodyLine(before) ? "" : before) + REDACTED
        cursor = at + m[0].length
      }
    }
    if (mode === "none") kept += line.slice(cursor)
    if (kept !== "" || !startedInBlock) out.push(kept)
  }
  return out.join("\n")
}

/** Redacts credentials in tool input or output sent to the judge. Linear time on any input. */
export function redactSecrets(text: string): string {
  let out = redactPrivateKeys(text)
  for (const [pattern, replacement] of SECRET_PATTERNS) out = out.replace(pattern, replacement)
  return out
}

/**
 * Context kept around each cut before redaction, so a secret that crosses the
 * final cut point is still seen whole and redacted, not left as a fragment.
 */
const REDACTION_CONTEXT_CHARS = 1_024

/** Longest tool-call input kept in a `[Tool call]` line. */
const TOOL_CALL_INPUT_MAX_CHARS = 600
/** Longest output kept in a `[Tool result]` line; the head and the tail are kept. */
const TOOL_RESULT_OUTPUT_MAX_CHARS = 4_000
/**
 * Share of a cut turn or tool result kept from the head; the tail gets the
 * rest, because it usually holds the outcome (done, tests pass, exit codes).
 */
const CUT_HEAD_SHARE = 0.3

function stringifyForHistory(value: unknown): string {
  if (typeof value === "string") return value
  if (value === undefined) return ""
  try {
    return JSON.stringify(value) ?? ""
  } catch {
    return String(value)
  }
}

/** Renders an AI SDK V3 tool-result output as text; attachments become short placeholders. */
function toolResultOutputText(output: unknown): { text: string; isError: boolean } {
  if (typeof output === "string") return { text: output, isError: false }
  if (!output || typeof output !== "object") return { text: "", isError: false }
  const out = output as { type?: unknown; value?: unknown; reason?: unknown }
  switch (out.type) {
    case "text":
      return { text: stringifyForHistory(out.value), isError: false }
    case "error-text":
      return { text: stringifyForHistory(out.value), isError: true }
    case "json":
      return { text: stringifyForHistory(out.value), isError: false }
    case "error-json":
      return { text: stringifyForHistory(out.value), isError: true }
    case "execution-denied":
      return {
        text: typeof out.reason === "string" && out.reason ? `execution denied: ${out.reason}` : "execution denied",
        isError: true,
      }
    case "content": {
      const items = Array.isArray(out.value) ? out.value : []
      const chunks: string[] = []
      for (const item of items) {
        if (!item || typeof item !== "object") continue
        if ((item as any).type === "text" && typeof (item as any).text === "string") {
          chunks.push((item as any).text)
        } else if (typeof (item as any).type === "string") {
          // Never replay attachment data (base64, URLs, file ids) as text.
          chunks.push(`[${(item as any).type} omitted]`)
        }
      }
      return { text: chunks.join("\n"), isError: false }
    }
    default:
      return { text: "", isError: false }
  }
}

/** Characters that can belong to a token (base64, base64url, JWT, hex, key=value). */
const TOKEN_CHAR = /[A-Za-z0-9_\-.+/=]/

function isTokenChar(c: string | undefined): boolean {
  return c !== undefined && TOKEN_CHAR.test(c)
}

/**
 * Where a kept head that would end at `end` must end so it does not split a
 * run of token characters: a token longer than the redaction context is never
 * recognised whole near a cut, so its partial run is dropped. The scan stays
 * inside the kept head, so it is bounded by its length.
 */
function headEndOutsideTokenRun(text: string, end: number): number {
  if (end <= 0 || end >= text.length) return end
  if (!isTokenChar(text[end - 1]) || !isTokenChar(text[end])) return end
  let start = end
  while (start > 0 && isTokenChar(text[start - 1])) start--
  return start
}

/** Like headEndOutsideTokenRun, for where a kept tail starts. */
function tailStartOutsideTokenRun(text: string, start: number): number {
  if (start <= 0 || start >= text.length) return start
  if (!isTokenChar(text[start - 1]) || !isTokenChar(text[start])) return start
  let end = start
  while (end < text.length && isTokenChar(text[end])) end++
  return end
}

/**
 * Redacts the first `keepChars` of text. Only `keepChars` plus
 * REDACTION_CONTEXT_CHARS are read, so the cost does not grow with the text.
 * When redaction shortens that window, less is kept, so the kept part never
 * reaches the cut edge of the window, where a secret may be cut in half, and
 * the kept part never ends inside a run of token characters.
 */
function redactHead(text: string, keepChars: number): string {
  const window = text.slice(0, keepChars + REDACTION_CONTEXT_CHARS)
  const redacted = redactSecrets(window)
  const cut = text.length > window.length
  const end = cut ? Math.min(keepChars, Math.max(0, redacted.length - REDACTION_CONTEXT_CHARS)) : keepChars
  return redacted.slice(0, headEndOutsideTokenRun(redacted, end))
}

/** Like redactHead, for the last `keepChars` of text. */
function redactTail(text: string, keepChars: number): string {
  const windowStart = Math.max(0, text.length - keepChars - REDACTION_CONTEXT_CHARS)
  const redacted = redactSecrets(text.slice(windowStart))
  const minStart = windowStart > 0 ? REDACTION_CONTEXT_CHARS : 0
  const start = Math.max(minStart, redacted.length - keepChars)
  return redacted.slice(tailStartOutsideTokenRun(redacted, start))
}

/**
 * Cuts text to about `maxChars` (a short head and a longer tail), redacting
 * only what is kept. Redaction can make the result a few characters longer
 * than `maxChars`; the line budget allows for it.
 */
function cutAndRedact(text: string, maxChars: number): string {
  if (text.length <= maxChars) return redactSecrets(text)
  const headChars = Math.floor(maxChars * CUT_HEAD_SHARE)
  const tailChars = maxChars - headChars
  const marker = `\n... [${text.length - maxChars} chars truncated] ...\n`
  return `${redactHead(text, headChars)}${marker}${redactTail(text, tailChars)}`
}

function toolCallLine(part: any): string {
  const name = typeof part.toolName === "string" && part.toolName ? part.toolName : "unknown"
  const raw = stringifyForHistory(part.input).trim()
  let input = raw.length <= TOOL_CALL_INPUT_MAX_CHARS ? redactSecrets(raw) : redactHead(raw, TOOL_CALL_INPUT_MAX_CHARS)
  if (raw.length > TOOL_CALL_INPUT_MAX_CHARS || input.length > TOOL_CALL_INPUT_MAX_CHARS) {
    input = `${input.slice(0, TOOL_CALL_INPUT_MAX_CHARS)}${HANDOFF_TRUNCATION_MARKER}`
  }
  return `[Tool call ${name}]: ${indentToolBody(escapeForgedLineStarts(input))}`
}

function toolResultLine(part: any): string {
  const name = typeof part.toolName === "string" && part.toolName ? part.toolName : "unknown"
  const { text, isError } = toolResultOutputText(part.output)
  const body = escapeForgedLineStarts(cutAndRedact(text.trim(), TOOL_RESULT_OUTPUT_MAX_CHARS))
  return `[Tool result ${name}${isError ? " (error)" : ""}]: ${indentToolBody(body) || "(no output)"}`
}

/**
 * Renders one message as history lines in part order: text runs become one
 * `[Historical user|assistant]` line, each tool call and tool result its own
 * line. Reasoning, files and approval parts are dropped.
 */
function historyLinesWithToolEvidence(msg: LanguageModelV3Prompt[number]): string[] {
  const lines: string[] = []
  if (!Array.isArray(msg.content)) return lines
  const label = msg.role === "user" ? "[Historical user]" : "[Historical assistant]"
  let textRun: string[] = []
  const flushText = () => {
    if (textRun.length > 0) lines.push(`${label}: ${escapeForgedLineStarts(textRun.join("\n"))}`)
    textRun = []
  }
  for (const part of msg.content as readonly any[]) {
    if (!part || typeof part !== "object") continue
    if (part.type === "text" && msg.role !== "tool") {
      if (typeof part.text === "string" && part.text.trim()) textRun.push(part.text.trim())
      continue
    }
    if (part.type === "tool-call") {
      flushText()
      lines.push(toolCallLine(part))
      continue
    }
    if (part.type === "tool-result") {
      flushText()
      lines.push(toolResultLine(part))
    }
  }
  flushText()
  return lines
}

function isCompactionCheckpointLine(line: string): boolean {
  return (
    line.includes("<conversation-checkpoint>") ||
    line.includes("[Prior conversation summary]\n") ||
    line.endsWith("[Prior conversation checkpoint]")
  )
}

const HISTORY_TEXT_LINE = /^\[Historical (?:user|assistant)\]: /

/**
 * Only `[Historical user|assistant]` text lines may hold a compaction
 * checkpoint; a tool call or tool result that quotes one never takes the pin.
 */
function isCheckpointCandidate(line: string): boolean {
  return HISTORY_TEXT_LINE.test(line) && isCompactionCheckpointLine(line)
}

function trimOverBudgetLine(line: string, budget: number): string | undefined {
  if (budget <= HANDOFF_TRUNCATION_MARKER.length + 2) return undefined
  const allowed = budget - HANDOFF_TRUNCATION_MARKER.length - 2
  // For an oversized `<conversation-checkpoint>`, preserve `<summary>...</summary>`
  // at the top and keep the *tail* of `<recent-context>` (newest turns) instead of
  // chopping off the end where the latest user state lives.
  // The kept tail starts a new line after the marker, possibly mid-line, so its
  // first line is escaped too; one character is reserved for that escape.
  const checkpoint = isCheckpointCandidate(line)
  const summaryEnd = line.indexOf("</summary>")
  if (checkpoint && summaryEnd !== -1 && line.includes("<conversation-checkpoint>")) {
    const headEnd = summaryEnd + "</summary>".length
    if (headEnd < allowed - 32) {
      const head = line.slice(0, headEnd)
      const tailBudget = Math.max(0, allowed - head.length - 2)
      const tail = line.slice(Math.max(headEnd, line.length - tailBudget))
      return `${head}${HANDOFF_TRUNCATION_MARKER}\n${escapeForgedLineStart(tail)}`
    }
  }
  if (checkpoint) {
    return `${line.slice(0, allowed)}${HANDOFF_TRUNCATION_MARKER}`
  }
  // A cut turn keeps a short head (its label and opening) and a longer tail,
  // where the outcome ("done", "tests pass", "exit 0") usually is.
  const kept = Math.max(0, allowed - 2)
  const headChars = Math.floor(kept * CUT_HEAD_SHARE)
  const tailChars = kept - headChars
  const tail = tailChars > 0 ? line.slice(line.length - tailChars) : ""
  return `${line.slice(0, headChars)}${HANDOFF_TRUNCATION_MARKER}\n${escapeForgedLineStart(tail)}`
}

/**
 * T3-Code-style `create_with_handoff` prompt builder (v0.2.0).
 * Plain-text-only handoff: ONLY `[Historical user]` / `[Historical assistant]`
 * text turns (capped at `maxChars`, default 16,000), dropping all reasoning,
 * tool calls, tool results, schemas, todos, and approvals — followed by the
 * latest raw user prompt + attachments. Zero `<workspace_tools_bridge>`,
 * zero OpenCode system prompt, zero tool schema injection.
 * With `includeToolEvidence`, tool calls and tool results are also kept, as
 * compact `[Tool call]` / `[Tool result]` text lines under the same budget.
 */
export function buildTextOnlyHandoffPromptBlocks(
  prompt: LanguageModelV3Prompt,
  options?: {
    readonly maxChars?: number
    /**
     * Also replay tool calls and tool results as `[Tool call]` / `[Tool result]`
     * text lines. Used for `generate` requests, where the /goal judge must see
     * command output, not only the assistant's claims about it.
     */
    readonly includeToolEvidence?: boolean
  },
): AcpContentBlock[] {
  const maxChars = options?.maxChars ?? 16_000
  const includeToolEvidence = options?.includeToolEvidence === true
  const header = includeToolEvidence ? TOOL_EVIDENCE_HANDOFF_HEADER : TEXT_ONLY_HANDOFF_HEADER
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) {
    return [{ type: "text", text: "Continue." }]
  }
  const { priorMsgs, trailingUserMsgs } = splitTrailingUserMessages(nonSystem)

  const lines: string[] = []
  for (const msg of priorMsgs) {
    const replayable = msg.role === "user" || msg.role === "assistant" || (includeToolEvidence && msg.role === "tool")
    if (!replayable) continue
    // Local plugin status/cooldown notices are harness output, not conversation
    // history — never send them upstream as `[Historical assistant]` lines.
    if (isLocalStatusMessage(msg as any)) continue
    if (includeToolEvidence) {
      lines.push(...historyLinesWithToolEvidence(msg))
      continue
    }
    const text = extractHistoryText(msg)
    if (!text) continue
    lines.push(msg.role === "user" ? `[Historical user]: ${text}` : `[Historical assistant]: ${text}`)
  }

  // Newest-first budget: drop oldest non-checkpoint lines first so the latest
  // compaction checkpoint summary survives alongside the newest turns.
  const framingOverhead = header.length
  const budget = Math.max(0, maxChars - framingOverhead)
  let total = lines.reduce((sum, l) => sum + l.length + 2, 0)
  const omitted = total > budget
  let pinnedCheckpointIdx = -1
  for (let i = lines.length - 1; i >= 0; i--) {
    if (isCheckpointCandidate(lines[i])) {
      pinnedCheckpointIdx = i
      break
    }
  }
  // A large checkpoint must not evict the turns that came after it. Any
  // checkpoint form is capped so the newer lines keep at least
  // NEWER_LINES_BUDGET_SHARE of the budget (or all of their size, if smaller).
  // The <conversation-checkpoint> form is trimmed further, to the room the
  // newer lines leave, but not below CHECKPOINT_BUDGET_SHARE or its summary.
  // Other forms are only cut as far as the newer lines' reserve requires.
  if (pinnedCheckpointIdx !== -1 && pinnedCheckpointIdx < lines.length - 1 && total > budget) {
    const afterTotal = lines.slice(pinnedCheckpointIdx + 1).reduce((sum, l) => sum + l.length + 2, 0)
    const checkpoint = lines[pinnedCheckpointIdx]
    const newerReserve = Math.min(afterTotal, Math.floor(budget * NEWER_LINES_BUDGET_SHARE))
    const reserveCap = budget - newerReserve
    let checkpointCap = reserveCap
    const summaryEnd = checkpoint.indexOf("</summary>")
    if (checkpoint.includes("<conversation-checkpoint>") && summaryEnd !== -1) {
      // Avoid cutting into <summary>: leave room for it plus a short recent-context tail.
      const summaryRoom = summaryEnd + "</summary>".length + HANDOFF_TRUNCATION_MARKER.length + 2 + 128
      const preferredCap = Math.max(Math.floor(budget * CHECKPOINT_BUDGET_SHARE), budget - afterTotal, summaryRoom)
      checkpointCap = Math.min(preferredCap, reserveCap)
    }
    if (checkpoint.length + 2 > checkpointCap) {
      const trimmed = trimOverBudgetLine(checkpoint, checkpointCap)
      if (trimmed !== undefined) {
        lines[pinnedCheckpointIdx] = trimmed
        total -= checkpoint.length - trimmed.length
      }
    }
  }
  while (lines.length > 1 && total > budget) {
    // Only the checkpoint and the newest turn are left: cut the newest turn to
    // fit rather than dropping it. Fall back to dropping it when no room is left.
    if (pinnedCheckpointIdx === 0 && lines.length === 2) {
      const trimmed = trimOverBudgetLine(lines[1], budget - (lines[0].length + 2))
      if (trimmed !== undefined) {
        total -= lines[1].length - trimmed.length
        lines[1] = trimmed
        break
      }
    }
    const dropIdx =
      pinnedCheckpointIdx === 0 && lines.length > 1 ? 1 : 0
    const [dropped] = lines.splice(dropIdx, 1)
    total -= dropped.length + 2
    if (pinnedCheckpointIdx > dropIdx) pinnedCheckpointIdx--
    else if (pinnedCheckpointIdx === dropIdx) pinnedCheckpointIdx = -1
  }
  if (lines.length === 1 && lines[0].length + 2 > budget) {
    const trimmed = trimOverBudgetLine(lines[0], budget)
    if (trimmed === undefined) {
      lines.length = 0
    } else {
      lines[0] = trimmed
    }
  }

  const blocks: AcpContentBlock[] = []
  const notice = omitted ? `${HANDOFF_OMISSION_NOTICE}\n` : ""
  if (lines.length > 0) {
    blocks.push({
      type: "text",
      text: `${header}\n${notice}${lines.join("\n\n")}\n`,
    })
  } else if (omitted && maxChars > header.length) {
    // Every history line was dropped: still say so, unless the budget cannot hold the header line.
    blocks.push({ type: "text", text: `${header}\n${notice}` })
  }

  const beforeUserCount = blocks.length
  appendUserMessagesBlocks(blocks, trailingUserMsgs)

  // If the session ended on an assistant/tool step (e.g. mid-turn failover)
  // with no trailing user message, still trigger continuation after the handoff.
  if (blocks.length === beforeUserCount) {
    blocks.push({ type: "text", text: "Continue." })
  }
  return blocks
}

/**
 * Removes any line matching internal OpenCode signatures from arbitrary text (prompts or tool metadata).
 */
export function stripUnsafeInternalLines(text: string): string {
  return text
    .split(/\r?\n/)
    .filter((line) => !UNSAFE_INTERNAL_SIGNATURE.test(line))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
}

/**
 * Strips OpenCode's internal `opencode` Code Mode namespace (`session_move`, worktrees, etc.)
 * without modifying or obfuscating strings.
 */
export function stripInternalOpencodeNamespace(codemodeText: string): string {
  const lines = codemodeText.split(/\r?\n/)
  const kept: string[] = []
  let skippingNamespace = false

  for (const line of lines) {
    if (skippingNamespace) {
      if (line.startsWith("  ") || line.startsWith("\t")) {
        continue
      }
      skippingNamespace = false
    }

    if (/^- opencode(?:\b|[(:])/.test(line)) {
      skippingNamespace = true
      continue
    }

    if (UNSAFE_INTERNAL_SIGNATURE.test(line)) {
      continue
    }

    kept.push(line)
  }

  return kept
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
}

/**
 * Extracts only user-owned workspace context (`AGENTS.md`, skills, MCP guidance, and
 * non-internal Code Mode tool namespaces) from OpenCode's `system` parts.
 */
export function extractSafeAcpContext(systemParts: ReadonlyArray<any>): string {
  const sections: string[] = []

  for (const part of systemParts) {
    const entries = part?.metadata?.experimental?.instructions
    if (!Array.isArray(entries)) continue

    for (const entry of entries) {
      const key = typeof entry?.key === "string" ? entry.key : ""
      if (!ALLOWED_INSTRUCTION_KEYS.has(key)) continue
      const rawText = typeof entry?.text === "string" ? entry.text : ""
      if (!rawText.trim()) continue

      const sectionText =
        key === "core/codemode" ? stripInternalOpencodeNamespace(rawText) : rawText.trim()
      if (sectionText) {
        sections.push(sectionText)
      }
    }
  }

  if (sections.length === 0) return ""

  return stripUnsafeInternalLines(sections.join("\n\n"))
}

/**
 * Extracts a stable SHA-256 fingerprint of the latest OpenCode compaction
 * checkpoint present in `prompt`, or `undefined` when no compaction checkpoint
 * is present.
 *
 * OpenCode represents compacted history either as a `<conversation-checkpoint>`
 * wrapper containing `<summary>` / "The following is a summary" (normal auto-
 * or manual-compaction turns) or as a native `{ type: "compaction" }` part
 * rewritten by `sanitizeForAcpModel` to `[Prior conversation summary]\n...` or
 * `[Prior conversation checkpoint]`.
 *
 * Comparing this fingerprint against the last compaction already applied to the
 * live ACP session lets the bridge soft-reset `agy acp` exactly once per
 * compaction (breaking the post-compaction token-carryover loop) while leaving
 * subsequent turns on the fresh compacted session untouched — even across
 * plugin reloads, server restarts, or compactions executed on another provider.
 */
const CONVERSATION_CHECKPOINT_RE =
  /<conversation-checkpoint>[\s\S]*?(?:<summary>|The following is a summary)[\s\S]*?(?:<\/conversation-checkpoint>|$)/g

export function extractCompactionCheckpointFingerprint(
  prompt: LanguageModelV3Prompt,
): string | undefined {
  let latestCheckpoint: string | undefined
  for (let idx = 0; idx < prompt.length; idx++) {
    const msg = prompt[idx]
    if (msg.role === "system" || !Array.isArray(msg.content)) continue
    for (const part of msg.content) {
      if (!part || typeof part !== "object" || part.type !== "text") continue
      const text = typeof (part as any).text === "string" ? (part as any).text : ""
      if (!text) continue
      CONVERSATION_CHECKPOINT_RE.lastIndex = 0
      let match: RegExpExecArray | null
      while ((match = CONVERSATION_CHECKPOINT_RE.exec(text)) !== null) {
        latestCheckpoint = match[0]
      }
      const trimmed = text.trim()
      if (trimmed.startsWith("[Prior conversation summary]\n")) {
        latestCheckpoint = trimmed
      } else if (trimmed === "[Prior conversation checkpoint]") {
        latestCheckpoint = `${trimmed}#${idx}`
      }
    }
  }
  if (!latestCheckpoint) return undefined
  return createHash("sha256").update(latestCheckpoint).digest("hex").slice(0, 32)
}

/**
 * Detects an OpenCode synthetic auto-resume prompt following a halted API error turn so the
 * bridge does not automatically replay an erroring request on server restart.
 */
export function isSyntheticRestartAfterError(prompt: LanguageModelV3Prompt): boolean {
  const nonSystem = prompt.filter((m) => m.role !== "system")
  if (nonSystem.length === 0) return false

  const last = nonSystem[nonSystem.length - 1]
  if (last.role !== "user") return false

  const lastText = last.content
    .filter(
      (p): p is { type: "text"; text: string } =>
        p.type === "text" && typeof p.text === "string",
    )
    .map((p) => p.text)
    .join("\n")

  if (!lastText.includes("The server restarted while you were working.")) return false

  for (let i = nonSystem.length - 2; i >= 0; i--) {
    const msg = nonSystem[i]
    if (msg.role !== "assistant") continue
    const assistantText = msg.content
      .filter(
        (p): p is { type: "text"; text: string } =>
          p.type === "text" && typeof p.text === "string",
      )
      .map((p) => p.text)
      .join("\n")
    return (
      assistantText.includes("Antigravity ACP halted") ||
      STREAMED_API_ERROR_PATTERN.test(assistantText)
    )
  }

  return false
}
