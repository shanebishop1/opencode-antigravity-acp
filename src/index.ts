import { Plugin } from "@opencode/plugin/effect"
import { Effect, Stream } from "effect"
import type { AcpDiscoveredModel } from "./acp-client.js"
import {
  ACP_PROVIDER_ID,
  sanitizeForAcpModel,
  sanitizeForNonAcpModel,
} from "./history-sanitizer.js"
import { AcpRpc } from "./rpc.js"
import { SessionBridgeManager } from "./session-bridge.js"

function buildModelEntries(models: readonly AcpDiscoveredModel[], bridgeGeneration: string): any[] {
  return models.map((m) => ({
    id: m.id,
    modelID: m.id,
    providerID: ACP_PROVIDER_ID,
    type: "chat",
    family: m.family ?? m.id,
    name: m.name,
    package: "aisdk:antigravity-acp",
    // Per-bridge-generation marker. OpenCode caches LanguageModelV3 objects
    // keyed by {providerID, id, modelID, package, settings, headers, body,
    // limit} and never evicts on plugin reload, so a reloaded plugin would
    // otherwise keep resolving to the disposed bridge's stale LM. Bumping this
    // inert settings field forces a cache miss so turns resolve to the live
    // bridge. Ignored semantically (our sdk/language hooks override everything).
    settings: { antigravityBridgeGeneration: bridgeGeneration },
    capabilities: {
      tools: true,
      input: ["text", "image"],
      output: ["text"],
    },
    variants: m.variants.map((v) => ({ id: v.id })),
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: {
      context: 1048576,
      output: 65536,
    },
  }))
}

const OPENCODE_FIRST_MESSAGE_RE = /<message>([\s\S]*)<\/message>/i
const OPENCODE_CONVERSATION_RETITLE_RE = /<conversation>[\s\S]*<\/conversation>[\s\S]*\bCurrent title:/i
const OPENCODE_RETITLE_RE = /(?:<conversation>[\s\S]*?<\/conversation>|\bCurrent title:)/i

export function summarizeTitleFromMessages(messages: readonly any[]): string | undefined {
  let hasNonTextUserPart = false
  for (const msg of messages) {
    if (msg?.role !== "user" || !Array.isArray(msg.content)) continue
    const raw = msg.content
      .filter((p: any) => p?.type === "text" && typeof p.text === "string")
      .map((p: any) => p.text)
      .join(" ")
    if (raw.trim()) {
      // Re-title prompt carrying both <conversation> and "Current title:" wins even
      // if the quoted conversation itself contains a literal "<message>...</message>".
      if (OPENCODE_CONVERSATION_RETITLE_RE.test(raw)) return ""
      // Check OpenCode's first-message wrapper before loose re-title markers so a first
      // user message mentioning "Current title:" or <conversation> isn't misclassified.
      const firstMatch = OPENCODE_FIRST_MESSAGE_RE.exec(raw)
      if (firstMatch) {
        const text = firstMatch[1].replace(/\s+/g, " ").trim()
        if (!text) return ""
        return text.length > 60 ? `${text.slice(0, 57)}...` : text
      }
      // OpenCode re-title prompts carry the existing conversation + "Current title:".
      // Return empty string so OpenCode skips calling the model without overwriting the title.
      if (OPENCODE_RETITLE_RE.test(raw)) return ""
      const text = raw.replace(/\s+/g, " ").trim()
      if (text) return text.length > 60 ? `${text.slice(0, 57)}...` : text
    }
    if (msg.content.some((p: any) => p?.type !== "text")) hasNonTextUserPart = true
  }
  // An image- or file-only first message still gets a local title instead of an ACP turn.
  return hasNonTextUserPart ? "Attachment" : undefined
}

/**
 * The model the session has selected now, or undefined when it cannot be read. A failure to read is never
 * an error here: the caller falls back to its safe default.
 */
export function currentSessionModel(
  ctx: any,
  sessionID: string,
): Effect.Effect<{ providerID: string; id: string } | undefined> {
  if (typeof ctx?.session?.get !== "function" || typeof sessionID !== "string") return Effect.succeed(undefined)
  return Effect.suspend(() => ctx.session.get({ sessionID }) as Effect.Effect<any, unknown>).pipe(
    Effect.map((info: any) => {
      const model = info?.model ?? info?.data?.model
      return typeof model?.providerID === "string" && typeof model?.id === "string"
        ? { providerID: model.providerID, id: model.id }
        : undefined
    }),
    Effect.catch(() => Effect.succeed(undefined)),
    Effect.catchDefect(() => Effect.succeed(undefined)),
  )
}

export default Plugin.define({
  id: ACP_PROVIDER_ID,
  effect: (ctx) =>
    Effect.gen(function* () {
      const bridgeGeneration = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
      const bridge = new SessionBridgeManager(ctx, ctx.location.directory, undefined, {
        onCatalogChanged: () => {
          Effect.runFork(ctx.provider.reload().pipe(Effect.catch(() => Effect.void)))
        },
      })

      yield* Effect.addFinalizer(() => Effect.promise(() => bridge.disposeAll()))

      const cacheStatus = yield* Effect.promise(() => bridge.loadCachedModels())

      yield* ctx.provider.transform((editor) => {
        if (editor.get(ACP_PROVIDER_ID as any)) {
          editor.remove(ACP_PROVIDER_ID as any)
        }
        editor.add({
          info: {
            id: ACP_PROVIDER_ID as any,
            name: "Antigravity (ACP)",
            activation: "enabled",
            package: "aisdk:antigravity-acp",
          } as any,
          models: buildModelEntries(bridge.getModels(), bridgeGeneration) as any,
        })
      })

      // Both sdk and language AISDK hooks are required when using "aisdk:antigravity-acp"
      yield* ctx.aisdk.hook(
        "sdk",
        (input) =>
          Effect.sync(() => {
            input.sdk = {
              languageModel: (id: string) => bridge.createLanguageModel(id),
            }
          }),
        { providerID: ACP_PROVIDER_ID as any },
      )

      yield* ctx.aisdk.hook(
        "language",
        (input) =>
          Effect.sync(() => {
            const id = String(input.model.modelID ?? input.model.id)
            input.language = bridge.createLanguageModel(id)
          }),
        { providerID: ACP_PROVIDER_ID as any },
      )

      // Thin ACP: zero outer-harness prompt injection. Snapshot the live tool
      // catalog for the Code Mode MCP relay (default), then always clear outer
      // system instructions. `input.tools` is preserved in Code Mode so
      // `mcp_oc_*` round-trips are permitted, cleared (`{}`) in Pure ACP
      // opt-out (schemas are never injected either way).
      yield* ctx.session.hook("context", (input) =>
        Effect.sync(() => {
          if (input.model.providerID === ACP_PROVIDER_ID) {
            sanitizeForAcpModel(input.messages as any[])
            // Host mode: OpenCode's system prompt goes to agy through session/new
            // `_meta` (agy's own prompt sections are removed). Otherwise none is sent.
            const systemText = bridge.hostAgent
              ? input.system
                  .map((part) => (typeof part?.text === "string" ? part.text : ""))
                  .filter((text) => text.trim().length > 0)
                  .join("\n\n")
              : ""
            bridge.updateContextSnapshot(input.sessionID, {
              systemText,
              agent: input.agent,
              tools: input.tools,
            })
            input.system = []
            // Only clear OpenCode's request tool allowlist in Pure ACP mode;
            // when + Code Mode is enabled, OpenCode needs `input.tools` intact
            // so `mcp_oc_*` tool-call round-trips (e.g. `execute`) are permitted
            // (our `doStream` ignores `options.tools` and never injects schemas).
            // Pure ACP still keeps `question` so agy's ask_question can be answered.
            if (!bridge.getState(input.sessionID).codeModeEnabled) {
              const question = input.tools.question
              input.tools = question ? { question } : {}
            }
          } else {
            bridge.clearAwaitingSteer(input.sessionID)
            sanitizeForNonAcpModel(input.messages as any[])
          }
        }),
      )

      // Compaction, generate and title requests do not run `context`: the host hands their message list to
      // their own hook. Sanitize both non-ACP models (strip ACP-hosted tool calls) and ACP models (rewrite
      // native compaction/effort parts cleanly before ephemeral compaction/generate/title turns).
      const sanitizeAuxiliary = (input: {
        readonly model: { readonly providerID: string }
        messages: unknown[]
      }) =>
        Effect.sync(() => {
          if (input.model.providerID === ACP_PROVIDER_ID) {
            sanitizeForAcpModel(input.messages as any[])
          } else {
            sanitizeForNonAcpModel(input.messages as any[])
          }
        })
      yield* ctx.session.hook("compaction", sanitizeAuxiliary)
      yield* ctx.session.hook("generate", sanitizeAuxiliary)
      yield* ctx.session.hook("title", sanitizeAuxiliary)

      // Pass exact sessionID, request kind, and selected variant into LanguageModelV3.doStream via headers
      yield* ctx.session.hook(
        "model.request",
        (input) =>
          Effect.sync(() => {
            input.headers["x-opencode-session-id"] = input.sessionID
            input.headers["x-opencode-request-kind"] = input.kind
            input.headers["x-opencode-agent"] = input.agent
            input.headers["x-opencode-variant"] = input.model.variant ?? ""
          }),
        { providerID: ACP_PROVIDER_ID as any },
      )

      // Avoid burning an ACP session/turn just to auto-title new threads.
      // Record derived fallback titles so agy's real `session_info_update` AI title
      // can upgrade the fallback ~1-2s later without overwriting user-renamed titles.
      yield* ctx.session.hook(
        "title",
        (input) =>
          Effect.sync(() => {
            if (input.result !== undefined) return
            const derived = summarizeTitleFromMessages(input.messages as any[])
            if (derived !== undefined) {
              input.result = derived
              if (derived.length > 0) {
                bridge.recordFallbackTitle(input.sessionID, derived)
              }
            }
          }),
        { providerID: ACP_PROVIDER_ID as any },
      )

      // Never let OpenCode Core blindly auto-retry Antigravity ACP quota/cooldown
      // errors against Google. Downstream fallback plugins (like exaskill.model-fallback)
      // register after provider hooks, so they still see the quota error, switch to
      // another provider, and override `decision` to retry immediately on the fallback.
      // OpenCode runs every retry hook on one decision object, and the last writer wins. A fallback plugin that
      // loads before this package (any file plugin does) sets `retry: true` after switching the session to
      // another provider; vetoing then would cancel that retry and fail the turn. So veto only while the session
      // is still on Antigravity: that is the blind retry against Google this hook exists to stop. When the
      // session's model cannot be read, veto (the old, safe behaviour).
      yield* ctx.session.hook(
        "retry",
        (input: any) =>
          Effect.gen(function* () {
            const msg = typeof input?.error?.message === "string" ? input.error.message : ""
            const quota =
              input?.error?.type === "provider.quota" ||
              input?.error?.type === "provider.rate-limit" ||
              /Antigravity ACP quota/i.test(msg)
            if (!quota) return
            if (input?.decision?.retry === true) {
              const current = yield* currentSessionModel(ctx, input.sessionID)
              if (current !== undefined && current.providerID !== ACP_PROVIDER_ID) return
            }
            input.decision = { retry: false }
          }),
        { providerID: ACP_PROVIDER_ID as any },
      )

      yield* ctx.rpc.register(AcpRpc, {
        getState: (input) => {
          const { sessionID } = input as { sessionID: string }
          return Effect.sync(() => bridge.getState(sessionID))
        },
        setMode: (input) => {
          const { sessionID, mode } = input as {
            sessionID: string
            mode: "auto" | "accept-edits" | "default" | "plan"
          }
          return Effect.promise(() => bridge.setMode(sessionID, mode))
        },
        setCodeMode: (input) => {
          const { sessionID, codeModeEnabled } = input as {
            sessionID: string
            codeModeEnabled: boolean
          }
          return Effect.promise(() => bridge.setCodeMode(sessionID, codeModeEnabled))
        },
        resetSession: (input) => {
          const { sessionID } = input as { sessionID: string }
          return Effect.promise(() => bridge.resetSession(sessionID))
        },
        warmSession: (input) => {
          const { sessionID } = input as { sessionID?: string }
          return Effect.promise(() => bridge.warmSession(sessionID))
        },
        reloadModels: () =>
          Effect.gen(function* () {
            const { models } = yield* Effect.promise(() => bridge.refreshModels({ force: true }))
            yield* ctx.provider.reload()
            return { modelCount: models.length }
          }).pipe(Effect.orDie),
      })

      if (cacheStatus.stale) {
        yield* Effect.forkScoped(
          Effect.promise(() => bridge.refreshModelsInBackground()).pipe(
            Effect.catch(() => Effect.void),
          ),
        )
      }

      // Track prompt admission synchronously so mid-turn steer messages yield cleanly
      // without ever racing the current turn's own origin prompt.
      yield* ctx.session.hook("prompt", (input) =>
        Effect.sync(() => {
          bridge.recordPromptHook(input.sessionID, input.messageID, input.delivery)
        }),
      )

      // Ensure Stop / Esc / failures / session deletion interrupt or dispose `agy acp` cleanly,
      // and yield active ACP turns at safe tool boundaries when a steer inbox item arrives.
      yield* Effect.forkScoped(
        ctx.event
          .subscribe({
            types: [
              "session.execution.interrupted",
              "session.execution.failed",
              "session.deleted",
              "session.inbox.enqueued",
              "session.inbox.delivery.changed",
              "session.inbox.delivered",
              "session.inbox.cancelled",
            ],
          })
          .pipe(
            Stream.runForEach((evt: any) => {
              const sid = evt?.data?.sessionID
              if (typeof sid !== "string" || sid.length === 0 || !bridge.hasSession(sid)) {
                return Effect.void
              }
              return Effect.promise(async () => {
                if (evt.type === "session.deleted") {
                  await bridge.deleteSession(sid)
                  return
                }
                if (evt.type === "session.inbox.delivered") {
                  const inboxID = evt?.data?.inboxID
                  if (typeof inboxID === "string" && inboxID.length > 0) {
                    bridge.handleInboxSettled(sid, inboxID)
                  }
                  return
                }
                if (evt.type === "session.inbox.cancelled") {
                  const inboxID = evt?.data?.inboxID
                  if (typeof inboxID === "string" && inboxID.length > 0) {
                    bridge.handleInboxCancelled(sid, inboxID)
                  }
                  return
                }
                if (evt.type === "session.inbox.delivery.changed") {
                  const inboxID = evt?.data?.inboxID
                  const delivery = evt?.data?.delivery
                  if (delivery === "steer") {
                    bridge.requestSteer(sid, typeof inboxID === "string" ? inboxID : undefined)
                  } else if (typeof inboxID === "string" && inboxID.length > 0) {
                    bridge.handleInboxCancelled(sid, inboxID)
                  }
                  return
                }
                if (evt.type === "session.inbox.enqueued") {
                  const inboxID = evt?.data?.inboxID
                  const delivery = evt?.data?.item?.delivery
                  if (delivery === "steer") {
                    bridge.requestSteer(sid, typeof inboxID === "string" ? inboxID : undefined)
                  }
                  return
                }
                await bridge.handleInterrupt(
                  sid,
                  evt.type === "session.execution.interrupted"
                    ? "Interrupted by user"
                    : "Session execution failed",
                  false,
                  typeof evt?.created === "number" && evt.created > 1e12
                    ? { eventCreatedAt: evt.created }
                    : undefined,
                )
              })
            }),
            Effect.catch(() => Effect.void),
          ),
      )

      yield* Effect.logInfo("Antigravity ACP plugin loaded", {
        directory: ctx.location.directory,
        models: bridge.getModels().length,
      })
    }).pipe(Effect.orDie),
})
