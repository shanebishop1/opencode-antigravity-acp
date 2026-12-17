import { afterEach, beforeEach, describe, expect, test } from "bun:test"
import { Effect } from "effect"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import {
  buildAgySpawnArgs,
  buildAgySpawnEnv,
  buildAgySpawnOptions,
  resolveAgyGeminiDir,
  type AcpProcessOptions,
} from "../src/acp-client.js"
import {
  buildTextOnlyHandoffPromptBlocks,
  extractCompactionCheckpointFingerprint,
} from "../src/history-sanitizer.js"
import { summarizeTitleFromMessages } from "../src/index.js"
import { SessionBridgeManager } from "../src/session-bridge.js"
import { buildSessionSpawnEnv, resolveSessionEnv } from "../src/session-env.js"

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

function makeFakeCtx(opts?: {
  sessionInfo?: Record<string, any>
  instructions?: () => Array<{ key: string; value: string }>
  onTitleUpdate?: (title: string) => void
  currentTitle?: () => string | undefined
}) {
  const store = new Map<string, unknown>()
  const ctx: any = {
    location: { directory: "/tmp/acp-city-test" },
    options: {},
    storage: {
      get: (k: string) => Effect.sync(() => store.get(k)),
      set: (k: string, v: unknown) => Effect.sync(() => void store.set(k, v)),
      remove: (k: string) => Effect.sync(() => void store.delete(k)),
    },
    session: {
      get: () =>
        Effect.sync(() => ({
          title: opts?.currentTitle?.(),
          location: { directory: "/tmp/acp-city-test" },
          ...(opts?.sessionInfo ?? {}),
        })),
      update: ({ title }: { title: string }) =>
        Effect.sync(() => {
          opts?.onTitleUpdate?.(title)
        }),
      instructions: opts?.instructions
        ? {
            entry: {
              list: () => Effect.sync(() => opts.instructions!()),
            },
          }
        : undefined,
    },
    permission: {
      assert: () => Effect.void,
    },
  }
  return { ctx, store }
}

async function consumeStream(stream: ReadableStream<any>): Promise<any[]> {
  const parts: any[] = []
  const reader = stream.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
  }
  return parts
}

// A real ~/.config/opencode/antigravity-acp-preamble.md must not leak into
// prompt assertions (plugin.test.ts and host-agent.test.ts do the same).
let previousPreamble: string | undefined
beforeEach(() => {
  previousPreamble = process.env.ANTIGRAVITY_ACP_PREAMBLE
  process.env.ANTIGRAVITY_ACP_PREAMBLE = "off"
})
afterEach(() => {
  if (previousPreamble === undefined) delete process.env.ANTIGRAVITY_ACP_PREAMBLE
  else process.env.ANTIGRAVITY_ACP_PREAMBLE = previousPreamble
})

describe("City session environment & --gemini-dir isolation", () => {
  test("resolveAgyGeminiDir and buildAgySpawnEnv preserve isolated City HOME/XDG while passing --gemini-dir", () => {
    const cityEnv = {
      HOME: "/Users/ezeke/.local/share/exac/exac-1/home",
      XDG_CONFIG_HOME: "/Users/ezeke/.local/share/exac/exac-1/home/.config",
      XDG_DATA_HOME: "/Users/ezeke/.local/share/exac/exac-1/home/.local/share",
      GC_AGENT: "mayor",
      GC_SESSION_ID: "e1-wisp-123",
      GEMINI_API_KEY: "should-be-scrubbed",
    }
    const geminiDir = resolveAgyGeminiDir(cityEnv, "/Users/ezeke")
    expect(geminiDir).toBe(path.join("/Users/ezeke", ".gemini"))

    const spawnEnv = buildAgySpawnEnv(cityEnv, "darwin", "oauth-personal", "/Users/ezeke")
    expect(spawnEnv.HOME).toBe("/Users/ezeke/.local/share/exac/exac-1/home")
    expect(spawnEnv.XDG_CONFIG_HOME).toBe("/Users/ezeke/.local/share/exac/exac-1/home/.config")
    expect(spawnEnv.GC_AGENT).toBe("mayor")
    expect(spawnEnv.GC_SESSION_ID).toBe("e1-wisp-123")
    expect(spawnEnv.GEMINI_API_KEY).toBeUndefined()

    const args = buildAgySpawnArgs(
      {
        cwd: "/Users/ezeke/exac-1/.gc/agents/mayor",
        env: cityEnv,
        homeDir: "/Users/ezeke",
        includeDefaultCustomizations: false,
        extraDirs: ["/Users/ezeke/exac-1"],
      },
      cityEnv,
    )
    expect(args).toContain("--gemini-dir")
    expect(args[args.indexOf("--gemini-dir") + 1]).toBe(path.join("/Users/ezeke", ".gemini"))
    expect(args).toContain("--add-dir")
    expect(args[args.indexOf("--add-dir") + 1]).toBe("/Users/ezeke/exac-1")

    const spawnOpts = buildAgySpawnOptions(
      {
        cwd: "/Users/ezeke/exac-1/.gc/agents/mayor",
        env: cityEnv,
        homeDir: "/Users/ezeke",
        authMethod: "oauth-personal",
      },
      "darwin",
    )
    expect((spawnOpts.env as any).HOME).toBe("/Users/ezeke/.local/share/exac/exac-1/home")
    expect((spawnOpts.env as any).GC_AGENT).toBe("mayor")
  })

  test("buildAgySpawnEnv falls back to homeDirOverride when source.HOME is absent", () => {
    const spawnEnv = buildAgySpawnEnv({ PATH: "/usr/bin" }, "linux", "oauth-personal", "/home/shane")
    expect(spawnEnv.HOME).toBe("/home/shane")
    expect(resolveAgyGeminiDir({ HOME: "/home/shane" }, "/home/shane")).toBeUndefined()
  })

  test("resolveSessionEnv loads private Exac session-env.json, builds extraDirs, and refuses symlinks/traversal", () => {
    const root = makeTempDir("acp-city-env-")
    try {
      const runsDir = path.join(root, "runs")
      const incDir = path.join(runsDir, "inc_abc123")
      const cityDir = path.join(root, "city")
      const gcHome = path.join(root, "gc-home")
      const cwdDir = path.join(cityDir, "agents", "mayor")
      fs.mkdirSync(incDir, { recursive: true })
      fs.mkdirSync(gcHome, { recursive: true })
      fs.mkdirSync(cwdDir, { recursive: true })

      const envPath = path.join(incDir, "session-env.json")
      fs.writeFileSync(
        envPath,
        JSON.stringify({
          GC_AGENT: "mayor",
          GC_SESSION_ID: "e1-wisp-mayor",
          GC_CITY: cityDir,
          GC_HOME: gcHome,
          EXAC_LOCAL: path.join(cityDir, "assets/exac/exac_local.py"),
          EXAC_MEMORY_BIND: path.join(cityDir, "assets/exac/gc_binding.py"),
          HOME: cwdDir, // same as cwd -> deduplicated out of extraDirs
        }),
        { mode: 0o600 },
      )

      const resolved = resolveSessionEnv(
        "ses_inc_abc123",
        { metadata: { exac_incarnation: "inc_abc123" } },
        { runsDir, cwd: cwdDir },
      )
      expect(resolved).toBeDefined()
      expect(resolved!.env.GC_AGENT).toBe("mayor")
      expect(resolved!.env.GC_SESSION_ID).toBe("e1-wisp-mayor")
      expect(resolved!.env.EXAC_LOCAL).toContain("exac_local.py")
      expect(resolved!.extraDirs).toContain(path.resolve(cityDir))
      expect(resolved!.extraDirs).toContain(path.resolve(gcHome))
      expect(resolved!.extraDirs).not.toContain(path.resolve(cwdDir))

      // Path traversal incarnation is rejected
      expect(
        resolveSessionEnv("ses_bad", { metadata: { exac_incarnation: "../inc_abc123" } }, { runsDir }),
      ).toBeUndefined()

      // World/group-readable session-env.json (0644) is rejected
      const looseInc = path.join(runsDir, "inc_loose")
      fs.mkdirSync(looseInc, { recursive: true })
      fs.writeFileSync(path.join(looseInc, "session-env.json"), JSON.stringify({ GC_AGENT: "mayor" }), {
        mode: 0o644,
      })
      fs.chmodSync(path.join(looseInc, "session-env.json"), 0o644)
      expect(
        resolveSessionEnv("ses_loose", { metadata: { exac_incarnation: "inc_loose" } }, { runsDir }),
      ).toBeUndefined()

      // Symlinked session-env.json is rejected
      const symInc = path.join(runsDir, "inc_sym")
      fs.mkdirSync(symInc, { recursive: true })
      fs.symlinkSync(envPath, path.join(symInc, "session-env.json"))
      expect(
        resolveSessionEnv("ses_sym", { metadata: { exac_incarnation: "inc_sym" } }, { runsDir }),
      ).toBeUndefined()

      // buildSessionSpawnEnv never leaks server-only credentials from hostEnv
      const spawnEnv = buildSessionSpawnEnv(resolved!.env, {
        CLAUDE_CODE_OAUTH_TOKEN: "secret-claude",
        CLIPROXY_API_KEY: "secret-proxy",
        OPENCODE_SERVER_PASSWORD: "secret-password",
        HTTPS_PROXY: "http://proxy:8080",
      })
      expect(spawnEnv.GC_AGENT).toBe("mayor")
      expect(spawnEnv.HTTPS_PROXY).toBe("http://proxy:8080")
      expect(spawnEnv.CLAUDE_CODE_OAUTH_TOKEN).toBeUndefined()
      expect(spawnEnv.CLIPROXY_API_KEY).toBeUndefined()
      expect(spawnEnv.OPENCODE_SERVER_PASSWORD).toBeUndefined()
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  test("resolveSessionEnv falls back to forked session .env file under activityRoot/forks", () => {
    const root = makeTempDir("acp-fork-env-")
    try {
      const forksDir = path.join(root, "forks")
      fs.mkdirSync(forksDir, { recursive: true })
      fs.writeFileSync(
        path.join(forksDir, "ses_fork123.env"),
        JSON.stringify({ GC_AGENT: "polecat", GC_SESSION_ID: "e1-fork-1" }),
        { mode: 0o600 },
      )
      const resolved = resolveSessionEnv("ses_fork123", {}, { activityRoot: root })
      expect(resolved?.env.GC_AGENT).toBe("polecat")
      expect(resolved?.env.GC_SESSION_ID).toBe("e1-fork-1")
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  test("SessionBridgeManager fails closed when a City session env file is missing", async () => {
    const { ctx } = makeFakeCtx({
      sessionInfo: { metadata: { exac_incarnation: "inc_missing" } },
    })
    let spawned = 0
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-city-test", undefined, {
      defaultCodeModeEnabled: false,
      resolveSessionEnv: () => undefined,
      createProc: () => {
        spawned++
        throw new Error("should not spawn")
      },
    })
    const lm = bridge.createLanguageModel("gemini-4-neon")
    await expect(
      lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
        headers: { "x-opencode-session-id": "ses_missing_env", "x-opencode-request-kind": "primary" },
      } as any),
    ).rejects.toThrow(/private session environment file is missing or invalid/i)
    expect(spawned).toBe(0)
    await bridge.disposeAll()
  })

  test("SessionBridgeManager skips warmSpare, passes session env, and respawns on env signature change", async () => {
    const root = makeTempDir("acp-bridge-env-")
    try {
      const runsDir = path.join(root, "runs")
      const incDir = path.join(runsDir, "inc_mayor")
      fs.mkdirSync(incDir, { recursive: true })
      const envFile = path.join(incDir, "session-env.json")
      fs.writeFileSync(
        envFile,
        JSON.stringify({ GC_AGENT: "mayor", GC_SESSION_ID: "e1-mayor-1" }),
        { mode: 0o600 },
      )

      const spawned: AcpProcessOptions[] = []
      const resumedIds: string[] = []
      let sessionCounter = 0

      const { ctx } = makeFakeCtx({
        sessionInfo: { metadata: { exac_incarnation: "inc_mayor" } },
      })

      const bridge = new SessionBridgeManager(ctx, "/tmp/acp-city-test", undefined, {
        defaultCodeModeEnabled: false,
        resolveSessionEnv: (sid, info, opts) =>
          resolveSessionEnv(sid, info, { ...opts, runsDir }),
        createProc: (opts) => {
          spawned.push(opts)
          let closed = false
          const proc: any = {
            get isClosed() {
              return closed
            },
            initialize: async () => ({}),
            authenticate: async () => ({}),
            newSession: async () => ({ sessionId: `acp-city-${++sessionCounter}` }),
            resumeSession: async (p: any) => {
              resumedIds.push(p.sessionId)
              return { sessionId: p.sessionId }
            },
            setModel: async () => ({}),
            setMode: async () => ({}),
            setConfigOption: async () => ({}),
            prompt: async (sid: string) => {
              opts.onUpdate?.(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "ok" },
              })
              return { stopReason: "end_turn" }
            },
            dispose: async () => {
              closed = true
            },
            killImmediate: () => {
              closed = true
            },
          }
          return proc
        },
      })

      // Pre-warm an env-less spare first; the City session must NOT claim it.
      await bridge.warmSession()
      expect(spawned.length).toBe(1)
      expect(spawned[0].env).toBeUndefined()

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res1 = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "wake 1" }] }],
        headers: { "x-opencode-session-id": "ses_mayor", "x-opencode-request-kind": "primary" },
      } as any)
      await consumeStream(res1.stream)

      expect(spawned.length).toBe(2)
      expect(spawned[0].sessionId).toBeUndefined()
      expect(spawned[1].sessionId).toBe("ses_mayor")
      expect(spawned[1].env?.GC_AGENT).toBe("mayor")
      expect(spawned[1].env?.GC_SESSION_ID).toBe("e1-mayor-1")
      expect(spawned[1].env?.OPENCODE_SESSION_ID).toBe("ses_mayor")

      // Update session-env.json on disk -> next turn must recycle proc & resume ACP session with new env
      fs.writeFileSync(
        envFile,
        JSON.stringify({ GC_AGENT: "mayor", GC_SESSION_ID: "e1-mayor-2" }),
        { mode: 0o600 },
      )
      const res2 = await lm.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "wake 1" }] },
          {
            role: "assistant",
            content: [{ type: "text", text: "ok", providerOptions: { "antigravity-acp": { acp: true } } }],
          },
          { role: "user", content: [{ type: "text", text: "wake 2" }] },
        ],
        headers: { "x-opencode-session-id": "ses_mayor", "x-opencode-request-kind": "primary" },
      } as any)
      await consumeStream(res2.stream)

      expect(spawned.length).toBe(3)
      expect(spawned[2].sessionId).toBe("ses_mayor")
      expect(spawned[2].env?.GC_SESSION_ID).toBe("e1-mayor-2")
      expect(spawned[2].env?.OPENCODE_SESSION_ID).toBe("ses_mayor")
      expect(resumedIds).toEqual(["acp-city-1"])

      await bridge.disposeAll()
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  test("SessionBridgeManager delivers explicit session instruction entries once per ACP session and redelivers on change", async () => {
    let entries = [
      { key: "exac-rig-guidance", value: "Rig rules here" },
      { key: "gas-city-prime", value: "You are the Mayor." },
    ]
    const sentPrompts: Array<Array<{ type: string; text?: string }>> = []

    const { ctx } = makeFakeCtx({
      instructions: () => entries,
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-city-test", undefined, {
      defaultCodeModeEnabled: false,
      resolveSessionEnv: () => undefined,
      createProc: (opts) => {
        let closed = false
        const proc: any = {
          get isClosed() {
            return closed
          },
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: "acp-ins-1" }),
          resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
          setModel: async () => ({}),
          setMode: async () => ({}),
          setConfigOption: async () => ({}),
          prompt: async (sid: string, blocks: any[]) => {
            sentPrompts.push(blocks)
            opts.onUpdate?.(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "done" },
            })
            return { stopReason: "end_turn" }
          },
          dispose: async () => {
            closed = true
          },
          killImmediate: () => {
            closed = true
          },
        }
        return proc
      },
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    // Turn 1: receives gas-city-prime first, then exac-rig-guidance, then user prompt
    const r1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "check inbox" }] }],
      headers: { "x-opencode-session-id": "ses_ins", "x-opencode-request-kind": "primary" },
    } as any)
    await consumeStream(r1.stream)
    expect(sentPrompts.length).toBe(1)
    expect(sentPrompts[0][0].text).toContain('<session_instructions name="gas-city-prime">')
    expect(sentPrompts[0][0].text!.indexOf("gas-city-prime")).toBeLessThan(
      sentPrompts[0][0].text!.indexOf("exac-rig-guidance"),
    )
    expect(sentPrompts[0][1].text).toBe("check inbox")

    // Turn 2 (unchanged instructions): does NOT re-send instructions
    const r2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "check inbox" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "done", providerOptions: { "antigravity-acp": { acp: true } } }],
        },
        { role: "user", content: [{ type: "text", text: "next wake" }] },
      ],
      headers: { "x-opencode-session-id": "ses_ins", "x-opencode-request-kind": "primary" },
    } as any)
    await consumeStream(r2.stream)
    expect(sentPrompts.length).toBe(2)
    expect(sentPrompts[1].length).toBe(1)
    expect(sentPrompts[1][0].text).toBe("next wake")

    // Turn 3 (instructions updated): re-delivers updated instructions
    entries = [{ key: "gas-city-prime", value: "You are the Mayor v2." }]
    const r3 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "check inbox" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "done", providerOptions: { "antigravity-acp": { acp: true } } }],
        },
        { role: "user", content: [{ type: "text", text: "next wake" }] },
        {
          role: "assistant",
          content: [{ type: "text", text: "done", providerOptions: { "antigravity-acp": { acp: true } } }],
        },
        { role: "user", content: [{ type: "text", text: "wake 3" }] },
      ],
      headers: { "x-opencode-session-id": "ses_ins", "x-opencode-request-kind": "primary" },
    } as any)
    await consumeStream(r3.stream)
    expect(sentPrompts.length).toBe(3)
    expect(sentPrompts[2][0].text).toContain("You are the Mayor v2.")
    expect(sentPrompts[2][1].text).toBe("wake 3")

    await bridge.disposeAll()
  })
})

describe("Title unwrapping & session_info_update upgrade (ses_d84bc5b93ffeRzf8UYHMBX7lJ2)", () => {
  test("unwraps OpenCode first-message <message> wrapper and skips re-title prompts", () => {
    const wrapped =
      "Here is the first message of the conversation:\n<message>\nFix the broken login redirect on mobile\n</message>\nReply with only the title."
    expect(
      summarizeTitleFromMessages([{ role: "user", content: [{ type: "text", text: wrapped }] }]),
    ).toBe("Fix the broken login redirect on mobile")

    const withLiteralPhrase =
      "Here is the first message of the conversation:\n<message>\nWhy does Current title: break?\n</message>\nReply with only the title."
    expect(
      summarizeTitleFromMessages([{ role: "user", content: [{ type: "text", text: withLiteralPhrase }] }]),
    ).toBe("Why does Current title: break?")

    const emptyWrapped =
      "Here is the first message of the conversation:\n<message>\n   \n</message>\nReply with only the title."
    expect(
      summarizeTitleFromMessages([{ role: "user", content: [{ type: "text", text: emptyWrapped }] }]),
    ).toBe("")

    const retitle =
      "Here is the conversation so far:\n<conversation>\nUser: hi\n</conversation>\nCurrent title: Old Title\nReply with only the title."
    expect(
      summarizeTitleFromMessages([{ role: "user", content: [{ type: "text", text: retitle }] }]),
    ).toBe("")
  })

  test("session_info_update upgrades plugin fallback title to AGY AI title without touching user-renamed titles", async () => {
    let currentTitle: string | undefined = "Fix the broken login redirect on mobile"
    const updates: string[] = []
    const { ctx } = makeFakeCtx({
      currentTitle: () => currentTitle,
      onTitleUpdate: (t) => {
        updates.push(t)
        currentTitle = t
      },
    })

    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-city-test", undefined, {
      defaultCodeModeEnabled: false,
      resolveSessionEnv: () => undefined,
      createProc: (opts) => {
        let closed = false
        let turn = 0
        const proc: any = {
          get isClosed() {
            return closed
          },
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: "acp-title-upgrade" }),
          resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
          setModel: async () => ({}),
          setMode: async () => ({}),
          setConfigOption: async () => ({}),
          prompt: async (sid: string) => {
            turn++
            if (turn === 1) {
              opts.onUpdate?.(sid, {
                sessionUpdate: "session_info_update",
                title: "Fixing Mobile Login Redirect",
              })
            } else {
              opts.onUpdate?.(sid, {
                sessionUpdate: "session_info_update",
                title: "Should Not Overwrite User Rename",
              })
            }
            opts.onUpdate?.(sid, {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "ok" },
            })
            return { stopReason: "end_turn" }
          },
          dispose: async () => {
            closed = true
          },
          killImmediate: () => {
            closed = true
          },
        }
        return proc
      },
    })

    bridge.recordFallbackTitle("ses_title_up", "Fix the broken login redirect on mobile")
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const r1 = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Fix the broken login redirect on mobile" }] }],
      headers: { "x-opencode-session-id": "ses_title_up", "x-opencode-request-kind": "primary" },
    } as any)
    await consumeStream(r1.stream)
    // Wait briefly for forked Effect title update
    await new Promise((r) => setTimeout(r, 30))
    expect(updates).toEqual(["Fixing Mobile Login Redirect"])
    expect(currentTitle).toBe("Fixing Mobile Login Redirect")

    // User manually renames the session -> later AGY title must NOT overwrite it
    currentTitle = "My Custom Session Name"
    const r2 = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Fix the broken login redirect on mobile" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "more" }] },
      ],
      headers: { "x-opencode-session-id": "ses_title_up", "x-opencode-request-kind": "primary" },
    } as any)
    await consumeStream(r2.stream)
    await new Promise((r) => setTimeout(r, 30))
    expect(updates).toEqual(["Fixing Mobile Login Redirect"])
    expect(currentTitle).toBe("My Custom Session Name")

    await bridge.disposeAll()
  })
})

describe("Isolated HOME file token storage & compaction/usage hardening", () => {
  test("buildAgySpawnEnv enables AGY_CLI_FORCE_FILE_TOKEN_STORAGE=1 only for isolated-HOME OAuth flows", () => {
    const isolated = buildAgySpawnEnv(
      { HOME: "/Users/ezeke/.local/share/exac/exac-1/home", GC_AGENT: "mayor" },
      "darwin",
      "oauth-personal",
      "/Users/ezeke",
    )
    expect(isolated.AGY_CLI_FORCE_FILE_TOKEN_STORAGE).toBe("1")
    expect(isolated.HOME).toBe("/Users/ezeke/.local/share/exac/exac-1/home")

    // Caller override is respected
    const explicitOff = buildAgySpawnEnv(
      {
        HOME: "/projects/shane/exac-1-worker/home",
        AGY_CLI_FORCE_FILE_TOKEN_STORAGE: "0",
      },
      "linux",
      "oauth-personal",
      "/home/shane",
    )
    expect(explicitOff.AGY_CLI_FORCE_FILE_TOKEN_STORAGE).toBe("0")

    // Non-isolated HOME and API-key flows are untouched
    const sameHome = buildAgySpawnEnv({ HOME: "/Users/ezeke" }, "darwin", "oauth-personal", "/Users/ezeke")
    expect(sameHome.AGY_CLI_FORCE_FILE_TOKEN_STORAGE).toBeUndefined()

    const apiKey = buildAgySpawnEnv(
      { HOME: "/Users/ezeke/.local/share/exac/exac-1/home", GEMINI_API_KEY: "test-key" },
      "linux",
      "gemini-api-key",
      "/Users/ezeke",
    )
    expect(apiKey.AGY_CLI_FORCE_FILE_TOKEN_STORAGE).toBeUndefined()

    // buildSessionSpawnEnv forwards host AGY_CLI_FORCE_FILE_TOKEN_STORAGE when absent from session env
    const sessionSpawn = buildSessionSpawnEnv(
      { HOME: "/tmp/city-home", GC_AGENT: "mayor" },
      { AGY_CLI_FORCE_FILE_TOKEN_STORAGE: "1", OPENAI_API_KEY: "secret" },
    )
    expect(sessionSpawn.AGY_CLI_FORCE_FILE_TOKEN_STORAGE).toBe("1")
    expect(sessionSpawn.OPENAI_API_KEY).toBeUndefined()
  })

  test("usage_update with used=0 does not clobber positive context occupancy clamp", async () => {
    const { ctx } = makeFakeCtx()
    const bridge = new SessionBridgeManager(ctx, "/tmp/acp-city-test", undefined, {
      defaultCodeModeEnabled: false,
      resolveSessionEnv: () => undefined,
      createProc: (opts: AcpProcessOptions) => {
        let closed = false
        return {
          get isClosed() {
            return closed
          },
          initialize: async () => ({}),
          authenticate: async () => ({}),
          newSession: async () => ({ sessionId: "acp-usage-zero" }),
          resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
          setModel: async () => ({}),
          setMode: async () => ({}),
          setConfigOption: async () => ({}),
          prompt: async (sid: string) => {
            opts.onUpdate?.(sid, { sessionUpdate: "usage_update", used: 120_000, size: 1_048_576 })
            opts.onUpdate?.(sid, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done" } })
            // Trailing used=0 must NOT erase 120_000 and expose raw cumulative 480_000
            opts.onUpdate?.(sid, { sessionUpdate: "usage_update", used: 0, size: 1_048_576 })
            return {
              stopReason: "end_turn",
              usage: { inputTokens: 480_000, outputTokens: 200 },
            }
          },
          dispose: async () => {
            closed = true
          },
          killImmediate: () => {
            closed = true
          },
        } as any
      },
    })

    const lm = bridge.createLanguageModel("gemini-4-neon")
    const res = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "run checks" }] }],
      headers: { "x-opencode-session-id": "ses_usage_zero", "x-opencode-request-kind": "primary" },
    } as any)
    const parts = await consumeStream(res.stream)
    const finish = parts.find((p) => p.type === "finish")
    expect(finish?.usage?.inputTokens?.total).toBe(120_000)
    await bridge.disposeAll()
  })

  test("buildTextOnlyHandoffPromptBlocks pins compaction checkpoint and preserves tail of oversized recent-context", () => {
    const checkpoint = [
      "<conversation-checkpoint>",
      "<summary>KEY OBJECTIVE: keep City healthy</summary>",
      "<recent-context>",
      "OLDER ".repeat(400),
      "LATEST USER MESSAGE: please check mayor auth",
      "</recent-context>",
      "</conversation-checkpoint>",
    ].join("\n")

    // Case 1: Checkpoint stays pinned when subsequent middle turns exceed budget
    const blocks1 = buildTextOnlyHandoffPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: checkpoint }] },
        { role: "assistant", content: [{ type: "text", text: "OLD MIDDLE ".repeat(300) }] },
        { role: "user", content: [{ type: "text", text: "newer question" }] },
        { role: "assistant", content: [{ type: "text", text: "newer answer" }] },
        { role: "user", content: [{ type: "text", text: "final prompt" }] },
      ] as any,
      { maxChars: 3500 },
    )
    const hist1 = blocks1[0].type === "text" ? blocks1[0].text : ""
    expect(hist1).toContain("<summary>KEY OBJECTIVE: keep City healthy</summary>")
    expect(hist1).not.toContain("OLD MIDDLE OLD MIDDLE")

    // Case 2: Oversized single checkpoint preserves <summary> AND tail of <recent-context>
    const blocks2 = buildTextOnlyHandoffPromptBlocks(
      [
        { role: "user", content: [{ type: "text", text: checkpoint }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "now respond" }] },
      ] as any,
      { maxChars: 600 },
    )
    const hist2 = blocks2[0].type === "text" ? blocks2[0].text : ""
    expect(hist2).toContain("<summary>KEY OBJECTIVE: keep City healthy</summary>")
    expect(hist2).toContain("LATEST USER MESSAGE: please check mayor auth")

    // Textless fallback checkpoints at different indices produce distinct fingerprints
    const fp1 = extractCompactionCheckpointFingerprint([
      { role: "assistant", content: [{ type: "text", text: "[Prior conversation checkpoint]" }] },
    ] as any)
    const fp2 = extractCompactionCheckpointFingerprint([
      { role: "user", content: [{ type: "text", text: "a" }] },
      { role: "assistant", content: [{ type: "text", text: "[Prior conversation checkpoint]" }] },
    ] as any)
    expect(fp1).toBeDefined()
    expect(fp2).toBeDefined()
    expect(fp1).not.toBe(fp2)
  })
})

describe("OPENCODE_SESSION_ID and EXAC_OPENCODE_HEADLESS propagation", () => {
  test("buildSessionSpawnEnv stamps exact OPENCODE_SESSION_ID, propagates EXAC_OPENCODE_HEADLESS=1, and blocks leaks", () => {
    const hostEnv = {
      OPENCODE_SESSION_ID: "ses_parent_leaked",
      EXAC_OPENCODE_HEADLESS: "1",
      CLAUDE_CODE_OAUTH_TOKEN: "secret-claude",
      CLIPROXY_API_KEY: "secret-proxy",
      OPENAI_API_KEY: "secret-openai",
      OPENCODE_SERVER_PASSWORD: "secret-password",
      HTTPS_PROXY: "http://proxy:8080",
    }

    // Explicit sessionID wins over both hostEnv and any stale value in sessionEnv
    const withSession = buildSessionSpawnEnv(
      { GC_AGENT: "polecat", OPENCODE_SESSION_ID: "ses_stale" },
      hostEnv,
      "ses_09c802002a9bf5ba41b5c5e350153039",
    )
    expect(withSession.OPENCODE_SESSION_ID).toBe("ses_09c802002a9bf5ba41b5c5e350153039")
    expect(withSession.EXAC_OPENCODE_HEADLESS).toBe("1")
    expect(withSession.HTTPS_PROXY).toBe("http://proxy:8080")
    expect(withSession.CLAUDE_CODE_OAUTH_TOKEN).toBeUndefined()
    expect(withSession.CLIPROXY_API_KEY).toBeUndefined()
    expect(withSession.OPENAI_API_KEY).toBeUndefined()
    expect(withSession.OPENCODE_SERVER_PASSWORD).toBeUndefined()

    // Without a real sessionID (omitted, blank, or __default__), OPENCODE_SESSION_ID is never leaked
    for (const badId of [undefined, "", "   ", "__default__"]) {
      const env = buildSessionSpawnEnv({ GC_AGENT: "polecat", OPENCODE_SESSION_ID: "ses_stale" }, hostEnv, badId)
      expect(env.OPENCODE_SESSION_ID).toBeUndefined()
      expect(env.EXAC_OPENCODE_HEADLESS).toBe("1")
    }

    // Non-"1" host EXAC_OPENCODE_HEADLESS is not propagated; explicit sessionEnv value is preserved
    const hostNonOne = buildSessionSpawnEnv({ GC_AGENT: "polecat" }, { EXAC_OPENCODE_HEADLESS: "0" }, "ses_a")
    expect(hostNonOne.EXAC_OPENCODE_HEADLESS).toBeUndefined()

    const sessionExplicit = buildSessionSpawnEnv(
      { GC_AGENT: "polecat", EXAC_OPENCODE_HEADLESS: "0" },
      { EXAC_OPENCODE_HEADLESS: "1" },
      "ses_a",
    )
    expect(sessionExplicit.EXAC_OPENCODE_HEADLESS).toBe("0")
  })

  test("buildAgySpawnEnv and buildAgySpawnOptions scrub ambient OPENCODE_SESSION_ID and stamp explicit sessionId", () => {
    const parentEnv = {
      HOME: "/Users/ezeke/.local/share/exac/exac-1/home",
      EXAC_OPENCODE_HEADLESS: "1",
      OPENCODE_SESSION_ID: "ses_parent_should_not_leak",
      GC_CITY: "/Users/ezeke/exac-1",
    }

    // No sessionId -> parent OPENCODE_SESSION_ID is scrubbed, EXAC_OPENCODE_HEADLESS preserved
    const scrubbed = buildAgySpawnEnv(parentEnv, "darwin", "oauth-personal", "/Users/ezeke")
    expect(scrubbed.OPENCODE_SESSION_ID).toBeUndefined()
    expect(scrubbed.EXAC_OPENCODE_HEADLESS).toBe("1")

    // Synthetic __default__ placeholder is never stamped
    const defaultPlaceholder = buildAgySpawnEnv(parentEnv, "darwin", "oauth-personal", "/Users/ezeke", "__default__")
    expect(defaultPlaceholder.OPENCODE_SESSION_ID).toBeUndefined()

    // Explicit sessionId stamps THIS session's ID and overwrites ambient parent ID
    const stamped = buildAgySpawnEnv(
      parentEnv,
      "linux",
      "oauth-personal",
      "/home/shane",
      "ses_09c802002a9bf5ba41b5c5e350153039",
    )
    expect(stamped.OPENCODE_SESSION_ID).toBe("ses_09c802002a9bf5ba41b5c5e350153039")
    expect(stamped.EXAC_OPENCODE_HEADLESS).toBe("1")

    // Windows scrubs case-insensitively before stamping
    const winScrubbed = buildAgySpawnEnv({ opencode_session_id: "ses_parent" }, "win32", "oauth-personal")
    expect(winScrubbed.opencode_session_id).toBeUndefined()
    expect(winScrubbed.OPENCODE_SESSION_ID).toBeUndefined()

    const winStamped = buildAgySpawnEnv(
      { opencode_session_id: "ses_parent" },
      "win32",
      "oauth-personal",
      undefined,
      "ses_win_child",
    )
    expect(winStamped.opencode_session_id).toBeUndefined()
    expect(winStamped.OPENCODE_SESSION_ID).toBe("ses_win_child")

    // buildAgySpawnOptions threads options.sessionId into env
    const opts = buildAgySpawnOptions(
      {
        cwd: "/Users/ezeke/exac-1/.gc/agents/mayor",
        env: parentEnv,
        homeDir: "/Users/ezeke",
        authMethod: "oauth-personal",
        sessionId: "ses_exact_target",
      },
      "darwin",
    )
    expect((opts.env as Record<string, string | undefined>).OPENCODE_SESSION_ID).toBe("ses_exact_target")
    expect((opts.env as Record<string, string | undefined>).EXAC_OPENCODE_HEADLESS).toBe("1")
  })

  test("SessionBridgeManager isolates OPENCODE_SESSION_ID per session across primary and ephemeral City turns", async () => {
    const root = makeTempDir("acp-session-id-iso-")
    const prevParentSid = process.env.OPENCODE_SESSION_ID
    const prevHeadless = process.env.EXAC_OPENCODE_HEADLESS
    try {
      process.env.OPENCODE_SESSION_ID = "ses_host_parent_must_not_leak"
      process.env.EXAC_OPENCODE_HEADLESS = "1"

      const runsDir = path.join(root, "runs")
      for (const inc of ["inc_worker_a", "inc_worker_b"]) {
        const incDir = path.join(runsDir, inc)
        fs.mkdirSync(incDir, { recursive: true })
        fs.writeFileSync(
          path.join(incDir, "session-env.json"),
          JSON.stringify({
            GC_AGENT: inc,
            GC_CITY: root,
            // Deliberately omit EXAC_OPENCODE_HEADLESS to prove host fallback works too
          }),
          { mode: 0o600 },
        )
      }

      const spawned: AcpProcessOptions[] = []
      const incBySession: Record<string, string> = {
        ses_worker_a: "inc_worker_a",
        ses_worker_b: "inc_worker_b",
      }
      const store = new Map<string, unknown>()
      const ctx: any = {
        location: { directory: root },
        options: {},
        storage: {
          get: (k: string) => Effect.sync(() => store.get(k)),
          set: (k: string, v: unknown) => Effect.sync(() => void store.set(k, v)),
          remove: (k: string) => Effect.sync(() => void store.delete(k)),
        },
        session: {
          get: ({ sessionID }: { sessionID: string }) =>
            Effect.sync(() => ({
              location: { directory: root },
              metadata: incBySession[sessionID] ? { exac_incarnation: incBySession[sessionID] } : undefined,
            })),
          update: () => Effect.void,
        },
        permission: {
          assert: () => Effect.void,
        },
      }

      let seq = 0
      const bridge = new SessionBridgeManager(ctx, root, undefined, {
        defaultCodeModeEnabled: false,
        resolveSessionEnv: (sid, info, opts) => resolveSessionEnv(sid, info, { ...opts, runsDir }),
        createProc: (opts) => {
          spawned.push(opts)
          let closed = false
          return {
            get isClosed() {
              return closed
            },
            initialize: async () => ({}),
            authenticate: async () => ({}),
            newSession: async () => ({ sessionId: `acp-iso-${++seq}` }),
            resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
            setModel: async () => ({}),
            setMode: async () => ({}),
            setConfigOption: async () => ({}),
            prompt: async (sid: string) => {
              opts.onUpdate?.(sid, {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: "ok" },
              })
              return { stopReason: "end_turn" }
            },
            dispose: async () => {
              closed = true
            },
            killImmediate: () => {
              closed = true
            },
          } as any
        },
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")

      // Session A primary turn
      const rA = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "run gate A" }] }],
        headers: { "x-opencode-session-id": "ses_worker_a", "x-opencode-request-kind": "primary" },
      } as any)
      await consumeStream(rA.stream)

      // Session B primary turn
      const rB = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "run gate B" }] }],
        headers: { "x-opencode-session-id": "ses_worker_b", "x-opencode-request-kind": "primary" },
      } as any)
      await consumeStream(rB.stream)

      // Session A ephemeral compaction turn
      const rComp = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "summarize" }] }],
        headers: { "x-opencode-session-id": "ses_worker_a", "x-opencode-request-kind": "compaction" },
      } as any)
      await consumeStream(rComp.stream)

      // Non-City turn with omitted session-id header (__default__) must not pass __default__
      const rDefault = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "plain" }] }],
        headers: { "x-opencode-request-kind": "primary" },
      } as any)
      await consumeStream(rDefault.stream)

      expect(spawned.length).toBe(4)

      expect(spawned[0].sessionId).toBe("ses_worker_a")
      expect(spawned[0].env?.OPENCODE_SESSION_ID).toBe("ses_worker_a")
      expect(spawned[0].env?.EXAC_OPENCODE_HEADLESS).toBe("1")

      expect(spawned[1].sessionId).toBe("ses_worker_b")
      expect(spawned[1].env?.OPENCODE_SESSION_ID).toBe("ses_worker_b")
      expect(spawned[1].env?.EXAC_OPENCODE_HEADLESS).toBe("1")

      expect(spawned[2].sessionId).toBe("ses_worker_a")
      expect(spawned[2].env?.OPENCODE_SESSION_ID).toBe("ses_worker_a")
      expect(spawned[2].env?.EXAC_OPENCODE_HEADLESS).toBe("1")

      expect(spawned[3].sessionId).toBeUndefined()
      const defaultSpawnOpts = buildAgySpawnOptions(spawned[3], "darwin")
      expect((defaultSpawnOpts.env as Record<string, string | undefined>).OPENCODE_SESSION_ID).toBeUndefined()

      await bridge.disposeAll()
    } finally {
      if (prevParentSid === undefined) delete process.env.OPENCODE_SESSION_ID
      else process.env.OPENCODE_SESSION_ID = prevParentSid
      if (prevHeadless === undefined) delete process.env.EXAC_OPENCODE_HEADLESS
      else process.env.EXAC_OPENCODE_HEADLESS = prevHeadless
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  test("dangerouslySkipPermissions defaults false, honors plugin option and env var, and never applies to ephemeral turns", async () => {
    const prevEnv = process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS
    delete process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS
    const root = makeTempDir("acp-skip-perms-")
    try {
      // Spawn args omit the flag unless explicitly true
      expect(buildAgySpawnArgs({ cwd: root })).not.toContain("--dangerously-skip-permissions")
      expect(buildAgySpawnArgs({ cwd: root, dangerouslySkipPermissions: false })).not.toContain(
        "--dangerously-skip-permissions",
      )
      expect(buildAgySpawnArgs({ cwd: root, dangerouslySkipPermissions: true })).toContain(
        "--dangerously-skip-permissions",
      )

      // ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS must never leak into child spawn envs
      const sessionSpawnEnv = buildSessionSpawnEnv(
        { GC_AGENT: "steward", ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS: "1" },
        { ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS: "1" },
        "ses_steward",
      )
      expect(sessionSpawnEnv.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS).toBeUndefined()

      const posixAgyEnv = buildAgySpawnEnv(
        { PATH: "/usr/bin", ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS: "1" },
        "darwin",
      )
      expect(posixAgyEnv.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS).toBeUndefined()

      const winAgyEnv = buildAgySpawnEnv(
        { PATH: "C:\\Windows", antigravity_acp_dangerously_skip_permissions: "1" },
        "win32",
      )
      expect(winAgyEnv.antigravity_acp_dangerously_skip_permissions).toBeUndefined()
      expect(winAgyEnv.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS).toBeUndefined()

      const runBridge = async (pluginOptions?: Record<string, unknown>) => {
        const spawned: AcpProcessOptions[] = []
        let seq = 0
        const ctx: any = {
          options: pluginOptions,
          location: { directory: root },
          storage: { get: () => Effect.succeed(undefined), set: () => Effect.void },
          session: {
            get: () => Effect.succeed({ location: { directory: root } }),
            update: () => Effect.void,
          },
          permission: { assert: () => Effect.void },
        }
        const bridge = new SessionBridgeManager(ctx, root, undefined, {
          defaultCodeModeEnabled: false,
          resolveSessionEnv: () => undefined,
          createProc: (opts) => {
            spawned.push(opts)
            let closed = false
            return {
              get isClosed() {
                return closed
              },
              initialize: async () => ({}),
              authenticate: async () => ({}),
              newSession: async () => ({ sessionId: `acp-sp-${++seq}` }),
              resumeSession: async (p: any) => ({ sessionId: p.sessionId }),
              setModel: async () => ({}),
              setMode: async () => ({}),
              setConfigOption: async () => ({}),
              prompt: async (sid: string) => {
                opts.onUpdate?.(sid, {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "ok" },
                })
                return { stopReason: "end_turn" }
              },
              dispose: async () => {
                closed = true
              },
              killImmediate: () => {
                closed = true
              },
            } as any
          },
        })

        // Warm spare
        await bridge.warmSession()
        // Wait a tick for ensureWarmSpare to invoke createProc
        await new Promise((r) => setTimeout(r, 10))

        const lm = bridge.createLanguageModel("gemini-4-neon")
        // Primary turn (claims warm spare)
        const r1 = await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
          headers: { "x-opencode-session-id": "ses_1", "x-opencode-request-kind": "primary" },
        } as any)
        await consumeStream(r1.stream)

        // Second primary session (spawns fresh proc)
        const r2 = await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "hello 2" }] }],
          headers: { "x-opencode-session-id": "ses_2", "x-opencode-request-kind": "primary" },
        } as any)
        await consumeStream(r2.stream)

        // Ephemeral compaction turn (must always stay dangerouslySkipPermissions: false)
        const rComp = await lm.doStream({
          prompt: [{ role: "user", content: [{ type: "text", text: "compact" }] }],
          headers: { "x-opencode-session-id": "ses_1", "x-opencode-request-kind": "compaction" },
        } as any)
        await consumeStream(rComp.stream)

        await bridge.disposeAll()
        return spawned
      }

      // Default (interactive): false everywhere
      const defaultSpawns = await runBridge(undefined)
      expect(defaultSpawns.length).toBe(3)
      expect(defaultSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([false, false, false])

      // Plugin option true (City headless): true for warm spare & primary, false for ephemeral
      const optTrueSpawns = await runBridge({ dangerouslySkipPermissions: true })
      expect(optTrueSpawns.length).toBe(3)
      expect(optTrueSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([true, true, false])

      // Env var overrides plugin option
      process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS = "0"
      const envOffSpawns = await runBridge({ dangerouslySkipPermissions: true })
      expect(envOffSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([false, false, false])

      process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS = "1"
      const envOnSpawns = await runBridge({ dangerouslySkipPermissions: false })
      expect(envOnSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([true, true, false])

      // Unrecognized non-empty env values fail closed (never fall through to option: true)
      process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS = "yes"
      const envUnknownSpawns = await runBridge({ dangerouslySkipPermissions: true })
      expect(envUnknownSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([false, false, false])

      // Blank/whitespace env delegates to plugin option
      process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS = "   "
      const envBlankSpawns = await runBridge({ dangerouslySkipPermissions: true })
      expect(envBlankSpawns.map((s) => s.dangerouslySkipPermissions)).toEqual([true, true, false])
    } finally {
      if (prevEnv === undefined) delete process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS
      else process.env.ANTIGRAVITY_ACP_DANGEROUSLY_SKIP_PERMISSIONS = prevEnv
      fs.rmSync(root, { recursive: true, force: true })
    }
  })
})
