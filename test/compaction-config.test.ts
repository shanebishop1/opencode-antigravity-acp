import { describe, expect, test } from "bun:test"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { buildAgySpawnEnv, buildAgySpawnOptions, type AcpProcessOptions } from "../src/acp-client.js"
import {
  computeAgyAutoCompactLimitFromBuffer,
  normalizeAutoCompactOverrideOption,
  readOpenCodeCompactionConfig,
  resolveAutoCompactOverride,
  stripJsoncCommentsAndTrailingCommas,
} from "../src/compaction-config.js"
import { SessionBridgeManager } from "../src/session-bridge.js"
import { buildSessionSpawnEnv } from "../src/session-env.js"

function withTempDir<T>(fn: (dir: string) => T): T {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-compact-"))
  try {
    return fn(dir)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
}

async function readAllParts(stream: ReadableStream<any>): Promise<any[]> {
  const reader = stream.getReader()
  const out: any[] = []
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    out.push(value)
  }
  return out
}

function makeFakeCtx(options: Record<string, unknown> = {}): any {
  const store = new Map<string, unknown>()
  return {
    location: { directory: "/tmp" },
    options,
    storage: {
      get: (k: string) => ({ _tag: "Success", value: store.get(k) }),
      set: (k: string, v: unknown) => {
        store.set(k, v)
        return { _tag: "Success", value: undefined }
      },
      remove: (k: string) => {
        store.delete(k)
        return { _tag: "Success", value: undefined }
      },
    },
    session: {
      get: () => ({ _tag: "Success", value: undefined }),
      update: () => ({ _tag: "Success", value: undefined }),
    },
    provider: { reload: () => ({ _tag: "Success", value: undefined }) },
  }
}

function makeStubProc(
  id: string,
  opts: AcpProcessOptions,
  onPrompt?: (sid: string) => Promise<any>,
): any {
  return {
    isClosed: false,
    initialize: async () => ({}),
    authenticate: async () => ({}),
    newSession: async () => ({ sessionId: id }),
    resumeSession: async ({ sessionId }: any) => ({ sessionId }),
    setModel: async () => ({}),
    setMode: async () => ({}),
    setConfigOption: async () => ({}),
    prompt: async (sid: string) => {
      if (onPrompt) return onPrompt(sid)
      opts.onUpdate?.(sid, {
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "ok" },
      })
      return { stopReason: "end_turn" }
    },
    cancel: async () => {},
    notifyCancel: () => {},
    dispose: async () => {},
  }
}

describe("OpenCode compaction config sync to AGY_CLI_AUTO_COMPACT_OVERRIDE", () => {
  test("stripJsoncCommentsAndTrailingCommas handles BOM, URLs, escaped quotes, comments, and trailing commas", () => {
    const raw = `\uFEFF{
      "$schema": "https://opencode.ai/config.json",
      "note": "quoted \\"// not a comment\\" /* also not */ ,}",
      // Compact 1M-context models at 400k
      "compaction": {
        /* block comment */
        "buffer": 600000,
      },
    }`
    const parsed = JSON.parse(stripJsoncCommentsAndTrailingCommas(raw))
    expect(parsed.$schema).toBe("https://opencode.ai/config.json")
    expect(parsed.note).toBe('quoted "// not a comment" /* also not */ ,}')
    expect(parsed.compaction.buffer).toBe(600_000)
  })

  test("computeAgyAutoCompactLimitFromBuffer matches OpenCode trigger minus safety headroom", () => {
    // 1,048,576 - 600,000 = 448,576 trigger -> minus 48,000 headroom = 400,576
    expect(computeAgyAutoCompactLimitFromBuffer(600_000)).toBe(400_576)
    // Percentage buffer: 1,048,576 - round(60% = 629,146) = 419,430 -> minus 48,000 = 371,430
    expect(computeAgyAutoCompactLimitFromBuffer("60%")).toBe(371_430)
    // Near floor: trigger 110,000 -> margin 13,200 -> clamped at safe 100,000 floor
    expect(computeAgyAutoCompactLimitFromBuffer(938_576)).toBe(100_000)
    // Below safe agy serialization floor (would cause maxMessageTokens=0) -> undefined
    expect(computeAgyAutoCompactLimitFromBuffer(980_000)).toBeUndefined()
    // Invalid or out-of-range buffers -> undefined
    expect(computeAgyAutoCompactLimitFromBuffer(0)).toBeUndefined()
    expect(computeAgyAutoCompactLimitFromBuffer(1_048_576)).toBeUndefined()
    expect(computeAgyAutoCompactLimitFromBuffer("100%")).toBeUndefined()
    expect(computeAgyAutoCompactLimitFromBuffer("bogus")).toBeUndefined()
  })

  test("readOpenCodeCompactionConfig respects full 5-layer OpenCode precedence, git-root walk, disable flags, and malformed fail-safe", () => {
    withTempDir((dir) => {
      const xdg = path.join(dir, "xdg")
      const globalDir = path.join(xdg, "opencode")
      const repoRoot = path.join(dir, "repo")
      const nestedCwd = path.join(repoRoot, "packages", "app")
      const configDir = path.join(dir, "cfg-dir")
      const explicitFile = path.join(dir, "explicit.jsonc")

      fs.mkdirSync(globalDir, { recursive: true })
      fs.mkdirSync(path.join(repoRoot, ".git"), { recursive: true })
      fs.mkdirSync(nestedCwd, { recursive: true })
      fs.mkdirSync(configDir, { recursive: true })

      // Layer 1: Global config (with UTF-8 BOM)
      fs.writeFileSync(
        path.join(globalDir, "opencode.jsonc"),
        `\uFEFF{\n  // Global buffer\n  "compaction": { "buffer": 600000 },\n}\n`,
      )
      expect(readOpenCodeCompactionConfig({ env: { XDG_CONFIG_HOME: xdg }, cwd: nestedCwd })).toEqual({
        auto: undefined,
        buffer: 600_000,
      })

      // Layer 2: Project config walks from git root -> nested cwd
      fs.writeFileSync(
        path.join(repoRoot, "opencode.jsonc"),
        `{ "compaction": { "reserved": 550000 } }`,
      )
      expect(readOpenCodeCompactionConfig({ env: { XDG_CONFIG_HOME: xdg }, cwd: nestedCwd })).toEqual({
        auto: undefined,
        buffer: 550_000,
      })
      fs.writeFileSync(
        path.join(nestedCwd, "opencode.jsonc"),
        `{ "compaction": { "buffer": 500000, "auto": false } }`,
      )
      expect(readOpenCodeCompactionConfig({ env: { XDG_CONFIG_HOME: xdg }, cwd: nestedCwd })).toEqual({
        auto: false,
        buffer: 500_000,
      })

      // Project config MUST be skipped when OPENCODE_DISABLE_PROJECT_CONFIG or OPENCODE_CONFIG_PROJECT_DISABLE is truthy
      expect(
        readOpenCodeCompactionConfig({
          env: { XDG_CONFIG_HOME: xdg, OPENCODE_DISABLE_PROJECT_CONFIG: "1" },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: undefined, buffer: 600_000 })
      expect(
        readOpenCodeCompactionConfig({
          env: { XDG_CONFIG_HOME: xdg, OPENCODE_CONFIG_PROJECT_DISABLE: "TRUE" },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: undefined, buffer: 600_000 })

      // Layer 3: OPENCODE_CONFIG_DIR overrides project/global
      fs.writeFileSync(
        path.join(configDir, "opencode.jsonc"),
        `{ "compaction": { "buffer": 450000, "auto": true } }`,
      )
      expect(
        readOpenCodeCompactionConfig({
          env: { XDG_CONFIG_HOME: xdg, OPENCODE_CONFIG_DIR: configDir },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: true, buffer: 450_000 })

      // Layer 4: OPENCODE_CONFIG explicit file overrides OPENCODE_CONFIG_DIR
      fs.writeFileSync(explicitFile, `{ "compaction": { "buffer": 400000 } }`)
      expect(
        readOpenCodeCompactionConfig({
          env: {
            XDG_CONFIG_HOME: xdg,
            OPENCODE_CONFIG_DIR: configDir,
            OPENCODE_CONFIG: explicitFile,
          },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: true, buffer: 400_000 })

      // Layer 5: OPENCODE_CONFIG_CONTENT has highest precedence (supports JSONC + BOM)
      expect(
        readOpenCodeCompactionConfig({
          env: {
            XDG_CONFIG_HOME: xdg,
            OPENCODE_CONFIG_DIR: configDir,
            OPENCODE_CONFIG: explicitFile,
            OPENCODE_CONFIG_CONTENT: `\uFEFF{ /* inline */ "compaction": { "buffer": "55%", }, }`,
          },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: true, buffer: "55%" })

      // Malformed JSONC fails safely without crashing or clobbering earlier layers
      expect(
        readOpenCodeCompactionConfig({
          env: {
            XDG_CONFIG_HOME: xdg,
            OPENCODE_DISABLE_PROJECT_CONFIG: "1",
            OPENCODE_CONFIG_CONTENT: `{ "compaction": { broken`,
          },
          cwd: nestedCwd,
        }),
      ).toEqual({ auto: undefined, buffer: 600_000 })
    })
  })

  test("normalizeAutoCompactOverrideOption validates floors consistently and treats 0/'0'/false/'off' identically", () => {
    expect(normalizeAutoCompactOverrideOption(false)).toBe(false)
    expect(normalizeAutoCompactOverrideOption(0)).toBe(false)
    expect(normalizeAutoCompactOverrideOption("0")).toBe(false)
    expect(normalizeAutoCompactOverrideOption("false")).toBe(false)
    expect(normalizeAutoCompactOverrideOption("OFF")).toBe(false)

    expect(normalizeAutoCompactOverrideOption(350_000)).toBe("350000")
    expect(normalizeAutoCompactOverrideOption("400000")).toBe("400000")
    expect(normalizeAutoCompactOverrideOption("400K")).toBe("400K")
    expect(normalizeAutoCompactOverrideOption("0.45M")).toBe("0.45M")
    expect(normalizeAutoCompactOverrideOption("40%")).toBe("40%")

    // Below safe floor or invalid strings are rejected
    expect(normalizeAutoCompactOverrideOption(50_000)).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("50000")).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("50K")).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("5%")).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("105%")).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("bogus")).toBeUndefined()
    expect(normalizeAutoCompactOverrideOption("")).toBeUndefined()
  })

  test("resolveAutoCompactOverride honors spawn env > plugin option > server configEnv", () => {
    withTempDir((dir) => {
      const serverHome = path.join(dir, "server-home")
      const childHome = path.join(dir, "child-home")
      fs.mkdirSync(path.join(serverHome, ".config", "opencode"), { recursive: true })
      fs.mkdirSync(path.join(childHome, ".config", "opencode"), { recursive: true })
      fs.writeFileSync(
        path.join(serverHome, ".config", "opencode", "opencode.jsonc"),
        `{ "compaction": { "buffer": 600000 } }`,
      )
      // Child HOME has a completely different config that must NOT override server configEnv
      fs.writeFileSync(
        path.join(childHome, ".config", "opencode", "opencode.jsonc"),
        `{ "compaction": { "buffer": 200000 } }`,
      )

      // 1. Derived from server configEnv (448,576 - 48,000 = 400,576), ignoring child HOME
      expect(
        resolveAutoCompactOverride({
          env: { HOME: childHome },
          configEnv: { HOME: serverHome, OPENCODE_DISABLE_PROJECT_CONFIG: "1" },
        }),
      ).toBe("400576")

      // 2. Explicit plugin option overrides config; 0 / false / "off" disable derivation
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome }, optionOverride: "400K" })).toBe("400K")
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome }, optionOverride: 350_000 })).toBe("350000")
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome }, optionOverride: 0 })).toBeUndefined()
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome }, optionOverride: false })).toBeUndefined()
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome }, optionOverride: "off" })).toBeUndefined()

      // 3. Explicit AGY_CLI_AUTO_COMPACT_OVERRIDE in child spawn env wins over everything
      expect(
        resolveAutoCompactOverride({
          env: { HOME: childHome, AGY_CLI_AUTO_COMPACT_OVERRIDE: "500K" },
          configEnv: { HOME: serverHome },
          optionOverride: "400K",
        }),
      ).toBeUndefined()
      expect(
        resolveAutoCompactOverride({
          env: { HOME: childHome, agy_cli_auto_compact_override: "500K" },
          configEnv: { HOME: serverHome },
          platform: "win32",
        }),
      ).toBeUndefined()

      // 4. compaction.auto: false disables auto-derivation
      fs.writeFileSync(
        path.join(serverHome, ".config", "opencode", "opencode.jsonc"),
        `{ "compaction": { "auto": false, "buffer": 600000 } }`,
      )
      expect(resolveAutoCompactOverride({ env: { HOME: serverHome } })).toBeUndefined()
    })
  })

  test("buildAgySpawnEnv and buildSessionSpawnEnv propagate AGY_CLI_AUTO_COMPACT_OVERRIDE and clean empty win32 keys", () => {
    const injected = buildAgySpawnEnv({ HOME: "/tmp/h" }, "darwin", "oauth-personal", undefined, "ses_1", "400576")
    expect(injected.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("400576")

    const preserved = buildAgySpawnEnv(
      { HOME: "/tmp/h", AGY_CLI_AUTO_COMPACT_OVERRIDE: "700K" },
      "darwin",
      "oauth-personal",
      undefined,
      "ses_1",
      "400576",
    )
    expect(preserved.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("700K")

    const winPreserved = buildAgySpawnEnv(
      { HOME: "C:\\h", agy_cli_auto_compact_override: "700K" },
      "win32",
      "oauth-personal",
      undefined,
      "ses_1",
      "400576",
    )
    expect(winPreserved.agy_cli_auto_compact_override).toBe("700K")
    expect(winPreserved.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBeUndefined()

    // Empty case-insensitive win32 key must be deleted before setting the canonical key
    const winEmptyReplaced = buildAgySpawnEnv(
      { HOME: "C:\\h", agy_cli_auto_compact_override: "   " },
      "win32",
      "oauth-personal",
      undefined,
      "ses_1",
      "400576",
    )
    expect(winEmptyReplaced.agy_cli_auto_compact_override).toBeUndefined()
    expect(winEmptyReplaced.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("400576")

    const spawnOpts = buildAgySpawnOptions(
      { cwd: "/tmp", env: { HOME: "/tmp/h" }, autoCompactOverride: "400576" },
      "darwin",
    )
    expect(spawnOpts.env?.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("400576")

    // City session env inherits host AGY_CLI_AUTO_COMPACT_OVERRIDE unless sessionEnv specifies its own
    const inherited = buildSessionSpawnEnv(
      { HOME: "/city/home" },
      { AGY_CLI_AUTO_COMPACT_OVERRIDE: "400576", OPENAI_API_KEY: "secret" },
      "ses_city",
    )
    expect(inherited.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("400576")
    expect(inherited.OPENAI_API_KEY).toBeUndefined()

    const sessionWins = buildSessionSpawnEnv(
      { HOME: "/city/home", AGY_CLI_AUTO_COMPACT_OVERRIDE: "350000" },
      { AGY_CLI_AUTO_COMPACT_OVERRIDE: "400576" },
      "ses_city",
    )
    expect(sessionWins.AGY_CLI_AUTO_COMPACT_OVERRIDE).toBe("350000")
  })

  test("SessionBridgeManager wires autoCompactOverride on warmSession() spare and primary procs, not ephemeral compaction procs", async () => {
    const spawned: AcpProcessOptions[] = []
    let seq = 0
    const bridge = new SessionBridgeManager(makeFakeCtx(), "/tmp", undefined, {
      defaultAutoCompactOverride: "400576",
      createProc: (opts) => {
        spawned.push(opts)
        return makeStubProc(`acp-${++seq}`, opts)
      },
    })

    // 1. warmSession() spawns warm spare with autoCompactOverride
    await bridge.warmSession()
    expect(spawned).toHaveLength(1)
    expect(spawned[0].autoCompactOverride).toBe("400576")

    // 2. First primary turn claims the warm spare; a second primary session spawns fresh with autoCompactOverride
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const firstPrimary = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hello" }] }],
      headers: { "x-opencode-session-id": "ses-compact-sync" },
    } as any)
    await readAllParts(firstPrimary.stream)
    expect(spawned).toHaveLength(1)

    const secondPrimary = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hello 2" }] }],
      headers: { "x-opencode-session-id": "ses-compact-sync-2" },
    } as any)
    await readAllParts(secondPrimary.stream)
    expect(spawned).toHaveLength(2)
    expect(spawned[1].autoCompactOverride).toBe("400576")

    // 3. Ephemeral compaction request must NOT cap agy with autoCompactOverride
    const compact = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "summarize" }] }],
      headers: {
        "x-opencode-session-id": "ses-compact-sync",
        "x-opencode-request-kind": "compaction",
      },
    } as any)
    await readAllParts(compact.stream)
    expect(spawned).toHaveLength(3)
    expect(spawned[2].autoCompactOverride).toBeUndefined()

    await bridge.disposeAll()
  })

  test("headless City session with stripped spawnEnv still reads OpenCode server configEnv from process.env", async () => {
    const prevContent = process.env.OPENCODE_CONFIG_CONTENT
    const prevDisable = process.env.OPENCODE_DISABLE_PROJECT_CONFIG
    const prevAgyOverride = process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE
    try {
      process.env.OPENCODE_CONFIG_CONTENT = JSON.stringify({ compaction: { buffer: 600_000 } })
      process.env.OPENCODE_DISABLE_PROJECT_CONFIG = "1"
      delete process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE

      const spawned: AcpProcessOptions[] = []
      let seq = 0
      const bridge = new SessionBridgeManager(makeFakeCtx(), "/tmp", undefined, {
        // Simulates a City session whose session-env.json stripped OPENCODE_* and uses an isolated HOME
        resolveSessionEnv: () => ({
          env: { HOME: "/nonexistent/isolated-city-home", PATH: "/usr/bin" },
          extraDirs: [],
          signature: "city-sig-1",
          sourcePath: "/tmp/fake-session-env.json",
        }),
        createProc: (opts) => {
          spawned.push(opts)
          return makeStubProc(`acp-city-${++seq}`, opts)
        },
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "city task" }] }],
        headers: { "x-opencode-session-id": "ses-city-headless" },
      } as any)
      await readAllParts(res.stream)

      expect(spawned).toHaveLength(1)
      expect(spawned[0].env?.OPENCODE_CONFIG_CONTENT).toBeUndefined()
      expect(spawned[0].autoCompactOverride).toBe("400576")

      await bridge.disposeAll()
    } finally {
      if (prevContent === undefined) delete process.env.OPENCODE_CONFIG_CONTENT
      else process.env.OPENCODE_CONFIG_CONTENT = prevContent
      if (prevDisable === undefined) delete process.env.OPENCODE_DISABLE_PROJECT_CONFIG
      else process.env.OPENCODE_DISABLE_PROJECT_CONFIG = prevDisable
      if (prevAgyOverride === undefined) delete process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE
      else process.env.AGY_CLI_AUTO_COMPACT_OVERRIDE = prevAgyOverride
    }
  })

  test("buildUsage preserves disjoint cache reads without folding separate thoughtTokens into inclusive inputTokens", async () => {
    const cases = [
      {
        name: "inclusive input + separate thoughtTokens (thought !== cache)",
        usedUpdates: [1_350],
        promptUsage: {
          inputTokens: 1_000,
          cachedReadTokens: 300,
          outputTokens: 200,
          thoughtTokens: 150,
          totalTokens: 1_350,
        },
        expectInputTotal: 1_000,
        expectCacheRead: 300,
        expectNoCache: 700,
      },
      {
        name: "inclusive input + separate thoughtTokens (thought === cache)",
        usedUpdates: [1_500],
        promptUsage: {
          inputTokens: 1_000,
          cachedReadTokens: 300,
          outputTokens: 200,
          thoughtTokens: 300,
          totalTokens: 1_500,
        },
        expectInputTotal: 1_000,
        expectCacheRead: 300,
        expectNoCache: 700,
      },
      {
        name: "inclusive input + separate thoughtTokens (no cache)",
        usedUpdates: [1_350],
        promptUsage: {
          inputTokens: 1_000,
          outputTokens: 200,
          thoughtTokens: 150,
          totalTokens: 1_350,
        },
        expectInputTotal: 1_000,
        expectCacheRead: undefined,
        expectNoCache: 1_000,
      },
      {
        name: "single-step cached turn (disjoint inputTokens + cachedReadTokens)",
        usedUpdates: [260_499],
        promptUsage: {
          inputTokens: 2_383,
          cachedReadTokens: 257_640,
          outputTokens: 476,
          thoughtTokens: 120,
          totalTokens: 260_499,
        },
        expectInputTotal: 260_023,
        expectCacheRead: 257_640,
        expectNoCache: 2_383,
      },
      {
        name: "disjoint input + separate thoughtTokens (thoughts not folded into input)",
        usedUpdates: [60_700],
        promptUsage: {
          inputTokens: 10_000,
          cachedReadTokens: 50_000,
          outputTokens: 200,
          thoughtTokens: 500,
          totalTokens: 60_700,
        },
        expectInputTotal: 60_000,
        expectCacheRead: 50_000,
        expectNoCache: 10_000,
      },
      {
        name: "disjoint input + cachedReadTokens without totalTokens",
        usedUpdates: [260_499],
        promptUsage: {
          inputTokens: 2_383,
          cachedReadTokens: 257_640,
          outputTokens: 476,
        },
        expectInputTotal: 260_023,
        expectCacheRead: 257_640,
        expectNoCache: 2_383,
      },
      {
        name: "multi-step turn with mid-turn agy compaction dropping occupancy to 25,560",
        usedUpdates: [73_327, 83_560, 25_560],
        promptUsage: {
          inputTokens: 37_304,
          cachedReadTokens: 298_554,
          outputTokens: 1_583,
          thoughtTokens: 224,
          totalTokens: 337_441,
        },
        expectInputTotal: 25_560,
        expectCacheRead: 25_560,
        expectNoCache: 0,
      },
      {
        name: "multi-step turn where uncached input < active used < cumulative total",
        usedUpdates: [73_353, 87_223],
        promptUsage: {
          inputTokens: 16_666,
          cachedReadTokens: 464_703,
          outputTokens: 485,
          thoughtTokens: 76,
          totalTokens: 481_854,
        },
        expectInputTotal: 87_223,
        expectCacheRead: 87_223,
        expectNoCache: 0,
      },
    ]

    for (const tc of cases) {
      const bridge = new SessionBridgeManager(makeFakeCtx(), "/tmp", undefined, {
        defaultAutoCompactOverride: false,
        createProc: (opts) =>
          makeStubProc("acp-usage", opts, async (sid) => {
            for (const used of tc.usedUpdates) {
              opts.onUpdate?.(sid, { sessionUpdate: "usage_update", used, size: 1_048_576 })
            }
            opts.onUpdate?.(sid, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } })
            return { stopReason: "end_turn", usage: tc.promptUsage }
          }),
      })

      const lm = bridge.createLanguageModel("gemini-4-neon")
      const res = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: tc.name }] }],
        headers: { "x-opencode-session-id": `ses-${tc.name}` },
      } as any)
      const parts = await readAllParts(res.stream)
      const finish = parts.find((p) => p.type === "finish")
      expect(finish?.usage.inputTokens.total).toBe(tc.expectInputTotal)
      expect(finish?.usage.inputTokens.cacheRead).toBe(tc.expectCacheRead)
      expect(finish?.usage.inputTokens.noCache).toBe(tc.expectNoCache)
      await bridge.disposeAll()
    }
  })
})
