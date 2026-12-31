import { describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { buildThinAcpPromptBlocks, toolMedia } from "../src/history-sanitizer"
import { SessionBridgeManager } from "../src/session-bridge"

const PNG = Buffer.from("bytes of a").toString("base64")
const JPG = Buffer.from("bytes of b").toString("base64")
const text = (value: string) => ({ type: "text", text: value })
const user = { role: "user", content: [text("Compare them")] }
const result = (id: string) => ({
  role: "tool",
  content: [{ type: "tool-result", toolCallId: id, toolName: "read", output: { type: "text", value: "Image read successfully" } }],
})
const file = (filename: string, mediaType: string, b64: string) => ({
  type: "file", filename, mediaType, data: `data:${mediaType};base64,${b64}`,
})
/** As OpenCode 2.5.1 sends the media of a step's tool results. */
const media = (...files: unknown[]) => ({ role: "user", content: [text("Attached media from tool result:"), ...files] })
const blocks = (prompt: unknown[], ...ids: string[]) => toolMedia(prompt as any, new Set(ids))?.blocks

describe("media of tool results as prompt blocks", () => {
  test("each image comes with its name", () => {
    const prompt = [user, result("c1"), result("c2"), media(file("a.png", "image/png", PNG), file("b.jpg", "image/jpeg", JPG))]
    expect(blocks(prompt, "c1", "c2")!.slice(1)).toEqual([
      { type: "text", text: "a.png" },
      { type: "image", data: PNG, mimeType: "image/png" },
      { type: "text", text: "b.jpg" },
      { type: "image", data: JPG, mimeType: "image/jpeg" },
    ])
  })

  test("a file that cannot be shown is named", () => {
    expect(blocks([user, result("c1"), media(file("a.pdf", "application/pdf", PNG))], "c1")!.at(-1)).toEqual(
      { type: "text", text: "[Attached file: a.pdf (application/pdf)]" },
    )
  })

  test("only what follows the answered calls counts, and a late message keeps its own words", () => {
    const own = { role: "user", content: [text("Look at this"), file("mine.png", "image/png", PNG)] }
    expect(blocks([user, result("c1")], "c1")).toBeUndefined()
    const ownBlocks = [text("Look at this"), { type: "image", data: PNG, mimeType: "image/png" }]
    expect(blocks([user, result("c1"), own], "c1")).toEqual(ownBlocks)
    const both = blocks([user, result("c1"), media(file("a.png", "image/png", PNG)), own], "c1")!
    expect(both.slice(1)).toEqual([text("a.png"), { type: "image", data: PNG, mimeType: "image/png" }, ...ownBlocks])
    expect(blocks([user, result("c1"), media(file("a.png", "image/png", PNG)), result("c2")], "c2")).toBeUndefined()
  })
})

describe("showing an opened image to the model", () => {
  type Settle = { resolve: (value: unknown) => void; reject: (error: Error) => void }

  async function openImage(tool: "read" | "question" = "read", after: unknown[] = [media(file("a.png", "image/png", PNG))]) {
    const sent: any[][] = []
    const prompts: Settle[] = []
    const ctx = {
      options: {},
      location: { directory: "/tmp/acp-test-dir" },
      storage: { get: () => Effect.succeed(undefined), set: () => Effect.void, remove: () => Effect.void },
      session: { get: () => Effect.succeed({ location: { directory: "/tmp/acp-test-dir" } }), update: () => Effect.void },
      permission: { assert: () => Effect.void },
    }
    const bridge = new SessionBridgeManager(ctx as any, "/tmp/acp-test-dir", undefined, {
      createProc: () => ({
        isClosed: false, initialize: async () => ({}), authenticate: async () => ({}),
        newSession: async () => ({ sessionId: "acp-images" }), setModel: async () => {},
        setMode: async () => {}, notifyCancel: () => {}, dispose: async () => {},
        prompt: (_id: string, content: any[]) => {
          sent.push(content)
          return new Promise((resolve, reject) => prompts.push({ resolve, reject }))
        },
      } as any),
    })
    const headers = { "x-opencode-session-id": "images" }
    const lm = bridge.createLanguageModel("gemini-4-neon")
    const drain = async (stream: ReadableStream<any>) => {
      const parts: any[] = []
      for await (const part of stream as any) parts.push(part)
      return parts
    }
    const first = (await lm.doStream({ prompt: [user], headers } as any)).stream
    const session = (bridge as any).sessions.get("images")
    let answer: any
    const answered = (bridge as any)
      .handleIncomingMcpCall("images", "read", { path: "a.png" }, new AbortController().signal)
      .then((value: any) => { answer = value })
    if (tool === "question") {
      for (const pending of session.activeTurn.pendingMcpCalls.values()) pending.userQuestion = true
    }
    ;(bridge as any).tryFlushToolCalls(session, session.activeTurn)
    const call = (await drain(first)).find((part) => part.type === "tool-call")
    const second = (await lm.doStream({
      prompt: [user, result(call.toolCallId), ...after], headers,
    } as any)).stream
    await new Promise((resolve) => setTimeout(resolve, 5))
    return { bridge, session, sent, prompts, toolCallId: call.toolCallId, answered, answer: () => answer, rest: drain(second) }
  }

  test("the image is sent first, the result follows once agy has it, and the last prompt ends the turn", async () => {
    const run = await openImage()
    try {
      expect(run.sent).toHaveLength(2)
      expect(run.sent[1].at(-1)).toEqual({ type: "image", data: PNG, mimeType: "image/png" })
      expect(run.answer()).toBeUndefined()
      run.prompts[0].resolve({ stopReason: "end_turn", usage: { outputTokens: 7 } })
      await run.answered
      expect(run.answer()).toEqual({ content: [text("Image read successfully")], isError: false })
      let ended = false
      void run.rest.then(() => { ended = true })
      await new Promise((resolve) => setTimeout(resolve, 5))
      expect(ended).toBe(false)
      run.prompts[1].resolve({ stopReason: "end_turn", usage: { outputTokens: 5 } })
      const end = (await run.rest).at(-1)
      expect(end?.finishReason?.unified).toBe("stop")
      expect(end?.usage.outputTokens.total).toBe(12)
    } finally {
      await run.bridge.disposeAll()
    }
  })

  const finished = '<background-result kind="shell" id="sh_1" state="completed">DONE-42</background-result>'

  test("a background result that arrives with the tool result reaches the model", async () => {
    const run = await openImage("read", [{ role: "user", content: [text(finished)] }])
    try {
      expect(run.sent[1]).toEqual([text(finished)])
      run.prompts[0].resolve({ stopReason: "end_turn" })
      await run.answered
      expect(run.answer()).toEqual({ content: [text("Image read successfully")], isError: false })
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("a background result that is refused as a prompt comes with the tool result", async () => {
    const run = await openImage("read", [{ role: "user", content: [text(finished)] }])
    try {
      run.prompts[1].reject(new Error("busy"))
      await run.answered
      expect(run.answer().content[0].text).toContain(finished)
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("a refused image is reported to the model and the turn goes on", async () => {
    const run = await openImage()
    try {
      run.prompts[1].reject(new Error("image too large"))
      await run.answered
      expect(run.answer().content[0].text).toContain("could not be shown to you: image too large")
      run.prompts[0].resolve({ stopReason: "end_turn" })
      expect((await run.rest).at(-1)?.finishReason?.unified).toBe("stop")
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("an image agy already has is not sent again when the user steers", async () => {
    const run = await openImage()
    try {
      const history = [user, result(run.toolCallId), media(file("a.png", "image/png", PNG))]
      const next = [...history, { role: "user", content: [text("Stop, look at b")] }]
      const resend = () =>
        buildThinAcpPromptBlocks(next as any, { alreadyDelivered: run.session.lastDeliveredUserTail.run })
      expect(resend()).toEqual([{ type: "text", text: "Stop, look at b" }])
      run.prompts[1].reject(new Error("image too large"))
      await run.answered
      expect(resend().some((block) => block.type === "image")).toBe(true)
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("a steer that crosses a refusal keeps following the prompt that still runs", async () => {
    const run = await openImage()
    try {
      ;(run.bridge as any).yieldTurnForSteer(run.session, run.session.activeTurn)
      run.prompts[1].reject(new Error("image too large"))
      await run.answered
      expect(run.session.settlingPrompt).toBeDefined()
      expect(run.session.steeredPrompt).toBe(run.session.settlingPrompt)
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("a refusal never changes a question's answer", async () => {
    const run = await openImage("question")
    try {
      run.prompts[1].reject(new Error("waiting for an answer"))
      await run.answered
      expect(run.answer().content).toEqual([text("Image read successfully")])
    } finally {
      await run.bridge.disposeAll()
    }
  })

  test("a quota error that arrives with the earlier prompt's end fails the turn", async () => {
    const run = await openImage()
    try {
      run.prompts[1].reject(new Error("RESOURCE_EXHAUSTED (code 429)"))
      run.prompts[0].resolve({ stopReason: "end_turn" })
      await run.answered
      expect(run.answer().content).toEqual([text("Image read successfully")])
      const end = await run.rest.then((parts) => parts.at(-1), (error) => ({ type: "error", error }))
      expect(end?.type).toBe("error")
    } finally {
      await run.bridge.disposeAll()
    }
  })
})
