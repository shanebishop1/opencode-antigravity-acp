import { describe, expect, test } from "bun:test"
import { Effect } from "effect"
import { toolMediaBlocks } from "../src/history-sanitizer"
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
const blocks = (prompt: unknown[], ...ids: string[]) => toolMediaBlocks(prompt as any, new Set(ids))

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

  test("only the media of the answered calls counts, never a person's own message", () => {
    const own = { role: "user", content: [text("Look at this"), file("mine.png", "image/png", PNG)] }
    expect(blocks([user, result("c1")], "c1")).toBeUndefined()
    expect(blocks([user, result("c1"), own], "c1")).toBeUndefined()
    expect(blocks([user, result("c1"), media(file("a.png", "image/png", PNG)), result("c2")], "c2")).toBeUndefined()
  })
})

describe("showing an opened image to the model", () => {
  type Settle = { resolve: (value: unknown) => void; reject: (error: Error) => void }

  async function openImage() {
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
    ;(bridge as any).tryFlushToolCalls(session, session.activeTurn)
    const call = (await drain(first)).find((part) => part.type === "tool-call")
    const second = (await lm.doStream({
      prompt: [user, result(call.toolCallId), media(file("a.png", "image/png", PNG))], headers,
    } as any)).stream
    await new Promise((resolve) => setTimeout(resolve, 5))
    return { bridge, sent, prompts, answered, answer: () => answer, rest: drain(second) }
  }

  test("the image is sent first, the result follows once agy has it, and the last prompt ends the turn", async () => {
    const run = await openImage()
    try {
      expect(run.sent).toHaveLength(2)
      expect(run.sent[1].at(-1)).toEqual({ type: "image", data: PNG, mimeType: "image/png" })
      expect(run.answer()).toBeUndefined()
      run.prompts[0].resolve({ stopReason: "end_turn" })
      await run.answered
      expect(run.answer()).toEqual({ content: [text("Image read successfully")], isError: false })
      let ended = false
      void run.rest.then(() => { ended = true })
      await new Promise((resolve) => setTimeout(resolve, 5))
      expect(ended).toBe(false)
      run.prompts[1].resolve({ stopReason: "end_turn" })
      expect((await run.rest).at(-1)?.finishReason?.unified).toBe("stop")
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
})
