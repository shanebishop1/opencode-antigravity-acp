import { describe, expect, test } from "bun:test"
import {
  buildTextOnlyHandoffPromptBlocks,
  TEXT_ONLY_HANDOFF_HEADER,
  TOOL_EVIDENCE_HANDOFF_HEADER,
} from "../src/history-sanitizer.js"

// A replay that drops or cuts history must say so. Without a notice, a model
// that lost an agreed-items reply answered "Nothing was agreed in this chat".
const NOTICE = "Some earlier context was left out to fit; missing context is not evidence either way."

const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] })
const assistant = (text: string) => ({ role: "assistant", content: [{ type: "text", text }] })
const firstText = (blocks: any[]) => (blocks[0]?.type === "text" ? blocks[0].text : "")

describe("history handoff omission notice", () => {
  test("no notice when the whole history fits", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks(
      [user("first ask"), assistant("first answer"), user("now")] as any,
      { maxChars: 10_000 },
    )
    const text = firstText(blocks)
    expect(text.startsWith(`${TEXT_ONLY_HANDOFF_HEADER}\n[Historical user]: first ask`)).toBe(true)
    expect(text).not.toContain(NOTICE)
  })

  test("dropping whole old lines adds the notice right after the header", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks(
      [user("A".repeat(3000)), assistant("agreed items: 1. ship it"), user("now")] as any,
      { maxChars: 1000 },
    )
    const text = firstText(blocks)
    expect(text.startsWith(`${TEXT_ONLY_HANDOFF_HEADER}\n${NOTICE}\n[Historical assistant]: agreed items`)).toBe(true)
    expect(text).not.toContain("AAAA")
  })

  test("the notice is not charged to the budget: a line that fits exactly is still kept", () => {
    // Budget = maxChars - header. Two lines cost (len + 2) each. Size them to fill the budget
    // exactly; a third, older line must be dropped. Charging the notice would drop line B too.
    const budget = 2000
    const maxChars = TEXT_ONLY_HANDOFF_HEADER.length + budget
    const lineB = `[Historical assistant]: ${"B".repeat(budget / 2 - 2 - "[Historical assistant]: ".length)}`
    const lineC = `[Historical user]: ${"C".repeat(budget / 2 - 2 - "[Historical user]: ".length)}`
    expect(lineB.length + 2 + lineC.length + 2).toBe(budget)
    const blocks = buildTextOnlyHandoffPromptBlocks(
      [
        user("old line that must go"),
        assistant(lineB.slice("[Historical assistant]: ".length)),
        user(lineC.slice("[Historical user]: ".length)),
        assistant("tail"),
        user("now"),
      ] as any,
      { maxChars: maxChars + "\n\n[Historical assistant]: tail".length },
    )
    const text = firstText(blocks)
    expect(text).toContain(NOTICE)
    expect(text).not.toContain("old line that must go")
    expect(text).toContain(lineB)
    expect(text).toContain(lineC)
  })

  test("cutting a single oversized line adds the notice", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks([assistant("X".repeat(5000)), user("now")] as any, {
      maxChars: 1000,
    })
    const text = firstText(blocks)
    expect(text).toContain("[truncated]")
    expect(text).toContain(NOTICE)
  })

  test("trimming the pinned checkpoint adds the notice and keeps the summary", () => {
    const checkpoint = [
      "<conversation-checkpoint>",
      "<summary>KEY OBJECTIVE: keep agreed items</summary>",
      "<recent-context>",
      "OLDER ".repeat(800),
      "</recent-context>",
      "</conversation-checkpoint>",
    ].join("\n")
    const blocks = buildTextOnlyHandoffPromptBlocks(
      [user(checkpoint), assistant("ok"), user("newer"), assistant("newer answer"), user("now")] as any,
      { maxChars: 2000 },
    )
    const text = firstText(blocks)
    expect(text).toContain("<summary>KEY OBJECTIVE: keep agreed items</summary>")
    expect(text).toContain(NOTICE)
  })

  test("when every history line is dropped, the header and notice are still sent", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks([assistant("Y".repeat(500)), user("now")] as any, {
      maxChars: TEXT_ONLY_HANDOFF_HEADER.length + 10,
    })
    expect(firstText(blocks)).toBe(`${TEXT_ONLY_HANDOFF_HEADER}\n${NOTICE}\n`)
    expect(JSON.stringify(blocks)).toContain("now")
  })

  test("a budget too small for the header still sends no history block, as before", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks([assistant("Y".repeat(500)), user("now")] as any, {
      maxChars: 10,
    })
    expect(JSON.stringify(blocks)).not.toContain(TEXT_ONLY_HANDOFF_HEADER)
    expect(JSON.stringify(blocks)).toContain("now")
  })

  test("at the header-size boundary the block stays within maxChars plus the notice line", () => {
    const msgs = [assistant("Y".repeat(500)), user("now")] as any
    const atHeader = buildTextOnlyHandoffPromptBlocks(msgs, { maxChars: TEXT_ONLY_HANDOFF_HEADER.length })
    expect(JSON.stringify(atHeader)).not.toContain(TEXT_ONLY_HANDOFF_HEADER)
    const maxChars = TEXT_ONLY_HANDOFF_HEADER.length + 1
    const text = firstText(buildTextOnlyHandoffPromptBlocks(msgs, { maxChars }))
    expect(text).toBe(`${TEXT_ONLY_HANDOFF_HEADER}\n${NOTICE}\n`)
    expect(text.length).toBeLessThanOrEqual(maxChars + NOTICE.length + 1)
  })

  test("the goal-judge form (tool evidence) gets the same notice", () => {
    const blocks = buildTextOnlyHandoffPromptBlocks(
      [user("Z".repeat(4000)), assistant("claim: tests pass"), user("judge")] as any,
      { maxChars: TOOL_EVIDENCE_HANDOFF_HEADER.length + 600, includeToolEvidence: true },
    )
    const text = firstText(blocks)
    expect(text.startsWith(`${TOOL_EVIDENCE_HANDOFF_HEADER}\n${NOTICE}\n`)).toBe(true)
  })
})
