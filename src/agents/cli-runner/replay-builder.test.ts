import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { buildCliResumeReplayPrompt } from "./replay-builder.js";

const tempRoots: string[] = [];

afterEach(() => {
  for (const root of tempRoots.splice(0)) {
    fs.rmSync(root, { force: true, recursive: true });
  }
});

describe("buildCliResumeReplayPrompt", () => {
  it("builds replay from an OpenClaw transcript and drops the duplicated current user turn", async () => {
    const fixture = createTranscriptFixture({
      agentId: "tsuki",
      sessionId: "11111111-1111-4111-8111-111111111111",
      messages: [
        userMessage("浜村支店長へのメール草案を作って"),
        assistantMessage("件名: ご相談\n浜村支店長、本文案です。"),
        userMessage("送って"),
      ],
    });

    const result = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      sessionFile: fixture.sessionFile,
      storePath: fixture.storePath,
      sessionKey: "agent:tsuki:discord:channel:1488341145292509325",
      currentPrompt: "送って",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(result.ok).toBe(true);
    if (!result.ok) {
      return;
    }
    expect(result.prompt).toContain("浜村支店長");
    expect(result.prompt).toContain("<current_user_message>\n送って\n</current_user_message>");
    expect(result.droppedCurrentPromptDuplicate).toBe(true);
    expect(result.prompt.match(/\n送って\n/g)?.length).toBe(1);
  });

  it("resolves sessionId.jsonl when sessionFile points at a stale missing transcript", async () => {
    const fixture = createTranscriptFixture({
      agentId: "tsuki",
      sessionId: "22222222-2222-4222-8222-222222222222",
      sessionFileName: "22222222-2222-4222-8222-222222222222.jsonl",
      messages: [userMessage("前の話"), assistantMessage("復元できる本文")],
    });

    const staleSessionFile = path.join(
      path.dirname(fixture.sessionFile),
      "99999999-9999-4999-8999-999999999999.jsonl",
    );

    const result = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      sessionFile: staleSessionFile,
      storePath: fixture.storePath,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.prompt).toContain("復元できる本文");
      expect(result.transcriptCandidateCount).toBeGreaterThan(1);
    }
  });

  it("fails closed when no OpenClaw transcript can be resolved", async () => {
    const root = createTempRoot();
    const storePath = path.join(root, "agents", "tsuki", "sessions", "sessions.json");
    fs.mkdirSync(path.dirname(storePath), { recursive: true });
    fs.writeFileSync(storePath, "{}");

    const result = await buildCliResumeReplayPrompt({
      sessionId: "33333333-3333-4333-8333-333333333333",
      agentId: "tsuki",
      storePath,
      currentPrompt: "送って",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(result).toMatchObject({ ok: false, reason: "no_transcript" });
  });

  it("caps historical tool result text before rendering replay", async () => {
    const largeResult = "A".repeat(10_000);
    const fixture = createTranscriptFixture({
      agentId: "main",
      sessionId: "44444444-4444-4444-8444-444444444444",
      messages: [
        userMessage("ログを見て"),
        {
          role: "tool",
          content: [{ type: "tool_result", content: largeResult }],
        },
        assistantMessage("必要な結論は tail にあります"),
      ],
    });

    const result = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      sessionFile: fixture.sessionFile,
      storePath: fixture.storePath,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      maxToolResultChars: 512,
    });

    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.prompt.length).toBeLessThan(5_000);
      expect(result.prompt).toContain("OpenClaw replay truncated");
    }
  });

  it("redacts credential-like strings from replay content", async () => {
    const token = "ghp_abcdefghijklmnopqrstuvwxyz123456";
    const fixture = createTranscriptFixture({
      agentId: "main",
      sessionId: "55555555-5555-4555-8555-555555555555",
      messages: [userMessage(`ログに ${token} が入っていた`), assistantMessage("確認しました")],
    });

    const result = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      sessionFile: fixture.sessionFile,
      storePath: fixture.storePath,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.prompt).not.toContain(token);
      expect(result.prompt).toContain("ghp_ab");
    }
  });

  it("keeps only the transcript tail when the replay token budget is small", async () => {
    const messages = Array.from({ length: 40 }, (_, index) =>
      index % 2 === 0
        ? userMessage(`古い依頼 ${index} ${"x".repeat(200)}`)
        : assistantMessage(`古い回答 ${index} ${"y".repeat(200)}`),
    );
    messages.push(assistantMessage("最後の重要な結論"));
    const fixture = createTranscriptFixture({
      agentId: "aoi",
      sessionId: "66666666-6666-4666-8666-666666666666",
      messages,
    });

    const result = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      sessionFile: fixture.sessionFile,
      storePath: fixture.storePath,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      maxReplayTokens: 1_600,
    });

    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.prompt).toContain("最後の重要な結論");
      expect(result.droppedMessageCount).toBeGreaterThan(0);
      expect(result.estimatedTokens).toBeLessThanOrEqual(1_600);
    }
  });
});

function createTranscriptFixture(params: {
  agentId: string;
  sessionId: string;
  sessionFileName?: string;
  messages: unknown[];
}): {
  agentId: string;
  sessionId: string;
  storePath: string;
  sessionFile: string;
} {
  const root = createTempRoot();
  const sessionsDir = path.join(root, "agents", params.agentId, "sessions");
  fs.mkdirSync(sessionsDir, { recursive: true });
  const storePath = path.join(sessionsDir, "sessions.json");
  const sessionFile = path.join(sessionsDir, params.sessionFileName ?? `${params.sessionId}.jsonl`);
  fs.writeFileSync(storePath, "{}");
  fs.writeFileSync(
    sessionFile,
    params.messages
      .map((message, index) =>
        JSON.stringify({
          id: `line-${index}`,
          message,
        }),
      )
      .join("\n"),
  );
  return {
    agentId: params.agentId,
    sessionId: params.sessionId,
    storePath,
    sessionFile,
  };
}

function createTempRoot(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "openclaw-replay-builder-"));
  tempRoots.push(root);
  return root;
}

function userMessage(content: string): unknown {
  return { role: "user", content, timestamp: 1_775_000_000_000 };
}

function assistantMessage(content: string): unknown {
  return {
    role: "assistant",
    content: [{ type: "text", text: content }],
    timestamp: 1_775_000_001_000,
  };
}
