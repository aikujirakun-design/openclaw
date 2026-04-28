import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { runPreparedCliAgent } from "./cli-runner.js";
import { buildCliResumeReplayPrompt } from "./cli-runner/replay-builder.js";
import type { PreparedCliRunContext } from "./cli-runner/types.js";
import { FailoverError } from "./failover-error.js";

const mocks = vi.hoisted(() => ({
  executePreparedCliRun: vi.fn(),
}));

vi.mock("./cli-runner/execute.runtime.js", () => ({
  executePreparedCliRun: mocks.executePreparedCliRun,
}));

const tempRoots: string[] = [];

beforeEach(() => {
  mocks.executePreparedCliRun.mockReset();
});

afterEach(() => {
  for (const root of tempRoots.splice(0)) {
    fs.rmSync(root, { force: true, recursive: true });
  }
});

describe("Claude CLI session_expired transcript replay", () => {
  it("fresh retry uses replay plus current prompt and does not pass --resume", async () => {
    const fixture = createFixture({
      agentId: "tsuki",
      sessionId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
      messages: [
        userMessage("浜村支店長へのメール草案を作って"),
        assistantMessage("件名: ご面談のお願い\n浜村支店長、本文案です。"),
        userMessage("送って"),
      ],
    });

    mocks.executePreparedCliRun
      .mockRejectedValueOnce(expiredError())
      .mockImplementationOnce(async (context: PreparedCliRunContext, cliSessionId?: string) => ({
        text: "送信前確認を行います",
        rawText: "送信前確認を行います",
        sessionId: "fresh-cli-session",
        finalPromptText: context.params.prompt,
        usage: { input: 100, output: 20, total: 120 },
        cliSessionId,
      }));

    const result = await runPreparedCliAgent(
      buildContext({
        fixture,
        currentPrompt: "送って",
        cliSessionId: "expired-cli-session",
      }),
    );

    expect(mocks.executePreparedCliRun).toHaveBeenCalledTimes(2);
    expect(mocks.executePreparedCliRun.mock.calls[0]?.[1]).toBe("expired-cli-session");
    expect(mocks.executePreparedCliRun.mock.calls[1]?.[1]).toBeUndefined();

    const replayContext = mocks.executePreparedCliRun.mock.calls[1]?.[0] as
      | PreparedCliRunContext
      | undefined;
    expect(replayContext?.params.prompt).toContain("<openclaw_resume_replay>");
    expect(replayContext?.params.prompt).toContain("浜村支店長");
    expect(replayContext?.params.prompt).toContain("<current_user_message>\n送って");
    expect(result.meta.agentMeta?.cliSessionBinding?.sessionId).toBe("fresh-cli-session");
  });

  it("fails closed when transcript is missing and never sends a current-only fresh prompt", async () => {
    const fixture = createFixture({
      agentId: "tsuki",
      sessionId: "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
      messages: [],
      skipTranscript: true,
    });

    mocks.executePreparedCliRun.mockRejectedValueOnce(expiredError());

    await expect(
      runPreparedCliAgent(
        buildContext({
          fixture,
          currentPrompt: "送って",
          cliSessionId: "expired-cli-session",
        }),
      ),
    ).rejects.toMatchObject({ reason: "session_expired" });

    expect(mocks.executePreparedCliRun).toHaveBeenCalledTimes(1);
  });

  it("drops the duplicated current prompt from transcript replay", async () => {
    const fixture = createFixture({
      agentId: "main",
      sessionId: "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
      messages: [userMessage("草案作って"), assistantMessage("草案です"), userMessage("送って")],
    });

    const replay = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      storePath: fixture.storePath,
      sessionFile: fixture.sessionFile,
      currentPrompt: "送って",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(replay.ok).toBe(true);
    if (replay.ok) {
      expect(replay.droppedCurrentPromptDuplicate).toBe(true);
      expect(replay.prompt.match(/\n送って\n/g)?.length).toBe(1);
    }
  });

  it("caps tool result text and redacts credentials before replay", async () => {
    const secret = "ghp_abcdefghijklmnopqrstuvwxyz123456";
    const fixture = createFixture({
      agentId: "main",
      sessionId: "dddddddd-dddd-4ddd-8ddd-dddddddddddd",
      messages: [
        userMessage("ログ確認して"),
        {
          role: "tool",
          content: [
            {
              type: "tool_result",
              content: `${"x".repeat(9000)}\nsecret=${secret}`,
            },
          ],
        },
        assistantMessage("確認しました"),
      ],
    });

    const replay = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      storePath: fixture.storePath,
      sessionFile: fixture.sessionFile,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      maxToolResultChars: 512,
    });

    expect(replay.ok).toBe(true);
    if (replay.ok) {
      expect(replay.prompt).toContain("OpenClaw replay truncated");
      expect(replay.prompt).not.toContain(secret);
      expect(replay.prompt).not.toContain("ghp_");
    }
  });

  it("honors replay token budget while keeping the recent tail", async () => {
    const messages = Array.from({ length: 80 }, (_, index) =>
      index % 2 === 0
        ? userMessage(`古い依頼 ${index} ${"u".repeat(250)}`)
        : assistantMessage(`古い回答 ${index} ${"a".repeat(250)}`),
    );
    messages.push(assistantMessage("最後の決定事項: 添付してから送る"));
    const fixture = createFixture({
      agentId: "aoi",
      sessionId: "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee",
      messages,
    });

    const replay = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      storePath: fixture.storePath,
      sessionFile: fixture.sessionFile,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      maxReplayTokens: 1_800,
    });

    expect(replay.ok).toBe(true);
    if (replay.ok) {
      expect(replay.prompt).toContain("最後の決定事項");
      expect(replay.droppedMessageCount).toBeGreaterThan(0);
      expect(replay.estimatedTokens).toBeLessThanOrEqual(1_800);
    }
  });

  it("falls back from stale sessionFile to sessionId.jsonl", async () => {
    const fixture = createFixture({
      agentId: "mira",
      sessionId: "ffffffff-ffff-4fff-8fff-ffffffffffff",
      messages: [userMessage("前提"), assistantMessage("stale file fallback works")],
    });
    const staleSessionFile = path.join(
      path.dirname(fixture.sessionFile),
      "99999999-9999-4999-8999-999999999999.jsonl",
    );

    const replay = await buildCliResumeReplayPrompt({
      sessionId: fixture.sessionId,
      agentId: fixture.agentId,
      storePath: fixture.storePath,
      sessionFile: staleSessionFile,
      currentPrompt: "続けて",
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
    });

    expect(replay.ok).toBe(true);
    if (replay.ok) {
      expect(replay.prompt).toContain("stale file fallback works");
      expect(replay.transcriptCandidateCount).toBeGreaterThan(1);
    }
  });
});

function expiredError(): FailoverError {
  return new FailoverError("No conversation found with session ID expired-cli-session", {
    reason: "session_expired",
    provider: "claude-cli",
    model: "claude-sonnet-4-6",
    status: 410,
  });
}

function buildContext(params: {
  fixture: Fixture;
  currentPrompt: string;
  cliSessionId: string;
}): PreparedCliRunContext {
  return {
    params: {
      sessionId: params.fixture.sessionId,
      sessionKey: `agent:${params.fixture.agentId}:discord:channel:test`,
      agentId: params.fixture.agentId,
      sessionFile: params.fixture.sessionFile,
      workspaceDir: params.fixture.workspaceDir,
      config: {},
      prompt: params.currentPrompt,
      provider: "claude-cli",
      model: "claude-sonnet-4-6",
      timeoutMs: 30_000,
      runId: "run-test",
      cliSessionId: params.cliSessionId,
    },
    started: Date.now(),
    workspaceDir: params.fixture.workspaceDir,
    backendResolved: { id: "claude-cli" } as never,
    preparedBackend: { backend: {} as never, cleanup: vi.fn() },
    reusableCliSession: { sessionId: params.cliSessionId },
    modelId: "claude-sonnet-4-6",
    normalizedModel: "claude-sonnet-4-6",
    systemPrompt: "system",
    systemPromptReport: {} as never,
    bootstrapPromptWarningLines: [],
    authEpochVersion: 0,
  };
}

type Fixture = {
  root: string;
  agentId: string;
  sessionId: string;
  storePath: string;
  sessionFile: string;
  workspaceDir: string;
};

function createFixture(params: {
  agentId: string;
  sessionId: string;
  messages: unknown[];
  skipTranscript?: boolean;
}): Fixture {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "openclaw-replay-fixture-"));
  tempRoots.push(root);
  const sessionsDir = path.join(root, "agents", params.agentId, "sessions");
  const workspaceDir = path.join(root, "workspace");
  fs.mkdirSync(sessionsDir, { recursive: true });
  fs.mkdirSync(workspaceDir, { recursive: true });

  const storePath = path.join(sessionsDir, "sessions.json");
  const sessionFile = path.join(sessionsDir, `${params.sessionId}.jsonl`);
  fs.writeFileSync(storePath, "{}");
  if (!params.skipTranscript) {
    fs.writeFileSync(
      sessionFile,
      params.messages
        .map((message, index) => JSON.stringify({ id: `line-${index}`, message }))
        .join("\n"),
    );
  }

  return {
    root,
    agentId: params.agentId,
    sessionId: params.sessionId,
    storePath,
    sessionFile,
    workspaceDir,
  };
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
