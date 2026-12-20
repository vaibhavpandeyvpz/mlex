import { getEventListeners } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { MlexModel } from "../client.js";
import { registry } from "./models.js";

const checkpoint = registry()[0];
const messages = [
  {
    role: "user",
    content: "Write the numbers from one to one thousand, in order.",
  },
];

describe.skipIf(!checkpoint)("per-request controls", () => {
  it("cancels before prefill and during decode without poisoning the next request", async () => {
    const model = await MlexModel.load(checkpoint.dir);
    const controller = new AbortController();
    controller.abort();
    const early = await model.generate(messages, { signal: controller.signal });
    expect(early.finishReason).toBe("aborted");
    expect(early.usage.completionTokens).toBe(0);
    const active = new AbortController();
    let count = 0;
    const stopped = await model.generate(
      messages,
      { signal: active.signal, maxTokens: 512 },
      () => {
        count++;
        active.abort();
      },
    );
    expect(count).toBe(1);
    expect(stopped.finishReason).toBe("aborted");
    expect(getEventListeners(active.signal, "abort")).toHaveLength(0);
    const next = await model.generate(messages, { maxTokens: 3 });
    expect(next.finishReason).not.toBe("aborted");
    expect(next.usage.cachedTokens).toBe(0);
  });

  it("keeps request controls separate from the memory budget", async () => {
    const dir = await mkdtemp(join(tmpdir(), "mlex-test-"));
    try {
      const model = await MlexModel.load(checkpoint.dir, { maxBytes: 0 });
      const snapshotPath = join(dir, "conversation.mlexkv");
      const controller = new AbortController();
      await model.generate(messages, {
        maxTokens: 2,
        snapshotPath,
        signal: controller.signal,
      });
      expect(getEventListeners(controller.signal, "abort")).toHaveLength(0);
      const original = await readFile(snapshotPath);
      expect(original.length).toBeGreaterThan(112);
      await model.generate(messages, {
        maxTokens: 3,
        snapshotPath,
        promptCache: false,
      });
      expect((await readFile(snapshotPath)).equals(original)).toBe(true);
      await expect(
        model.generate(messages, { snapshotPath: join(dir, "notes.txt") }),
      ).rejects.toThrow("mlexkv");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
