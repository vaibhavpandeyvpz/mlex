# mlex.js

**Run your favorite LLMs at blazing-fast speeds on Apple Silicon — from Node.js.**

`mlex.js` is a native Node.js addon (prebuilt, no compiler required) wrapping [Apple MLX](https://github.com/ml-explore/mlx) for local LLM inference on the GPU via Metal. It loads MLX-format checkpoints straight from a Hugging Face Hub-style model directory and gives you a single OpenAI-style `generate` call, with streaming, system prompts, tool calling, and multi-modal (image/audio/video) input built in.

Under the hood, this package wraps the [`mlex`](https://crates.io/crates/mlex) Rust crate.

## Features

- **No Python, no system MLX install.** Everything needed to run MLX models is compiled into the native addon.
- **Broad quantization support.** Dense bf16/fp16, affine 2/3/4/5/6/8-bit at any group size, `mxfp4`, `mxfp8`, `nvfp4`, and mixed per-layer precision checkpoints such as **OptiQ** or Google **QAT** exports.
- **Wide architecture coverage.** Qwen2/Qwen3/Qwen3.5 (dense + MoE + vision-capable variants), Gemma4 (text + multi-modal), NemotronH, DharaAR, and vanilla-Llama-shaped checkpoints (e.g. MiniCPM5).
- **Multi-modal.** Attach images on vision-capable Qwen3.5 or Gemma4 checkpoints, and attach audio/video on Gemma4 checkpoints with the corresponding towers.
- **System prompts.** A leading `{ role: 'system' }` message is rendered by every supported chat template, exactly like the OpenAI/Anthropic system role.
- **Reasoning / "thinking".** Opt into native "thinking" mode on the families that support it, with an optional token budget and the reasoning span split out of `text` automatically.
- **Usage metrics.** Every reply includes an OpenAI/Anthropic-style `usage` block (`promptTokens`, `cachedTokens`, `completionTokens`).
- **Tool calling.** Pass OpenAI-style function schemas; get parsed tool calls back out of the reply.
- **Streaming.** Optional `onToken` callback fires once per generated token.
- **Prompt caching and cancellation.** The model reuses complete cached prefixes in memory. You can bound the pool, save text state across restarts and stop requests with an `AbortSignal`.

## Installation

```bash
npm install mlex.js
```

Prebuilt binaries are published for `aarch64-apple-darwin` only. `mlex.js` requires macOS on Apple Silicon — MLX's Metal backend doesn't run on Intel Macs, so there's no x86_64 build.

## Quickstart

```js
import { MlexModel } from "mlex.js";

const model = await MlexModel.load("./models/Qwen3-0.6B-4bit");

const messages = [{ role: "user", content: "Say hello in five words." }];
const { text } = await model.generate(messages);
console.log(text);
```

`generate` always resolves with `{ text, toolCalls, usage, reasoning }` (`toolCalls` is an empty array unless you pass `tools` — see [Tool calling](#tool-calling) below; `reasoning` is `undefined` unless the model emitted a recognized reasoning span — see [Reasoning](#reasoning--thinking) below).

### System prompts

A leading `{ role: 'system', content: ... }` message is rendered by every supported chat template (Qwen, Gemma4, NemotronH, DharaAR, ...) exactly like OpenAI/Anthropic's system role — put instructions there rather than folding them into the first user turn:

```js
const messages = [
  {
    role: "system",
    content: "You are a terse assistant. Answer in one sentence.",
  },
  { role: "user", content: "What's the capital of France?" },
];
const { text } = await model.generate(messages);
```

### Streaming tokens

```js
const { text } = await model.generate(messages, undefined, (err, token) => {
  if (!err) process.stdout.write(token.text);
});
```

Each streamed `token` also carries a `kind` — `'text'`, `'reasoning'`, or `'toolCall'` — so you can route reasoning, the final answer, and in-progress tool-call syntax to separate UI regions live, instead of waiting for the resolved `{ text, reasoning, toolCalls }` once generation finishes (mirroring OpenAI/Anthropic's typed streaming deltas). It's best-effort at token granularity — a marker split across two tokens is only classified correctly once its second half arrives:

```js
let liveAnswer = "";
let liveThinking = "";
await model.generate(messages, { enableThinking: true }, (err, token) => {
  if (err) return;
  if (token.kind === "reasoning") liveThinking += token.text;
  else if (token.kind === "text") liveAnswer += token.text;
  // token.kind === 'toolCall' -> raw, not-yet-parsed tool-call syntax
});
```

### Multi-turn conversations

Pass the full `messages` array every turn. A cache hit requires the entire stored token sequence to match the start of the new prompt, with at least one token left to evaluate. Sharing only the system prompt or changing the rendered chat history can cause a miss. For media, the attachment bytes and order must also match.

```js
const messages = [{ role: "user", content: "What's the capital of France?" }];
const { text } = await model.generate(messages);

messages.push({ role: "assistant", content: text });
messages.push({ role: "user", content: "What's its population?" });
const { text: reply2 } = await model.generate(messages);
```

The cache is a small in-process pool (LRU + idle-TTL eviction, keyed by longest exact-prefix match on token ids), sized once when the model loads — pass a second argument to `MlexModel.load` to override the defaults (16 entries, a 5 minute idle TTL, and an 8-token minimum before a prefix is worth caching at all):

```js
const model = await MlexModel.load("./models/Qwen3-0.6B-4bit", {
  maxEntries: 32,
  ttlSeconds: 60,
  minCacheableTokens: 16,
  maxBytes: 512 * 1024 ** 2, // 512 MiB of retained token IDs and tensors
});
```

The optional `maxBytes` budget covers retained token IDs and tensor sizes. It excludes model weights, temporary allocations and active requests. With no byte budget the entry count and TTL still apply. When active MLX memory exceeds 90% of its allocator limit, the pool also sheds least recently used entries. Set `maxBytes: 0` to disable in-memory retention. Pass `promptCache: false` on a request to bypass both memory and disk.

### Cancellation and restart recovery

```js
const controller = new AbortController();
const timer = setTimeout(() => controller.abort(), 10_000);
try {
  const result = await model.generate(messages, {
    signal: controller.signal,
    snapshotPath: "./private/chat-42.mlexkv",
  });
  if (result.finishReason === "aborted") console.log("Stopped");
  else console.log(result.text, result.usage.cachedTokens);
} finally {
  clearTimeout(timer);
}
```

Cancellation is cooperative. The engine checks between 512-token chunks of text prefill and during decoding. Media preprocessing and submitted GPU work can finish first. An aborted decode can return partial text with no tool calls. It does not replace cached state.

Disk caching is off by default. Use a separate `.mlexkv` path per conversation in an existing private directory you control. A successful text turn can atomically replace the file. On a memory miss, the same checkpoint can restore the saved state if the prefix matches. Missing, incompatible or corrupt files cause a cold prefill. Reads and writes are best effort, add latency and have a 2 GiB file limit. Snapshots contain sensitive, unencrypted model state. Only read trusted files and delete them when the conversation is removed. The memory TTL does not clean up files.

### Sampling options

```js
const { text } = await model.generate(messages, {
  maxTokens: 512,
  temperature: 0.7,
  topP: 0.95,
  topK: 40,
  seed: 42,
});
```

### Reasoning / "thinking"

Qwen3/3.5/3.6, Gemma4, MiniCPM5, and NemotronH checkpoints support an opt-in "thinking" mode via their chat template's `enable_thinking` variable. Set `options.enableThinking` to turn it on; any reasoning span the model emits (`<think>...</think>` or Gemma4's `<|channel>thought...<channel|>`) is stripped out of `text` automatically and returned separately as `reasoning`. `options.reasoningBudgetTokens` caps how long that span may run — once the budget is hit, generation is force-moved to the final answer, mirroring Anthropic's extended-thinking `budget_tokens`:

```js
const { text, reasoning } = await model.generate(messages, {
  enableThinking: true,
  reasoningBudgetTokens: 256,
});
if (reasoning) console.log("[thinking]", reasoning);
console.log(text);

// Round-trip the reasoning back into history on the next turn, matching
// templates that special-case `reasoningContent`:
messages.push({
  role: "assistant",
  content: text,
  reasoningContent: reasoning,
});
```

Leaving `enableThinking` unset keeps the template's own default, which for every family above means reasoning is off.

### Usage metrics

Every `generate` call reports token usage, mirroring the `usage` block OpenAI/Anthropic return alongside a chat completion:

```js
const { usage } = await model.generate(messages);
console.log(usage.promptTokens, usage.cachedTokens, usage.completionTokens);
```

`cachedTokens` counts prompt tokens served from memory or a matching disk snapshot.

### Tool calling

Pass `tools` as part of the same `options` object — there's no separate method:

```js
const tools = [
  {
    name: "get_weather",
    description: "Get the current weather for a city",
    parameters: {
      type: "object",
      properties: { city: { type: "string" } },
      required: ["city"],
    },
  },
];

const messages = [{ role: "user", content: "What's the weather in Paris?" }];
const { text, toolCalls } = await model.generate(messages, { tools });

for (const call of toolCalls) {
  console.log(`model wants to call ${call.name} with ${call.argumentsJson}`);
}
```

Feed a tool's result back in as a `{ role: 'tool', toolCallId, content }` message (and record the assistant's `toolCalls` on its turn) to continue the conversation across a tool round-trip.

### Multi-modal input

```js
import { readFileSync } from "node:fs";

if (model.supportsImages()) {
  const messages = [
    {
      role: "user",
      content: "Describe this image.",
      images: [readFileSync("photo.jpg")],
    },
  ];
  const { text } = await model.generate(messages);
  console.log(text);
}
```

`model.supportsImages()` is true on image-capable Qwen3.5 and Gemma4 checkpoints. `audios` and `videos` are additionally supported on Gemma4 checkpoints with the corresponding towers; `model.supportsAudio()` gates audio input, and video frames are routed through the vision tower. All supported media types can be attached to the same message alongside text.

## API reference

### `MlexModel`

| Member           | Signature                                                                          | Description                                                                                                                                                                                                                                                         |
| ---------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MlexModel.load` | `(modelPath: string, promptCache?: JsPromptCacheConfig) => Promise<MlexModel>`     | Load a model directory (`config.json`, safetensors shards, `tokenizer.json`, optional `chat_template.jinja`). `promptCache` overrides the internal prompt-cache pool's sizing; omit it to keep the defaults.                                                       |
| `generate`       | `(messages, options?, onToken?) => Promise<{ text, toolCalls, usage, reasoning }>` | Generate a reply to the full message transcript. Pass `options.tools` to enable tool calling — `toolCalls` is empty otherwise. Pass `options.enableThinking` to enable reasoning — `reasoning` is `undefined` otherwise (unless the model reasons unconditionally). |
| `supportsImages` | `() => boolean`                                                                    | Whether the loaded checkpoint accepts image/video input.                                                                                                                                                                                                            |
| `supportsAudio`  | `() => boolean`                                                                    | Whether the loaded checkpoint accepts audio input.                                                                                                                                                                                                                  |

### Types

```ts
interface JsChatMessage {
  role: string; // "system" | "user" | "assistant" | "tool"
  content: string;
  images?: Buffer[];
  audios?: Buffer[];
  videos?: Buffer[];
  toolCallId?: string; // set on a `role: "tool"` reply
  toolCalls?: JsToolCall[]; // set on an assistant turn that issued calls
  reasoningContent?: string; // round-trips a prior reply's `reasoning`
}

interface JsGenerateOptions {
  maxTokens?: number; // default 256
  temperature?: number; // default 0 (greedy)
  topP?: number; // default 1.0
  topK?: number;
  seed?: number;
  tools?: JsTool[]; // enables tool calling for this call
  enableThinking?: boolean; // opt into "thinking" mode, where supported
  reasoningBudgetTokens?: number; // cap on the reasoning span's length
  promptCache?: boolean; // default true, false bypasses memory and disk
  signal?: AbortSignal;
  snapshotPath?: string; // optional trusted .mlexkv file for text turns
}

interface JsToken {
  id: number;
  text: string;
  finished: boolean;
  kind: "text" | "reasoning" | "toolCall";
}

interface JsTool {
  name: string;
  description?: string;
  parameters: Record<string, unknown> | boolean; // JSON Schema
}

interface JsToolCall {
  id: string;
  name: string;
  argumentsJson: string; // JSON-encoded arguments object
}

interface JsUsage {
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
}

interface JsGenerateResult {
  text: string;
  toolCalls: JsToolCall[]; // empty unless `options.tools` was passed and used
  usage: JsUsage;
  reasoning?: string; // present if the model emitted a recognized reasoning span
  finishReason: "stop" | "length" | "toolCalls" | "aborted"; // why generation stopped
}

interface JsPromptCacheConfig {
  maxEntries?: number; // default 16; max cached prefixes kept at once (LRU-evicted beyond this)
  ttlSeconds?: number; // default 300 (5 minutes); how long an unused entry is kept
  minCacheableTokens?: number; // default 8 for in-memory entries
  maxBytes?: number; // optional in-memory budget, zero disables retention
}
```

Full type definitions ship in `index.d.ts`.

## Supported architectures

| `model_type` in `config.json`                                    | Family               | Notes                                                         |
| ---------------------------------------------------------------- | -------------------- | ------------------------------------------------------------- |
| `qwen2`, `llama`                                                 | Qwen2 / Llama-shaped | Also covers MiniCPM5 and similar vanilla-GQA checkpoints      |
| `qwen3`                                                          | Qwen3                | Dense, with QK-norm                                           |
| `qwen3_5`, `qwen3_5_moe` (+ `_text` variants)                    | Qwen3.5              | Dense, Mixture-of-Experts, and vision-capable variants        |
| `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text` | Gemma4               | Text-only, unified, and multi-modal (vision + audio) variants |
| `nemotron_h`                                                     | NemotronH            | Hybrid Mamba2 / GatedDelta / attention layers                 |
| `dhara_ar`                                                       | DharaAR              | Canon convolution layers, post-RoPE QK-norm, logit softcap    |

See the [top-level project README](https://github.com/vaibhavpandeyvpz/mlex#readme) for the full picture, including the Rust API and how to build from source.

## License

MIT
