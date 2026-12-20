import type {
  JsChatMessage,
  JsGenerateOptions as NativeOptions,
  JsGenerateResult,
  JsPromptCacheConfig,
  JsToken,
} from "./index.js";

export type {
  JsChatMessage,
  JsGenerateResult,
  JsPromptCacheConfig,
  JsToken,
  JsTool,
  JsToolCall,
  JsUsage,
} from "./index.js";

export interface JsGenerateOptions extends NativeOptions {
  /** Request cooperative cancellation. The result has finishReason "aborted". */
  signal?: AbortSignal;
}

/** A loaded MLX model with a shared in-process prompt cache. */
export declare class MlexModel {
  private constructor();
  static load(
    modelPath: string,
    promptCache?: JsPromptCacheConfig | null,
  ): Promise<MlexModel>;
  generate(
    messages: JsChatMessage[],
    options?: JsGenerateOptions | null,
    onToken?: ((error: Error | null, token: JsToken) => void) | null,
  ): Promise<JsGenerateResult>;
  supportsImages(): boolean;
  supportsAudio(): boolean;
}
