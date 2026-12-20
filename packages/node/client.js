"use strict";

const { MlexModel: NativeModel, CancelToken } = require("./index.js");

// Keep AbortSignal and listener lifetime on the JS thread. Each generation
// gets an independent atomic flag, even when the model or signal is shared.
class MlexModel {
  #native;

  constructor(native) {
    this.#native = native;
  }

  static async load(path, config) {
    if (
      config?.maxBytes != null &&
      (!Number.isSafeInteger(config.maxBytes) || config.maxBytes < 0)
    ) {
      throw new RangeError("maxBytes must be a nonnegative safe integer");
    }
    return new MlexModel(await NativeModel.load(path, config));
  }

  supportsImages() {
    return this.#native.supportsImages();
  }

  supportsAudio() {
    return this.#native.supportsAudio();
  }

  async generate(messages, options, onToken) {
    if (!options?.signal)
      return this.#native.generate(messages, options, onToken);
    const { signal, ...params } = options;
    const token = new CancelToken();
    const cancel = () => token.cancel();
    if (signal.aborted) cancel();
    else signal.addEventListener("abort", cancel, { once: true });
    try {
      // A token queued by the native thread may arrive after cancellation.
      const deliver =
        onToken &&
        ((error, value) => {
          if (!signal.aborted) onToken(error, value);
        });
      return await this.#native.generate(messages, params, deliver, token);
    } finally {
      signal.removeEventListener("abort", cancel);
    }
  }
}

exports.MlexModel = MlexModel;
