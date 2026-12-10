---
title: Local embeddings in VRL
short: Embeddings
weight: 4
---

Vector's `embed` and `embed_batch` functions generate semantic embeddings inside a `remap` transform. They accept arbitrary VRL values, run a locally provisioned ONNX model, and return arrays of floating-point numbers. Vector does not contact an external embedding service or download models automatically.

## Configuration

Local inference is opt-in at build time. Build Vector with `vrl-functions-embedding`, then add an `embedding` block to each remap transform that uses these functions:

```yaml {title="vector.yaml"}
transforms:
  enrich:
    type: remap
    inputs:
      - logs
    source: |
      .embedding = embed(.)
    embedding:
      provider: local
      model:
        name: bge-m3
        path: ${EMBEDDING_MODEL_PATH}
        revision: "1"
        model_file: model.onnx
        tokenizer_file: tokenizer.json
        config_file: config.json
        special_tokens_map_file: special_tokens_map.json
        tokenizer_config_file: tokenizer_config.json
      dimensions: 1024
      device: cpu
      batch_size: 32
      normalize_embeddings: true
      max_input_tokens: 8192
      truncation: truncate
      pooling: cls
      queue_capacity: 128
      intra_threads: 4
```

The model directory must contain all five configured files before Vector starts. `model.name` and the optional `model.revision` identify the local model in configuration and diagnostics; they do not trigger retrieval. Use `optimum-cli export onnx` or another explicit provisioning step to prepare a compatible sentence-embedding model. Models with external ONNX initializer files are not currently supported.

`dimensions` is required and is checked against every model output. `batch_size` limits each inference chunk. `max_input_tokens` includes tokenizer-added special tokens. Set `truncation: error` to reject overlong inputs instead of truncating them. `pooling` can be `mean` or `cls`; choose the strategy required by the model (`cls` for BGE-M3). `queue_capacity` bounds waiting requests, and `intra_threads` optionally limits ONNX Runtime's CPU threads.

`device` supports `auto` and `cpu` in the base embedding feature. CUDA, Core ML, and DirectML additionally require the `vrl-functions-embedding-cuda`, `vrl-functions-embedding-coreml`, and `vrl-functions-embedding-directml` build features respectively, plus a compatible ONNX Runtime and drivers. Accelerator initialization errors are reported at startup rather than silently falling back to another device.

Vector's standard environment-variable interpolation can be used for paths and other settings, as shown by `${EMBEDDING_MODEL_PATH}` above.

## VRL usage

Strings are embedded directly:

```vrl
.embedding = embed("This is an example sentence")
```

Objects preserve field names and do not require manual serialization:

```vrl
.embedding = embed({
    action: "login",
    user: "john",
    status: "failed"
})
```

Nested objects and arrays are supported:

```vrl
.embedding = embed({
    user: {
        name: "john",
        role: "admin"
    },
    action: "login",
    details: {
        status: "failed",
        reason: "invalid credentials"
    }
})

.embedding = embed(["first value", "second value", "third value"])
```

Numbers, booleans, null, timestamps, and regular expressions are also accepted:

```vrl
.number_embedding = embed(12345)
.boolean_embedding = embed(true)
.null_embedding = embed(null)
```

Use `embed_batch` to embed heterogeneous values in one request. The outer array has one embedding per input, in the same order. An empty array returns an empty result without invoking the model.

```vrl
.embeddings = embed_batch(["first", {action: "login"}, 42, true])
```

`embed` returns `[float, ...]`; `embed_batch` returns `[[float, ...], ...]`. The number of floats always matches `dimensions` or the call fails.

## Text conversion

Conversion is deterministic and independent of inference:

- Object keys are sorted at every depth, so insertion order does not affect the text.
- Objects use `key: value` lines. Arrays retain their order and use `- value` lines.
- Nested containers are indented by two spaces.
- Numbers and booleans use their normal readable forms; null is `null`.
- Timestamps use RFC 3339 and regular expressions use their pattern text.
- Empty objects and arrays use `<empty object>` and `<empty array>`. Nested empty strings use `<empty string>`; a top-level empty string remains empty.
- Invalid UTF-8 byte strings are rejected.

For example, this object:

```json
{
  "action": "login",
  "user": "john",
  "details": {
    "status": "failed",
    "reason": "invalid credentials"
  }
}
```

becomes:

```text
action: login
details:
  reason: invalid credentials
  status: failed
user: john
```

## Errors and performance

Model loading and initialization happen during remap compilation, not in the per-record path. Initialization validates configuration and local files. Runtime validation rejects missing output rows, incorrect dimensions, non-finite values, and zero vectors when normalization is enabled. Inference failures never produce an empty fallback vector. These errors abort VRL resolution and follow the remap transform's `drop_on_error` and `reroute_dropped` behavior.

A dedicated worker owns the model and safely serves concurrent callers. ONNX inference does not run on Tokio's worker threads, but VRL is synchronous, so the calling transform still waits for its result. There is no cross-record buffering. `embed_batch` batches only the values explicitly supplied in one call.

Large models increase startup time and memory usage. Size `batch_size`, `queue_capacity`, and `intra_threads` for the available CPU, memory, and event concurrency. The model and worker are released when the compiled remap runtime is dropped.
