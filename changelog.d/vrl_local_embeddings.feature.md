The `remap` transform now supports optional local ONNX embedding models and the `embed` and `embed_batch` VRL functions. These functions accept arbitrary VRL values, serialize objects deterministically, and return embedding vectors without requiring an external service or automatic model downloads. The `umap` and `umap_batch` functions project embedding vectors onto a deterministic two-dimensional plane for visualization.

authors: Pavel Grishin
