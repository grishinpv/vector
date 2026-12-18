use std::path::PathBuf;

use snafu::Snafu;
use vector_config::configurable_component;

const DEFAULT_BATCH_SIZE: usize = 32;
const DEFAULT_MAX_INPUT_TOKENS: usize = 512;
const DEFAULT_QUEUE_CAPACITY: usize = 128;

/// Configuration for local inference and projection used by the VRL `embed` and `umap` functions.
#[configurable_component]
#[derive(Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingConfig {
    /// The inference provider.
    #[serde(default)]
    pub provider: Provider,

    /// The embedding model to load.
    pub model: ModelConfig,

    /// The exact number of values expected in each embedding.
    #[configurable(validation(range(min = 1)))]
    pub dimensions: usize,

    /// The execution device. `auto` prefers an available GPU and falls back to CPU.
    #[serde(default)]
    pub device: Device,

    /// The maximum number of inputs passed to the model in one inference call.
    #[serde(default = "default_batch_size")]
    #[configurable(validation(range(min = 1)))]
    pub batch_size: usize,

    /// Whether to L2-normalize returned embeddings.
    #[serde(default = "default_true")]
    pub normalize_embeddings: bool,

    /// The maximum input length, including special tokens added by the tokenizer.
    #[serde(default = "default_max_input_tokens")]
    #[configurable(validation(range(min = 1)))]
    pub max_input_tokens: usize,

    /// Whether overlong inputs are truncated or rejected.
    #[serde(default)]
    pub truncation: Truncation,

    /// The strategy used to pool token-level model output into one vector per input.
    #[serde(default)]
    pub pooling: Pooling,

    /// The maximum number of inference requests waiting for the dedicated worker.
    #[serde(default = "default_queue_capacity")]
    #[configurable(validation(range(min = 1)))]
    pub queue_capacity: usize,

    /// The number of ONNX Runtime intra-operation CPU threads. The backend default is used when omitted.
    pub intra_threads: Option<usize>,

    /// A deterministic UMAP projection for mapping embeddings to two-dimensional coordinates.
    pub umap: Option<UmapConfig>,
}

/// Settings for reconstructing a fixed UMAP projection from reference embedding vectors.
#[configurable_component]
#[derive(Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct UmapConfig {
    /// A JSON array of reference embedding vectors. The same file and settings reproduce the same plane.
    pub training_path: PathBuf,

    /// The number of nearest neighbours used to construct the UMAP graph.
    #[serde(default = "default_umap_n_neighbors")]
    #[configurable(validation(range(min = 2)))]
    pub n_neighbors: usize,

    /// The number of optimization epochs used to fit the reference projection.
    #[serde(default = "default_umap_n_epochs")]
    #[configurable(validation(range(min = 1)))]
    pub n_epochs: usize,

    /// The number of optimization epochs used to place new embeddings on the existing plane.
    #[serde(default = "default_umap_n_transform_epochs")]
    #[configurable(validation(range(min = 1)))]
    pub n_transform_epochs: usize,

    /// The deterministic random seed used for fitting and transforming.
    #[serde(default = "default_umap_random_seed")]
    pub random_seed: u64,
}

/// A local ONNX embedding model.
#[configurable_component]
#[derive(Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// A descriptive model name used in diagnostics.
    pub name: String,

    /// A directory containing the ONNX model and tokenizer files.
    pub path: PathBuf,

    /// An optional local model revision, included in diagnostics. Vector never downloads revisions.
    pub revision: Option<String>,

    /// The ONNX model file, relative to `path`.
    #[serde(default = "default_model_file")]
    pub model_file: PathBuf,

    /// The tokenizer JSON file, relative to `path`.
    #[serde(default = "default_tokenizer_file")]
    pub tokenizer_file: PathBuf,

    /// The model configuration JSON file, relative to `path`.
    #[serde(default = "default_config_file")]
    pub config_file: PathBuf,

    /// The special tokens map JSON file, relative to `path`.
    #[serde(default = "default_special_tokens_map_file")]
    pub special_tokens_map_file: PathBuf,

    /// The tokenizer configuration JSON file, relative to `path`.
    #[serde(default = "default_tokenizer_config_file")]
    pub tokenizer_config_file: PathBuf,
}

/// The embedding inference provider.
#[configurable_component]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// Local ONNX inference. No network service or model download is used.
    #[default]
    Local,
}

/// The device used for local model inference.
#[configurable_component]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    /// Prefer an available GPU execution provider and fall back to CPU.
    #[default]
    Auto,
    /// Use the CPU execution provider.
    Cpu,
    /// Use CUDA. Requires a build with the `vrl-functions-embedding-cuda` feature.
    Cuda,
    /// Use Core ML. Requires a build with the `vrl-functions-embedding-coreml` feature.
    Coreml,
    /// Use `DirectML`. Requires a build with the `vrl-functions-embedding-directml` feature.
    Directml,
}

/// The behavior for inputs exceeding the configured token limit.
#[configurable_component]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// Reject an input whose tokenized length exceeds `max_input_tokens`.
    Error,
    /// Truncate the tokenized input to `max_input_tokens`.
    #[default]
    Truncate,
}

/// The strategy used to convert token-level outputs into one embedding.
#[configurable_component]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    /// Use the first token's hidden state.
    Cls,
    /// Average token hidden states using the attention mask.
    #[default]
    Mean,
}

#[derive(Clone, Debug, Eq, PartialEq, Snafu)]
pub enum ConfigError {
    #[snafu(display("embedding model name must not be empty"))]
    EmptyModelName,
    #[snafu(display("embedding dimensions must be greater than zero"))]
    InvalidDimensions,
    #[snafu(display("embedding batch_size must be greater than zero"))]
    InvalidBatchSize,
    #[snafu(display("embedding max_input_tokens must be greater than zero"))]
    InvalidMaxInputTokens,
    #[snafu(display("embedding queue_capacity must be greater than zero"))]
    InvalidQueueCapacity,
    #[snafu(display("embedding intra_threads must be greater than zero when configured"))]
    InvalidIntraThreads,
    #[snafu(display("embedding model {field} must be a relative file name, got `{path:?}`"))]
    InvalidModelFile { field: &'static str, path: PathBuf },
}

impl EmbeddingConfig {
    /// Validates model settings before initializing the backend.
    ///
    /// # Errors
    ///
    /// Returns an error when a numeric setting is zero or a model file is not a relative file name.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.model.name.trim().is_empty() {
            return Err(ConfigError::EmptyModelName);
        }
        if self.dimensions == 0 {
            return Err(ConfigError::InvalidDimensions);
        }
        if self.batch_size == 0 {
            return Err(ConfigError::InvalidBatchSize);
        }
        if self.max_input_tokens == 0 {
            return Err(ConfigError::InvalidMaxInputTokens);
        }
        if self.queue_capacity == 0 {
            return Err(ConfigError::InvalidQueueCapacity);
        }
        if self.intra_threads == Some(0) {
            return Err(ConfigError::InvalidIntraThreads);
        }
        for (field, path) in [
            ("model_file", &self.model.model_file),
            ("tokenizer_file", &self.model.tokenizer_file),
            ("config_file", &self.model.config_file),
            (
                "special_tokens_map_file",
                &self.model.special_tokens_map_file,
            ),
            ("tokenizer_config_file", &self.model.tokenizer_config_file),
        ] {
            if path.is_absolute()
                || path.components().count() != 1
                || path.extension().and_then(|ext| ext.to_str()).is_none()
            {
                return Err(ConfigError::InvalidModelFile {
                    field,
                    path: path.clone(),
                });
            }
        }
        Ok(())
    }
}

const fn default_batch_size() -> usize {
    DEFAULT_BATCH_SIZE
}

const fn default_max_input_tokens() -> usize {
    DEFAULT_MAX_INPUT_TOKENS
}

const fn default_queue_capacity() -> usize {
    DEFAULT_QUEUE_CAPACITY
}

const fn default_true() -> bool {
    true
}

const fn default_umap_n_neighbors() -> usize {
    15
}

const fn default_umap_n_epochs() -> usize {
    200
}

const fn default_umap_n_transform_epochs() -> usize {
    50
}

const fn default_umap_random_seed() -> u64 {
    42
}

fn default_model_file() -> PathBuf {
    "model.onnx".into()
}

fn default_tokenizer_file() -> PathBuf {
    "tokenizer.json".into()
}

fn default_config_file() -> PathBuf {
    "config.json".into()
}

fn default_special_tokens_map_file() -> PathBuf {
    "special_tokens_map.json".into()
}

fn default_tokenizer_config_file() -> PathBuf {
    "tokenizer_config.json".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> EmbeddingConfig {
        EmbeddingConfig {
            provider: Provider::Local,
            model: ModelConfig {
                name: "test-model".into(),
                path: "/models/test".into(),
                revision: None,
                model_file: default_model_file(),
                tokenizer_file: default_tokenizer_file(),
                config_file: default_config_file(),
                special_tokens_map_file: default_special_tokens_map_file(),
                tokenizer_config_file: default_tokenizer_config_file(),
            },
            dimensions: 3,
            device: Device::Cpu,
            batch_size: 32,
            normalize_embeddings: true,
            max_input_tokens: 512,
            truncation: Truncation::Truncate,
            pooling: Pooling::Mean,
            queue_capacity: 128,
            intra_threads: None,
            umap: None,
        }
    }

    #[test]
    fn valid_configuration() {
        assert_eq!(config().validate(), Ok(()));
    }

    #[test]
    fn invalid_dimensions() {
        let mut config = config();
        config.dimensions = 0;
        assert_eq!(config.validate(), Err(ConfigError::InvalidDimensions));
    }

    #[test]
    fn invalid_inference_settings() {
        let mut batch_config = config();
        batch_config.batch_size = 0;
        assert_eq!(batch_config.validate(), Err(ConfigError::InvalidBatchSize));

        let mut tokens_config = config();
        tokens_config.max_input_tokens = 0;
        assert_eq!(
            tokens_config.validate(),
            Err(ConfigError::InvalidMaxInputTokens)
        );

        let mut threads_config = config();
        threads_config.intra_threads = Some(0);
        assert_eq!(
            threads_config.validate(),
            Err(ConfigError::InvalidIntraThreads)
        );
    }

    #[test]
    fn model_files_cannot_escape_model_directory() {
        let mut config = config();
        config.model.model_file = "../model.onnx".into();
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidModelFile {
                field: "model_file",
                ..
            })
        ));
    }
}
