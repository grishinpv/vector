mod config;
#[cfg(feature = "local")]
mod local;
mod runtime;
mod serializer;
#[cfg(feature = "umap")]
mod umap;

pub use config::{
    ConfigError, Device, EmbeddingConfig, ModelConfig, Pooling, Provider, Truncation, UmapConfig,
};
pub use runtime::{Embedding, EmbeddingBackend, Error};
pub use serializer::{SerializationError, value_to_text};
#[cfg(feature = "umap")]
pub use umap::UmapProjection;
