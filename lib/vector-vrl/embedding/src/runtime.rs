use std::{
    sync::{Arc, mpsc},
    thread,
};

use snafu::Snafu;

use crate::EmbeddingConfig;

pub trait EmbeddingBackend: Send + 'static {
    /// Produces one embedding for each input string.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend cannot complete inference.
    fn embed_batch(&mut self, inputs: &[String], batch_size: usize)
    -> Result<Vec<Vec<f32>>, Error>;
}

#[derive(Clone, Debug)]
pub struct Embedding {
    inner: Arc<Inner>,
}

#[cfg(feature = "umap")]
type Projection = crate::UmapProjection;
#[cfg(not(feature = "umap"))]
#[derive(Debug)]
struct Projection;

#[derive(Debug)]
struct Inner {
    sender: Option<mpsc::SyncSender<Request>>,
    worker: Option<thread::JoinHandle<()>>,
    projection: Option<Projection>,
}

#[derive(Debug)]
struct Request {
    inputs: Vec<String>,
    response: mpsc::SyncSender<Result<Vec<Vec<f32>>, Error>>,
}

#[derive(Clone, Debug, Eq, PartialEq, Snafu)]
pub enum Error {
    #[snafu(display("invalid embedding configuration: {message}"))]
    InvalidConfiguration { message: String },
    #[snafu(display(
        "local embedding support is unavailable; rebuild Vector with the `vrl-functions-embedding` feature"
    ))]
    BackendUnavailable,
    #[snafu(display("failed to start the embedding worker: {message}"))]
    WorkerStart { message: String },
    #[snafu(display("embedding worker stopped during model initialization"))]
    InitializationDisconnected,
    #[snafu(display(
        "embedding request queue is full; increase queue_capacity or reduce concurrency"
    ))]
    QueueFull,
    #[snafu(display("embedding worker is no longer running"))]
    WorkerStopped,
    #[snafu(display("embedding backend returned {actual} vectors for {expected} inputs"))]
    OutputCount { expected: usize, actual: usize },
    #[snafu(display("embedding {input_index} has {actual} dimensions; expected {expected}"))]
    InvalidDimensions {
        input_index: usize,
        expected: usize,
        actual: usize,
    },
    #[snafu(display(
        "embedding {input_index} contains a non-finite value at dimension {dimension}"
    ))]
    NonFinite {
        input_index: usize,
        dimension: usize,
    },
    #[snafu(display("embedding {input_index} is a zero vector and cannot be normalized"))]
    ZeroVector { input_index: usize },
    #[snafu(display("embedding model `{model}` could not be initialized: {message}"))]
    ModelInitialization { model: String, message: String },
    #[snafu(display("embedding inference failed: {message}"))]
    Inference { message: String },
    #[snafu(display("UMAP projection failed: {message}"))]
    Projection { message: String },
    #[snafu(display("UMAP projection is not configured on this remap transform"))]
    ProjectionNotConfigured,
    #[snafu(display(
        "embedding input {input_index} has {actual} tokens, exceeding max_input_tokens ({max})"
    ))]
    InputTooLong {
        input_index: usize,
        actual: usize,
        max: usize,
    },
}

impl Embedding {
    /// Initializes the configured local embedding model.
    ///
    /// # Errors
    ///
    /// Returns an error when configuration validation or model initialization fails.
    #[cfg(feature = "local")]
    pub fn from_config(config: &EmbeddingConfig) -> Result<Self, Error> {
        config
            .validate()
            .map_err(|error| Error::InvalidConfiguration {
                message: error.to_string(),
            })?;

        #[cfg(feature = "umap")]
        let projection = config
            .umap
            .as_ref()
            .map(|umap| crate::UmapProjection::load(umap, config.dimensions))
            .transpose()?;
        #[cfg(not(feature = "umap"))]
        if config.umap.is_some() {
            return Err(Error::InvalidConfiguration {
                message: "UMAP support is unavailable; rebuild Vector with the `vrl-functions-embedding` feature".into(),
            });
        }
        #[cfg(not(feature = "umap"))]
        let projection = None;

        let local = crate::local::LocalConfig::from(config);
        let dimensions = config.dimensions;
        let batch_size = config.batch_size;
        let normalize = config.normalize_embeddings;
        let queue_capacity = config.queue_capacity;
        Self::spawn(
            move || crate::local::FastEmbedBackend::new(local),
            dimensions,
            batch_size,
            normalize,
            queue_capacity,
            projection,
        )
    }

    /// Validates configuration when local embedding support is unavailable.
    ///
    /// # Errors
    ///
    /// Always returns an error after validating the configuration because the local backend is disabled.
    #[cfg(not(feature = "local"))]
    pub fn from_config(config: &EmbeddingConfig) -> Result<Self, Error> {
        config
            .validate()
            .map_err(|error| Error::InvalidConfiguration {
                message: error.to_string(),
            })?;
        Err(Error::BackendUnavailable)
    }

    /// Creates an embedding runtime around a caller-supplied backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the worker cannot be started or initialized.
    pub fn with_backend<B>(
        backend: B,
        dimensions: usize,
        normalize: bool,
        queue_capacity: usize,
    ) -> Result<Self, Error>
    where
        B: EmbeddingBackend,
    {
        Self::spawn(
            move || Ok(backend),
            dimensions,
            32,
            normalize,
            queue_capacity,
            None,
        )
    }

    /// Creates an embedding runtime with a fitted UMAP projection.
    ///
    /// # Errors
    ///
    /// Returns an error when the worker cannot be started or initialized.
    #[cfg(feature = "umap")]
    pub fn with_backend_and_projection<B>(
        backend: B,
        dimensions: usize,
        normalize: bool,
        queue_capacity: usize,
        projection: crate::UmapProjection,
    ) -> Result<Self, Error>
    where
        B: EmbeddingBackend,
    {
        Self::spawn(
            move || Ok(backend),
            dimensions,
            32,
            normalize,
            queue_capacity,
            Some(projection),
        )
    }

    fn spawn<B, F>(
        factory: F,
        dimensions: usize,
        batch_size: usize,
        normalize: bool,
        queue_capacity: usize,
        projection: Option<Projection>,
    ) -> Result<Self, Error>
    where
        B: EmbeddingBackend,
        F: FnOnce() -> Result<B, Error> + Send + 'static,
    {
        let (sender, receiver) = mpsc::sync_channel::<Request>(queue_capacity);
        let (initialized_sender, initialized_receiver) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("vrl-embedding".into())
            .spawn(move || {
                let mut backend = match factory() {
                    Ok(backend) => {
                        if initialized_sender.send(Ok(())).is_err() {
                            return;
                        }
                        backend
                    }
                    Err(error) => {
                        drop(initialized_sender.send(Err(error)));
                        return;
                    }
                };

                while let Ok(request) = receiver.recv() {
                    let result =
                        backend
                            .embed_batch(&request.inputs, batch_size)
                            .and_then(|embeddings| {
                                validate_embeddings(
                                    embeddings,
                                    request.inputs.len(),
                                    dimensions,
                                    normalize,
                                )
                            });
                    drop(request.response.send(result));
                }
            })
            .map_err(|error| Error::WorkerStart {
                message: error.to_string(),
            })?;

        match initialized_receiver.recv() {
            Ok(Ok(())) => Ok(Self {
                inner: Arc::new(Inner {
                    sender: Some(sender),
                    worker: Some(worker),
                    projection,
                }),
            }),
            Ok(Err(error)) => {
                drop(worker.join());
                Err(error)
            }
            Err(_) => {
                drop(worker.join());
                Err(Error::InitializationDisconnected)
            }
        }
    }

    /// Embeds one input string.
    ///
    /// # Errors
    ///
    /// Returns an error when inference fails or the output is invalid.
    pub fn embed(&self, input: String) -> Result<Vec<f32>, Error> {
        let mut embeddings = self.embed_batch(vec![input])?;
        Ok(embeddings.remove(0))
    }

    /// Embeds input strings in order.
    ///
    /// # Errors
    ///
    /// Returns an error when inference fails or the output is invalid.
    pub fn embed_batch(&self, inputs: Vec<String>) -> Result<Vec<Vec<f32>>, Error> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }

        let (response, result) = mpsc::sync_channel(1);
        let request = Request { inputs, response };
        self.inner
            .sender
            .as_ref()
            .ok_or(Error::WorkerStopped)?
            .try_send(request)
            .map_err(|error| match error {
                mpsc::TrySendError::Full(_) => Error::QueueFull,
                mpsc::TrySendError::Disconnected(_) => Error::WorkerStopped,
            })?;
        result.recv().map_err(|_| Error::WorkerStopped)?
    }

    #[must_use]
    pub fn has_projection(&self) -> bool {
        self.inner.projection.is_some()
    }

    /// Projects embedding vectors onto the configured UMAP plane.
    ///
    /// # Errors
    ///
    /// Returns an error when no projection is configured or projection fails.
    #[cfg(feature = "umap")]
    pub fn project_batch(&self, vectors: &[Vec<f32>]) -> Result<Vec<[f64; 2]>, Error> {
        self.inner
            .projection
            .as_ref()
            .ok_or(Error::ProjectionNotConfigured)?
            .transform(vectors)
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take()
            && worker.thread().id() != thread::current().id()
        {
            drop(worker.join());
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn validate_embeddings(
    mut embeddings: Vec<Vec<f32>>,
    input_count: usize,
    dimensions: usize,
    normalize: bool,
) -> Result<Vec<Vec<f32>>, Error> {
    if embeddings.len() != input_count {
        return Err(Error::OutputCount {
            expected: input_count,
            actual: embeddings.len(),
        });
    }

    for (input_index, embedding) in embeddings.iter_mut().enumerate() {
        if embedding.len() != dimensions {
            return Err(Error::InvalidDimensions {
                input_index,
                expected: dimensions,
                actual: embedding.len(),
            });
        }
        for (dimension, value) in embedding.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinite {
                    input_index,
                    dimension,
                });
            }
        }
        if normalize {
            let norm = embedding
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>()
                .sqrt();
            if norm == 0.0 {
                return Err(Error::ZeroVector { input_index });
            }
            for value in embedding {
                *value = (f64::from(*value) / norm) as f32;
            }
        }
    }
    Ok(embeddings)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[derive(Clone)]
    struct MockBackend {
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    }

    impl EmbeddingBackend for MockBackend {
        fn embed_batch(
            &mut self,
            inputs: &[String],
            _batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, Error> {
            self.calls.lock().unwrap().push(inputs.to_vec());
            Ok(inputs
                .iter()
                .map(|input| vec![input.len() as f32, 1.0, -2.0])
                .collect())
        }
    }

    #[test]
    fn returns_finite_vectors_with_expected_dimensions() {
        let embedding = Embedding::with_backend(
            MockBackend {
                calls: Arc::default(),
            },
            3,
            false,
            8,
        )
        .unwrap();
        let result = embedding.embed("hello".into()).unwrap();
        assert_eq!(result, vec![5.0, 1.0, -2.0]);
        assert!(result.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn normalizes_when_enabled() {
        let embedding = Embedding::with_backend(
            MockBackend {
                calls: Arc::default(),
            },
            3,
            true,
            8,
        )
        .unwrap();
        let result = embedding.embed("hello".into()).unwrap();
        let norm = result.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn reuses_backend_and_preserves_batch_order() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let embedding = Embedding::with_backend(
            MockBackend {
                calls: Arc::clone(&calls),
            },
            3,
            false,
            8,
        )
        .unwrap();
        let result = embedding
            .embed_batch(vec!["a".into(), "bb".into(), "ccc".into()])
            .unwrap();
        assert_eq!(result[0][0], 1.0);
        assert_eq!(result[1][0], 2.0);
        assert_eq!(result[2][0], 3.0);
        embedding.embed("again".into()).unwrap();
        assert_eq!(calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn supports_concurrent_callers() {
        let embedding = Embedding::with_backend(
            MockBackend {
                calls: Arc::default(),
            },
            3,
            false,
            16,
        )
        .unwrap();
        let threads = (0..8)
            .map(|index| {
                let embedding = embedding.clone();
                thread::spawn(move || embedding.embed("x".repeat(index + 1)).unwrap()[0])
            })
            .collect::<Vec<_>>();
        for (index, thread) in threads.into_iter().enumerate() {
            assert_eq!(thread.join().unwrap(), (index + 1) as f32);
        }
    }

    #[test]
    fn rejects_invalid_backend_output() {
        struct WrongDimensions;
        impl EmbeddingBackend for WrongDimensions {
            fn embed_batch(
                &mut self,
                inputs: &[String],
                _batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, Error> {
                Ok(inputs.iter().map(|_| vec![1.0]).collect())
            }
        }
        let embedding = Embedding::with_backend(WrongDimensions, 3, false, 8).unwrap();
        assert_eq!(
            embedding.embed("test".into()),
            Err(Error::InvalidDimensions {
                input_index: 0,
                expected: 3,
                actual: 1,
            })
        );
    }

    #[test]
    fn rejects_non_finite_backend_output() {
        struct NonFinite;
        impl EmbeddingBackend for NonFinite {
            fn embed_batch(
                &mut self,
                _inputs: &[String],
                _batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, Error> {
                Ok(vec![vec![f32::NAN]])
            }
        }
        let embedding = Embedding::with_backend(NonFinite, 1, false, 8).unwrap();
        assert!(matches!(
            embedding.embed("test".into()),
            Err(Error::NonFinite { .. })
        ));
    }

    #[test]
    fn rejects_wrong_output_count() {
        struct MissingOutput;
        impl EmbeddingBackend for MissingOutput {
            fn embed_batch(
                &mut self,
                _inputs: &[String],
                _batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, Error> {
                Ok(Vec::new())
            }
        }
        let embedding = Embedding::with_backend(MissingOutput, 1, false, 8).unwrap();
        assert_eq!(
            embedding.embed("test".into()),
            Err(Error::OutputCount {
                expected: 1,
                actual: 0,
            })
        );
    }

    #[test]
    fn initialization_failures_are_returned() {
        let result = Embedding::spawn::<MockBackend, _>(
            || {
                Err(Error::Inference {
                    message: "initialization failed".into(),
                })
            },
            3,
            32,
            false,
            8,
            None,
        );
        assert!(matches!(result, Err(Error::Inference { .. })));
    }

    #[test]
    fn dropping_runtime_stops_worker_and_releases_backend() {
        struct DropBackend(Option<mpsc::Sender<()>>);
        impl EmbeddingBackend for DropBackend {
            fn embed_batch(
                &mut self,
                _inputs: &[String],
                _batch_size: usize,
            ) -> Result<Vec<Vec<f32>>, Error> {
                unreachable!()
            }
        }
        impl Drop for DropBackend {
            fn drop(&mut self) {
                self.0.take().unwrap().send(()).unwrap();
            }
        }

        let (dropped, confirmed) = mpsc::channel();
        let embedding = Embedding::with_backend(DropBackend(Some(dropped)), 1, false, 8).unwrap();
        drop(embedding);
        confirmed.recv().unwrap();
    }
}
