use std::{fs, path::Path};

use fastembed::{
    InitOptionsUserDefined, OutputKey, Pooling as FastEmbedPooling, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};
use ort::session::builder::AutoDevicePolicy;

use crate::{Device, EmbeddingBackend, EmbeddingConfig, Error, ModelConfig, Pooling, Truncation};

const OUTPUT_PRECEDENCE: &[OutputKey] = &[
    OutputKey::OnlyOne,
    OutputKey::ByName("text_embeds"),
    OutputKey::ByName("last_hidden_state"),
    OutputKey::ByName("sentence_embedding"),
];

pub struct LocalConfig {
    model: ModelConfig,
    device: Device,
    max_input_tokens: usize,
    truncation: Truncation,
    pooling: Pooling,
    intra_threads: Option<usize>,
}

impl From<&EmbeddingConfig> for LocalConfig {
    fn from(config: &EmbeddingConfig) -> Self {
        Self {
            model: config.model.clone(),
            device: config.device,
            max_input_tokens: config.max_input_tokens,
            truncation: config.truncation,
            pooling: config.pooling,
            intra_threads: config.intra_threads,
        }
    }
}

pub struct FastEmbedBackend {
    model: TextEmbedding,
    max_input_tokens: usize,
    truncation: Truncation,
    pooling: FastEmbedPooling,
}

impl FastEmbedBackend {
    pub fn new(config: LocalConfig) -> Result<Self, Error> {
        let model_name = config.model.revision.as_ref().map_or_else(
            || config.model.name.clone(),
            |revision| format!("{}@{}", config.model.name, revision),
        );
        Self::load(config).map_err(|message| Error::ModelInitialization {
            model: model_name,
            message,
        })
    }

    fn load(config: LocalConfig) -> Result<Self, String> {
        if !config.model.path.is_dir() {
            return Err(format!(
                "model path `{}` was not found or is not a directory",
                config.model.path.display()
            ));
        }
        if config
            .model
            .model_file
            .extension()
            .and_then(|ext| ext.to_str())
            != Some("onnx")
        {
            return Err(format!(
                "unsupported model format for `{}`; expected an .onnx file",
                config.model.model_file.display()
            ));
        }

        let tokenizer_files = TokenizerFiles {
            tokenizer_file: read_file(&config.model.path, &config.model.tokenizer_file)?,
            config_file: read_file(&config.model.path, &config.model.config_file)?,
            special_tokens_map_file: read_file(
                &config.model.path,
                &config.model.special_tokens_map_file,
            )?,
            tokenizer_config_file: read_file(
                &config.model.path,
                &config.model.tokenizer_config_file,
            )?,
        };
        let onnx_file = read_file(&config.model.path, &config.model.model_file)?;
        let pooling = match config.pooling {
            Pooling::Cls => FastEmbedPooling::Cls,
            Pooling::Mean => FastEmbedPooling::Mean,
        };
        let model = UserDefinedEmbeddingModel::new(onnx_file, tokenizer_files)
            .with_pooling(pooling.clone());

        let mut options = InitOptionsUserDefined::new().with_max_length(config.max_input_tokens);
        if let Some(intra_threads) = config.intra_threads {
            options = options.with_intra_threads(intra_threads);
        }
        match config.device {
            Device::Auto => {
                #[cfg(all(target_os = "windows", feature = "directml"))]
                {
                    options = options
                        .with_execution_providers(vec![ort::ep::DirectML::default().build()]);
                }
                #[cfg(not(all(target_os = "windows", feature = "directml")))]
                {
                    options = options.with_auto_device(AutoDevicePolicy::PreferGPU);
                }
            }
            Device::Cpu => {
                options = options.with_auto_device(AutoDevicePolicy::PreferCPU);
            }
            Device::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    options = options.with_execution_providers(vec![
                        ort::execution_providers::CUDAExecutionProvider::default().build(),
                    ]);
                }
                #[cfg(not(feature = "cuda"))]
                return Err(
                    "CUDA was requested, but Vector was built without the `vrl-functions-embedding-cuda` feature"
                        .into(),
                );
            }
            Device::Coreml => {
                #[cfg(feature = "coreml")]
                {
                    options = options.with_execution_providers(vec![
                        ort::execution_providers::CoreMLExecutionProvider::default().build(),
                    ]);
                }
                #[cfg(not(feature = "coreml"))]
                return Err(
                    "Core ML was requested, but Vector was built without the `vrl-functions-embedding-coreml` feature"
                        .into(),
                );
            }
            Device::Directml => {
                #[cfg(feature = "directml")]
                {
                    options = options.with_execution_providers(vec![
                        ort::ep::DirectML::default().build().error_on_failure(),
                    ]);
                }
                #[cfg(not(feature = "directml"))]
                return Err(
                    "DirectML was requested, but Vector was built without the `vrl-functions-embedding-directml` feature"
                        .into(),
                );
            }
        }

        let model = TextEmbedding::try_new_from_user_defined(model, options)
            .map_err(|error| format!("failed to load the ONNX model or tokenizer: {error}"))?;
        Ok(Self {
            model,
            max_input_tokens: config.max_input_tokens,
            truncation: config.truncation,
            pooling,
        })
    }
}

impl EmbeddingBackend for FastEmbedBackend {
    fn embed_batch(
        &mut self,
        inputs: &[String],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Error> {
        if self.truncation == Truncation::Error {
            for (input_index, input) in inputs.iter().enumerate() {
                let actual = self
                    .model
                    .tokenizer
                    .encode(input.as_str(), true)
                    .map_err(|error| Error::Inference {
                        message: format!("failed to tokenize input {input_index}: {error}"),
                    })?
                    .len();
                if actual > self.max_input_tokens {
                    return Err(Error::InputTooLong {
                        input_index,
                        actual,
                        max: self.max_input_tokens,
                    });
                }
            }
        }

        let output = self
            .model
            .transform(inputs, Some(batch_size))
            .map_err(|error| Error::Inference {
                message: error.to_string(),
            })?;
        let mut embeddings = Vec::with_capacity(inputs.len());
        for batch in output.into_raw() {
            let pooled = batch
                .select_and_pool_output(&OUTPUT_PRECEDENCE, Some(self.pooling.clone()))
                .map_err(|error| Error::Inference {
                    message: format!("failed to pool the model output: {error}"),
                })?;
            for row in pooled.rows() {
                embeddings.push(row.iter().copied().collect());
            }
        }
        Ok(embeddings)
    }
}

fn read_file(directory: &Path, file: &Path) -> Result<Vec<u8>, String> {
    let path = directory.join(file);
    fs::read(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            format!("required model file `{}` was not found", path.display())
        } else {
            format!("failed to read model file `{}`: {error}", path.display())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Provider, Truncation};

    fn local_config(path: &Path) -> LocalConfig {
        LocalConfig::from(&EmbeddingConfig {
            provider: Provider::Local,
            model: ModelConfig {
                name: "test-model".into(),
                path: path.into(),
                revision: None,
                model_file: "model.onnx".into(),
                tokenizer_file: "tokenizer.json".into(),
                config_file: "config.json".into(),
                special_tokens_map_file: "special_tokens_map.json".into(),
                tokenizer_config_file: "tokenizer_config.json".into(),
            },
            dimensions: 3,
            device: Device::Cpu,
            batch_size: 2,
            normalize_embeddings: false,
            max_input_tokens: 16,
            truncation: Truncation::Error,
            pooling: Pooling::Mean,
            queue_capacity: 2,
            intra_threads: None,
            umap: None,
        })
    }

    #[test]
    fn missing_model_path_is_actionable() {
        let path = Path::new("this-model-directory-does-not-exist");
        let error = FastEmbedBackend::new(local_config(path)).err().unwrap();
        assert!(matches!(error, Error::ModelInitialization { .. }));
        assert!(error.to_string().contains("model path"));
    }

    #[test]
    fn unsupported_model_format_is_actionable() {
        let mut config = local_config(&std::env::temp_dir());
        config.model.model_file = "model.safetensors".into();
        let error = FastEmbedBackend::new(config).err().unwrap();
        assert!(error.to_string().contains("expected an .onnx file"));
    }
}
