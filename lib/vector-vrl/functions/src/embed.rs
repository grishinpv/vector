use std::fmt;

use indoc::indoc;
use vector_vrl_category::Category;
use vector_vrl_embedding::{Embedding, value_to_text};
use vrl::{
    diagnostic::{DiagnosticMessage, Label},
    prelude::*,
};

fn runtime_error(error: impl fmt::Display) -> ExpressionError {
    ExpressionError::Error {
        message: error.to_string(),
        labels: vec![],
        notes: vec![],
    }
}

fn configured_embedding(
    ctx: &FunctionCompileContext,
) -> Result<Embedding, Box<dyn DiagnosticMessage>> {
    ctx.get_external_context::<Embedding>()
        .cloned()
        .ok_or_else(|| Box::new(EmbeddingNotConfigured) as Box<dyn DiagnosticMessage>)
}

#[derive(Debug)]
struct EmbeddingNotConfigured;

impl fmt::Display for EmbeddingNotConfigured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the `embed` and `umap` functions require an `embedding` configuration on this remap transform"
        )
    }
}

impl std::error::Error for EmbeddingNotConfigured {}

impl DiagnosticMessage for EmbeddingNotConfigured {
    fn code(&self) -> usize {
        113
    }

    fn labels(&self) -> Vec<Label> {
        vec![Label::primary(
            "embedding model is not configured",
            Span::default(),
        )]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Embed;

impl Function for Embed {
    fn identifier(&self) -> &'static str {
        "embed"
    }

    fn description(&self) -> &'static str {
        indoc! {"
            Generates a local semantic embedding for any VRL value and returns an array of floats.

            Strings are passed directly to the model. Object keys are sorted recursively and rendered as `key: value` lines. Arrays retain their order and use `- value` lines. Nested containers are indented by two spaces. Null is rendered as `null`; empty objects, empty arrays, and nested empty strings use explicit `<empty ...>` markers. Timestamps use RFC 3339 and regular expressions use their pattern text.

            Configure `embedding` on the enclosing remap transform. The model is loaded once during VRL compilation and shared by all calls. Inference runs on a dedicated worker, but VRL resolution waits synchronously for the result. Backend, dimension, non-finite output, token-limit, and queue-capacity errors abort the VRL program; no empty fallback vector is returned.
        "}
    }

    fn category(&self) -> &'static str {
        Category::Enrichment.as_ref()
    }

    fn return_kind(&self) -> u16 {
        kind::ARRAY
    }

    fn parameters(&self) -> &'static [Parameter] {
        const PARAMETERS: &[Parameter] = &[Parameter::required(
            "value",
            kind::ANY,
            "Any VRL value to convert to text and embed.",
        )];
        PARAMETERS
    }

    fn examples(&self) -> &'static [Example] {
        &[
            example! {
                title: "Embed a string",
                source: r#"embed("This is an example sentence")"#,
                result: Ok("[0.125, -0.5, 0.75]"),
            },
            example! {
                title: "Embed an object",
                source: r#"embed({action: "login", user: "john", status: "failed"})"#,
                result: Ok("[0.125, -0.5, 0.75]"),
            },
            example! {
                title: "Embed a nested object",
                source: r#"embed({user: {name: "john", role: "admin"}, details: {status: "failed", reason: "invalid credentials"}})"#,
                result: Ok("[0.125, -0.5, 0.75]"),
            },
            example! {
                title: "Embed an array",
                source: r#"embed(["first value", "second value", "third value"])"#,
                result: Ok("[0.125, -0.5, 0.75]"),
            },
            example! {
                title: "Embed primitive values",
                source: r"[embed(12345), embed(true), embed(null)]",
                result: Ok("[[0.125, -0.5, 0.75], [0.125, -0.5, 0.75], [0.125, -0.5, 0.75]]"),
            },
        ]
    }

    fn compile(
        &self,
        _state: &TypeState,
        ctx: &mut FunctionCompileContext,
        arguments: ArgumentList,
    ) -> Compiled {
        let embedding = configured_embedding(ctx)?;
        let value = arguments.required("value");
        Ok(EmbedFn { embedding, value }.into())
    }
}

#[derive(Clone, Debug)]
struct EmbedFn {
    embedding: Embedding,
    value: Box<dyn Expression>,
}

impl FunctionExpression for EmbedFn {
    fn resolve(&self, ctx: &mut Context) -> Resolved {
        let value = self.value.resolve(ctx)?;
        let text = value_to_text(&value).map_err(runtime_error)?;
        let embedding = self.embedding.embed(text).map_err(runtime_error)?;
        Ok(vector_to_value(embedding))
    }

    fn type_def(&self, _: &TypeState) -> TypeDef {
        TypeDef::array(Collection::from_unknown(Kind::float()))
            .infallible()
            .impure()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EmbedBatch;

impl Function for EmbedBatch {
    fn identifier(&self) -> &'static str {
        "embed_batch"
    }

    fn description(&self) -> &'static str {
        indoc! {"
            Generates one local semantic embedding per element of an array, preserving input order. Each element can be any VRL value and is converted using the same deterministic representation as `embed`.

            The configured batch size controls inference chunking. Calls are submitted immediately; this function does not buffer records across VRL executions. An empty input array returns an empty array without invoking the model.
        "}
    }

    fn category(&self) -> &'static str {
        Category::Enrichment.as_ref()
    }

    fn return_kind(&self) -> u16 {
        kind::ARRAY
    }

    fn parameters(&self) -> &'static [Parameter] {
        const PARAMETERS: &[Parameter] = &[Parameter::required(
            "values",
            kind::ARRAY,
            "An array of VRL values to embed in order.",
        )];
        PARAMETERS
    }

    fn examples(&self) -> &'static [Example] {
        &[example! {
            title: "Embed a batch of heterogeneous values",
            source: r#"embed_batch(["first", {action: "login"}, 42, true])"#,
            result: Ok("[[0.125, -0.5, 0.75], [0.125, -0.5, 0.75], [0.125, -0.5, 0.75], [0.125, -0.5, 0.75]]"),
        }]
    }

    fn compile(
        &self,
        _state: &TypeState,
        ctx: &mut FunctionCompileContext,
        arguments: ArgumentList,
    ) -> Compiled {
        let embedding = configured_embedding(ctx)?;
        let values = arguments.required("values");
        Ok(EmbedBatchFn { embedding, values }.into())
    }
}

#[derive(Clone, Debug)]
struct EmbedBatchFn {
    embedding: Embedding,
    values: Box<dyn Expression>,
}

impl FunctionExpression for EmbedBatchFn {
    fn resolve(&self, ctx: &mut Context) -> Resolved {
        let Value::Array(values) = self.values.resolve(ctx)? else {
            unreachable!("the VRL compiler restricts values to an array");
        };
        let inputs = values
            .iter()
            .map(value_to_text)
            .collect::<Result<Vec<_>, _>>()
            .map_err(runtime_error)?;
        let embeddings = self.embedding.embed_batch(inputs).map_err(runtime_error)?;
        Ok(Value::Array(
            embeddings.into_iter().map(vector_to_value).collect(),
        ))
    }

    fn type_def(&self, _: &TypeState) -> TypeDef {
        TypeDef::array(Collection::from_unknown(Kind::array(
            Collection::from_unknown(Kind::float()),
        )))
        .infallible()
        .impure()
    }
}

fn vector_to_value(vector: Vec<f32>) -> Value {
    Value::Array(
        vector
            .into_iter()
            .map(|value| {
                Value::Float(
                    NotNan::new(f64::from(value))
                        .expect("the embedding runtime rejects non-finite values"),
                )
            })
            .collect(),
    )
}

#[cfg(feature = "umap")]
fn configured_umap(ctx: &FunctionCompileContext) -> Result<Embedding, Box<dyn DiagnosticMessage>> {
    let embedding = configured_embedding(ctx)?;
    if !embedding.has_projection() {
        return Err(Box::new(UmapNotConfigured));
    }
    Ok(embedding)
}

#[cfg(feature = "umap")]
#[derive(Debug)]
struct UmapNotConfigured;

#[cfg(feature = "umap")]
impl fmt::Display for UmapNotConfigured {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the `umap` functions require an `embedding.umap` configuration on this remap transform"
        )
    }
}

#[cfg(feature = "umap")]
impl std::error::Error for UmapNotConfigured {}

#[cfg(feature = "umap")]
impl DiagnosticMessage for UmapNotConfigured {
    fn code(&self) -> usize {
        114
    }

    fn labels(&self) -> Vec<Label> {
        vec![Label::primary(
            "UMAP projection is not configured",
            Span::default(),
        )]
    }
}

#[cfg(feature = "umap")]
#[derive(Clone, Copy, Debug)]
pub struct Umap;

#[cfg(feature = "umap")]
impl Function for Umap {
    fn identifier(&self) -> &'static str {
        "umap"
    }

    fn description(&self) -> &'static str {
        indoc! {"
            Projects an embedding into two coordinates using the fitted UMAP model configured in `embedding.umap`. Returns `[x, y]` in the same coordinate system for every event.
        "}
    }

    fn category(&self) -> &'static str {
        Category::Enrichment.as_ref()
    }

    fn return_kind(&self) -> u16 {
        kind::ARRAY
    }

    fn parameters(&self) -> &'static [Parameter] {
        const PARAMETERS: &[Parameter] = &[Parameter::required(
            "vector",
            kind::ARRAY,
            "An embedding vector to project onto a plane.",
        )];
        PARAMETERS
    }

    fn examples(&self) -> &'static [Example] {
        &[example! {
            title: "Project an embedding onto a plane",
            source: r"umap([0.125, -0.5, 0.75])",
            result: Ok("[0.1, 0.2]"),
        }]
    }

    fn compile(
        &self,
        _state: &TypeState,
        ctx: &mut FunctionCompileContext,
        arguments: ArgumentList,
    ) -> Compiled {
        let embedding = configured_umap(ctx)?;
        let vector = arguments.required("vector");
        Ok(UmapFn { embedding, vector }.into())
    }
}

#[cfg(feature = "umap")]
#[derive(Clone, Debug)]
struct UmapFn {
    embedding: Embedding,
    vector: Box<dyn Expression>,
}

#[cfg(feature = "umap")]
impl FunctionExpression for UmapFn {
    fn resolve(&self, ctx: &mut Context) -> Resolved {
        let vector = value_to_vector(self.vector.resolve(ctx)?)?;
        let coordinates = self
            .embedding
            .project_batch(&[vector])
            .map_err(runtime_error)?
            .remove(0);
        Ok(coordinates_to_value(coordinates))
    }

    fn type_def(&self, _: &TypeState) -> TypeDef {
        TypeDef::array(Collection::from_unknown(Kind::float()))
            .infallible()
            .impure()
    }
}

#[cfg(feature = "umap")]
#[derive(Clone, Copy, Debug)]
pub struct UmapBatch;

#[cfg(feature = "umap")]
impl Function for UmapBatch {
    fn identifier(&self) -> &'static str {
        "umap_batch"
    }

    fn description(&self) -> &'static str {
        indoc! {"
            Projects an array of embedding vectors into two-dimensional coordinates with one UMAP inference. Returns one `[x, y]` array per input, preserving order. An empty input returns an empty array.
        "}
    }

    fn category(&self) -> &'static str {
        Category::Enrichment.as_ref()
    }

    fn return_kind(&self) -> u16 {
        kind::ARRAY
    }

    fn parameters(&self) -> &'static [Parameter] {
        const PARAMETERS: &[Parameter] = &[Parameter::required(
            "vectors",
            kind::ARRAY,
            "An array of embedding vectors to project onto a plane.",
        )];
        PARAMETERS
    }

    fn examples(&self) -> &'static [Example] {
        &[example! {
            title: "Project a batch of embeddings",
            source: r"umap_batch([[0.125, -0.5, 0.75], [0.5, 0.25, -0.125]])",
            result: Ok("[[0.1, 0.2], [0.3, 0.4]]"),
        }]
    }

    fn compile(
        &self,
        _state: &TypeState,
        ctx: &mut FunctionCompileContext,
        arguments: ArgumentList,
    ) -> Compiled {
        let embedding = configured_umap(ctx)?;
        let vectors = arguments.required("vectors");
        Ok(UmapBatchFn { embedding, vectors }.into())
    }
}

#[cfg(feature = "umap")]
#[derive(Clone, Debug)]
struct UmapBatchFn {
    embedding: Embedding,
    vectors: Box<dyn Expression>,
}

#[cfg(feature = "umap")]
impl FunctionExpression for UmapBatchFn {
    fn resolve(&self, ctx: &mut Context) -> Resolved {
        let Value::Array(values) = self.vectors.resolve(ctx)? else {
            unreachable!("the VRL compiler restricts vectors to an array");
        };
        let vectors = values
            .into_iter()
            .map(value_to_vector)
            .collect::<Result<Vec<_>, _>>()?;
        let coordinates = self
            .embedding
            .project_batch(&vectors)
            .map_err(runtime_error)?;
        Ok(Value::Array(
            coordinates.into_iter().map(coordinates_to_value).collect(),
        ))
    }

    fn type_def(&self, _: &TypeState) -> TypeDef {
        TypeDef::array(Collection::from_unknown(Kind::array(
            Collection::from_unknown(Kind::float()),
        )))
        .infallible()
        .impure()
    }
}

#[cfg(feature = "umap")]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn value_to_vector(value: Value) -> Result<Vec<f32>, ExpressionError> {
    let Value::Array(values) = value else {
        return Err(runtime_error("UMAP input must be an array of numbers"));
    };
    values
        .into_iter()
        .map(|value| match value {
            Value::Float(value) => Ok(value.into_inner() as f32),
            Value::Integer(value) => Ok(value as f32),
            _ => Err(runtime_error("UMAP input must be an array of numbers")),
        })
        .collect()
}

#[cfg(feature = "umap")]
fn coordinates_to_value(coordinates: [f64; 2]) -> Value {
    Value::Array(
        coordinates
            .into_iter()
            .map(|value| {
                Value::Float(
                    NotNan::new(value).expect("the UMAP runtime rejects non-finite coordinates"),
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use vector_vrl_embedding::EmbeddingBackend;
    use vrl::{
        compiler::{
            CompilationResult, CompileConfig, TargetValue, compile_with_state, state::RuntimeState,
        },
        value,
        value::Secrets,
    };

    use super::*;

    struct MockBackend {
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    }

    impl EmbeddingBackend for MockBackend {
        fn embed_batch(
            &mut self,
            inputs: &[String],
            _batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, vector_vrl_embedding::Error> {
            self.calls.lock().unwrap().push(inputs.to_vec());
            Ok(inputs
                .iter()
                .map(|input| vec![input.len() as f32, 0.5, -1.0])
                .collect())
        }
    }

    fn float_array(values: &[f64]) -> Value {
        Value::Array(
            values
                .iter()
                .map(|value| Value::Float(NotNan::new(*value).unwrap()))
                .collect(),
        )
    }

    fn compile_and_run(
        source: &str,
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    ) -> Result<Value, ExpressionError> {
        let embedding = Embedding::with_backend(MockBackend { calls }, 3, false, 16).unwrap();
        compile_and_run_with_embedding(source, embedding)
    }

    fn compile_and_run_with_embedding(
        source: &str,
        embedding: Embedding,
    ) -> Result<Value, ExpressionError> {
        let functions: Vec<Box<dyn Function>> = vec![
            Box::new(Embed),
            Box::new(EmbedBatch),
            #[cfg(feature = "umap")]
            Box::new(Umap),
            #[cfg(feature = "umap")]
            Box::new(UmapBatch),
        ];
        let mut config = CompileConfig::default();
        config.set_custom(embedding);
        let CompilationResult { program, .. } =
            compile_with_state(source, &functions, &TypeState::default(), config).unwrap();
        let mut target = TargetValue {
            value: Value::Object(ObjectMap::new()),
            metadata: value!({}),
            secrets: Secrets::new(),
        };
        let mut state = RuntimeState::default();
        let timezone = TimeZone::default();
        let mut context = Context::new(&mut target, &mut state, &timezone);
        program.resolve(&mut context)
    }

    #[test]
    fn embed_supports_all_container_types_in_vrl() {
        let calls = Arc::default();
        let result = compile_and_run(
            r#". = embed({"user": {"name": "john", "role": "admin"}, "action": "login"})"#,
            Arc::clone(&calls),
        )
        .unwrap();
        assert_eq!(
            result,
            float_array(&[46.0, 0.5, -1.0]),
            "serialized text length determines the mock embedding"
        );
        assert_eq!(
            calls.lock().unwrap()[0][0],
            "action: login\nuser:\n  name: john\n  role: admin"
        );
    }

    #[test]
    fn embed_batch_returns_ordered_vectors() {
        let result = compile_and_run(
            r#". = embed_batch(["a", 12345, true, null, ["nested"]])"#,
            Arc::default(),
        )
        .unwrap();
        let array = result.as_array().unwrap();
        assert_eq!(array.len(), 5);
        assert_eq!(array[0], float_array(&[1.0, 0.5, -1.0]));
        assert_eq!(array[1], float_array(&[5.0, 0.5, -1.0]));
        assert_eq!(array[2], float_array(&[4.0, 0.5, -1.0]));
        assert_eq!(array[3], float_array(&[4.0, 0.5, -1.0]));
        assert_eq!(array[4], float_array(&[8.0, 0.5, -1.0]));
    }

    #[test]
    fn empty_batch_does_not_call_the_model() {
        let calls = Arc::default();
        let result = compile_and_run(". = embed_batch([])", Arc::clone(&calls)).unwrap();
        assert_eq!(result, float_array(&[]));
        assert!(calls.lock().unwrap().is_empty());
    }

    #[test]
    fn missing_configuration_is_a_compile_error() {
        let functions: Vec<Box<dyn Function>> = vec![Box::new(Embed)];
        let result = compile_with_state(
            r#". = embed("test")"#,
            &functions,
            &TypeState::default(),
            CompileConfig::default(),
        );
        assert!(result.is_err());
    }

    #[cfg(feature = "umap")]
    #[test]
    fn umap_functions_return_finite_xy_coordinates() {
        let training: Vec<Vec<f64>> = (0..20)
            .flat_map(|index| {
                let offset = index as f64 * 0.01;
                [
                    vec![offset, offset, 0.0],
                    vec![10.0 + offset, 10.0, 10.0 - offset],
                ]
            })
            .collect();
        let projection = vector_vrl_embedding::UmapProjection::fit(&training, 5, 5, 5, 42).unwrap();
        let embedding = Embedding::with_backend_and_projection(
            MockBackend {
                calls: Arc::default(),
            },
            3,
            false,
            16,
            projection,
        )
        .unwrap();
        let result = compile_and_run_with_embedding(
            r#". = {"single": umap([0.0, 0.0, 0.0]), "batch": umap_batch([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])}"#,
            embedding,
        )
        .unwrap();
        let result = result.as_object().unwrap();
        assert_eq!(result["single"].as_array().unwrap().len(), 2);
        let batch = result["batch"].as_array().unwrap();
        assert_eq!(batch.len(), 2);
        for coordinates in std::iter::once(&result["single"]).chain(batch) {
            assert!(coordinates.as_array().unwrap().iter().all(|value| {
                value
                    .as_float()
                    .is_some_and(|coordinate| coordinate.is_finite())
            }));
        }
    }
}
