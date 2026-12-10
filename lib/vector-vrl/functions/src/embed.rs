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
            "the `embed` functions require an `embedding` configuration on this remap transform"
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
            "embedding model is not configured".into(),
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
                source: r#"[embed(12345), embed(true), embed(null)]"#,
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
        Ok(EmbedFn { embedding, value }.as_expr())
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
        Ok(EmbedBatchFn { embedding, values }.as_expr())
    }
}

#[derive(Clone, Debug)]
struct EmbedBatchFn {
    embedding: Embedding,
    values: Box<dyn Expression>,
}

impl FunctionExpression for EmbedBatchFn {
    fn resolve(&self, ctx: &mut Context) -> Resolved {
        let values = match self.values.resolve(ctx)? {
            Value::Array(values) => values,
            _ => unreachable!("the VRL compiler restricts values to an array"),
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

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use vector_vrl_embedding::EmbeddingBackend;
    use vrl::{
        compiler::{
            CompilationResult, CompileConfig, TargetValue, compile_with_state, runtime::Terminate,
            state::RuntimeState,
        },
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

    fn compile_and_run(
        source: &str,
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    ) -> Result<Value, Terminate> {
        let embedding = Embedding::with_backend(MockBackend { calls }, 3, false, 16).unwrap();
        let functions: Vec<Box<dyn Function>> = vec![Box::new(Embed), Box::new(EmbedBatch)];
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
        let mut context = Context::new(&mut target, &mut state, &TimeZone::default());
        program.resolve(&mut context)
    }

    #[test]
    fn embed_supports_all_container_types_in_vrl() {
        let calls = Arc::default();
        let result = compile_and_run(
            r#". = embed({user: {name: "john", role: "admin"}, action: "login"})"#,
            Arc::clone(&calls),
        )
        .unwrap();
        assert_eq!(
            result,
            value!([46.0, 0.5, -1.0]),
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
        assert_eq!(array[0], value!([1.0, 0.5, -1.0]));
        assert_eq!(array[1], value!([5.0, 0.5, -1.0]));
        assert_eq!(array[2], value!([4.0, 0.5, -1.0]));
        assert_eq!(array[3], value!([4.0, 0.5, -1.0]));
        assert_eq!(array[4], value!([8.0, 0.5, -1.0]));
    }

    #[test]
    fn empty_batch_does_not_call_the_model() {
        let calls = Arc::default();
        let result = compile_and_run(". = embed_batch([])", Arc::clone(&calls)).unwrap();
        assert_eq!(result, value!([]));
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
}
