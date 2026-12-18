package metadata

generated: components: transforms: remap: configuration: {
	drop_on_abort: {
		description: """
			Drops any event that is manually aborted during processing.

			If a VRL program is manually aborted (using [`abort`][vrl_docs_abort]) when
			processing an event, this option controls whether the original, unmodified event is sent
			downstream without any modifications or if it is dropped.

			Additionally, dropped events can potentially be diverted to a specially-named output for
			further logging and analysis by setting `reroute_dropped`.

			[vrl_docs_abort]: https://vector.dev/docs/reference/vrl/expressions/#abort
			"""
		required: false
		type: bool: default: true
	}
	drop_on_error: {
		description: """
			Drops any event that encounters an error during processing.

			Normally, if a VRL program encounters an error when processing an event, the original,
			unmodified event is sent downstream. In some cases, you may not want to send the event
			any further, such as if certain transformation or enrichment is strictly required. Setting
			`drop_on_error` to `true` allows you to ensure these events do not get processed any
			further.

			Additionally, dropped events can potentially be diverted to a specially named output for
			further logging and analysis by setting `reroute_dropped`.
			"""
		required: false
		type: bool: default: false
	}
	embedding: {
		description: """
			Local model settings for the `embed`, `embed_batch`, `umap`, and `umap_batch` VRL functions.

			The models are loaded when this transform is initialized and reused for every event.
			Vector does not download model files automatically.
			"""
		required: false
		type: object: options: {
			batch_size: {
				description: "The maximum number of inputs passed to the model in one inference call."
				required:    false
				type: uint: default: 32
			}
			device: {
				description: "The device used for local model inference."
				required:    false
				type: string: {
					default: "auto"
					enum: {
						auto:     "Prefer an available GPU execution provider and fall back to CPU."
						coreml:   "Use Core ML. Requires a build with the `vrl-functions-embedding-coreml` feature."
						cpu:      "Use the CPU execution provider."
						cuda:     "Use CUDA. Requires a build with the `vrl-functions-embedding-cuda` feature."
						directml: "Use DirectML. Requires a build with the `vrl-functions-embedding-directml` feature."
					}
				}
			}
			dimensions: {
				description: "The exact number of values expected in each embedding."
				required:    true
				type: uint: {}
			}
			intra_threads: {
				description: "The number of ONNX Runtime intra-operation CPU threads. The backend default is used when omitted."
				required:    false
				type: uint: {}
			}
			max_input_tokens: {
				description: "The maximum input length, including special tokens added by the tokenizer."
				required:    false
				type: uint: default: 512
			}
			model: {
				description: "A local ONNX embedding model."
				required:    true
				type: object: options: {
					config_file: {
						description: "The model configuration JSON file, relative to `path`."
						required:    false
						type: string: default: "config.json"
					}
					model_file: {
						description: "The ONNX model file, relative to `path`."
						required:    false
						type: string: default: "model.onnx"
					}
					name: {
						description: "A descriptive model name used in diagnostics."
						required:    true
						type: string: {}
					}
					path: {
						description: "A directory containing the ONNX model and tokenizer files."
						required:    true
						type: string: {}
					}
					revision: {
						description: "An optional local model revision, included in diagnostics. Vector never downloads revisions."
						required:    false
						type: string: {}
					}
					special_tokens_map_file: {
						description: "The special tokens map JSON file, relative to `path`."
						required:    false
						type: string: default: "special_tokens_map.json"
					}
					tokenizer_config_file: {
						description: "The tokenizer configuration JSON file, relative to `path`."
						required:    false
						type: string: default: "tokenizer_config.json"
					}
					tokenizer_file: {
						description: "The tokenizer JSON file, relative to `path`."
						required:    false
						type: string: default: "tokenizer.json"
					}
				}
			}
			normalize_embeddings: {
				description: "Whether to L2-normalize returned embeddings."
				required:    false
				type: bool: default: true
			}
			pooling: {
				description: "The strategy used to convert token-level outputs into one embedding."
				required:    false
				type: string: {
					default: "mean"
					enum: {
						cls:  "Use the first token's hidden state."
						mean: "Average token hidden states using the attention mask."
					}
				}
			}
			provider: {
				description: "The embedding inference provider."
				required:    false
				type: string: {
					default: "local"
					enum: local: "Local ONNX inference. No network service or model download is used."
				}
			}
			queue_capacity: {
				description: "The maximum number of inference requests waiting for the dedicated worker."
				required:    false
				type: uint: default: 128
			}
			truncation: {
				description: "The behavior for inputs exceeding the configured token limit."
				required:    false
				type: string: {
					default: "truncate"
					enum: {
						error:    "Reject an input whose tokenized length exceeds `max_input_tokens`."
						truncate: "Truncate the tokenized input to `max_input_tokens`."
					}
				}
			}
			umap: {
				description: "A deterministic UMAP projection for mapping embeddings to two-dimensional coordinates."
				required: false
				type: object: options: {
					n_epochs: {
						description: "The number of optimization epochs used to fit the reference projection."
						required:    false
						type: uint: default: 200
					}
					n_neighbors: {
						description: "The number of nearest neighbours used to construct the UMAP graph."
						required:    false
						type: uint: default: 15
					}
					n_transform_epochs: {
						description: "The number of optimization epochs used to place new embeddings on the existing plane."
						required:    false
						type: uint: default: 50
					}
					random_seed: {
						description: "The deterministic random seed used for fitting and transforming."
						required:    false
						type: uint: default: 42
					}
					training_path: {
						description: "A JSON array of reference embedding vectors. The same file and settings reproduce the same plane."
						required:    true
						type: string: {}
					}
				}
			}
		}
	}
	file: {
		description: """
			File path to the [Vector Remap Language][vrl] (VRL) program to execute for each event.

			If a relative path is provided, its root is the current working directory.

			[vrl]: https://vector.dev/docs/reference/vrl

			Exactly one of `source`, `file`, or `files` must be set.
			"""
		required:              false
		required_one_of:       ["source", "file", "files"]
		required_one_of_group: "program"
		type: string: {}
	}
	files: {
		description: """
			File paths to the [Vector Remap Language][vrl] (VRL) programs to execute for each event.

			If a relative path is provided, its root is the current working directory.

			[vrl]: https://vector.dev/docs/reference/vrl

			Exactly one of `source`, `file`, or `files` must be set.
			"""
		required:              false
		required_one_of:       ["source", "file", "files"]
		required_one_of_group: "program"
		type: array: items: type: string: {}
	}
	metric_tag_values: {
		description: """
			When set to `single`, metric tag values are exposed as single strings, the
			same as they were before this config option. Tags with multiple values show the last assigned value, and null values
			are ignored.

			When set to `full`, all metric tags are exposed as arrays of either string or null
			values.

			When set to `auto`, single-value tags are exposed as strings and multi-value tags as
			arrays. Writes follow the same convention -- assigning a string or null produces a
			single tag, assigning an array produces a multi-value tag. This preserves the
			underlying shape of metrics that mix single- and multi-value tags.
			"""
		required: false
		type: string: {
			default: "single"
			enum: {
				auto: """
					Tag values are exposed using their underlying shape: single-value tags as strings,
					multi-value tags as arrays. A length-1 array round-trips as a scalar; use `Full` to
					force array shape.
					"""
				full: "All tags are exposed as arrays of either string or null values."
				single: """
					Tag values are exposed as single strings, the same as they were before this config
					option. Tags with multiple values show the last assigned value, and null values
					are ignored.
					"""
			}
		}
	}
	reroute_dropped: {
		description: """
			Reroutes dropped events to a named output instead of halting processing on them.

			When using `drop_on_error` or `drop_on_abort`, events that are "dropped" are processed no
			further. In some cases, it may be desirable to keep the events around for further analysis,
			debugging, or retrying.

			In these cases, `reroute_dropped` can be set to `true` which forwards the original event
			to a specially-named output, `dropped`. The original event is annotated with additional
			fields describing why the event was dropped.
			"""
		required: false
		type: bool: default: false
	}
	source: {
		description: """
			The [Vector Remap Language][vrl] (VRL) program to execute for each event.

			[vrl]: https://vector.dev/docs/reference/vrl

			Exactly one of `source`, `file`, or `files` must be set.
			"""
		required:              false
		required_one_of:       ["source", "file", "files"]
		required_one_of_group: "program"
		type: string: {
			examples: [
				"""
					. = parse_json!(.message)
					.new_field = "new value"
					.status = to_int!(.status)
					.duration = parse_duration!(.duration, "s")
					.new_name = del(.old_name)
					"""
			]
			syntax: "vrl_program"
		}
	}
	timezone: {
		description: """
			The name of the timezone to apply to timestamp conversions that do not contain an explicit
			time zone.

			This overrides the [global `timezone`][global_timezone] option. The time zone name may be
			any name in the [TZ database][tz_database], or `local` to indicate system local time.

			[global_timezone]: https://vector.dev/docs/reference/configuration//global-options#timezone
			[tz_database]: https://en.wikipedia.org/wiki/List_of_tz_database_time_zones
			"""
		required: false
		type: string: examples: ["local", "America/New_York", "EST5EDT"]
	}
}
