use std::{fmt::Write as _, str::Utf8Error};

use snafu::Snafu;
use vrl::value::Value;

#[derive(Clone, Debug, Eq, PartialEq, Snafu)]
pub enum SerializationError {
    #[snafu(display("embedding input contains a string with invalid UTF-8: {source}"))]
    InvalidUtf8 { source: Utf8Error },
}

/// Converts a VRL value to deterministic, model-ready text without cloning the value.
///
/// # Errors
///
/// Returns an error when a string contains invalid UTF-8.
pub fn value_to_text(value: &Value) -> Result<String, SerializationError> {
    let mut output = String::new();
    write_value(value, &mut output, 0, false)?;
    Ok(output)
}

fn write_value(
    value: &Value,
    output: &mut String,
    indent: usize,
    nested: bool,
) -> Result<(), SerializationError> {
    match value {
        Value::Object(object) if !object.is_empty() => {
            let mut fields = object.iter().collect::<Vec<_>>();
            fields.sort_unstable_by_key(|(key, _)| *key);
            for (index, (key, value)) in fields.into_iter().enumerate() {
                if index != 0 {
                    output.push('\n');
                }
                write_indent(output, indent);
                output.push_str(key.as_str());
                if is_nonempty_container(value) {
                    output.push_str(":\n");
                    write_value(value, output, indent + 2, true)?;
                } else {
                    output.push_str(": ");
                    write_value(value, output, indent + 2, true)?;
                }
            }
        }
        Value::Array(array) if !array.is_empty() => {
            for (index, value) in array.iter().enumerate() {
                if index != 0 {
                    output.push('\n');
                }
                write_indent(output, indent);
                if is_nonempty_container(value) {
                    output.push_str("-\n");
                    write_value(value, output, indent + 2, true)?;
                } else {
                    output.push_str("- ");
                    write_value(value, output, indent + 2, true)?;
                }
            }
        }
        Value::Object(_) => output.push_str("<empty object>"),
        Value::Array(_) => output.push_str("<empty array>"),
        Value::Bytes(bytes) => {
            let text = std::str::from_utf8(bytes)
                .map_err(|source| SerializationError::InvalidUtf8 { source })?;
            if nested && text.is_empty() {
                output.push_str("<empty string>");
            } else {
                output.push_str(text);
            }
        }
        Value::String(string) => {
            let text = AsRef::<str>::as_ref(string);
            if nested && text.is_empty() {
                output.push_str("<empty string>");
            } else {
                output.push_str(text);
            }
        }
        Value::Regex(regex) => output.push_str(regex.as_str()),
        Value::Integer(integer) => {
            write!(output, "{integer}").expect("writing to a string cannot fail");
        }
        Value::Float(float) => {
            write!(output, "{float}").expect("writing to a string cannot fail");
        }
        Value::Boolean(boolean) => output.push_str(if *boolean { "true" } else { "false" }),
        Value::Timestamp(timestamp) => output.push_str(&timestamp.to_rfc3339()),
        Value::Null => output.push_str("null"),
    }
    Ok(())
}

fn is_nonempty_container(value: &Value) -> bool {
    match value {
        Value::Object(object) => !object.is_empty(),
        Value::Array(array) => !array.is_empty(),
        _ => false,
    }
}

fn write_indent(output: &mut String, indent: usize) {
    for _ in 0..indent {
        output.push(' ');
    }
}

#[cfg(test)]
mod tests {
    use vrl::{prelude::Bytes, value::Value};

    use super::*;

    #[test]
    fn strings_are_passed_through() {
        assert_eq!(value_to_text(&Value::from("hello")).unwrap(), "hello");
        assert_eq!(value_to_text(&Value::from("")).unwrap(), "");
    }

    #[test]
    fn primitives_are_readable() {
        assert_eq!(value_to_text(&Value::from(12_345)).unwrap(), "12345");
        assert_eq!(value_to_text(&Value::from(1.25)).unwrap(), "1.25");
        assert_eq!(value_to_text(&Value::from(true)).unwrap(), "true");
        assert_eq!(value_to_text(&Value::Null).unwrap(), "null");
    }

    #[test]
    fn objects_are_sorted_and_nested() {
        let value = vrl::value!({
            "user": "john",
            "action": "login",
            "details": {
                "status": "failed",
                "reason": "invalid credentials"
            }
        });
        assert_eq!(
            value_to_text(&value).unwrap(),
            "action: login\ndetails:\n  reason: invalid credentials\n  status: failed\nuser: john"
        );
    }

    #[test]
    fn object_order_does_not_change_output() {
        let first = vrl::value!({"z": 1, "a": {"z": 2, "a": 3}});
        let second = vrl::value!({"a": {"a": 3, "z": 2}, "z": 1});
        assert_eq!(
            value_to_text(&first).unwrap(),
            value_to_text(&second).unwrap()
        );
    }

    #[test]
    fn arrays_preserve_order_and_support_nesting() {
        let value = vrl::value!(["first", ["second", {"b": true, "a": null}], "third"]);
        assert_eq!(
            value_to_text(&value).unwrap(),
            "- first\n-\n  - second\n  -\n    a: null\n    b: true\n- third"
        );
    }

    #[test]
    fn empty_values_are_explicit_inside_containers() {
        let value = vrl::value!({"array": [], "object": {}, "string": ""});
        assert_eq!(
            value_to_text(&value).unwrap(),
            "array: <empty array>\nobject: <empty object>\nstring: <empty string>"
        );
        assert_eq!(value_to_text(&vrl::value!({})).unwrap(), "<empty object>");
        assert_eq!(value_to_text(&vrl::value!([])).unwrap(), "<empty array>");
    }

    #[test]
    fn invalid_utf8_is_an_error() {
        let value = Value::Bytes(Bytes::from_static(&[0xff]));
        assert!(matches!(
            value_to_text(&value),
            Err(SerializationError::InvalidUtf8 { .. })
        ));
    }
}
