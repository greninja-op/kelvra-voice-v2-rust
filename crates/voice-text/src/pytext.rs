//! Small helpers that reproduce Python string and number behavior exactly,
//! so ported code gives the same output as the Python service.

use serde_json::Value;

/// Python `round(x, ndigits)`: correctly rounded, ties to even on the exact
/// binary value. Rust float formatting rounds the same way.
pub fn py_round(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let s = format!("{:.*}", ndigits, x);
    let v: f64 = s.parse().unwrap_or(x);
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Python `s.split()` (whitespace runs, no empty items).
pub fn split_ws(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

/// Python `len(s.split())`.
pub fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

/// Python `s[0].upper() + s[1:]`. Empty input gives empty output (Python
/// would raise IndexError).
pub fn upper_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => {
            let mut out: String = c.to_uppercase().collect();
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

/// The `if s and s[0].islower(): s = s[0].upper() + s[1:]` idiom.
pub fn upper_first_if_lower(s: &str) -> String {
    match s.chars().next() {
        Some(c) if c.is_lowercase() => upper_first(s),
        _ => s.to_string(),
    }
}

/// Python `str.capitalize()`: first character upper, the rest lower.
pub fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => {
            let mut out: String = c.to_uppercase().collect();
            out.push_str(&chars.as_str().to_lowercase());
            out
        }
        None => String::new(),
    }
}

fn is_cased(c: char) -> bool {
    c.is_lowercase() || c.is_uppercase()
}

/// Python `str.title()`: a cased character after an uncased one is upper,
/// otherwise lower. So `let's` becomes `Let'S`, as in Python.
pub fn title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for c in s.chars() {
        if is_cased(c) {
            if prev_cased {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_cased = true;
        } else {
            out.push(c);
            prev_cased = false;
        }
    }
    out
}

/// Python `s.strip(chars)`.
pub fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

/// Python `s.rstrip(chars)`.
pub fn rstrip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_end_matches(|c| chars.contains(c))
}

/// Python `s.endswith(tuple_of_strings)`.
pub fn ends_with_any(s: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|x| s.ends_with(x))
}

/// Python truthiness of a JSON value.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Seconds since the Unix epoch as a float (Python `time.time()`).
pub fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Write `value` as 2-space indented JSON (Python `json.dump(..., indent=2)`).
pub fn write_json_pretty(path: &std::path::Path, value: &Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(value).map_err(std::io::Error::other)?;
    std::fs::write(path, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_string_helpers() {
        assert_eq!(title("let's review the voice architecture"), "Let'S Review The Voice Architecture");
        assert_eq!(capitalize("hELLO World"), "Hello world");
        assert_eq!(upper_first("abc"), "Abc");
        assert_eq!(upper_first(""), "");
        assert_eq!(strip_chars("..hi!?", ".,;:!?"), "hi");
        assert_eq!(rstrip_chars("hi.,;", ".,;"), "hi");
    }

    #[test]
    fn python_round() {
        assert_eq!(py_round(45.454545, 1), 45.5);
        assert_eq!(py_round(0.25, 1), 0.2);
        assert_eq!(py_round(-40.909, 1), -40.9);
        assert_eq!(py_round(0.5, 4), 0.5);
    }
}
