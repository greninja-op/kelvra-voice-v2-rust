//! HTTP plumbing shared by every route: FastAPI-shaped errors, a JSON body
//! reader with pydantic-like 422 errors, query and form value parsing, and
//! multipart reading.

use std::collections::HashMap;

use axum::body::Bytes;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};

/// JSON response with status 200.
pub fn ok(v: Value) -> Response {
    (StatusCode::OK, axum::Json(v)).into_response()
}

/// JSON response with an explicit status.
pub fn json_status(status: u16, v: Value) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, axum::Json(v)).into_response()
}

/// FastAPI `HTTPException(status_code, detail)`.
pub fn http_error(status: u16, detail: impl Into<String>) -> Response {
    json_status(status, json!({ "detail": detail.into() }))
}

/// Starlette's plain-text 500 for an unhandled exception.
pub fn internal_error() -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, [(header::CONTENT_TYPE, "text/plain; charset=utf-8")], "Internal Server Error")
        .into_response()
}

/// 422 with a pydantic v2 style error list.
pub fn validation_error(errors: Vec<Value>) -> Response {
    json_status(422, json!({ "detail": errors }))
}

pub fn missing(loc_kind: &str, name: &str, input: Value) -> Value {
    json!({"type": "missing", "loc": [loc_kind, name], "msg": "Field required", "input": input})
}

/// Insert a header, ignoring values that are not valid header text.
pub fn set_header(resp: &mut Response, name: &'static str, value: &str) {
    if let Ok(v) = HeaderValue::from_str(value) {
        resp.headers_mut().insert(name, v);
    }
}

// ---------------------------------------------------------------- JSON bodies

/// A request model: the required field names let the reader report every
/// missing field at once (pydantic does), before serde runs.
pub trait Model: DeserializeOwned {
    const REQUIRED: &'static [&'static str];
}

fn type_error_entry(path: &str, msg: &str, input: Value) -> Value {
    let mut loc = vec![json!("body")];
    for seg in path.split('.') {
        if seg.is_empty() || seg == "?" {
            continue;
        }
        match seg.parse::<i64>() {
            Ok(i) => loc.push(json!(i)),
            Err(_) => loc.push(json!(seg)),
        }
    }
    let (kind, text) = if msg.contains("expected a string") {
        ("string_type", "Input should be a valid string")
    } else if msg.contains("expected a boolean") {
        ("bool_type", "Input should be a valid boolean")
    } else if msg.contains("expected i64") || msg.contains("expected u64") || msg.contains("expected i32") || msg.contains("expected integer") {
        ("int_type", "Input should be a valid integer")
    } else if msg.contains("expected f64") || msg.contains("expected f32") {
        ("float_type", "Input should be a valid number")
    } else if msg.contains("expected a sequence") {
        ("list_type", "Input should be a valid list")
    } else if msg.contains("expected a map") {
        ("dict_type", "Input should be a valid dictionary")
    } else {
        ("value_error", msg)
    };
    json!({"type": kind, "loc": loc, "msg": text, "input": input})
}

fn lookup<'a>(root: &'a Value, path: &str) -> Value {
    let mut cur = root;
    for seg in path.split('.') {
        if seg.is_empty() || seg == "?" {
            continue;
        }
        let next = match seg.parse::<usize>() {
            Ok(i) => cur.get(i),
            Err(_) => cur.get(seg),
        };
        match next {
            Some(v) => cur = v,
            None => return Value::Null,
        }
    }
    cur.clone()
}

/// Parse raw body bytes into a model. `None` body (empty) gives the default
/// when one is supplied, else a 422 `missing` for the whole body.
pub fn parse_model<T: Model>(body: &[u8], default: Option<T>) -> Result<(T, Map<String, Value>), Response> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return match default {
            Some(d) => Ok((d, Map::new())),
            None => Err(validation_error(vec![json!({
                "type": "missing", "loc": ["body"], "msg": "Field required", "input": null
            })])),
        };
    }
    let value: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            return Err(validation_error(vec![json!({
                "type": "json_invalid",
                "loc": ["body", e.column().saturating_sub(1)],
                "msg": "JSON decode error",
                "input": {},
                "ctx": {"error": e.to_string()},
            })]))
        }
    };
    let obj = match &value {
        Value::Object(m) => m.clone(),
        other => {
            return Err(validation_error(vec![json!({
                "type": "model_attributes_type",
                "loc": ["body"],
                "msg": "Input should be a valid dictionary or object to extract fields from",
                "input": other,
            })]))
        }
    };
    let missing_fields: Vec<Value> = T::REQUIRED
        .iter()
        .filter(|f| !obj.contains_key(**f))
        .map(|f| missing("body", f, value.clone()))
        .collect();
    if !missing_fields.is_empty() {
        return Err(validation_error(missing_fields));
    }
    let de = value.clone();
    match serde_path_to_error::deserialize::<_, T>(de) {
        Ok(t) => Ok((t, obj)),
        Err(err) => {
            let path = err.path().to_string();
            let input = lookup(&value, &path);
            Err(validation_error(vec![type_error_entry(&path, &err.inner().to_string(), input)]))
        }
    }
}

// ---------------------------------------------------------------- query/form values

/// Raw query parameters (last value wins, like FastAPI for scalar params).
pub type QueryMap = HashMap<String, String>;

fn bool_parse(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

/// Typed lookups that collect pydantic-like errors for one location kind.
pub struct Params<'a> {
    kind: &'static str,
    map: &'a HashMap<String, String>,
    pub errors: Vec<Value>,
    /// FastAPI treats an empty form value of an optional field as missing.
    empty_is_missing: bool,
}

impl<'a> Params<'a> {
    pub fn query(map: &'a HashMap<String, String>) -> Self {
        Self { kind: "query", map, errors: Vec::new(), empty_is_missing: false }
    }

    pub fn form(map: &'a HashMap<String, String>) -> Self {
        Self { kind: "body", map, errors: Vec::new(), empty_is_missing: true }
    }

    fn raw(&self, name: &str) -> Option<&'a String> {
        match self.map.get(name) {
            Some(v) if self.empty_is_missing && v.is_empty() => None,
            other => other,
        }
    }

    pub fn opt_str(&mut self, name: &str) -> Option<String> {
        self.raw(name).cloned()
    }

    pub fn str_or(&mut self, name: &str, default: &str) -> String {
        self.raw(name).cloned().unwrap_or_else(|| default.to_string())
    }

    pub fn required_str(&mut self, name: &str) -> String {
        match self.map.get(name) {
            Some(v) => v.clone(),
            None => {
                self.errors.push(missing(self.kind, name, Value::Null));
                String::new()
            }
        }
    }

    pub fn bool_or(&mut self, name: &str, default: bool) -> bool {
        match self.raw(name) {
            None => default,
            Some(v) => match bool_parse(v) {
                Some(b) => b,
                None => {
                    self.errors.push(json!({
                        "type": "bool_parsing",
                        "loc": [self.kind, name],
                        "msg": "Input should be a valid boolean, unable to interpret input",
                        "input": v,
                    }));
                    default
                }
            },
        }
    }

    pub fn int_or(&mut self, name: &str, default: i64) -> i64 {
        match self.raw(name) {
            None => default,
            Some(v) => match v.trim().parse::<i64>() {
                Ok(i) => i,
                Err(_) => {
                    self.errors.push(json!({
                        "type": "int_parsing",
                        "loc": [self.kind, name],
                        "msg": "Input should be a valid integer, unable to parse string as an integer",
                        "input": v,
                    }));
                    default
                }
            },
        }
    }

    /// `Err(422)` when any lookup failed.
    pub fn finish(self) -> Result<(), Response> {
        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(validation_error(self.errors))
        }
    }
}

// ---------------------------------------------------------------- multipart

/// One uploaded file.
pub struct UploadedFile {
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Bytes,
}

/// Text fields plus file parts of a multipart (or urlencoded) form.
#[derive(Default)]
pub struct FormData {
    pub fields: HashMap<String, String>,
    pub files: HashMap<String, UploadedFile>,
}

/// Read a form body. Non-form content types give an empty form, matching
/// FastAPI where every form parameter then takes its default.
pub async fn read_form(req: Request) -> Result<FormData, Response> {
    let ctype = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut out = FormData::default();
    if ctype.starts_with("multipart/form-data") {
        let mut mp = match Multipart::from_request(req, &()).await {
            Ok(m) => m,
            Err(e) => return Err(http_error(400, format!("There was an error parsing the body: {e}"))),
        };
        loop {
            let field = match mp.next_field().await {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(e) => return Err(http_error(400, format!("There was an error parsing the body: {e}"))),
            };
            let name = field.name().unwrap_or("").to_string();
            let filename = field.file_name().map(|s| s.to_string());
            let content_type = field.content_type().map(|s| s.to_string());
            let data = match field.bytes().await {
                Ok(b) => b,
                Err(e) => return Err(http_error(400, format!("There was an error parsing the body: {e}"))),
            };
            if filename.is_some() {
                out.files.insert(name, UploadedFile { filename, content_type, data });
            } else {
                out.fields.insert(name, String::from_utf8_lossy(&data).into_owned());
            }
        }
    } else if ctype.starts_with("application/x-www-form-urlencoded") {
        let body = axum::body::to_bytes(req.into_body(), usize::MAX)
            .await
            .map_err(|e| http_error(400, format!("There was an error parsing the body: {e}")))?;
        for (k, v) in url_decode_pairs(&body) {
            out.fields.insert(k, v);
        }
    }
    Ok(out)
}

fn url_decode_pairs(body: &[u8]) -> Vec<(String, String)> {
    let text = String::from_utf8_lossy(body);
    text.split('&')
        .filter(|p| !p.is_empty())
        .map(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(k), percent_decode(v))
        })
        .collect()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(b) => {
                        out.push(b);
                        i += 3;
                    }
                    None => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Header value as a string, if present and valid.
pub fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers.get(name).and_then(|v| v.to_str().ok()).map(|s| s.to_string())
}
