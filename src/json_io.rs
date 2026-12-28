use std::fmt::Write;

use crate::error::{ArtError, Result};
use crate::types::{ArtConfig, Category, ResonanceResult};

/// Maximum nesting depth permitted during JSON parsing.
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum input payload size in bytes accepted by [`parse_json`].
pub const MAX_JSON_BYTES: usize = 64 * 1024 * 1024;

/// Maximum integer exactly representable in IEEE-754 `f64` (`2^53`).
pub const MAX_EXACT_F64_INT: u64 = 1u64 << 53;

/// Minimal RFC 8259 JSON value representation preserving exact unsigned integer lexemes.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(u64),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Looks up a field in a JSON object by key.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Returns the inner finite `f64` if this value is an exact-precision integer or finite float.
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Self::Integer(v) => {
                if *v > MAX_EXACT_F64_INT {
                    return Err(ArtError::Json(format!(
                        "integer {v} exceeds exact f64 precision limit ({MAX_EXACT_F64_INT})"
                    )));
                }
                Ok(*v as f64)
            }
            Self::Number(v) if v.is_finite() => Ok(*v),
            _ => Err(ArtError::Json("expected finite number".to_string())),
        }
    }

    /// Returns the inner exact non-negative integer lexeme as `u64`.
    pub fn as_u64(&self) -> Result<u64> {
        match self {
            Self::Integer(v) => Ok(*v),
            _ => Err(ArtError::Json(
                "expected exact non-negative integer".to_string(),
            )),
        }
    }

    /// Returns the inner exact non-negative integer as `usize`.
    pub fn as_usize(&self) -> Result<usize> {
        let v = self.as_u64()?;
        usize::try_from(v).map_err(|_| ArtError::Json(format!("integer out of usize range: {v}")))
    }

    /// Returns the inner boolean value.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(ArtError::Json("expected boolean".to_string())),
        }
    }

    /// Returns the inner string slice.
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(ArtError::Json("expected string".to_string())),
        }
    }

    /// Returns the inner array slice.
    pub fn as_array(&self) -> Result<&[JsonValue]> {
        match self {
            Self::Array(items) => Ok(items.as_slice()),
            _ => Err(ArtError::Json("expected array".to_string())),
        }
    }

    /// Parses a JSON array of numbers into `Vec<f64>`.
    pub fn as_f64_vec(&self) -> Result<Vec<f64>> {
        self.as_array()?.iter().map(Self::as_f64).collect()
    }

    /// Parses a JSON array of `0`/`1` integers into `Vec<u8>`.
    pub fn as_binary_vec(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for item in self.as_array()? {
            let v = item.as_u64()?;
            if v > 1 {
                return Err(ArtError::Json(format!(
                    "binary pattern entries must be 0 or 1, got {v}"
                )));
            }
            out.push(v as u8);
        }
        Ok(out)
    }
}

/// Parses a JSON string into a [`JsonValue`], rejecting oversized payloads, trailing data, and excessive depth.
pub fn parse_json(input: &str) -> Result<JsonValue> {
    if input.len() > MAX_JSON_BYTES {
        return Err(ArtError::Json(format!(
            "json payload exceeds maximum size of {MAX_JSON_BYTES} bytes"
        )));
    }
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(ArtError::Json(format!(
            "unexpected trailing token at byte {}",
            parser.pos
        )));
    }
    Ok(value)
}

/// Serializes a [`JsonValue`] into compact RFC 8259 JSON.
pub fn to_json(value: &JsonValue) -> Result<String> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(value: &JsonValue, out: &mut String) -> Result<()> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Integer(u) => {
            let _ = write!(out, "{u}");
        }
        JsonValue::Number(n) => {
            if !n.is_finite() {
                return Err(ArtError::Json(format!(
                    "cannot serialize non-finite number {n}"
                )));
            }
            let _ = write!(out, "{n}");
        }
        JsonValue::String(s) => write_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_escaped_string(k, out);
                out.push(':');
                write_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_JSON_DEPTH {
            return Err(ArtError::Json("maximum nesting depth exceeded".to_string()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(ArtError::Json(format!(
                "unexpected byte '{}' at {}",
                b as char, self.pos
            ))),
            None => Err(ArtError::Json("unexpected end of input".to_string())),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<()> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(ArtError::Json(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ArtError::Json("truncated unicode escape".to_string()));
        }
        let raw = &self.bytes[self.pos..self.pos + 4];
        if !raw.iter().all(u8::is_ascii_hexdigit) {
            return Err(ArtError::Json(
                "invalid unicode escape hex digit".to_string(),
            ));
        }
        let slice = std::str::from_utf8(raw)
            .map_err(|_| ArtError::Json("invalid unicode escape bytes".to_string()))?;
        self.pos += 4;
        u16::from_str_radix(slice, 16)
            .map_err(|_| ArtError::Json(format!("invalid hex escape '\\u{slice}'")))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| ArtError::Json("unterminated escape".to_string()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                self.expect_bytes(b"\\u")?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(ArtError::Json(
                                        "invalid low surrogate".to_string(),
                                    ));
                                }
                                let scalar = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                let ch = char::from_u32(scalar).ok_or_else(|| {
                                    ArtError::Json("invalid unicode scalar".to_string())
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(ArtError::Json("unexpected low surrogate".to_string()));
                            } else {
                                let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                    ArtError::Json("invalid unicode codepoint".to_string())
                                })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(ArtError::Json(format!(
                                "invalid escape sequence '\\{}'",
                                esc as char
                            )));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(ArtError::Json(
                        "unescaped control character in string".to_string(),
                    ));
                }
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| ArtError::Json("invalid utf-8 in string".to_string()))?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| ArtError::Json("unterminated string".to_string()))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(ArtError::Json("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        let is_negative = self.peek() == Some(b'-');
        if is_negative {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(ArtError::Json(format!("invalid number at byte {start}"))),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ArtError::Json(format!(
                    "invalid fraction at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ArtError::Json(format!(
                    "invalid exponent at byte {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ArtError::Json("invalid number bytes".to_string()))?;
        if !is_float {
            if !is_negative {
                let int_val = s
                    .parse::<u64>()
                    .map_err(|_| ArtError::Json(format!("integer out of u64 range: '{s}'")))?;
                return Ok(JsonValue::Integer(int_val));
            }
            let mag = s[1..].parse::<u64>().map_err(|_| {
                ArtError::Json(format!(
                    "negative integer '{s}' exceeds exact f64 precision limit (-{MAX_EXACT_F64_INT})"
                ))
            })?;
            if mag > MAX_EXACT_F64_INT {
                return Err(ArtError::Json(format!(
                    "negative integer '{s}' exceeds exact f64 precision limit (-{MAX_EXACT_F64_INT})"
                )));
            }
        }
        let val: f64 = s
            .parse()
            .map_err(|_| ArtError::Json(format!("cannot parse number '{s}'")))?;
        if !val.is_finite() {
            return Err(ArtError::Json(format!("number overflowed f64: '{s}'")));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_JSON_DEPTH {
            return Err(ArtError::Json("maximum nesting depth exceeded".to_string()));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(ArtError::Json(format!(
                        "expected ',' or ']' at {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_JSON_DEPTH {
            return Err(ArtError::Json("maximum nesting depth exceeded".to_string()));
        }
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(ArtError::Json(format!(
                    "expected string key at {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ArtError::Json(format!("expected ':' at {}", self.pos)));
            }
            self.pos += 1;
            let value = self.parse_value(depth)?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(ArtError::Json(format!(
                        "expected ',' or '}}' at {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

/// Converts an [`ArtConfig`] into JSON.
pub fn config_to_json(cfg: &ArtConfig) -> JsonValue {
    JsonValue::Object(vec![
        ("vigilance".to_string(), JsonValue::Number(cfg.vigilance)),
        (
            "choice_alpha".to_string(),
            JsonValue::Number(cfg.choice_alpha),
        ),
        (
            "learning_rate".to_string(),
            JsonValue::Number(cfg.learning_rate),
        ),
        (
            "max_categories".to_string(),
            JsonValue::Integer(cfg.max_categories as u64),
        ),
        ("seed".to_string(), JsonValue::Integer(cfg.seed)),
    ])
}

/// Parses and validates an [`ArtConfig`] from JSON.
pub fn config_from_json(value: &JsonValue) -> Result<ArtConfig> {
    let default = ArtConfig::default();
    let vigilance = value
        .get("vigilance")
        .map(JsonValue::as_f64)
        .transpose()?
        .unwrap_or(default.vigilance);
    let choice_alpha = value
        .get("choice_alpha")
        .map(JsonValue::as_f64)
        .transpose()?
        .unwrap_or(default.choice_alpha);
    let learning_rate = value
        .get("learning_rate")
        .map(JsonValue::as_f64)
        .transpose()?
        .unwrap_or(default.learning_rate);
    let max_categories = value
        .get("max_categories")
        .map(JsonValue::as_usize)
        .transpose()?
        .unwrap_or(default.max_categories);
    let seed = value
        .get("seed")
        .map(JsonValue::as_u64)
        .transpose()?
        .unwrap_or(default.seed);
    ArtConfig::new(vigilance, choice_alpha, learning_rate, max_categories, seed)
}

/// Converts a [`Category`] into JSON.
pub fn category_to_json(cat: &Category) -> JsonValue {
    JsonValue::Object(vec![
        ("id".to_string(), JsonValue::Integer(cat.id as u64)),
        (
            "weight".to_string(),
            JsonValue::Array(cat.weight.iter().copied().map(JsonValue::Number).collect()),
        ),
        ("committed".to_string(), JsonValue::Bool(cat.committed)),
        (
            "match_count".to_string(),
            JsonValue::Integer(cat.match_count),
        ),
    ])
}

/// Parses and validates a [`Category`] from JSON.
pub fn category_from_json(value: &JsonValue) -> Result<Category> {
    let id = value
        .get("id")
        .ok_or_else(|| ArtError::Json("missing category.id".to_string()))?
        .as_usize()?;
    let weight = value
        .get("weight")
        .ok_or_else(|| ArtError::Json("missing category.weight".to_string()))?
        .as_f64_vec()?;
    let committed = value
        .get("committed")
        .map(JsonValue::as_bool)
        .transpose()?
        .unwrap_or(true);
    let match_count = value
        .get("match_count")
        .map(JsonValue::as_u64)
        .transpose()?
        .unwrap_or(1);
    let cat = Category {
        id,
        weight,
        committed,
        match_count,
    };
    cat.validate()?;
    Ok(cat)
}

/// Converts a [`ResonanceResult`] into JSON.
pub fn resonance_to_json(res: &ResonanceResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            "category_id".to_string(),
            JsonValue::Integer(res.category_id as u64),
        ),
        ("is_new".to_string(), JsonValue::Bool(res.is_new)),
        (
            "match_score".to_string(),
            JsonValue::Number(res.match_score),
        ),
        (
            "reset_count".to_string(),
            JsonValue::Integer(res.reset_count as u64),
        ),
    ])
}

/// Converts an optional prediction result into JSON (`null` when unmatched).
pub fn optional_resonance_to_json(res: &Option<ResonanceResult>) -> JsonValue {
    match res {
        Some(r) => resonance_to_json(r),
        None => JsonValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trips_escapes_and_unicode() {
        let obj = JsonValue::Object(vec![
            (
                "text".to_string(),
                JsonValue::String("a\"b\\c\n\t\u{0007}".to_string()),
            ),
            ("num".to_string(), JsonValue::Number(0.75)),
            ("flag".to_string(), JsonValue::Bool(true)),
            ("empty".to_string(), JsonValue::Null),
            (
                "arr".to_string(),
                JsonValue::Array(vec![JsonValue::Integer(1), JsonValue::Integer(2)]),
            ),
        ]);
        let encoded = to_json(&obj).unwrap();
        let decoded = parse_json(&encoded).unwrap();
        assert_eq!(obj, decoded);

        assert_eq!(
            parse_json(r#""\u0041""#).unwrap(),
            JsonValue::String("A".to_string())
        );
        assert_eq!(
            parse_json(r#""\uD83D\uDE00""#).unwrap(),
            JsonValue::String("😀".to_string())
        );
    }

    #[test]
    fn json_rejects_malformed_deep_and_non_finite_values() {
        assert!(parse_json("true false").is_err());
        assert!(parse_json("[1,2,]").is_err());
        assert!(parse_json("01").is_err());
        assert!(parse_json(r#""\uD800""#).is_err());
        assert!(parse_json("\"\n\"").is_err());
        let deep = "[".repeat(MAX_JSON_DEPTH + 2) + &"]".repeat(MAX_JSON_DEPTH + 2);
        assert!(parse_json(&deep).is_err());
        assert!(to_json(&JsonValue::Number(f64::NAN)).is_err());
        assert!(to_json(&JsonValue::Number(f64::INFINITY)).is_err());
    }

    #[test]
    fn domain_json_codecs_validate_invariants() {
        let cfg = ArtConfig::new(0.8, 0.01, 0.5, 32, 99).unwrap();
        assert_eq!(config_from_json(&config_to_json(&cfg)).unwrap(), cfg);
        assert!(parse_json(r#""\u+041""#).is_err());
        let rounded = parse_json("[1.0000000000000001]").unwrap();
        assert!(rounded.as_binary_vec().is_err());
        let bad_cfg = parse_json(r#"{"vigilance": 1.5}"#).unwrap();
        assert!(config_from_json(&bad_cfg).is_err());

        let cat = Category::new_committed(3, vec![0.2, 0.8]).unwrap();
        assert_eq!(category_from_json(&category_to_json(&cat)).unwrap(), cat);
        let bad_cat = parse_json(r#"{"id": 0, "weight": [1.5]}"#).unwrap();
        assert!(category_from_json(&bad_cat).is_err());
    }
}
