//! `json.loads` / `json.dumps(ensure_ascii=False)` with Python's value model, for the text the
//! Qwen4 protocol round-trips (tool-call `arguments` strings, parameter values).
//!
//! `serde_json::Value` cannot carry what Python's loader produces: arbitrary-precision ints
//! (`123456789012345678901234`), `NaN` / `Infinity`, and serde's default float parser is not
//! correctly rounded (a 17-digit `random()` repr came back one ulp off -> a different `repr`; QW4-WP5
//! gate, 12 of 120 random conversations). This parser keeps ints as their digits, parses floats with
//! Rust's correctly rounded `str::parse`, and keeps dict keys in first-insertion order with the last
//! value (Python's `dict(pairs)`).

use serde_json::{Map, Number, Value};

use crate::template::pysem::py_float_repr;

/// A Python JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum PyJ {
    Null,
    Bool(bool),
    /// The digits, sign included, normalized as Python's `int` prints them.
    Int(String),
    Float(f64),
    Str(String),
    List(Vec<PyJ>),
    Dict(Vec<(String, PyJ)>),
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn lit(&mut self, t: &str) -> bool {
        if self.s[self.i..].starts_with(t.as_bytes()) {
            self.i += t.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self, depth: usize) -> Option<PyJ> {
        if depth > 900 {
            return None;
        }
        self.ws();
        let c = *self.s.get(self.i)?;
        match c {
            b'{' => {
                self.i += 1;
                let mut d: Vec<(String, PyJ)> = Vec::new();
                self.ws();
                if self.lit("}") {
                    return Some(PyJ::Dict(d));
                }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return None;
                    }
                    let k = self.string()?;
                    self.ws();
                    if !self.lit(":") {
                        return None;
                    }
                    let v = self.value(depth + 1)?;
                    match d.iter_mut().find(|(kk, _)| *kk == k) {
                        Some(slot) => slot.1 = v,
                        None => d.push((k, v)),
                    }
                    self.ws();
                    if self.lit(",") {
                        continue;
                    }
                    if self.lit("}") {
                        return Some(PyJ::Dict(d));
                    }
                    return None;
                }
            }
            b'[' => {
                self.i += 1;
                let mut l = Vec::new();
                self.ws();
                if self.lit("]") {
                    return Some(PyJ::List(l));
                }
                loop {
                    l.push(self.value(depth + 1)?);
                    self.ws();
                    if self.lit(",") {
                        continue;
                    }
                    if self.lit("]") {
                        return Some(PyJ::List(l));
                    }
                    return None;
                }
            }
            b'"' => self.string().map(PyJ::Str),
            b'n' if self.lit("null") => Some(PyJ::Null),
            b't' if self.lit("true") => Some(PyJ::Bool(true)),
            b'f' if self.lit("false") => Some(PyJ::Bool(false)),
            b'N' if self.lit("NaN") => Some(PyJ::Float(f64::NAN)),
            b'I' if self.lit("Infinity") => Some(PyJ::Float(f64::INFINITY)),
            b'-' if self.lit("-Infinity") => Some(PyJ::Float(f64::NEG_INFINITY)),
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }
    fn number(&mut self) -> Option<PyJ> {
        let start = self.i;
        let digits = |p: &mut Self| {
            let a = p.i;
            while p.i < p.s.len() && p.s[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i - a
        };
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        // int part: 0 | [1-9]\d*
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                digits(self);
            }
            _ => return None,
        }
        let int_end = self.i;
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.')
            && self.s.get(self.i + 1).is_some_and(u8::is_ascii_digit)
        {
            self.i += 1;
            digits(self);
            float = true;
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            let save = self.i;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                self.i = save;
            } else {
                float = true;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).ok()?;
        if float {
            return text.parse::<f64>().ok().map(PyJ::Float);
        }
        let _ = int_end;
        Some(PyJ::Int(if text == "-0" {
            "0".to_owned()
        } else {
            text.to_owned()
        }))
    }
    fn hex4(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
        let v = u32::from_str_radix(h, 16).ok()?;
        self.i += 4;
        Some(v)
    }
    fn string(&mut self) -> Option<String> {
        self.i += 1; // the opening quote
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len()
                && !matches!(self.s[self.i], b'"' | b'\\')
                && self.s[self.i] >= 0x20
            {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i]).ok()?);
            match *self.s.get(self.i)? {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.i += 1;
                    let e = *self.s.get(self.i)?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            let c = if (0xD800..0xDC00).contains(&u) && self.lit("\\u") {
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return None; // a lone surrogate: Python keeps it, Rust cannot
                                }
                                0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                u
                            };
                            out.push(char::from_u32(c)?);
                        }
                        _ => return None,
                    }
                }
                _ => return None, // a raw control character (strict)
            }
        }
    }
}

/// `json.loads(text)`; `None` where Python raises (and on a lone surrogate, which Rust cannot hold).
#[must_use]
pub fn loads(text: &str) -> Option<PyJ> {
    let mut p = P {
        s: text.as_bytes(),
        i: 0,
    };
    let v = p.value(0)?;
    p.ws();
    (p.i == p.s.len()).then_some(v)
}

/// `json.dumps(v, ensure_ascii=False)`.
#[must_use]
pub fn dumps(v: &PyJ) -> String {
    let mut out = String::new();
    write(&mut out, v);
    out
}

fn write(out: &mut String, v: &PyJ) {
    match v {
        PyJ::Null => out.push_str("null"),
        PyJ::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        PyJ::Int(d) => out.push_str(d),
        PyJ::Float(f) if f.is_nan() => out.push_str("NaN"),
        PyJ::Float(f) if f.is_infinite() => {
            out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" })
        }
        PyJ::Float(f) => out.push_str(&py_float_repr(*f)),
        PyJ::Str(s) => out.push_str(&crate::template::pysem::py_json_dumps(&Value::String(
            s.clone(),
        ))),
        PyJ::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(out, x);
            }
            out.push(']');
        }
        PyJ::Dict(d) => {
            out.push('{');
            for (i, (k, x)) in d.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(out, &PyJ::Str(k.clone()));
                out.push_str(": ");
                write(out, x);
            }
            out.push('}');
        }
    }
}

/// The nearest `serde_json::Value` (an int past 64 bits becomes its float, a non-finite float
/// `null`) -- for API fields only; the exact text is [`dumps`].
#[must_use]
pub fn to_value(v: &PyJ) -> Value {
    match v {
        PyJ::Null => Value::Null,
        PyJ::Bool(b) => Value::Bool(*b),
        PyJ::Int(d) => d
            .parse::<i64>()
            .map(Value::from)
            .or_else(|_| d.parse::<u64>().map(Value::from))
            .unwrap_or_else(|_| {
                d.parse::<f64>()
                    .ok()
                    .and_then(Number::from_f64)
                    .map_or(Value::Null, Value::Number)
            }),
        PyJ::Float(f) => Number::from_f64(*f).map_or(Value::Null, Value::Number),
        PyJ::Str(s) => Value::String(s.clone()),
        PyJ::List(l) => Value::Array(l.iter().map(to_value).collect()),
        PyJ::Dict(d) => Value::Object(
            d.iter()
                .map(|(k, x)| (k.clone(), to_value(x)))
                .collect::<Map<_, _>>(),
        ),
    }
}

/// From a request's `serde_json::Value` (already parsed by the HTTP layer).
#[must_use]
pub fn from_value(v: &Value) -> PyJ {
    match v {
        Value::Null => PyJ::Null,
        Value::Bool(b) => PyJ::Bool(*b),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => PyJ::Int(i.to_string()),
            (None, Some(u)) => PyJ::Int(u.to_string()),
            _ => PyJ::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(s) => PyJ::Str(s.clone()),
        Value::Array(a) => PyJ::List(a.iter().map(from_value).collect()),
        Value::Object(o) => PyJ::Dict(o.iter().map(|(k, x)| (k.clone(), from_value(x))).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_values_round_trip() {
        for (src, want) in [
            (
                r#"{"n": 123456789012345678901234}"#,
                r#"{"n": 123456789012345678901234}"#,
            ),
            (
                r#"{"x": NaN, "y": -Infinity}"#,
                r#"{"x": NaN, "y": -Infinity}"#,
            ),
            (
                r#" [1.0, 1e5, -0, 0.8444218515250481, 1e-05] "#,
                "[1.0, 100000.0, 0, 0.8444218515250481, 1e-05]",
            ),
            (r#"{"a": 1, "b": 2, "a": 3}"#, r#"{"a": 3, "b": 2}"#),
            (r#""😀é\n""#, "\"\u{1F600}\u{e9}\\n\""),
        ] {
            assert_eq!(dumps(&loads(src).unwrap()), want, "{src}");
        }
        for bad in ["{not json", "01", "[1,]", "\"a\u{1}\"", "1 2", ""] {
            assert!(loads(bad).is_none(), "{bad:?}");
        }
    }
}
