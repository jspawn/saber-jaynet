//! The Qwen4-35B-A3B tokenizer: byte-level BPE over `tiktoken.model`, no normalizer.
//!
//! Behaviour reproduced (QW4-WP5, gated id for id against the model's own tokenizer):
//!
//! * the vocabulary is `tiktoken.model`: one `base64(token bytes) rank` per line, ranks 0..N
//!   contiguous (N = 248,044); the rank IS the token id;
//! * the special ids are N..N+276: the names `tokenizer_config.json`'s `added_tokens_decoder`
//!   gives, and `<|reserved_token_ID|>` for the rest;
//! * text is split by the model's pre-tokenizer pattern (`PATTERN`; NOT Flash-Next's: letters
//!   absorb combining marks `\p{M}`), and each piece is one id when it is a whole vocabulary
//!   entry, else merged pairwise lowest rank first, leftmost on a tie;
//! * there is NO Unicode normalization (Flash-Next's `tokenizer.json` runs NFC; this does not);
//! * `encode_ordinary` never produces a special id (special-looking text is plain bytes: the chat
//!   encoder's data segments); `encode_with_specials` matches every special name first (its
//!   scaffolding segments, and the `/v1/completions` prompt path).

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use fancy_regex::Regex;

use crate::ModelError;

/// The pre-tokenizer pattern (`tokenizer_config.json` `pretokenize_regex`).
pub const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Special / reserved slots above the base vocabulary (config `vocab_size` = base + this).
pub const RESERVED_SPECIALS: u32 = 276;

/// The loaded vocabulary.
pub struct Qwen4Bpe {
    ranks: HashMap<Vec<u8>, u32>,
    /// id -> bytes (base tokens) or the special's name.
    decoder: Vec<Vec<u8>>,
    /// The first special id (= the base vocabulary size).
    first_special: u32,
    specials: HashMap<String, u32>,
    /// Ids the HF tokenizer drops under `skip_special_tokens` (`special: true` in the config).
    skip: Vec<bool>,
    pat: Regex,
}

impl std::fmt::Debug for Qwen4Bpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Bpe")
            .field("base", &self.first_special)
            .field("vocab", &self.decoder.len())
            .finish_non_exhaustive()
    }
}

impl Qwen4Bpe {
    /// Load `tiktoken.model` + `tokenizer_config.json` from a checkpoint directory.
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self, ModelError> {
        let dir = dir.as_ref();
        let vocab = std::fs::read_to_string(dir.join("tiktoken.model"))?;
        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        Self::from_parts(&vocab, &config)
    }

    /// Build from the vocabulary file's text and the parsed `tokenizer_config.json`.
    pub fn from_parts(vocab: &str, config: &serde_json::Value) -> Result<Self, ModelError> {
        Self::from_parts_with_pattern(vocab, config, PATTERN)
    }

    /// [`Self::from_parts`] with another pre-tokenizer pattern (the gate's control only).
    pub fn from_parts_with_pattern(
        vocab: &str,
        config: &serde_json::Value,
        pattern: &str,
    ) -> Result<Self, ModelError> {
        let err = |m: String| ModelError::Tokenizer(m);
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(250_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(250_000);
        for (n, line) in vocab.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let (b64, rank) = line
                .split_once(' ')
                .ok_or_else(|| err(format!("tiktoken.model line {}: no rank", n + 1)))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| err(format!("tiktoken.model line {}: {e}", n + 1)))?;
            let rank: u32 = rank
                .trim()
                .parse()
                .map_err(|e| err(format!("tiktoken.model line {}: {e}", n + 1)))?;
            if rank as usize != decoder.len() {
                return Err(err(format!(
                    "tiktoken.model line {}: rank {rank} is not contiguous (expected {})",
                    n + 1,
                    decoder.len()
                )));
            }
            decoder.push(bytes.clone());
            ranks.insert(bytes, rank);
        }
        let first_special = decoder.len() as u32;
        let named: HashMap<u32, (String, bool)> = config
            .get("added_tokens_decoder")
            .and_then(serde_json::Value::as_object)
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| {
                        let id: u32 = k.parse().ok()?;
                        let content = v.get("content")?.as_str()?.to_owned();
                        let special = v
                            .get("special")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false);
                        Some((id, (content, special)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let total = first_special + RESERVED_SPECIALS;
        let mut specials = HashMap::new();
        let mut skip = vec![false; total as usize];
        for id in first_special..total {
            let (name, special) = named
                .get(&id)
                .cloned()
                .unwrap_or_else(|| (format!("<|reserved_token_{id}|>"), false));
            skip[id as usize] = special;
            decoder.push(name.clone().into_bytes());
            specials.insert(name, id);
        }
        if specials.keys().any(|s| {
            !s.starts_with('<') || !s.ends_with('>') || s[1..s.len() - 1].contains(['<', '>'])
        }) {
            return Err(err(
                "a special token is not of the form <..> with no inner angle bracket".into(),
            ));
        }
        let pat = Regex::new(pattern).map_err(|e| err(format!("pattern: {e}")))?;
        Ok(Self {
            ranks,
            decoder,
            first_special,
            specials,
            skip,
            pat,
        })
    }

    /// Ids in the vocabulary (base + specials) -- the config's `vocab_size` (248,320).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// The first special id (the base vocabulary size).
    #[must_use]
    pub fn first_special(&self) -> u32 {
        self.first_special
    }

    /// A special token's id by name.
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials.get(name).copied()
    }

    /// Whether `skip_special_tokens` drops the id.
    #[must_use]
    pub fn is_skipped_special(&self, id: u32) -> bool {
        self.skip.get(id as usize).copied().unwrap_or(false)
    }

    /// Data text: special names are plain bytes, never control ids.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        self.encode_ordinary_into(text, &mut out)?;
        Ok(out)
    }

    /// Scaffolding text: every special name is its id, the text between is ordinary.
    pub fn encode_with_specials(&self, text: &str) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0usize, 0usize);
        while i < bytes.len() {
            if bytes[i] == b'<' {
                if let Some(j) = bytes[i + 1..].iter().position(|&b| b == b'>') {
                    let end = i + 1 + j + 1;
                    if let Some(&id) = self.specials.get(&text[i..end]) {
                        self.encode_ordinary_into(&text[start..i], &mut out)?;
                        out.push(id);
                        start = end;
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
        self.encode_ordinary_into(&text[start..], &mut out)?;
        Ok(out)
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), ModelError> {
        for m in self.pat.find_iter(text) {
            let m = m.map_err(|e| ModelError::Tokenizer(format!("pre-tokenizer: {e}")))?;
            let piece = m.as_str().as_bytes();
            if let Some(&id) = self.ranks.get(piece) {
                out.push(id);
            } else {
                self.merge_into(piece, out);
            }
        }
        Ok(())
    }

    /// Pairwise merge, lowest rank first, leftmost on a tie.
    fn merge_into(&self, piece: &[u8], out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let rank_of = |a: usize, b: usize| self.ranks.get(&piece[a..b]).copied().unwrap_or(NONE);
        // bounds[k] = start of part k; the last entry is piece.len()
        let mut bounds: Vec<usize> = (0..=piece.len()).collect();
        // pair[k] = rank of parts k and k+1 merged
        let mut pair: Vec<u32> = (0..piece.len().saturating_sub(1))
            .map(|k| rank_of(k, k + 2))
            .collect();
        loop {
            let mut best = (NONE, 0usize);
            for (k, &r) in pair.iter().enumerate() {
                if r < best.0 {
                    best = (r, k);
                }
            }
            if best.0 == NONE {
                break;
            }
            let k = best.1;
            bounds.remove(k + 1);
            pair.remove(k);
            if k < pair.len() {
                pair[k] = rank_of(bounds[k], bounds[k + 2]);
            }
            if k > 0 {
                pair[k - 1] = rank_of(bounds[k - 1], bounds[k + 1]);
            }
        }
        for w in bounds.windows(2) {
            let id = self
                .ranks
                .get(&piece[w[0]..w[1]])
                .copied()
                .expect("every single byte is a vocabulary entry");
            out.push(id);
        }
    }

    /// The raw bytes of ids (a special id is its name).
    #[must_use]
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(b) = self.decoder.get(id as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    /// Decode to text, invalid UTF-8 replaced (the model's `errors="replace"`).
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let bytes = if skip_special_tokens {
            let kept: Vec<u32> = ids
                .iter()
                .copied()
                .filter(|&i| !self.is_skipped_special(i))
                .collect();
            self.decode_bytes(&kept)
        } else {
            self.decode_bytes(ids)
        };
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Qwen4Bpe {
        // bytes 0..=255 as ranks 0..=255, then "ab" 256, "abc" 257, "bc" 258
        let mut v = String::new();
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        for b in 0u8..=255 {
            v.push_str(&format!("{} {}\n", b64(&[b]), b));
        }
        v.push_str(&format!("{} 256\n", b64(b"bc")));
        v.push_str(&format!("{} 257\n", b64(b"ab")));
        v.push_str(&format!("{} 258\n", b64(b"abc")));
        let cfg = serde_json::json!({"added_tokens_decoder": {
            "259": {"content": "<|im_start|>", "special": true},
            "260": {"content": "<think>", "special": true}
        }});
        Qwen4Bpe::from_parts(&v, &cfg).unwrap()
    }

    #[test]
    fn merges_lowest_rank_first() {
        let t = tiny();
        // "abc" is one vocabulary entry
        assert_eq!(t.encode_ordinary("abc").unwrap(), vec![258]);
        // "abcd": bc (256) merges before ab (257); then a + bc = "abc" (258): [abc, d]
        assert_eq!(t.encode_ordinary("abcd").unwrap(), vec![258, 100]);
        // "abd": ab (257) is the only pair: [ab, d]
        assert_eq!(t.encode_ordinary("abd").unwrap(), vec![257, 100]);
        assert_eq!(t.vocab_size(), 259 + RESERVED_SPECIALS as usize);
    }

    #[test]
    fn specials_only_where_allowed() {
        let t = tiny();
        let data = t.encode_ordinary("x<think>").unwrap();
        assert!(!data.contains(&260));
        let sp = t
            .encode_with_specials("x<think><|im_start|><|reserved_token_300|>")
            .unwrap();
        assert_eq!(&sp[1..], &[260, 259, 300]);
        assert_eq!(
            t.decode(&sp, false),
            "x<think><|im_start|><|reserved_token_300|>"
        );
        assert_eq!(t.decode(&sp, true), "x<|reserved_token_300|>");
    }
}
