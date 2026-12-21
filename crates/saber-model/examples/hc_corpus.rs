//! Prepare matching Qwen4 token prefixes and teacher-forced continuations.
use saber_model::qwen4chat::Qwen4Bpe;
use std::{env, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let bpe = Qwen4Bpe::from_model_dir(args.next().ok_or("missing pack")?)?;
    let corpus = args.next().ok_or("missing corpus")?;
    let out = args.next().ok_or("missing output directory")?;
    for (kind, name) in [("wiki", "wikitext2_test.txt"), ("code", "code_test.txt")] {
        let text = fs::read_to_string(corpus.join(name))?;
        let tokens = bpe.encode_ordinary(&text)?;
        let case = |label: String, end: usize, context: usize| -> std::io::Result<()> {
            let dir = out.join("inputs").join(&label);
            fs::create_dir_all(&dir)?;
            // The first forced ID completes the prefix. The following 256 are scored.
            let prompt = &tokens[end - context..end - 1];
            let continuation = &tokens[end - 1..end + 256];
            let meta = serde_json::json!({"token_ids": prompt, "offset": end});
            fs::write(dir.join("meta.json"), serde_json::to_vec(&meta)?)?;
            for mode in ["bf16", "hc8"] {
                let mode = out.join(mode);
                fs::create_dir_all(&mode)?;
                fs::write(
                    mode.join(format!("{label}.json")),
                    serde_json::to_vec(continuation)?,
                )?;
            }
            Ok(())
        };
        if tokens.len() < 65536 + 256 {
            return Err(format!("{name} too short").into());
        }
        for i in 0..8 {
            let end = 65536 + i * ((tokens.len() - 65536 - 256) / 8);
            case(format!("{kind}-0512-{i}"), end, 512)?;
        }
        for context in [8192, 32768, 65536] {
            case(format!("{kind}-{context}-0"), 65536, context)?;
        }
    }
    Ok(())
}
