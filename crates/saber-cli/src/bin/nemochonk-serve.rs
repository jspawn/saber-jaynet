#[path = "../nemochonk/mod.rs"]
mod nemochonk;

use std::path::PathBuf;

use nemochonk::exec::{ExecArgs, Mode};

fn main() -> anyhow::Result<()> {
    let mut args = ExecArgs {
        model_dir: PathBuf::from("/srv/models/saber-models/models/nemochonk-nano-95b-fitq"),
        dflash2_dir: None,
        prebuilt: PathBuf::from("prebuilt/gfx1201"),
        hip_lib: "/opt/rocm/lib/libamdhip64.so.7".to_owned(),
        devices: vec![0, 1],
        max_ctx: 131_072,
        max_chunk: 64,
        mode: Mode::Serve {
            host: "127.0.0.1".to_owned(),
            port: 8090,
            served_name: "NemoChonk-Nano-95B-A7B-Preview".to_owned(),
        },
    };

    let mut prompt_text: Option<String> = None;
    let mut decode_tokens: usize = 64;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 8090;
    let mut served_name = "NemoChonk-Nano-95B-A7B-Preview".to_owned();

    let mut cli = std::env::args().skip(1);
    while let Some(arg) = cli.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "Usage: nemochonk-serve --model DIR [--dflash2 DIR] [--prebuilt DIR] \
                     [--hip-lib PATH] [--devices 0,1] [--max-ctx 131072] [--max-chunk 64] \
                     [--host 127.0.0.1] [--port 8090] [--served-name NAME] \
                     [--prompt TEXT --decode N]"
                );
                return Ok(());
            }
            "--model" | "--pack" | "--checkpoint" => {
                args.model_dir = cli.next().expect("--model needs a value").into();
            }
            "--dflash2" | "--draft-pack" | "--fn-draft-pack" => {
                args.dflash2_dir = Some(cli.next().expect("--dflash2 needs a value").into());
            }
            "--prebuilt" => {
                args.prebuilt = cli.next().expect("--prebuilt needs a value").into();
            }
            "--hip-lib" => {
                args.hip_lib = cli.next().expect("--hip-lib needs a value");
            }
            "--devices" => {
                let s = cli.next().expect("--devices needs a value");
                args.devices = s
                    .split(',')
                    .map(|p| p.trim().parse::<i32>())
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--max-ctx" => {
                args.max_ctx = cli.next().expect("--max-ctx needs a value").parse()?;
            }
            "--max-chunk" => {
                args.max_chunk = cli.next().expect("--max-chunk needs a value").parse()?;
            }
            "--host" => {
                host = cli.next().expect("--host needs a value");
            }
            "--port" => {
                port = cli.next().expect("--port needs a value").parse()?;
            }
            "--served-name" => {
                served_name = cli.next().expect("--served-name needs a value");
            }
            "--prompt" => {
                prompt_text = Some(cli.next().expect("--prompt needs a value"));
            }
            "--decode" => {
                decode_tokens = cli.next().expect("--decode needs a value").parse()?;
            }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }

    args.mode = if let Some(prompt) = prompt_text {
        Mode::OneShot {
            prompt,
            decode: decode_tokens,
        }
    } else {
        Mode::Serve {
            host,
            port,
            served_name,
        }
    };

    nemochonk::exec::run(&args)
}
