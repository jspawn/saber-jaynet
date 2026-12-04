//! Qwen4 MoE (`model_type qwen4_moe`, e.g. `Qwen/Qwen4-35B-A3B`) configuration, TP2/EP2 pack
//! planning, and DFlash2 drafter specification.

pub mod config;
pub mod dflash;
pub mod pack_plan;

pub use config::{
    AttentionConfig, GdnConfig, HcConfig, LayerKind, MoeConfig, MtpConfig, QsaConfig,
    Qwen4MoeConfig, RopeConfig, VisionConfig,
};
pub use dflash::Qwen4Dflash2Config;
