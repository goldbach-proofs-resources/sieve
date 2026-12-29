#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

#[cfg(feature = "builtins-audit")]
pub use flk_builtins_audit as builtins_pin;
#[cfg(feature = "native-io")]
pub use flk_frontend::daemon;
#[cfg(feature = "native-io")]
pub use flk_frontend::io;
pub use flk_frontend::parse;
pub use flk_frontend::receipt;
pub use flk_frontend::snapshot;
pub use flk_ir::arena;
pub use flk_ir::types;
pub use flk_kernel as kernel;
