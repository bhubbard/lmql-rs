//! Pure-Rust port of ETH Zurich SRI Lab's LMQL (Language Model Query Language).
//!
//! Provides:
//! - [`parser`]: Parses LMQL query programs (`argmax`/`sample`/`beam`, prompt
//!   segments with `[VAR]` holes, `from "model"`, and `where` constraint clauses).
//! - [`constraints`]: Evaluates token-level logit masks (`InSet`, `StopsAt`,
//!   `MaxTokens`, `IntType`, `RegexMatch`, `And`, `Or`) against a vocabulary.
//! - [`decoder`]: Executes constrained decoding step-by-step over any [`TokenModel`].

pub mod constraints;
pub mod decoder;
pub mod error;
pub mod parser;

pub use constraints::{Constraint, FollowState};
pub use decoder::{execute_query, LmplResult, MockTokenModel, TokenModel};
pub use error::LmqlError;
pub use parser::{parse_query, DecoderStrategy, LmplQuery, PromptSegment};
