//! Error types for `lmql-core`.

use thiserror::Error;

/// Errors returned by LMQL parsing, constraint evaluation, and decoding.
#[derive(Debug, Error)]
pub enum LmqlError {
    /// Syntax or structural error in an LMQL query string.
    #[error("query parse error: {0}")]
    Parse(String),

    /// Invalid regular expression in a `REGEX(...)` constraint.
    #[error("invalid regex constraint: {0}")]
    Regex(#[from] regex::Error),

    /// No valid tokens remain after applying constraint masks.
    #[error("constraint unsatisfiable for variable `{variable}`: {reason}")]
    Unsatisfiable {
        /// Variable name being decoded.
        variable: String,
        /// Explanation of why no tokens are allowed.
        reason: String,
    },
}
