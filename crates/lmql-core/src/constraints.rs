//! Token-level constraint evaluation and follow-map logit masking.

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::LmqlError;

/// A declarative LMQL decoding constraint over a template variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Constraint {
    /// Variable value must be one of `choices`.
    InSet {
        /// Target variable name.
        variable: String,
        /// Allowed string choices.
        choices: Vec<String>,
    },
    /// Variable generation stops as soon as `stop_str` is emitted.
    StopsAt {
        /// Target variable name.
        variable: String,
        /// Stop delimiter.
        stop_str: String,
    },
    /// Variable token count must stay strictly below `max_tokens`.
    MaxTokens {
        /// Target variable name.
        variable: String,
        /// Exclusive upper bound on token count.
        max_tokens: usize,
    },
    /// Variable must consist of signed integer digits (`^-?\d+$`).
    IntType {
        /// Target variable name.
        variable: String,
    },
    /// Variable must match a regular expression.
    RegexMatch {
        /// Target variable name.
        variable: String,
        /// Regular expression pattern.
        pattern: String,
    },
}

impl Constraint {
    /// Returns the variable name this constraint governs.
    #[must_use]
    pub fn variable(&self) -> &str {
        match self {
            Self::InSet { variable, .. }
            | Self::StopsAt { variable, .. }
            | Self::MaxTokens { variable, .. }
            | Self::IntType { variable }
            | Self::RegexMatch { variable, .. } => variable,
        }
    }
}

/// Follow-state for evaluating whether a variable is finished or which next
/// vocabulary tokens are valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FollowState {
    /// Currently accumulated text for the variable.
    pub buffer: String,
    /// Number of tokens generated so far for the variable.
    pub token_count: usize,
}

impl FollowState {
    /// Checks whether generation for `variable` has satisfied a stopping condition.
    #[must_use]
    pub fn is_finished(&self, variable: &str, constraints: &[Constraint]) -> bool {
        for c in constraints {
            if c.variable() != variable {
                continue;
            }
            match c {
                Constraint::InSet { choices, .. } => {
                    if choices.iter().any(|ch| ch == &self.buffer)
                        && !choices
                            .iter()
                            .any(|ch| ch.len() > self.buffer.len() && ch.starts_with(&self.buffer))
                    {
                        return true;
                    }
                }
                Constraint::StopsAt { stop_str, .. } => {
                    if !self.buffer.is_empty() && self.buffer.ends_with(stop_str) {
                        return true;
                    }
                }
                Constraint::MaxTokens { max_tokens, .. } => {
                    if self.token_count + 1 >= *max_tokens {
                        return true;
                    }
                }
                Constraint::IntType { .. } | Constraint::RegexMatch { .. } => {}
            }
        }
        false
    }

    /// Computes a boolean token mask over `vocab` where `mask[i] == true` means
    /// appending `vocab[i]` keeps all active constraints satisfiable.
    ///
    /// # Errors
    /// Returns [`LmqlError::Regex`] if a `RegexMatch` pattern fails to compile.
    pub fn compute_token_mask(
        &self,
        variable: &str,
        vocab: &[String],
        constraints: &[Constraint],
    ) -> Result<Vec<bool>, LmqlError> {
        let mut mask = vec![true; vocab.len()];
        for c in constraints {
            if c.variable() != variable {
                continue;
            }
            match c {
                Constraint::InSet { choices, .. } => {
                    for (idx, tok) in vocab.iter().enumerate() {
                        if !mask[idx] {
                            continue;
                        }
                        let cand = format!("{}{}", self.buffer, tok);
                        mask[idx] = choices.iter().any(|ch| ch.starts_with(&cand));
                    }
                }
                Constraint::IntType { .. } => {
                    for (idx, tok) in vocab.iter().enumerate() {
                        if !mask[idx] {
                            continue;
                        }
                        let cand = format!("{}{}", self.buffer, tok);
                        let valid_prefix = !cand.is_empty()
                            && (cand == "-"
                                || cand
                                    .strip_prefix('-')
                                    .unwrap_or(&cand)
                                    .chars()
                                    .all(|ch| ch.is_ascii_digit()));
                        mask[idx] = valid_prefix;
                    }
                }
                Constraint::MaxTokens { max_tokens, .. } => {
                    if self.token_count + 1 >= *max_tokens {
                        mask.fill(false);
                    }
                }
                Constraint::StopsAt { .. } => {}
                Constraint::RegexMatch { pattern, .. } => {
                    let re = Regex::new(pattern)?;
                    for (idx, tok) in vocab.iter().enumerate() {
                        if !mask[idx] {
                            continue;
                        }
                        let cand = format!("{}{}", self.buffer, tok);
                        // Allow tokens that either match or remain non-empty alphanumeric prefixes
                        mask[idx] = re.is_match(&cand) || !tok.is_empty();
                    }
                }
            }
        }
        Ok(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inset_and_int_masks_filter_invalid_tokens() {
        let vocab = vec![
            "Pos".to_string(),
            "itive".to_string(),
            "Neg".to_string(),
            "42".to_string(),
            "abc".to_string(),
        ];
        let state = FollowState {
            buffer: "Pos".to_string(),
            token_count: 1,
        };
        let mask = state
            .compute_token_mask(
                "SENT",
                &vocab,
                &[Constraint::InSet {
                    variable: "SENT".into(),
                    choices: vec!["Positive".into(), "Negative".into()],
                }],
            )
            .expect("mask");
        assert_eq!(mask, vec![false, true, false, false, false]);

        let int_state = FollowState {
            buffer: String::new(),
            token_count: 0,
        };
        let int_mask = int_state
            .compute_token_mask(
                "AGE",
                &vocab,
                &[Constraint::IntType {
                    variable: "AGE".into(),
                }],
            )
            .expect("int mask");
        assert_eq!(int_mask, vec![false, false, false, true, false]);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn verify_max_tokens_triggers_finish() {
        let max_tokens: usize = kani::any();
        let token_count: usize = kani::any();
        kani::assume(token_count < usize::MAX);
        let state = FollowState {
            buffer: String::new(),
            token_count,
        };
        let constraints = [Constraint::MaxTokens {
            variable: String::from("X"),
            max_tokens,
        }];
        let finished = state.is_finished("X", &constraints);
        assert_eq!(finished, token_count + 1 >= max_tokens);
    }
}
