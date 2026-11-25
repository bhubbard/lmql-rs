//! Constrained LMQL query execution engine.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::constraints::FollowState;
use crate::parser::{DecoderStrategy, LmplQuery, PromptSegment};
use crate::LmqlError;

/// Abstract token-level language model interface for constrained decoding.
pub trait TokenModel {
    /// Returns the model's token vocabulary (index `i` corresponds to `logits[i]`).
    fn vocab(&self) -> &[String];

    /// Computes next-token logits given the current prompt prefix.
    ///
    /// # Errors
    /// Returns [`LmqlError`] if inference fails.
    fn next_token_logits(&self, prompt: &str) -> Result<Vec<f32>, LmqlError>;
}

/// Deterministic mock [`TokenModel`] for testing constraint-guided decoding.
#[derive(Debug, Clone)]
pub struct MockTokenModel {
    vocab: Vec<String>,
    preferred_order: Vec<usize>,
}

impl MockTokenModel {
    /// Creates a [`MockTokenModel`] with `vocab` and a default logit preference
    /// ordering (highest logit at `preferred_order[0]`).
    #[must_use]
    pub fn new(vocab: Vec<String>, preferred_order: Vec<usize>) -> Self {
        Self {
            vocab,
            preferred_order,
        }
    }
}

impl TokenModel for MockTokenModel {
    fn vocab(&self) -> &[String] {
        &self.vocab
    }

    fn next_token_logits(&self, _prompt: &str) -> Result<Vec<f32>, LmqlError> {
        let mut logits = vec![-10.0f32; self.vocab.len()];
        for (rank, &tok_idx) in self.preferred_order.iter().enumerate() {
            if tok_idx < logits.len() {
                logits[tok_idx] = 10.0 - (rank as f32);
            }
        }
        Ok(logits)
    }
}

/// Result of executing an [`LmplQuery`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LmplResult {
    /// Final rendered prompt + generated text.
    pub prompt: String,
    /// Bound variable values keyed by variable name.
    pub variables: HashMap<String, String>,
}

/// Executes an [`LmplQuery`] against `model`, enforcing token-level logit masks
/// from `where` constraints at every decoding step.
///
/// # Errors
/// Returns [`LmqlError::Unsatisfiable`] if constraints mask out all tokens
/// before a variable finishes.
pub fn execute_query(
    query: &LmplQuery,
    model: &dyn TokenModel,
    max_steps_per_var: usize,
) -> Result<LmplResult, LmqlError> {
    let vocab = model.vocab();
    let mut prompt = String::new();
    let mut variables = HashMap::new();

    for segment in &query.segments {
        match segment {
            PromptSegment::Literal(lit) => prompt.push_str(lit),
            PromptSegment::Variable(var) => {
                let mut state = FollowState {
                    buffer: String::new(),
                    token_count: 0,
                };
                for _ in 0..max_steps_per_var {
                    if state.is_finished(var, &query.constraints) {
                        break;
                    }
                    let mask = state.compute_token_mask(var, vocab, &query.constraints)?;
                    if !mask.iter().any(|&allowed| allowed) {
                        if !state.buffer.is_empty() {
                            break;
                        }
                        return Err(LmqlError::Unsatisfiable {
                            variable: var.clone(),
                            reason: "no vocabulary tokens satisfy active constraints".into(),
                        });
                    }
                    let full_ctx = format!("{prompt}{}", state.buffer);
                    let logits = model.next_token_logits(&full_ctx)?;
                    let chosen_idx = select_masked_token(&logits, &mask, &query.decoder)
                        .ok_or_else(|| LmqlError::Unsatisfiable {
                            variable: var.clone(),
                            reason: "empty logit selection".into(),
                        })?;
                    state.buffer.push_str(&vocab[chosen_idx]);
                    state.token_count += 1;
                    if state.is_finished(var, &query.constraints) {
                        break;
                    }
                }
                prompt.push_str(&state.buffer);
                variables.insert(var.clone(), state.buffer);
            }
        }
    }

    Ok(LmplResult { prompt, variables })
}

fn select_masked_token(logits: &[f32], mask: &[bool], _decoder: &DecoderStrategy) -> Option<usize> {
    logits
        .iter()
        .zip(mask.iter())
        .enumerate()
        .filter(|(_, (_, &allowed))| allowed)
        .max_by(|a, b| {
            a.1 .0
                .partial_cmp(b.1 .0)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_query;

    #[test]
    fn constrained_decoding_overrides_unconstrained_top_logit() {
        let query = parse_query(
            r#"
argmax
"Classification: [LABEL]."
from "mock"
where LABEL in ["Positive", "Negative"]
"#,
        )
        .expect("valid query");

        // Token 0 ("Wrong") has highest unconstrained logit, but is masked out!
        let vocab = vec![
            "Wrong".to_string(),
            "Pos".to_string(),
            "itive".to_string(),
            "Negative".to_string(),
        ];
        let model = MockTokenModel::new(vocab, vec![0, 1, 2, 3]);
        let res = execute_query(&query, &model, 8).expect("constrained execution succeeds");
        assert_eq!(
            res.variables.get("LABEL").map(String::as_str),
            Some("Positive")
        );
        assert_eq!(res.prompt, "Classification: Positive.");
    }
}
