//! LMQL query language parser (`decoder`, prompt segments, `from`, `where`).

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::constraints::Constraint;
use crate::LmqlError;

/// Decoding strategy specified at the top of an LMQL query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DecoderStrategy {
    /// Greedy decoding (`argmax`).
    Argmax,
    /// Stochastic sampling (`sample(temperature=...)`).
    Sample {
        /// Sampling temperature.
        temperature: f32,
    },
    /// Beam search (`beam(n=...)`).
    Beam {
        /// Beam width.
        width: usize,
    },
}

/// A segment of an LMQL prompt template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptSegment {
    /// Literal prompt text sent to the model.
    Literal(String),
    /// Constrained template variable `[NAME]`.
    Variable(String),
}

/// Parsed LMQL query program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmplQuery {
    /// Decoding algorithm.
    pub decoder: DecoderStrategy,
    /// Ordered prompt literals and `[VAR]` holes.
    pub segments: Vec<PromptSegment>,
    /// Target model identifier from `from "..."`.
    pub model: String,
    /// Parsed `where` constraint ASTs.
    pub constraints: Vec<Constraint>,
}

/// Parses an LMQL query string into an [`LmplQuery`].
///
/// Supports:
/// - `argmax` / `sample(temperature=0.7)` / `beam(n=2)`
/// - Quoted prompt strings with `[VAR]` placeholders
/// - `from "model"`
/// - `where` clauses: `VAR in ["A", "B"]`, `STOPS_AT(VAR, ".")`,
///   `len(TOKENS(VAR)) < N`, `INT(VAR)`, `REGEX(VAR, "...")`, joined by `and`.
///
/// # Errors
/// Returns [`LmqlError::Parse`] if the query structure is invalid.
pub fn parse_query(input: &str) -> Result<LmplQuery, LmqlError> {
    let mut decoder = DecoderStrategy::Argmax;
    let mut prompt_lines = Vec::new();
    let mut model = String::from("default");
    let mut where_clauses = Vec::new();
    let mut in_where = false;

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "argmax" {
            decoder = DecoderStrategy::Argmax;
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("sample(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let temp = rest
                .split('=')
                .nth(1)
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.8);
            decoder = DecoderStrategy::Sample { temperature: temp };
            continue;
        }
        if let Some(rest) = line.strip_prefix("beam(").and_then(|s| s.strip_suffix(')')) {
            let width = rest
                .split('=')
                .nth(1)
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(2);
            decoder = DecoderStrategy::Beam { width };
            continue;
        }
        if let Some(rest) = line.strip_prefix("from ") {
            model = rest.trim().trim_matches('"').trim_matches('\'').to_string();
            in_where = false;
            continue;
        }
        if let Some(rest) = line.strip_prefix("where") {
            in_where = true;
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                where_clauses.push(trimmed.to_string());
            }
            continue;
        }
        if in_where {
            where_clauses.push(line.to_string());
        } else {
            let unquoted = line.trim_matches('"').trim_matches('\'');
            prompt_lines.push(unquoted.to_string());
        }
    }

    let full_prompt = prompt_lines.join("\n");
    if full_prompt.is_empty() {
        return Err(LmqlError::Parse("query contains no prompt text".into()));
    }
    let segments = parse_prompt_segments(&full_prompt)?;
    let constraints = parse_where_block(&where_clauses.join(" "))?;

    Ok(LmplQuery {
        decoder,
        segments,
        model,
        constraints,
    })
}

fn parse_prompt_segments(prompt: &str) -> Result<Vec<PromptSegment>, LmqlError> {
    let var_re = Regex::new(r"\[([A-Za-z_][A-Za-z0-9_]*)\]")?;
    let mut segments = Vec::new();
    let mut last_end = 0;
    for cap in var_re.captures_iter(prompt) {
        let m = cap.get(0).expect("group 0");
        if m.start() > last_end {
            segments.push(PromptSegment::Literal(
                prompt[last_end..m.start()].to_string(),
            ));
        }
        segments.push(PromptSegment::Variable(cap[1].to_string()));
        last_end = m.end();
    }
    if last_end < prompt.len() {
        segments.push(PromptSegment::Literal(prompt[last_end..].to_string()));
    }
    Ok(segments)
}

fn parse_where_block(where_str: &str) -> Result<Vec<Constraint>, LmqlError> {
    if where_str.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut constraints = Vec::new();
    for raw_part in where_str.split(" and ") {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some(c) = try_parse_single_constraint(part)? {
            constraints.push(c);
        } else {
            return Err(LmqlError::Parse(format!(
                "unsupported where constraint: `{part}`"
            )));
        }
    }
    Ok(constraints)
}

fn try_parse_single_constraint(part: &str) -> Result<Option<Constraint>, LmqlError> {
    // VAR in ["A", "B"]
    let in_re = Regex::new(r#"^([A-Za-z_][A-Za-z0-9_]*)\s+in\s+\[(.*)\]$"#)?;
    if let Some(cap) = in_re.captures(part) {
        let var = cap[1].to_string();
        let choices = cap[2]
            .split(',')
            .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        return Ok(Some(Constraint::InSet {
            variable: var,
            choices,
        }));
    }

    // STOPS_AT(VAR, ".")
    let stops_re =
        Regex::new(r#"^STOPS_AT\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*["'](.*?)["']\s*\)$"#)?;
    if let Some(cap) = stops_re.captures(part) {
        return Ok(Some(Constraint::StopsAt {
            variable: cap[1].to_string(),
            stop_str: cap[2].to_string(),
        }));
    }

    // len(TOKENS(VAR)) < N
    let len_re =
        Regex::new(r#"^len\(\s*TOKENS\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\)\s*<\s*(\d+)$"#)?;
    if let Some(cap) = len_re.captures(part) {
        let max_tokens = cap[2]
            .parse::<usize>()
            .map_err(|e| LmqlError::Parse(e.to_string()))?;
        return Ok(Some(Constraint::MaxTokens {
            variable: cap[1].to_string(),
            max_tokens,
        }));
    }

    // INT(VAR)
    let int_re = Regex::new(r#"^INT\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$"#)?;
    if let Some(cap) = int_re.captures(part) {
        return Ok(Some(Constraint::IntType {
            variable: cap[1].to_string(),
        }));
    }

    // REGEX(VAR, "pattern")
    let regex_re = Regex::new(r#"^REGEX\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*["'](.*?)["']\s*\)$"#)?;
    if let Some(cap) = regex_re.captures(part) {
        let pattern = cap[2].to_string();
        let _ = Regex::new(&pattern)?;
        return Ok(Some(Constraint::RegexMatch {
            variable: cap[1].to_string(),
            pattern,
        }));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lmql_query_with_multiple_constraints() {
        let src = r#"
argmax
"Q: What is 2+2? A: [ANSWER] Sentiment: [SENTIMENT]"
from "openai/gpt-4o"
where INT(ANSWER) and len(TOKENS(ANSWER)) < 4 and SENTIMENT in ["Positive", "Neutral"]
"#;
        let q = parse_query(src).expect("valid query");
        assert_eq!(q.decoder, DecoderStrategy::Argmax);
        assert_eq!(q.model, "openai/gpt-4o");
        assert_eq!(q.constraints.len(), 3);
        assert!(matches!(q.segments[1], PromptSegment::Variable(ref v) if v == "ANSWER"));
    }
}
