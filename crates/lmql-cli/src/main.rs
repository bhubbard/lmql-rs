//! CLI for parsing, validating, and running constrained LMQL queries.

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lmql_core::{execute_query, parse_query, MockTokenModel};

#[derive(Parser)]
#[command(
    name = "lmql",
    about = "Pure-Rust LMQL constraint-guided LLM query CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Parse and print the AST of an `.lmql` query file.
    Parse {
        #[arg(long)]
        file: PathBuf,
    },
    /// Run an offline constrained-decoding demonstration.
    Demo,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Parse { file } => {
            let src =
                fs::read_to_string(&file).with_context(|| format!("reading {}", file.display()))?;
            let query = parse_query(&src)?;
            println!("{}", serde_json::to_string_pretty(&query)?);
        }
        Commands::Demo => {
            let query = parse_query(
                r#"
argmax
"Sentiment: [LABEL] | Score: [SCORE]"
from "mock"
where LABEL in ["Positive", "Negative"] and INT(SCORE) and len(TOKENS(SCORE)) < 2
"#,
            )?;
            let vocab = vec![
                "Invalid".to_string(),
                "Positive".to_string(),
                "95".to_string(),
                "Negative".to_string(),
            ];
            let model = MockTokenModel::new(vocab, vec![0, 1, 2, 3]);
            let res = execute_query(&query, &model, 8)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
    }
    Ok(())
}
