# lmql-rs

Pure-Rust port of [eth-sri/lmql](https://github.com/eth-sri/lmql) — constraint-guided LLM query language, follow-map token-mask evaluator, and constrained decoder.

Zero Python runtime required.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `lmql-core` | LMQL parser (`argmax`/`sample`/`beam`, `[VAR]` holes, `where` clauses), token-level logit mask evaluator (`InSet`, `StopsAt`, `MaxTokens`, `IntType`, `RegexMatch`), and `execute_query` constrained decoder |
| `lmql-cli` | `lmql` CLI (`parse`, `demo`) |

## Quickstart

```bash
cargo test --workspace
cargo run -p lmql-cli -- demo
```
