//! Release benchmark for `lmql-core` query parsing, token masking, and constrained decoding.

use std::hint::black_box;
use std::time::Instant;

use lmql_core::{execute_query, parse_query, FollowState, MockTokenModel};

fn bench<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{name}: median={:.4} ms (min={:.4} ms)",
        times[times.len() / 2],
        times[0]
    );
}

fn main() {
    let src = r#"
argmax
"Classification: [LABEL] | Score: [SCORE]"
from "mock"
where LABEL in ["Positive", "Negative", "Neutral"] and INT(SCORE) and len(TOKENS(SCORE)) < 2
"#;
    bench("parse_query(100x)", 3, 15, || {
        for _ in 0..100 {
            let _ = black_box(parse_query(black_box(src)));
        }
    });

    let query = parse_query(src).expect("query");
    let vocab: Vec<String> = (0..1000)
        .map(|i| match i {
            0 => "Invalid".to_string(),
            1 => "Positive".to_string(),
            2 => "95".to_string(),
            _ => format!("tok_{i}"),
        })
        .collect();
    let state = FollowState {
        buffer: "Pos".into(),
        token_count: 1,
    };
    bench("compute_token_mask(1000-vocab, 100x)", 3, 15, || {
        for _ in 0..100 {
            let _ = black_box(state.compute_token_mask("LABEL", &vocab, &query.constraints));
        }
    });

    let model = MockTokenModel::new(vocab, vec![0, 1, 2]);
    bench("execute_query(100x)", 3, 15, || {
        for _ in 0..100 {
            let _ = black_box(execute_query(&query, &model, 8));
        }
    });
}
