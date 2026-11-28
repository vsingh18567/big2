//! Evaluate one bot seat against three copies of an opponent.
//! Usage: eval --bot SPEC --opp SPEC[,SPEC...] [--deals N --seed S --threads T --python-schedule 0,3,1,...]

use big2_bot::agent::ModelCache;
use big2_bot::args::Args;
use big2_bot::eval::{EvalConfig, evaluate};

fn main() {
    let a = Args::parse();
    let bot = a.str("bot", "smart");
    let opps = a.str("opp", "random,greedy,smart");
    let schedule = if a.has("python-schedule") {
        Some(a.str("python-schedule", "").split(',').map(|s| s.parse().unwrap()).collect())
    } else {
        None
    };
    let cfg = EvalConfig {
        deals: a.get("deals", 1000),
        seed: a.get("seed", 12345),
        threads: a.get("threads", 14),
        python_schedule: schedule,
    };
    let cache = ModelCache::default();
    for opp in opps.split(',') {
        let t0 = std::time::Instant::now();
        let r = evaluate(&bot, opp, &cfg, &cache);
        let mut j = r.json(&bot, opp);
        j.pop();
        println!("{j}, \"seconds\": {:.1}}}", t0.elapsed().as_secs_f64());
    }
}
