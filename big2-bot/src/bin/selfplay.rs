//! Generate PPO training data with the current network.
//! Usage: selfplay --weights W --out DIR --games N [--threads T --seed S --temp 1.0
//!        --gamma 1 --lam 0.95 --loss-card-weight 0.5 --pool "self:0.8,smart:0.1,greedy:0.1"]

use std::sync::Arc;

use big2_bot::agent::ModelCache;
use big2_bot::args::Args;
use big2_bot::features::action_dim;
use big2_bot::nn::Model;
use big2_bot::npy::write_npy;
use big2_bot::selfplay::{SelfPlayConfig, run_selfplay};

fn main() {
    let a = Args::parse();
    let weights = a.str("weights", "");
    let out = a.str("out", "");
    assert!(!weights.is_empty() && !out.is_empty(), "--weights and --out required");
    let pool: Vec<(String, f32)> = a
        .str("pool", "self:1")
        .split(',')
        .map(|item| {
            let (name, w) = item.rsplit_once('@').map(|(n, w)| (n, w)).unwrap_or_else(|| {
                // name:weight, where name may itself contain ':' (e.g. net:path)
                let (n, w) = item.rsplit_once(':').unwrap();
                (n, w)
            });
            (name.to_string(), w.parse::<f32>().unwrap())
        })
        .collect();
    let cfg = SelfPlayConfig {
        games: a.get("games", 2000),
        threads: a.get("threads", 14),
        seed: a.get("seed", 1),
        temp: a.get("temp", 1.0),
        gamma: a.get("gamma", 1.0),
        lam: a.get("lam", 0.95),
        loss_card_weight: a.get("loss-card-weight", 0.5),
        pool,
        learner_seats_vs_pool: a.get("learner-seats", 1),
    };
    let t0 = std::time::Instant::now();
    let model = Arc::new(Model::load(&weights));
    let sd = model.input_dim();
    let mut cache = ModelCache::default();
    for (s, _) in &cfg.pool {
        if let Some(p) = s.strip_prefix("net:") {
            cache.get(p.split(':').next().unwrap());
        }
    }
    let tr = run_selfplay(model, &cache, &cfg);
    let n = tr.chosen.len();
    let m = tr.cand_count.iter().map(|&c| c as usize).sum::<usize>();
    std::fs::create_dir_all(&out).unwrap();
    let p = |f: &str| format!("{out}/{f}");
    write_npy(p("states.npy"), &tr.states, &[n, sd]).unwrap();
    write_npy(p("cands.npy"), &tr.cands, &[m, action_dim()]).unwrap();
    write_npy(p("cand_start.npy"), &tr.cand_start, &[n]).unwrap();
    write_npy(p("cand_count.npy"), &tr.cand_count, &[n]).unwrap();
    write_npy(p("chosen.npy"), &tr.chosen, &[n]).unwrap();
    write_npy(p("logp.npy"), &tr.logp, &[n]).unwrap();
    write_npy(p("value.npy"), &tr.value, &[n]).unwrap();
    write_npy(p("adv.npy"), &tr.adv, &[n]).unwrap();
    write_npy(p("ret.npy"), &tr.ret, &[n]).unwrap();
    let seat: Vec<u32> = tr.seat.iter().map(|&s| s as u32).collect();
    write_npy(p("seat.npy"), &seat, &[n]).unwrap();
    write_npy(p("game.npy"), &tr.game, &[n]).unwrap();
    write_npy(p("others.npy"), &tr.others, &[n, 156]).unwrap();
    write_npy(p("next_idx.npy"), &tr.next_idx, &[n]).unwrap();
    write_npy(p("reward.npy"), &tr.reward, &[n]).unwrap();
    let opp: Vec<String> = tr
        .opp_games
        .iter()
        .map(|(name, g, w)| format!("\"{name}\": [{g}, {w}]"))
        .collect();
    let stats = format!(
        "{{\"games\": {}, \"decisions\": {}, \"candidates\": {}, \"learner_win_rate\": {:.4}, \"avg_game_len\": {:.2}, \"seconds\": {:.2}, \"vs_pool\": {{{}}}}}",
        tr.games,
        n,
        m,
        tr.learner_wins / tr.learner_games.max(1.0),
        tr.game_len as f64 / tr.games.max(1) as f64,
        t0.elapsed().as_secs_f64(),
        opp.join(", ")
    );
    std::fs::write(p("stats.json"), &stats).unwrap();
    println!("{stats}");
}
