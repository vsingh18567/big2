//! Benchmark search configurations and check batched inference parity.
//! Usage: bench --net W --specs "search:...;search:..." --positions 50
use std::sync::Arc;

use big2_bot::agent::{Agent, ModelCache, NetEval};
use big2_bot::args::Args;
use big2_bot::batch::{BatchBufs, forward_batch};
use big2_bot::features::{action_dim, encode_action, encode_state, state_dim};
use big2_bot::game::Game;
use big2_bot::nn::Model;
use big2_bot::rng::Rng;

fn main() {
    let a = Args::parse();
    let net = a.str("net", "");
    let model = Arc::new(Model::load(&net));
    let mut rng = Rng::new(3);
    // Collect positions from self-play.
    let mut eval = NetEval::new(model.clone());
    let mut positions = Vec::new();
    let mut legal = Vec::new();
    while positions.len() < a.get("positions", 40) {
        let mut g = Game::random_deal(&mut rng);
        while !g.done {
            g.legal_moves(&mut legal);
            if legal.len() > 1 && rng.below(6) == 0 {
                positions.push(g);
            }
            let info = g.info();
            let mv = if legal.len() == 1 { legal[0] } else { eval.run(&info, &legal); eval.softmax(1.0); legal[eval.sample(&mut rng)] };
            g.step(mv);
        }
    }
    // Parity: batch vs single forward.
    let (sd, ad) = (state_dim(), action_dim());
    let mut states = vec![0u8; positions.len() * sd];
    let mut cands = Vec::new();
    let mut owner = Vec::new();
    let mut single_v = Vec::new();
    let mut single_l = Vec::new();
    for (r, g) in positions.iter().enumerate() {
        g.legal_moves(&mut legal);
        let info = g.info();
        encode_state(&info, &mut states[r * sd..(r + 1) * sd]);
        for &m in &legal {
            let off = cands.len();
            cands.resize(off + ad, 0);
            encode_action(&info, m, &mut cands[off..]);
            owner.push(r as u32);
        }
        single_v.push(eval.run(&info, &legal));
        single_l.extend_from_slice(&eval.logits);
    }
    let (mut bv, mut bl) = (Vec::new(), Vec::new());
    forward_batch(&model, &states, positions.len(), &cands, &owner, &mut BatchBufs::default(), &mut bv, &mut bl);
    let dv = bv.iter().zip(&single_v).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let dl = bl.iter().zip(&single_l).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("parity: max|dv|={dv:.2e} max|dlogit|={dl:.2e} over {} positions", positions.len());
    let mut cache = ModelCache::default();
    for spec in a.str("specs", "").split(';').filter(|s| !s.is_empty()) {
        let mut agent = big2_bot::search::build_search_agent(&[spec.trim_start_matches("search:")], &mut cache, spec);
        let t0 = std::time::Instant::now();
        let mut worlds = 0.0;
        let mut searched = 0;
        let mut maxt = 0f64;
        for g in &positions {
            g.legal_moves(&mut legal);
            let info = g.info();
            let t1 = std::time::Instant::now();
            agent.act(&info, &[], &legal, &mut rng);
            maxt = maxt.max(t1.elapsed().as_secs_f64() * 1000.0);
            if let Some(s) = agent.last_stats.first() {
                worlds += s.3 as f64;
                searched += 1;
            }
        }
        println!("{spec}: {:.1} ms/decision (max {:.0}), {:.0} worlds/searched decision, {searched}/{} searched",
            t0.elapsed().as_secs_f64() * 1000.0 / positions.len() as f64, maxt, worlds / searched.max(1) as f64, positions.len());
    }
}
