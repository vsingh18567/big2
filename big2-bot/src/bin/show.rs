//! Print one game: bot (seat 0) vs three opponents, with the bot's top candidate probabilities.
use std::sync::Arc;
use big2_bot::agent::{ModelCache, NetEval, make_agent};
use big2_bot::args::Args;
use big2_bot::game::Game;
use big2_bot::info::Action;
use big2_bot::nn::Model;
use big2_bot::rng::Rng;
use big2_bot::tables::tables;
use big2_rust::format_card_mask;

fn main() {
    let a = Args::parse();
    let t = tables();
    let model = Arc::new(Model::load(a.str("net", "")));
    let mut eval = NetEval::new(model);
    let mut cache = ModelCache::default();
    let mut opp = make_agent(&a.str("opp", "smart"), &mut cache);
    let mut rng = Rng::new(a.get("seed", 1));
    let mut g = Game::random_deal(&mut rng);
    for p in 0..4 { println!("P{p}: {}", format_card_mask(g.hands[p])); }
    let mut legal = Vec::new();
    let mut hist: Vec<Action> = Vec::new();
    while !g.done {
        g.legal_moves(&mut legal);
        let p = g.turn as usize;
        let info = g.info();
        let mv = if p == 0 && legal.len() > 1 {
            let v = eval.run(&info, &legal);
            eval.softmax(1.0);
            let mut c: Vec<(f32, u32)> = eval.probs.iter().copied().zip(legal.iter().copied()).collect();
            c.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
            let top: Vec<String> = c.iter().take(4).map(|(pr, m)| format!("{}={:.2}", t.catalog.format_move(*m).unwrap(), pr)).collect();
            println!("   [bot v={v:.2}] {}", top.join("  "));
            legal[eval.argmax()]
        } else { opp.act(&info, &hist, &legal, &mut rng) };
        println!("P{p} ({:2}) {}", g.count(p), t.catalog.format_move(mv).unwrap());
        hist.push(Action { actor: p as u8, mv });
        g.step(mv);
    }
    println!("winner P{}", g.winner);
}
