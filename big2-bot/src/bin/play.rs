//! Print one game between agent specs: `play --bot SPEC --opp SPEC --seed N` (bot in seat 0).
use big2_bot::agent::{ModelCache, make_agent};
use big2_bot::args::Args;
use big2_bot::game::Game;
use big2_bot::info::Action;
use big2_bot::rng::Rng;
use big2_bot::tables::{PASS, tables};
use big2_rust::format_card_mask;

fn main() {
    let a = Args::parse();
    let t = tables();
    let mut cache = ModelCache::default();
    let bot_spec = a.str("bot", "smart_v2");
    let opp_spec = a.str("opp", "smart");
    let mut agents: Vec<_> = (0..4).map(|p| make_agent(if p == 0 { &bot_spec } else { &opp_spec }, &mut cache)).collect();
    let mut rng = Rng::new(a.get("seed", 1));
    let mut g = Game::random_deal(&mut rng);
    for p in 0..4 {
        println!("P{p}: {}", format_card_mask(g.hands[p]));
    }
    let mut legal = Vec::new();
    let mut hist: Vec<Action> = Vec::new();
    while !g.done {
        g.legal_moves(&mut legal);
        let p = g.turn as usize;
        let info = g.info();
        let mv = if legal.len() == 1 { legal[0] } else { agents[p].act(&info, &hist, &legal, &mut rng) };
        let lead = g.last_move == big2_bot::tables::NONE;
        let txt = if mv == PASS { "pass".to_string() } else { format_card_mask(t.mask[mv as usize]) };
        println!("{}P{p} [{:2}] {}{}", if lead { "\n" } else { "" }, g.hands[p].count_ones(), txt,
                 if legal.len() == 1 { "  (forced)" } else { "" });
        hist.push(Action { actor: p as u8, mv });
        g.step(mv);
    }
    println!("\nwinner P{}  cards left: {:?}", g.winner, (0..4).map(|p| g.hands[p].count_ones()).collect::<Vec<_>>());
}
