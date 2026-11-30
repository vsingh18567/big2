//! Engine throughput: uniformly random play, single thread. Usage: simspeed --games N
use big2_bot::args::Args;
use big2_bot::game::Game;
use big2_bot::rng::Rng;
use std::time::Instant;

fn main() {
    let a = Args::parse();
    let n: usize = a.get("games", 200000);
    let mut rng = Rng::new(1);
    let mut legal = Vec::with_capacity(256);
    let (mut steps, mut legal_calls) = (0u64, 0u64);
    let t = Instant::now();
    for _ in 0..n {
        let mut g = Game::random_deal(&mut rng);
        while !g.done {
            g.legal_moves(&mut legal);
            legal_calls += 1;
            g.step(legal[rng.below(legal.len() as u32) as usize]);
            steps += 1;
        }
    }
    let s = t.elapsed().as_secs_f64();
    println!("{{\"engine\": \"big2-bot Game\", \"games\": {n}, \"games_per_s\": {:.0}, \"steps_per_s\": {:.0}, \"us_per_step\": {:.3}, \"legal_calls\": {legal_calls}}}",
             n as f64 / s, steps as f64 / s, 1e6 * s / steps as f64);
}
