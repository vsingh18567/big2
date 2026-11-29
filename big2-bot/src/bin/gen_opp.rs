//! Behaviour-cloning data for the learned opponent model.
//! Each seat of each game is drawn independently from a population of agents; every non-forced decision of
//! every seat is recorded with extended state features (state + the actor's public style statistics).
//! Usage: gen_opp --pop "net:A.bin:1.0:1,smart:1,greedy:1,random:1" --out DIR --games N [--threads T --seed S]

use std::sync::atomic::{AtomicUsize, Ordering};

use big2_bot::agent::{Agent, ModelCache, make_agent};
use big2_bot::args::Args;
use big2_bot::features::{action_dim, encode_action, encode_state_ext, ext_state_dim};
use big2_bot::game::Game;
use big2_bot::info::Action;
use big2_bot::npy::write_npy;
use big2_bot::rng::Rng;

#[derive(Default)]
struct Out {
    states: Vec<u8>,
    cands: Vec<u8>,
    cand_start: Vec<u32>,
    cand_count: Vec<u32>,
    chosen: Vec<u32>,
    agent: Vec<u32>,
}

fn main() {
    let a = Args::parse();
    let pop: Vec<(String, f32)> = a
        .str("pop", "smart:1,greedy:1,random:1")
        .split(',')
        .map(|it| {
            let (n, w) = it.rsplit_once(':').unwrap();
            (n.to_string(), w.parse().unwrap())
        })
        .collect();
    let out = a.str("out", "");
    let games: usize = a.get("games", 1000);
    let threads: usize = a.get("threads", 14);
    let seed: u64 = a.get("seed", 1);
    let (sd, ad) = (ext_state_dim(), action_dim());
    let next = AtomicUsize::new(0);
    let results: Vec<Out> = std::thread::scope(|s| {
        (0..threads)
            .map(|ti| {
                let (next, pop) = (&next, &pop);
                s.spawn(move || {
                    let mut cache = ModelCache::default();
                    // Four instances per population entry so each seat has its own state.
                    let mut agents: Vec<Vec<Box<dyn Agent>>> =
                        pop.iter().map(|(n, _)| (0..4).map(|_| make_agent(n, &mut cache)).collect()).collect();
                    let total: f32 = pop.iter().map(|p| p.1).sum();
                    let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (ti as u64 + 1));
                    let mut o = Out::default();
                    let mut legal = Vec::new();
                    loop {
                        if next.fetch_add(1, Ordering::Relaxed) >= games {
                            break;
                        }
                        let mut seat_agent = [0usize; 4];
                        for sa in seat_agent.iter_mut() {
                            let mut u = rng.uniform() * total;
                            let mut i = 0;
                            while i + 1 < pop.len() && u >= pop[i].1 {
                                u -= pop[i].1;
                                i += 1;
                            }
                            *sa = i;
                        }
                        let mut g = Game::random_deal(&mut rng);
                        let mut hist: Vec<Action> = Vec::new();
                        while !g.done {
                            g.legal_moves(&mut legal);
                            let p = g.turn as usize;
                            let info = g.info();
                            let mv = agents[seat_agent[p]][p].act(&info, &hist, &legal, &mut rng);
                            if legal.len() > 1 {
                                let base = o.states.len();
                                o.states.resize(base + sd, 0);
                                encode_state_ext(&info, &mut o.states[base..]);
                                o.cand_start.push((o.cands.len() / ad) as u32);
                                o.cand_count.push(legal.len() as u32);
                                for &m in &legal {
                                    let off = o.cands.len();
                                    o.cands.resize(off + ad, 0);
                                    encode_action(&info, m, &mut o.cands[off..]);
                                }
                                o.chosen.push(legal.iter().position(|&m| m == mv).unwrap() as u32);
                                o.agent.push(seat_agent[p] as u32);
                            }
                            hist.push(Action { actor: p as u8, mv });
                            g.step(mv);
                        }
                    }
                    o
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let mut all = Out::default();
    for mut r in results {
        let off = (all.cands.len() / ad) as u32;
        all.states.append(&mut r.states);
        all.cands.append(&mut r.cands);
        all.cand_start.extend(r.cand_start.iter().map(|x| x + off));
        all.cand_count.append(&mut r.cand_count);
        all.chosen.append(&mut r.chosen);
        all.agent.append(&mut r.agent);
    }
    let n = all.chosen.len();
    let m = all.cands.len() / ad;
    std::fs::create_dir_all(&out).unwrap();
    let p = |f: &str| format!("{out}/{f}");
    write_npy(p("states.npy"), &all.states, &[n, sd]).unwrap();
    write_npy(p("cands.npy"), &all.cands, &[m, ad]).unwrap();
    write_npy(p("cand_start.npy"), &all.cand_start, &[n]).unwrap();
    write_npy(p("cand_count.npy"), &all.cand_count, &[n]).unwrap();
    write_npy(p("chosen.npy"), &all.chosen, &[n]).unwrap();
    write_npy(p("agent.npy"), &all.agent, &[n]).unwrap();
    println!("{{\"games\": {games}, \"decisions\": {n}, \"candidates\": {m}}}");
}
