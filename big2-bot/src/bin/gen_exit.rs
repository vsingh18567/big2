//! Expert-iteration data: self-play where learner seats use search; records search Q-values.
//! Usage: gen_exit --search "net=W+worlds=64+k=6+batch=64" --out DIR --games N [--threads T --seed S
//!        --tau 0.05 --pool "self:0.8,smart:0.1,greedy:0.1" --lw 0.5]
//! Outputs (per decision): states, cand_start, cand_count, chosen, seat, game, value(root net), z (final outcome),
//! qbest (search value of chosen); (per candidate): cands, q (NaN = not searched), prior.

use big2_bot::agent::{Agent, ModelCache, make_agent};
use big2_bot::args::Args;
use big2_bot::features::{action_dim, encode_action, encode_state, state_dim};
use big2_bot::game::Game;
use big2_bot::info::Action;
use big2_bot::npy::write_npy;
use big2_bot::rng::Rng;
use big2_bot::search::build_search_agent;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct Out {
    states: Vec<u8>,
    cands: Vec<u8>,
    q: Vec<f32>,
    prior: Vec<f32>,
    cand_start: Vec<u32>,
    cand_count: Vec<u32>,
    chosen: Vec<u32>,
    seat: Vec<u32>,
    game: Vec<u32>,
    z: Vec<f32>,
    qbest: Vec<f32>,
    wins: f64,
    lgames: f64,
}

fn main() {
    let a = Args::parse();
    let search_spec = a.str("search", "");
    let out = a.str("out", "");
    let games: usize = a.get("games", 100);
    let threads: usize = a.get("threads", 14);
    let seed: u64 = a.get("seed", 1);
    let tau: f32 = a.get("tau", 0.0);
    let lw: f32 = a.get("lw", 0.5);
    let pool: Vec<(String, f32)> = a
        .str("pool", "self:1")
        .split(',')
        .map(|it| {
            let (n, w) = it.rsplit_once(':').unwrap();
            (n.to_string(), w.parse().unwrap())
        })
        .collect();
    let (sd, ad) = (state_dim(), action_dim());
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    let results: Vec<Out> = std::thread::scope(|s| {
        (0..threads)
            .map(|ti| {
                let next = &next;
                let search_spec = &search_spec;
                let pool = &pool;
                s.spawn(move || {
                    let mut cache = ModelCache::default();
                    let mut agent = build_search_agent(&[search_spec.as_str()], &mut cache, search_spec);
                    let mut opps: Vec<Option<Box<dyn Agent>>> =
                        pool.iter().map(|(n, _)| if n == "self" { None } else { Some(make_agent(n, &mut cache)) }).collect();
                    let mut o = Out::default();
                    let mut legal = Vec::new();
                    let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (ti as u64 + 1));
                    loop {
                        let gi = next.fetch_add(1, Ordering::Relaxed);
                        if gi >= games {
                            break;
                        }
                        let mut g = Game::random_deal(&mut rng);
                        let total: f32 = pool.iter().map(|p| p.1).sum();
                        let mut u = rng.uniform() * total;
                        let mut pi = 0;
                        while pi + 1 < pool.len() && u >= pool[pi].1 {
                            u -= pool[pi].1;
                            pi += 1;
                        }
                        let mut learner = [true; 4];
                        if opps[pi].is_some() {
                            learner = [false; 4];
                            learner[rng.below(4) as usize] = true;
                        }
                        let mut hist: Vec<Action> = Vec::new();
                        let start = o.chosen.len();
                        while !g.done {
                            g.legal_moves(&mut legal);
                            let p = g.turn as usize;
                            let info = g.info();
                            let mv = if !learner[p] {
                                opps[pi].as_mut().unwrap().act(&info, &hist, &legal, &mut rng)
                            } else if legal.len() == 1 {
                                legal[0]
                            } else {
                                let mut mv = agent.act(&info, &hist, &legal, &mut rng);
                                if !agent.last_stats.is_empty() {
                                    if tau > 0.0 {
                                        // Sample from softmax(Q / tau) over searched moves.
                                        let mx = agent.last_stats.iter().map(|x| x.2).fold(f32::NEG_INFINITY, f32::max);
                                        let w: Vec<f32> = agent.last_stats.iter().map(|x| ((x.2 - mx) / tau).exp()).collect();
                                        let mut r = rng.uniform() * w.iter().sum::<f32>();
                                        for (i, wi) in w.iter().enumerate() {
                                            if r < *wi {
                                                mv = agent.last_stats[i].0;
                                                break;
                                            }
                                            r -= wi;
                                        }
                                    }
                                    let base = o.states.len();
                                    o.states.resize(base + sd, 0);
                                    encode_state(&info, &mut o.states[base..]);
                                    o.cand_start.push((o.cands.len() / ad) as u32);
                                    o.cand_count.push(legal.len() as u32);
                                    let probs = agent.root.probs.clone();
                                    for (ci, &m) in legal.iter().enumerate() {
                                        let off = o.cands.len();
                                        o.cands.resize(off + ad, 0);
                                        encode_action(&info, m, &mut o.cands[off..]);
                                        let st = agent.last_stats.iter().find(|x| x.0 == m);
                                        o.q.push(st.map_or(f32::NAN, |x| x.2));
                                        o.prior.push(probs[ci]);
                                    }
                                    o.chosen.push(legal.iter().position(|&m| m == mv).unwrap() as u32);
                                    o.qbest.push(agent.last_stats.iter().find(|x| x.0 == mv).map_or(f32::NAN, |x| x.2));
                                    o.seat.push(p as u32);
                                    o.game.push((gi) as u32);
                                }
                                mv
                            };
                            hist.push(Action { actor: p as u8, mv });
                            g.step(mv);
                        }
                        for i in start..o.chosen.len() {
                            let p = o.seat[i] as usize;
                            o.z.push(if g.winner as usize == p { 1.0 } else { -lw * g.count(p) as f32 / 13.0 });
                        }
                        for p in 0..4 {
                            if learner[p] && opps[pi].is_some() {
                                o.lgames += 1.0;
                                o.wins += (g.winner as usize == p) as u8 as f64;
                            }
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
    for (k, mut r) in results.into_iter().enumerate() {
        let off = (all.cands.len() / ad) as u32;
        all.states.append(&mut r.states);
        all.cands.append(&mut r.cands);
        all.q.append(&mut r.q);
        all.prior.append(&mut r.prior);
        all.cand_start.extend(r.cand_start.iter().map(|x| x + off));
        all.cand_count.append(&mut r.cand_count);
        all.chosen.append(&mut r.chosen);
        all.seat.append(&mut r.seat);
        all.game.extend(r.game.iter().map(|g| g + (k as u32) * 0)); // game ids are global already
        all.z.append(&mut r.z);
        all.qbest.append(&mut r.qbest);
        all.wins += r.wins;
        all.lgames += r.lgames;
    }
    let n = all.chosen.len();
    let m = all.q.len();
    std::fs::create_dir_all(&out).unwrap();
    let p = |f: &str| format!("{out}/{f}");
    write_npy(p("states.npy"), &all.states, &[n, sd]).unwrap();
    write_npy(p("cands.npy"), &all.cands, &[m, ad]).unwrap();
    write_npy(p("q.npy"), &all.q, &[m]).unwrap();
    write_npy(p("prior.npy"), &all.prior, &[m]).unwrap();
    write_npy(p("cand_start.npy"), &all.cand_start, &[n]).unwrap();
    write_npy(p("cand_count.npy"), &all.cand_count, &[n]).unwrap();
    write_npy(p("chosen.npy"), &all.chosen, &[n]).unwrap();
    write_npy(p("seat.npy"), &all.seat, &[n]).unwrap();
    write_npy(p("game.npy"), &all.game, &[n]).unwrap();
    write_npy(p("z.npy"), &all.z, &[n]).unwrap();
    write_npy(p("qbest.npy"), &all.qbest, &[n]).unwrap();
    let stats = format!(
        "{{\"games\": {games}, \"decisions\": {n}, \"candidates\": {m}, \"vs_pool_win_rate\": {:.4}, \"seconds\": {:.1}}}",
        all.wins / all.lgames.max(1.0),
        t0.elapsed().as_secs_f64()
    );
    std::fs::write(p("stats.json"), &stats).unwrap();
    println!("{stats}");
}
