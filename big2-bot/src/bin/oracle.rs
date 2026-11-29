//! Perfect-information oracle upper bounds on the best-response win rate against a fixed opponent.
//!
//! The oracle sees all four hands and knows the opponents' policy exactly:
//! - greedy / smart: deterministic, so "can the bot force a win?" is single-agent planning (exact DFS).
//! - random: clairvoyant bound — the opponents' future random draws are also known (u_k per opponent decision,
//!   move = legal[floor(u_k * n)]), which again makes the game deterministic. This upper-bounds the
//!   perfect-information expectimax value, which in turn upper-bounds any legal (imperfect-information) bot.
//! DFS with failure memoisation and a node budget per deal; exhausted budgets are reported as "unknown",
//! giving a lower and an upper bound on the oracle win rate.
//!
//! Usage: oracle --opp greedy|smart|random --deals N [--seed S --threads T --budget NODES]

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use big2_bot::args::Args;
use big2_bot::game::Game;
use big2_bot::heuristics::{greedy_move, smart_move};
use big2_bot::rng::Rng;
use big2_bot::tables::{PASS, tables};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Res {
    Win,
    Lose,
    Unknown,
}

struct Solver {
    opp: u8, // 0 greedy, 1 smart, 2 random
    me: usize,
    draws: [[f32; 64]; 4],
    failed: HashSet<u64>,
    nodes: u64,
    budget: u64,
    legal: Vec<Vec<u32>>,
}

fn mix(mut h: u64, v: u64) -> u64 {
    h ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
    h
}

impl Solver {
    fn opp_move(&self, g: &Game, legal: &[u32], dec: &[u8; 4]) -> u32 {
        let p = g.turn as usize;
        match self.opp {
            0 => greedy_move(legal),
            1 => smart_move(&g.info(), legal),
            _ => {
                let u = self.draws[p][(dec[p] as usize).min(63)];
                legal[((u * legal.len() as f32) as usize).min(legal.len() - 1)]
            }
        }
    }

    fn key(&self, g: &Game, dec: &[u8; 4]) -> u64 {
        let mut h = 0u64;
        for p in 0..4 {
            h = mix(h, g.hands[p]);
        }
        h = mix(h, g.last_move as u64);
        h = mix(h, ((g.turn as u64) << 8) | g.passed as u64 | ((g.first_turn as u64) << 16));
        if self.opp == 2 {
            h = mix(h, u64::from_le_bytes([dec[0], dec[1], dec[2], dec[3], 0, 0, 0, 0]));
        }
        h
    }

    /// Advance through opponents' (deterministic) moves and forced moves until my real decision or game end.
    fn advance(&mut self, g: &mut Game, dec: &mut [u8; 4], depth: usize) -> Option<Res> {
        let mut legal = std::mem::take(&mut self.legal[depth]);
        let r = loop {
            if g.done {
                break Some(if g.winner as usize == self.me { Res::Win } else { Res::Lose });
            }
            g.legal_moves(&mut legal);
            let p = g.turn as usize;
            if p == self.me {
                if legal.len() == 1 {
                    g.step(legal[0]);
                    continue;
                }
                break None;
            }
            let mv = self.opp_move(g, &legal, dec);
            if legal.len() > 1 {
                dec[p] = dec[p].saturating_add(1);
            }
            g.step(mv);
        };
        self.legal[depth] = legal;
        r
    }

    fn solve(&mut self, mut g: Game, mut dec: [u8; 4], depth: usize) -> Res {
        if let Some(r) = self.advance(&mut g, &mut dec, depth) {
            return r;
        }
        let k = self.key(&g, &dec);
        if self.failed.contains(&k) {
            return Res::Lose;
        }
        self.nodes += 1;
        if self.nodes > self.budget {
            return Res::Unknown;
        }
        if self.legal.len() <= depth + 1 {
            self.legal.push(Vec::new());
        }
        let t = tables();
        let mut moves = self.legal[depth].clone();
        // Try moves that shed the most cards first (then lower keys), pass last.
        moves.sort_by_key(|&m| if m == PASS { (1, 0, 0) } else { (0, 5 - t.ncards[m as usize] as i32, t.key[m as usize] as i32) });
        let mut unknown = false;
        for mv in moves {
            let mut c = g;
            c.step(mv);
            match self.solve(c, dec, depth + 1) {
                Res::Win => return Res::Win,
                Res::Unknown => unknown = true,
                Res::Lose => {}
            }
            if self.nodes > self.budget {
                return Res::Unknown;
            }
        }
        if unknown {
            Res::Unknown
        } else {
            self.failed.insert(k);
            Res::Lose
        }
    }
}

/// Number of opponents' non-forced past decisions that the policy would NOT have made in hypothesised world `w`.
fn mismatches(opp: u8, info: &big2_bot::info::Info, hist: &[big2_bot::info::Action], w: &[u64; 4]) -> u32 {
    if opp == 2 {
        return 0; // random opponents: every legal history is consistent
    }
    let me = info.me as usize;
    let mut init = [0u64; 4];
    for p in 0..4 {
        init[p] = w[p] | info.played[p];
    }
    let mut g = Game::from_hands(init);
    let mut legal = Vec::with_capacity(64);
    let mut m = 0;
    for a in hist {
        if a.actor as usize != me {
            g.legal_moves(&mut legal);
            if legal.len() > 1 {
                let pred = if opp == 0 { greedy_move(&legal) } else { smart_move(&g.info(), &legal) };
                if pred != a.mv {
                    m += 1;
                }
            }
        }
        g.step(a.mv);
    }
    m
}

/// Realisable best-response bot: legal information only, but knows the opponents' policy.
/// Samples worlds (most consistent with observed opponent actions), solves each world exactly for every
/// candidate (opponent randomness sampled per world), plays the candidate that wins in the most worlds.
/// With `perfect` it is given the true hands (perfect information, opponents' future randomness unknown).
#[allow(clippy::too_many_arguments)]
fn bot_move(opp: u8, g: &Game, hist: &[big2_bot::info::Action], legal: &[u32], solves: usize, pool: usize, budget: u64, perfect: bool, rng: &mut Rng) -> u32 {
    let info = g.info();
    let me = info.me as usize;
    let w = (solves / legal.len()).clamp(8, 256);
    let worlds: Vec<[u64; 4]> = if perfect {
        vec![g.hands; w]
    } else {
        let mut cand: Vec<(u32, u64, [u64; 4])> = (0..pool)
            .map(|_| {
                let ws = big2_bot::search::sample_world(&info, rng);
                (mismatches(opp, &info, hist, &ws), rng.next_u64(), ws)
            })
            .collect();
        cand.sort_by_key(|c| (c.0, c.1));
        cand.into_iter().take(w).map(|c| c.2).collect()
    };
    let mut score = vec![0f32; legal.len()];
    for world in &worlds {
        let mut draws = [[0f32; 64]; 4];
        for row in draws.iter_mut() {
            for d in row.iter_mut() {
                *d = rng.uniform();
            }
        }
        let base = Game::from_info(&info, *world);
        for (ci, &mv) in legal.iter().enumerate() {
            let mut c = base;
            c.step(mv);
            let mut sv = Solver { opp, me, draws, failed: HashSet::new(), nodes: 0, budget, legal: vec![Vec::new(); 2] };
            score[ci] += match sv.solve(c, [0; 4], 0) {
                Res::Win => 1.0,
                Res::Unknown => 0.5,
                Res::Lose => 0.0,
            };
        }
    }
    let best = (0..legal.len()).max_by(|&x, &y| score[x].partial_cmp(&score[y]).unwrap()).unwrap();
    legal[best]
}

fn play_main(a: &Args) {
    let opp: u8 = match a.str("opp", "greedy").as_str() {
        "greedy" => 0,
        "smart" => 1,
        _ => 2,
    };
    let deals: usize = a.get("deals", 50);
    let seed: u64 = a.get("seed", 777);
    let threads: usize = a.get("threads", 14);
    let solves: usize = a.get("solves", 512);
    let pool: usize = a.get("pool", 512);
    let budget: u64 = a.get("budget", 20_000);
    let perfect = a.has("perfect");
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    let res: Vec<(u64, u64)> = std::thread::scope(|s| {
        (0..threads)
            .map(|_| {
                let next = &next;
                s.spawn(move || {
                    let (mut wins, mut games) = (0u64, 0u64);
                    let mut legal = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= deals {
                            break;
                        }
                        let mut drng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                        let deal = Game::random_deal(&mut drng);
                        for me in 0..4 {
                            let mut rng = Rng::new(drng.next_u64());
                            let mut g = deal;
                            let mut hist = Vec::new();
                            while !g.done {
                                g.legal_moves(&mut legal);
                                let p = g.turn as usize;
                                let mv = if legal.len() == 1 {
                                    legal[0]
                                } else if p == me {
                                    bot_move(opp, &g, &hist, &legal, solves, pool, budget, perfect, &mut rng)
                                } else {
                                    match opp {
                                        0 => greedy_move(&legal),
                                        1 => smart_move(&g.info(), &legal),
                                        _ => legal[rng.below(legal.len() as u32) as usize],
                                    }
                                };
                                hist.push(big2_bot::info::Action { actor: p as u8, mv });
                                g.step(mv);
                            }
                            games += 1;
                            wins += (g.winner as usize == me) as u64;
                        }
                    }
                    (wins, games)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let (w, n) = res.iter().fold((0, 0), |acc, r| (acc.0 + r.0, acc.1 + r.1));
    let p = w as f64 / n as f64;
    let half = 1.96 * (p * (1.0 - p) / n as f64).sqrt();
    println!(
        "{{\"mode\": \"{}\", \"opponent\": \"{}\", \"games\": {n}, \"wins\": {w}, \"win_rate\": {p:.4}, \"ci95\": [{:.4}, {:.4}], \"seconds\": {:.1}}}",
        if perfect { "perfect-info search" } else { "legal-info best-response search" },
        a.str("opp", "greedy"),
        p - half,
        p + half,
        t0.elapsed().as_secs_f64()
    );
}

fn main() {
    let a = Args::parse();
    if a.has("play") {
        play_main(&a);
        return;
    }
    let opp: u8 = match a.str("opp", "greedy").as_str() {
        "greedy" => 0,
        "smart" => 1,
        _ => 2,
    };
    let deals: usize = a.get("deals", 200);
    let seed: u64 = a.get("seed", 777);
    let threads: usize = a.get("threads", 2);
    let budget: u64 = a.get("budget", 2_000_000);
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    let res: Vec<(u64, u64, u64, u64)> = std::thread::scope(|s| {
        (0..threads)
            .map(|_| {
                let next = &next;
                s.spawn(move || {
                    let (mut w, mut l, mut u, mut nodes) = (0u64, 0u64, 0u64, 0u64);
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= deals {
                            break;
                        }
                        let mut drng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                        let g = Game::random_deal(&mut drng);
                        for me in 0..4 {
                            let mut draws = [[0f32; 64]; 4];
                            for row in draws.iter_mut() {
                                for d in row.iter_mut() {
                                    *d = drng.uniform();
                                }
                            }
                            let mut sv = Solver { opp, me, draws, failed: HashSet::new(), nodes: 0, budget, legal: vec![Vec::new(); 2] };
                            match sv.solve(g, [0; 4], 0) {
                                Res::Win => w += 1,
                                Res::Lose => l += 1,
                                Res::Unknown => u += 1,
                            }
                            nodes += sv.nodes;
                        }
                    }
                    (w, l, u, nodes)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let (w, l, u, nodes) = res.iter().fold((0, 0, 0, 0), |acc, r| (acc.0 + r.0, acc.1 + r.1, acc.2 + r.2, acc.3 + r.3));
    let n = (w + l + u) as f64;
    println!(
        "{{\"opponent\": \"{}\", \"games\": {}, \"oracle_wins\": {w}, \"losses\": {l}, \"unknown\": {u}, \"win_rate_lower\": {:.4}, \"win_rate_upper\": {:.4}, \"nodes_per_game\": {:.0}, \"seconds\": {:.1}}}",
        a.str("opp", "greedy"),
        w + l + u,
        w as f64 / n,
        (w + u) as f64 / n,
        nodes as f64 / n,
        t0.elapsed().as_secs_f64()
    );
}
