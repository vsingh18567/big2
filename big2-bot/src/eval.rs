//! Parallel evaluation harness: one bot seat against three copies of an opponent.
//!
//! Default mode is "duplicate": each deal is played four times with the bot
//! rotating through every seat, which balances seats and cancels most deal luck.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::agent::{Agent, ModelCache, make_agent};
use crate::game::Game;
use crate::info::Action;
use crate::rng::Rng;

#[derive(Clone, Debug, Default)]
pub struct EvalResult {
    pub games: u64,
    pub wins: u64,
    pub reward_sum: f64,
    /// Card-count score (Charlesworth 2018 / Patwa 2026): winner gets the cards left in the
    /// other three hands, a loser minus its own count. Sum and sum of squares.
    pub score_sum: f64,
    pub score_sq: f64,
    pub seat_games: [u64; 4],
    pub seat_wins: [u64; 4],
    pub bot_decisions: u64,
    pub bot_time_s: f64,
    /// Per-game (job index, seat, win, reward) records.
    pub records: Vec<(u32, u8, u8, f32)>,
}

impl EvalResult {
    pub fn win_rate(&self) -> f64 {
        self.wins as f64 / self.games.max(1) as f64
    }
    /// Wilson 95% interval.
    pub fn ci95(&self) -> (f64, f64) {
        let n = self.games.max(1) as f64;
        let p = self.win_rate();
        let z = 1.96f64;
        let den = 1.0 + z * z / n;
        let center = (p + z * z / (2.0 * n)) / den;
        let margin = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / den;
        ((center - margin).max(0.0), (center + margin).min(1.0))
    }
    pub fn merge(&mut self, o: &EvalResult) {
        self.games += o.games;
        self.wins += o.wins;
        self.reward_sum += o.reward_sum;
        self.score_sum += o.score_sum;
        self.score_sq += o.score_sq;
        for s in 0..4 {
            self.seat_games[s] += o.seat_games[s];
            self.seat_wins[s] += o.seat_wins[s];
        }
        self.bot_decisions += o.bot_decisions;
        self.bot_time_s += o.bot_time_s;
        self.records.extend_from_slice(&o.records);
    }
    pub fn json(&self, bot: &str, opp: &str) -> String {
        let (lo, hi) = self.ci95();
        format!(
            "{{\"bot\": \"{bot}\", \"opponent\": \"{opp}\", \"games\": {}, \"wins\": {}, \"win_rate\": {:.4}, \"ci95\": [{:.4}, {:.4}], \"avg_reward\": {:.4}, \"avg_card_score\": {:.3}, \"card_score_se\": {:.3}, \"seat_games\": {:?}, \"seat_wins\": {:?}, \"ms_per_bot_decision\": {:.3}}}",
            self.games,
            self.wins,
            self.win_rate(),
            lo,
            hi,
            self.reward_sum / self.games.max(1) as f64,
            self.score_sum / self.games.max(1) as f64,
            {
                let n = self.games.max(2) as f64;
                let m = self.score_sum / n;
                ((self.score_sq / n - m * m).max(0.0) / (n - 1.0)).sqrt()
            },
            self.seat_games,
            self.seat_wins,
            1000.0 * self.bot_time_s / self.bot_decisions.max(1) as f64
        )
    }
}

/// Seed sequence used by the Python harness (`Big2VecEnv` with one env, reset per game).
pub fn python_deal_seed(base: u64, game_index: u64) -> u64 {
    base.wrapping_add((game_index + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

pub fn play_one(game: Game, bot_seat: usize, bot: &mut dyn Agent, opps: &mut [Box<dyn Agent>], rng: &mut Rng, res: &mut EvalResult) {
    let mut g = game;
    let mut legal = Vec::with_capacity(256);
    let mut hist: Vec<Action> = Vec::with_capacity(256);
    while !g.done {
        g.legal_moves(&mut legal);
        let p = g.turn as usize;
        let info = g.info();
        let mv = if p == bot_seat {
            if legal.len() > 1 {
                let t0 = std::time::Instant::now();
                let m = bot.act(&info, &hist, &legal, rng);
                res.bot_time_s += t0.elapsed().as_secs_f64();
                res.bot_decisions += 1;
                m
            } else {
                // Let stateful bots observe forced moves too.
                bot.act(&info, &hist, &legal, rng)
            }
        } else {
            let k = (p + 4 - bot_seat) % 4 - 1;
            opps[k].act(&info, &hist, &legal, rng)
        };
        assert!(legal.contains(&mv), "agent chose illegal move {mv}");
        hist.push(Action { actor: p as u8, mv });
        g.step(mv);
    }
    let r = g.rewards();
    res.records.push((u32::MAX, bot_seat as u8, (g.winner as usize == bot_seat) as u8, r[bot_seat]));
    res.games += 1;
    res.reward_sum += r[bot_seat] as f64;
    let score = if g.winner as usize == bot_seat {
        (0..4).filter(|&q| q != bot_seat).map(|q| g.count(q) as f64).sum::<f64>()
    } else {
        -(g.count(bot_seat) as f64)
    };
    res.score_sum += score;
    res.score_sq += score * score;
    res.seat_games[bot_seat] += 1;
    if g.winner as usize == bot_seat {
        res.wins += 1;
        res.seat_wins[bot_seat] += 1;
    }
}

pub struct EvalConfig {
    pub deals: usize,
    pub seed: u64,
    pub threads: usize,
    /// If set, play exactly this seat schedule on Python-harness deal seeds (no duplication).
    pub python_schedule: Option<Vec<usize>>,
}

pub fn evaluate(bot_spec: &str, opp_spec: &str, cfg: &EvalConfig, cache: &ModelCache) -> EvalResult {
    let next = AtomicUsize::new(0);
    let jobs = match &cfg.python_schedule {
        Some(s) => s.len(),
        None => cfg.deals,
    };
    let results: Vec<EvalResult> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..cfg.threads.max(1))
            .map(|_| {
                let mut cache = cache.clone();
                let next = &next;
                s.spawn(move || {
                    let mut bot = make_agent(bot_spec, &mut cache);
                    let mut opps: Vec<Box<dyn Agent>> = (0..3).map(|_| make_agent(opp_spec, &mut cache)).collect();
                    let mut res = EvalResult::default();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs {
                            break;
                        }
                        match &cfg.python_schedule {
                            Some(sched) => {
                                let g = Game::from_reference_seed(python_deal_seed(cfg.seed, i as u64));
                                let mut rng = Rng::new(cfg.seed ^ (i as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
                                play_one(g, sched[i], bot.as_mut(), &mut opps, &mut rng, &mut res);
                                res.records.last_mut().unwrap().0 = i as u32;
                            }
                            None => {
                                let mut drng = Rng::new(cfg.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                                let g = Game::random_deal(&mut drng);
                                for seat in 0..4 {
                                    let mut rng = Rng::new(drng.next_u64() ^ seat as u64);
                                    play_one(g, seat, bot.as_mut(), &mut opps, &mut rng, &mut res);
                                    res.records.last_mut().unwrap().0 = i as u32;
                                }
                            }
                        }
                    }
                    res
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all = EvalResult::default();
    for r in &results {
        all.merge(r);
    }
    all
}
