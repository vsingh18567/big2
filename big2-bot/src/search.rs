//! Determinized rollout search (PIMC) guided by the policy/value network.
//!
//! At each decision: take the network's top-K candidate moves, sample W
//! "worlds" (deals of the unknown cards to the opponents consistent with their
//! card counts, optionally reweighted by how likely each opponent's past actions
//! are under the policy), and for every candidate play the world out with the
//! policy (common random numbers across candidates). Rollouts may be truncated
//! at my d-th future decision using the value head. The candidate with the best
//! mean outcome wins. Only public information and the bot's own hand are used.
//!
//! Spec: search:net=PATH+worlds=64+k=6+rtemp=1.0+depth=-1+lw=0.5+threads=1+prior=0.0+rollnet=PATH+belief=0

use std::sync::Arc;

use crate::agent::{Agent, ModelCache, NetEval};
use crate::batch::BatchRoller;
use crate::game::Game;
use crate::info::{Action, Info};
use crate::nn::Model;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub worlds: usize,
    pub topk: usize,
    /// Rollout sampling temperature; 0 = argmax.
    pub rtemp: f32,
    /// Truncate at my `depth`-th future decision with the value head; <0 = play to the end.
    pub depth: i32,
    /// Loser outcome = -lw * cards / 13.
    pub lw: f32,
    pub threads: usize,
    /// Weight of log-prior added to the mean outcome (tie-breaking / regularisation).
    pub prior: f32,
    /// Belief reweighting: number of candidate worlds sampled per kept world (0 = uniform worlds).
    pub belief: usize,
    /// Minimum prior probability for a candidate to be searched (besides the argmax).
    pub min_prob: f32,
    /// Time budget per decision in ms (overrides `worlds` when > 0).
    pub time_ms: f64,
    /// Batched lockstep rollouts with this many worlds per chunk (0 = unbatched).
    pub batch: usize,
    /// Likelihood tempering exponent for belief weighting.
    pub bbeta: f32,
    /// Resampled belief pool size in time mode.
    pub pool: usize,
    /// Successive elimination z-threshold in time mode (0 = off).
    pub prune: f64,
    /// Fraction of the time budget spent before pruning.
    pub prune_frac: f64,
    /// DIAGNOSTIC ONLY: opponents in rollouts play the smart heuristic (unbatched path).
    pub diag: u8,
    /// Opponent seats use only the `mix` models (the main rollout net plays only my seat).
    pub mix_only: bool,
    /// Worlds used for per-opponent model selection (0 = off).
    pub select: usize,
    /// Log-likelihood margin the opponent model must win by.
    pub select_margin: f32,
    /// Weight of the table prior, in pseudo-decisions (0 = per-game selection only).
    pub prior_k: f32,
    /// Weight worlds by the history likelihood under the selected per-opponent models.
    pub bsel: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            worlds: 64,
            topk: 6,
            rtemp: 1.0,
            depth: -1,
            lw: 0.5,
            threads: 1,
            prior: 0.0,
            belief: 0,
            min_prob: 0.0,
            time_ms: 0.0,
            batch: 0,
            bbeta: 1.0,
            pool: 512,
            prune: 0.0,
            prune_frac: 0.3,
            diag: 0,
            mix_only: false,
            select: 0,
            select_margin: 0.0,
            prior_k: 0.0,
            bsel: false,
        }
    }
}

pub struct SearchAgent {
    pub root: NetEval,
    pub roll_model: Arc<Model>,
    /// Extra opponent models mixed into rollouts (per world, per opponent seat).
    pub opp_models: Vec<Arc<Model>>,
    /// Seat → model chosen by the last model-selection step (0 = rollout net, 1 = opponent model, 2 = selfnet).
    pub last_choice: [u8; 4],
    /// `opp_models[1]` plays opponents judged self-like (otherwise the rollout net does).
    pub has_selfnet: bool,
    /// Table prior for model selection: smoothed per-decision log-likelihood advantage of the opponent
    /// model over the rollout net, pooled over opponents in previous games.
    pub table_rate: f32,
    pub table_seen: bool,
    game_rates_sum: f32,
    game_rates_n: u32,
    last_hist_len: usize,
    pub cfg: SearchConfig,
    pub label: String,
    pub last_stats: Vec<(u32, f32, f32, f32)>,
}

/// Deal the unknown cards to the three opponents uniformly at random.
pub fn sample_world(info: &Info, rng: &mut Rng) -> [u64; 4] {
    let mut cards = [0u8; 52];
    let mut n = 0;
    let mut u = info.unknown();
    while u != 0 {
        cards[n] = u.trailing_zeros() as u8;
        n += 1;
        u &= u - 1;
    }
    for i in (1..n).rev() {
        let j = rng.below(i as u32 + 1) as usize;
        cards.swap(i, j);
    }
    let me = info.me as usize;
    let mut hands = [0u64; 4];
    hands[me] = info.hand;
    let mut k = 0;
    for rel in 1..4 {
        let p = (me + rel) % 4;
        for _ in 0..info.counts[p] {
            hands[p] |= 1u64 << cards[k];
            k += 1;
        }
    }
    debug_assert_eq!(k, n);
    hands
}

/// Importance weights exp(beta * (ll - max)). With `bbeta >= 0` beta is fixed; with `bbeta < 0` beta is the
/// largest value in [0, 1] whose effective sample size is at least `-bbeta` of the pool (adaptive tempering, so a
/// few very likely worlds cannot collapse the search onto one deal).
pub fn temper_weights(ll: &[f64], bbeta: f32) -> Vec<f64> {
    let mx = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w_at = |b: f64| -> Vec<f64> { ll.iter().map(|l| (b * (l - mx)).exp()).collect() };
    if bbeta >= 0.0 {
        return w_at(bbeta as f64);
    }
    let target = (-bbeta as f64).min(1.0) * ll.len() as f64;
    let ess = |w: &[f64]| {
        let (s, s2) = w.iter().fold((0.0, 0.0), |(a, b), x| (a + x, b + x * x));
        s * s / s2.max(1e-300)
    };
    let w1 = w_at(1.0);
    if ess(&w1) >= target {
        return w1;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if ess(&w_at(mid)) >= target { lo = mid } else { hi = mid }
    }
    if std::env::var_os("B2_BELIEF_DIAG").is_some() {
        eprintln!("belief beta={lo:.4} ess(1)={:.1} n={}", ess(&w1), ll.len());
    }
    w_at(lo)
}

struct Roller {
    eval: NetEval,
    legal: Vec<u32>,
}

impl Roller {
    /// Play `g` out from the current state; returns `me`'s outcome.
    fn rollout(&mut self, mut g: Game, me: usize, cfg: &SearchConfig, rng: &mut Rng) -> f32 {
        let mut my_decisions = 0;
        loop {
            if g.done {
                return if g.winner as usize == me { 1.0 } else { -cfg.lw * g.count(me) as f32 / 13.0 };
            }
            g.legal_moves(&mut self.legal);
            if self.legal.len() == 1 {
                g.step(self.legal[0]);
                continue;
            }
            let p = g.turn as usize;
            let info = g.info();
            if cfg.diag > 0 && p != me {
                // DIAGNOSTIC ONLY: model opponents as the true benchmark heuristic (upper-bound probe).
                let mv = match cfg.diag {
                    1 => crate::heuristics::smart_move(&info, &self.legal),
                    2 => crate::heuristics::greedy_move(&self.legal),
                    _ => crate::heuristics::random_move(&self.legal, rng),
                };
                g.step(mv);
                continue;
            }
            if p == me && cfg.depth >= 0 && my_decisions >= cfg.depth {
                return self.eval.value(&info);
            }
            if p == me {
                my_decisions += 1;
            }
            self.eval.run(&info, &self.legal);
            let idx = if cfg.rtemp <= 0.0 {
                self.eval.argmax()
            } else {
                self.eval.softmax(cfg.rtemp);
                self.eval.sample(rng)
            };
            g.step(self.legal[idx]);
        }
    }
}

impl SearchAgent {
    fn candidates(&mut self, info: &Info, legal: &[u32]) -> Vec<(u32, f32)> {
        self.root.run(info, legal);
        self.root.softmax(1.0);
        let mut c: Vec<(u32, f32)> = legal.iter().copied().zip(self.root.probs.iter().copied()).collect();
        c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let best = c[0];
        c.truncate(self.cfg.topk.max(1));
        c.retain(|x| x.1 >= self.cfg.min_prob || x.0 == best.0);
        c
    }

    fn sample_worlds(&mut self, info: &Info, hist: &[Action], n: usize, rng: &mut Rng) -> Vec<[u64; 4]> {
        if self.cfg.belief == 0 || hist.is_empty() {
            return (0..n).map(|_| sample_world(info, rng)).collect();
        }
        // Importance resampling: draw belief*n uniform worlds, weight by tempered policy likelihood of history.
        let m = n * self.cfg.belief;
        let pool: Vec<[u64; 4]> = (0..m).map(|_| sample_world(info, rng)).collect();
        // Likelihood model: the learned opponent model if configured, else the rollout policy.
        let lmodel = self.opp_models.first().unwrap_or(&self.roll_model).clone();
        let nt = self.cfg.threads.max(1).min(m.div_ceil(64));
        let ll: Vec<f32> = if nt <= 1 {
            let mut bufs = crate::batch::BatchBufs::default();
            crate::batch::history_loglik_batch(&lmodel, info, hist, &pool, &mut bufs)
        } else {
            let chunk = m.div_ceil(nt);
            std::thread::scope(|sc| {
                let hs: Vec<_> = pool
                    .chunks(chunk)
                    .map(|c| {
                        let lm = &lmodel;
                        sc.spawn(move || {
                            let mut bufs = crate::batch::BatchBufs::default();
                            crate::batch::history_loglik_batch(lm, info, hist, c, &mut bufs)
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        };
        let ll64: Vec<f64> = ll.iter().map(|&l| l as f64).collect();
        let w = temper_weights(&ll64, self.cfg.bbeta);
        let total: f64 = w.iter().sum();
        // Systematic resampling.
        let mut out = Vec::with_capacity(n);
        let step = total / n as f64;
        let mut u = rng.uniform64() * step;
        let mut acc = 0.0;
        let mut i = 0;
        for _ in 0..n {
            while acc + w[i] < u && i + 1 < m {
                acc += w[i];
                i += 1;
            }
            out.push(pool[i]);
            u += step;
        }
        out
    }
}

/// Where a worker thread gets its worlds from.
enum WorldSource<'a> {
    /// A fixed list, split across threads.
    Fixed(&'a [[u64; 4]]),
    /// Resample from a weighted pool until the deadline.
    Pool(&'a [[u64; 4]], Instant),
    /// Fresh uniform worlds until the deadline.
    Uniform(Instant),
}

use std::time::{Duration, Instant};

/// Roll out every candidate on a set of worlds (common random numbers per world).
/// Returns one row of `cands.len()` outcomes per world.
fn run_worlds(
    roll_model: &Arc<Model>,
    extra: &[Arc<Model>],
    fixed_seats: Option<[u8; 4]>,
    cfg: &SearchConfig,
    info: &Info,
    cands: &[u32],
    src: &WorldSource,
    seeds: &[u64],
) -> Vec<Vec<f32>> {
    let me = info.me as usize;
    let k = cands.len();
    let nthreads = seeds.len();
    let results: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..nthreads)
            .map(|ti| {
                let roll_model = roll_model.clone();
                let extra: Vec<Arc<Model>> = extra.to_vec();
                let seed = seeds[ti];
                s.spawn(move || {
                    let mut rng = Rng::new(seed);
                    let mut rows: Vec<Vec<f32>> = Vec::new();
                    let chunk = cfg.batch.max(1);
                    let mut roller = Roller { eval: NetEval::new(roll_model.clone()), legal: Vec::with_capacity(128) };
                    let mut broller = (cfg.batch > 0).then(|| {
                        let mut b = BatchRoller::new(roll_model);
                        b.extra = extra.clone();
                        b
                    });
                    let mut first = true;
                    let mut last_chunk = Duration::ZERO;
                    loop {
                        let t0 = Instant::now();
                        let worlds: Vec<[u64; 4]> = match src {
                            WorldSource::Fixed(ws) => {
                                if !first {
                                    break;
                                }
                                ws.iter().skip(ti).step_by(nthreads).copied().collect()
                            }
                            WorldSource::Pool(pw, dl) => {
                                if !first && t0 + last_chunk >= *dl {
                                    break;
                                }
                                (0..chunk).map(|_| pw[rng.below(pw.len() as u32) as usize]).collect()
                            }
                            WorldSource::Uniform(dl) => {
                                if !first && t0 + last_chunk >= *dl {
                                    break;
                                }
                                (0..chunk).map(|_| sample_world(info, &mut rng)).collect()
                            }
                        };
                        first = false;
                        if worlds.is_empty() {
                            break;
                        }
                        if let Some(br) = broller.as_mut() {
                            for wchunk in worlds.chunks(chunk) {
                                let mut games = Vec::with_capacity(wchunk.len() * k);
                                let mut rngs = Vec::with_capacity(wchunk.len() * k);
                                for w in wchunk {
                                    let base = Game::from_info(info, *w);
                                    let rs = rng.next_u64();
                                    for &mv in cands {
                                        let mut g = base;
                                        g.step(mv);
                                        games.push(g);
                                        rngs.push(Rng::new(rs));
                                    }
                                }
                                let mes = vec![me as u8; games.len()];
                                let mut seat_model: Vec<[u8; 4]> = Vec::new();
                                if let Some(fs) = fixed_seats {
                                    seat_model = vec![fs; games.len()];
                                } else if !br.extra.is_empty() {
                                    // Per world: each opponent seat gets a model drawn from {main, extra...}.
                                    let nm = 1 + br.extra.len() as u32;
                                    for _ in wchunk {
                                        let mut sm = [0u8; 4];
                                        for (p, m) in sm.iter_mut().enumerate() {
                                            if p != me {
                                                *m = if cfg.mix_only { 1 + rng.below(nm - 1) as u8 } else { rng.below(nm) as u8 };
                                            }
                                        }
                                        for _ in 0..k {
                                            seat_model.push(sm);
                                        }
                                    }
                                }
                                let out = br.rollout_mixed(&mut games, &mes, &seat_model, cfg.depth, cfg.rtemp, cfg.lw, &mut rngs);
                                for row in out.chunks(k) {
                                    rows.push(row.to_vec());
                                }
                            }
                        } else {
                            for w in &worlds {
                                let base = Game::from_info(info, *w);
                                let roll_seed = rng.next_u64();
                                let mut row = Vec::with_capacity(k);
                                for &mv in cands {
                                    let mut g = base;
                                    g.step(mv);
                                    let mut r2 = Rng::new(roll_seed);
                                    row.push(roller.rollout(g, me, cfg, &mut r2));
                                }
                                rows.push(row);
                            }
                        }
                        last_chunk = t0.elapsed();
                    }
                    rows
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().flatten().collect()
}

impl Agent for SearchAgent {
    fn act(&mut self, info: &Info, hist: &[Action], legal: &[u32], rng: &mut Rng) -> u32 {
        self.last_stats.clear();
        if legal.len() == 1 {
            return legal[0];
        }
        let start = Instant::now();
        let cands = self.candidates(info, legal);
        if cands.len() == 1 {
            return cands[0].0;
        }
        let cfg = self.cfg.clone();
        let nthreads = cfg.threads.max(1);
        let moves: Vec<u32> = cands.iter().map(|c| c.0).collect();
        let roll_model = self.roll_model.clone();
        // Bayesian model selection per opponent: "plays like me" (rollout net) vs the learned opponent model.
        let mut sel_data: Option<(Vec<[u64; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>)> = None;
        let seat_choice: Option<[u8; 4]> = if cfg.select > 0 && !self.opp_models.is_empty() {
            let mut choice = [0u8; 4];
            if !hist.is_empty() {
                let ws: Vec<[u64; 4]> = (0..cfg.select).map(|_| sample_world(info, rng)).collect();
                let mut bufs = crate::batch::BatchBufs::default();
                let self_model = if self.has_selfnet { self.opp_models[1].clone() } else { self.roll_model.clone() };
                let (a, nd) = crate::batch::history_loglik_per_player(&self_model, info, hist, &ws, &mut bufs);
                let (b, _) = crate::batch::history_loglik_per_player(&self.opp_models[0], info, hist, &ws, &mut bufs);
                let lme = |rows: &[[f32; 4]], p: usize| {
                    let mx = rows.iter().map(|r| r[p]).fold(f32::NEG_INFINITY, f32::max);
                    mx + (rows.iter().map(|r| ((r[p] - mx) as f64).exp()).sum::<f64>() / rows.len() as f64).ln() as f32
                };
                // New game detected: fold the previous game's per-decision advantages into the table prior.
                if hist.len() < self.last_hist_len && self.game_rates_n > 0 {
                    let r = self.game_rates_sum / self.game_rates_n as f32;
                    self.table_rate = if self.table_seen { 0.7 * self.table_rate + 0.3 * r } else { r };
                    self.table_seen = true;
                }
                self.game_rates_sum = 0.0;
                self.game_rates_n = 0;
                let k = if self.table_seen { cfg.prior_k } else { 0.0 };
                for p in 0..4 {
                    if p == info.me as usize {
                        continue;
                    }
                    let adv = lme(&b, p) - lme(&a, p);
                    if nd[p] >= 1.0 {
                        self.game_rates_sum += adv / nd[p];
                        self.game_rates_n += 1;
                    }
                    // Margin is per observed (non-forced) decision; the table prior counts as `k` extra decisions.
                    if adv + k * self.table_rate > cfg.select_margin * (nd[p] + k) {
                        choice[p] = 1;
                    } else if self.has_selfnet {
                        choice[p] = 2;
                    }
                }
                sel_data = Some((ws, a, b));
            } else {
                // First decision of a game: only the table prior is available.
                let opp_like = self.table_seen && self.table_rate > cfg.select_margin;
                for p in 0..4 {
                    if p != info.me as usize {
                        choice[p] = if opp_like { 1 } else if self.has_selfnet { 2 } else { 0 };
                    }
                }
            }
            if hist.len() < self.last_hist_len && hist.is_empty() && self.game_rates_n > 0 {
                let r = self.game_rates_sum / self.game_rates_n as f32;
                self.table_rate = if self.table_seen { 0.7 * self.table_rate + 0.3 * r } else { r };
                self.table_seen = true;
                self.game_rates_n = 0;
                self.game_rates_sum = 0.0;
            }
            self.last_hist_len = hist.len();
            self.last_choice = choice;
            Some(choice)
        } else {
            None
        };
        // Belief over hidden hands using the *selected* model for each opponent (bsel=1).
        let belief_worlds: Option<Vec<[u64; 4]>> = match (&sel_data, seat_choice) {
            (Some((ws, a, b)), Some(choice)) if cfg.bsel => {
                let me = info.me as usize;
                let ll: Vec<f64> = (0..ws.len())
                    .map(|w| {
                        (0..4).filter(|&p| p != me).map(|p| if choice[p] == 1 { b[w][p] } else { a[w][p] } as f64).sum::<f64>()
                    })
                    .collect();
                let wts = temper_weights(&ll, cfg.bbeta);
                let n = if cfg.time_ms > 0.0 { cfg.pool } else { cfg.worlds };
                let total: f64 = wts.iter().sum();
                let step = total / n as f64;
                let mut u = rng.uniform64() * step;
                let (mut acc, mut i) = (0.0, 0usize);
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    while acc + wts[i] < u && i + 1 < ws.len() {
                        acc += wts[i];
                        i += 1;
                    }
                    out.push(ws[i]);
                    u += step;
                }
                Some(out)
            }
            _ => None,
        };
        // Per candidate: sum of outcomes and count over all worlds it was evaluated on.
        let mut sums = vec![0f64; cands.len()];
        let mut counts = vec![0usize; cands.len()];
        if cfg.time_ms <= 0.0 {
            let worlds = match &belief_worlds {
                Some(bw) => bw.clone(),
                None => self.sample_worlds(info, hist, cfg.worlds, rng),
            };
            let seeds: Vec<u64> = (0..nthreads).map(|_| rng.next_u64()).collect();
            let rows = run_worlds(&roll_model, &self.opp_models, seat_choice, &cfg, info, &moves, &WorldSource::Fixed(&worlds), &seeds);
            for r in &rows {
                for (c, v) in r.iter().enumerate() {
                    sums[c] += *v as f64;
                    counts[c] += 1;
                }
            }
        } else {
            let deadline = start + Duration::from_secs_f64(cfg.time_ms / 1000.0);
            let pool = match belief_worlds {
                Some(bw) => Some(bw),
                None => (cfg.belief > 0 && !hist.is_empty()).then(|| self.sample_worlds(info, hist, cfg.pool, rng)),
            };
            let src_until = |dl: Instant| match &pool {
                Some(p) => WorldSource::Pool(p, dl),
                None => WorldSource::Uniform(dl),
            };
            let mut active: Vec<usize> = (0..cands.len()).collect();
            if cfg.prune > 0.0 && cands.len() > 2 {
                // Phase 1: all candidates; then drop those clearly worse than the leader.
                let now = Instant::now();
                let p1 = now + (deadline - now).mul_f64(cfg.prune_frac);
                let seeds: Vec<u64> = (0..nthreads).map(|_| rng.next_u64()).collect();
                let rows = run_worlds(&roll_model, &self.opp_models, seat_choice, &cfg, info, &moves, &src_until(p1), &seeds);
                for r in &rows {
                    for (c, v) in r.iter().enumerate() {
                        sums[c] += *v as f64;
                        counts[c] += 1;
                    }
                }
                let n = rows.len().max(1) as f64;
                let best = (0..cands.len()).max_by(|&a, &b| sums[a].partial_cmp(&sums[b]).unwrap()).unwrap();
                active = (0..cands.len())
                    .filter(|&c| {
                        if c == best {
                            return true;
                        }
                        let d: Vec<f64> = rows.iter().map(|r| (r[c] - r[best]) as f64).collect();
                        let mean = d.iter().sum::<f64>() / n;
                        let var = d.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
                        mean + cfg.prune * (var / n).sqrt() >= 0.0
                    })
                    .collect();
            }
            if active.len() > 1 {
                let sub: Vec<u32> = active.iter().map(|&c| moves[c]).collect();
                let seeds: Vec<u64> = (0..nthreads).map(|_| rng.next_u64()).collect();
                let rows = run_worlds(&roll_model, &self.opp_models, seat_choice, &cfg, info, &sub, &src_until(deadline), &seeds);
                for r in &rows {
                    for (j, v) in r.iter().enumerate() {
                        sums[active[j]] += *v as f64;
                        counts[active[j]] += 1;
                    }
                }
            }
            // Pruned candidates keep their phase-1 means but cannot win unless they are the only option.
            for c in 0..cands.len() {
                if !active.contains(&c) {
                    sums[c] = f64::NEG_INFINITY;
                }
            }
        }
        let mut best = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (ci, &(mv, p)) in cands.iter().enumerate() {
            let mean = sums[ci] / counts[ci].max(1) as f64;
            let score = mean + cfg.prior as f64 * (p.max(1e-6) as f64).ln();
            self.last_stats.push((mv, p, if mean.is_finite() { mean as f32 } else { f32::NAN }, counts[ci] as f32));
            if score > best_score {
                best_score = score;
                best = ci;
            }
        }
        cands[best].0
    }

    fn name(&self) -> String {
        self.label.clone()
    }
}

pub fn parse_search_config(s: &str) -> (SearchConfig, String, Option<String>, Vec<String>, Option<String>) {
    let mut cfg = SearchConfig::default();
    let mut net = String::new();
    let mut rollnet = None;
    let mut mix = Vec::new();
    let mut selfnet = None;
    for kv in s.split('+') {
        let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("bad search option {kv}"));
        match k {
            "net" => net = v.to_string(),
            "rollnet" => rollnet = Some(v.to_string()),
            "mix" => mix = v.split('|').map(|x| x.to_string()).collect(),
            "selfnet" => selfnet = Some(v.to_string()),
            "worlds" => cfg.worlds = v.parse().unwrap(),
            "k" => cfg.topk = v.parse().unwrap(),
            "rtemp" => cfg.rtemp = v.parse().unwrap(),
            "depth" => cfg.depth = v.parse().unwrap(),
            "lw" => cfg.lw = v.parse().unwrap(),
            "threads" => cfg.threads = v.parse().unwrap(),
            "prior" => cfg.prior = v.parse().unwrap(),
            "belief" => cfg.belief = v.parse().unwrap(),
            "minp" => cfg.min_prob = v.parse().unwrap(),
            "ms" => cfg.time_ms = v.parse().unwrap(),
            "batch" => cfg.batch = v.parse().unwrap(),
            "bbeta" => cfg.bbeta = v.parse().unwrap(),
            "pool" => cfg.pool = v.parse().unwrap(),
            "prune" => cfg.prune = v.parse().unwrap(),
            "pfrac" => cfg.prune_frac = v.parse().unwrap(),
            "diag_smart" => cfg.diag = if v == "1" { 1 } else { 0 },
            "diag" => cfg.diag = match v { "smart" => 1, "greedy" => 2, "random" => 3, _ => 0 },
            "mixonly" => cfg.mix_only = v == "1",
            "select" => cfg.select = v.parse().unwrap(),
            "smargin" => cfg.select_margin = v.parse().unwrap(),
            "tprior" => cfg.prior_k = v.parse().unwrap(),
            "bsel" => cfg.bsel = v == "1",
            other => panic!("unknown search option {other}"),
        }
    }
    (cfg, net, rollnet, mix, selfnet)
}

pub fn make_search_agent(parts: &[&str], cache: &mut ModelCache, spec: &str) -> Box<dyn Agent> {
    Box::new(build_search_agent(parts, cache, spec))
}

pub fn build_search_agent(parts: &[&str], cache: &mut ModelCache, spec: &str) -> SearchAgent {
    let (cfg, net, rollnet, mix, selfnet) = parse_search_config(&parts.join(":"));
    let model = cache.get(&net);
    let roll_model = rollnet.map(|p| cache.get(&p)).unwrap_or_else(|| model.clone());
    let mut opp_models: Vec<Arc<Model>> = mix.iter().map(|p| cache.get(p)).collect();
    let has_selfnet = selfnet.is_some();
    if let Some(sn) = selfnet {
        assert_eq!(opp_models.len(), 1, "selfnet requires exactly one mix (opponent) model");
        opp_models.push(cache.get(&sn));
    }
    SearchAgent { root: NetEval::new(model), roll_model, opp_models, last_choice: [0; 4], has_selfnet, table_rate: 0.0, table_seen: false, game_rates_sum: 0.0, game_rates_n: 0, last_hist_len: 0, cfg, label: spec.to_string(), last_stats: Vec::new() }
}

/// Offline judge: mean rollout outcome of each candidate over `n` uniform worlds consistent with `info`
/// (win = 1; a loss scores -cfg.lw * cards / 13, so lw = 0 gives a win probability). Opponents in the
/// rollouts play the rollout net, or the smart heuristic when `cfg.diag == 1` (unbatched path, `cfg.batch = 0`).
pub fn judge_q(roll_model: &Arc<Model>, cfg: &SearchConfig, info: &Info, cands: &[u32], n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let worlds: Vec<[u64; 4]> = (0..n).map(|_| sample_world(info, &mut rng)).collect();
    let seeds: Vec<u64> = (0..cfg.threads.max(1)).map(|_| rng.next_u64()).collect();
    let rows = run_worlds(roll_model, &[], None, cfg, info, cands, &WorldSource::Fixed(&worlds), &seeds);
    let mut sums = vec![0f64; cands.len()];
    for r in &rows {
        for (c, v) in r.iter().enumerate() {
            sums[c] += *v as f64;
        }
    }
    sums.iter().map(|s| (s / rows.len().max(1) as f64) as f32).collect()
}
