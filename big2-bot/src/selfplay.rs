//! Self-play data generation for PPO.

use std::sync::Arc;

use crate::agent::{Agent, NetEval, make_agent, ModelCache};
use crate::features::{action_dim, state_dim};
use crate::game::Game;
use crate::info::Action;
use crate::nn::Model;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    pub games: usize,
    pub threads: usize,
    pub seed: u64,
    pub temp: f32,
    pub gamma: f32,
    pub lam: f32,
    /// Loser reward = -loss_card_weight * cards_left / 13. Winner = +1.
    pub loss_card_weight: f32,
    /// (spec, weight) pool of opponents; "self" means the learner itself.
    pub pool: Vec<(String, f32)>,
    /// When an opponent from the pool is used, how many learner seats (1 or 2).
    pub learner_seats_vs_pool: usize,
}

#[derive(Default)]
pub struct Traj {
    pub states: Vec<u8>,
    pub cands: Vec<u8>,
    pub cand_start: Vec<u32>,
    pub cand_count: Vec<u32>,
    pub chosen: Vec<u32>,
    pub logp: Vec<f32>,
    pub value: Vec<f32>,
    pub adv: Vec<f32>,
    pub ret: Vec<f32>,
    pub seat: Vec<u8>,
    pub game: Vec<u32>,
    /// Hidden hands of the other players (relative 1..3) for a privileged critic: [n x 156].
    pub others: Vec<u8>,
    /// Index of the same seat's next decision in this game (u32::MAX if last).
    pub next_idx: Vec<u32>,
    /// Terminal reward of the deciding seat.
    pub reward: Vec<f32>,
    // Per-game stats.
    pub games: u32,
    pub learner_wins: f32,
    pub learner_games: f32,
    pub opp_games: Vec<(String, f32, f32)>,
    pub game_len: u64,
}

impl Traj {
    fn append(&mut self, mut o: Traj) {
        let cand_off = (self.cands.len() / action_dim().max(1)) as u32;
        let game_off = self.games;
        self.states.append(&mut o.states);
        self.cands.append(&mut o.cands);
        self.cand_start.extend(o.cand_start.iter().map(|s| s + cand_off));
        self.cand_count.append(&mut o.cand_count);
        self.chosen.append(&mut o.chosen);
        self.logp.append(&mut o.logp);
        self.value.append(&mut o.value);
        self.adv.append(&mut o.adv);
        self.ret.append(&mut o.ret);
        self.seat.append(&mut o.seat);
        self.game.extend(o.game.iter().map(|g| g + game_off));
        let dec_off = self.reward.len() as u32;
        self.others.append(&mut o.others);
        self.next_idx.extend(o.next_idx.iter().map(|&x| if x == u32::MAX { x } else { x + dec_off }));
        self.reward.append(&mut o.reward);
        self.games += o.games;
        self.learner_wins += o.learner_wins;
        self.learner_games += o.learner_games;
        self.game_len += o.game_len;
        for (name, g, w) in o.opp_games {
            if let Some(e) = self.opp_games.iter_mut().find(|e| e.0 == name) {
                e.1 += g;
                e.2 += w;
            } else {
                self.opp_games.push((name, g, w));
            }
        }
    }
}

fn pick_pool(pool: &[(String, f32)], rng: &mut Rng) -> usize {
    let total: f32 = pool.iter().map(|p| p.1).sum();
    let mut u = rng.uniform() * total;
    for (i, p) in pool.iter().enumerate() {
        if u < p.1 {
            return i;
        }
        u -= p.1;
    }
    pool.len() - 1
}

fn worker(model: Arc<Model>, cache: ModelCache, cfg: &SelfPlayConfig, games: usize, seed: u64) -> Traj {
    let mut cache = cache;
    let mut rng = Rng::new(seed);
    let mut net = NetEval::new(model);
    let mut opp_agents: Vec<Option<Box<dyn Agent>>> = cfg
        .pool
        .iter()
        .map(|(s, _)| if s == "self" { None } else { Some(make_agent(s, &mut cache)) })
        .collect();
    let (sd, ad) = (state_dim(), action_dim());
    let mut tr = Traj::default();
    let mut legal = Vec::with_capacity(256);
    let mut hist: Vec<Action> = Vec::with_capacity(256);
    for gi in 0..games {
        let mut g = Game::random_deal(&mut rng);
        let pi = pick_pool(&cfg.pool, &mut rng);
        let mut learner = [true; 4];
        if opp_agents[pi].is_some() {
            learner = [false; 4];
            let first = rng.below(4) as usize;
            learner[first] = true;
            if cfg.learner_seats_vs_pool >= 2 {
                learner[(first + 2) % 4] = true;
            }
        }
        hist.clear();
        let start_dec = tr.chosen.len();
        let mut last_dec = [u32::MAX; 4];
        while !g.done {
            g.legal_moves(&mut legal);
            let p = g.turn as usize;
            let mv = if legal.len() == 1 {
                legal[0]
            } else if learner[p] {
                let info = g.info();
                let v = net.run(&info, &legal);
                net.softmax(cfg.temp);
                let idx = net.sample(&mut rng);
                tr.states.extend_from_slice(&net.state);
                tr.cand_start.push((tr.cands.len() / ad) as u32);
                tr.cand_count.push(legal.len() as u32);
                tr.cands.extend_from_slice(&net.cands);
                tr.chosen.push(idx as u32);
                tr.logp.push(net.probs[idx].max(1e-12).ln());
                tr.value.push(v);
                tr.seat.push(p as u8);
                tr.game.push(gi as u32);
                for rel in 1..4 {
                    let h = g.hands[(p + rel) % 4];
                    for c in 0..52 {
                        tr.others.push(((h >> c) & 1) as u8);
                    }
                }
                let di = (tr.chosen.len() - 1) as u32;
                if last_dec[p] != u32::MAX {
                    tr.next_idx[last_dec[p] as usize] = di;
                }
                tr.next_idx.push(u32::MAX);
                last_dec[p] = di;
                legal[idx]
            } else {
                let info = g.info();
                opp_agents[pi].as_mut().unwrap().act(&info, &hist, &legal, &mut rng)
            };
            hist.push(Action { actor: p as u8, mv });
            g.step(mv);
        }
        tr.game_len += hist.len() as u64;
        // Terminal rewards and GAE per learner seat.
        let mut reward = [0f32; 4];
        for (p, r) in reward.iter_mut().enumerate() {
            *r = if p == g.winner as usize {
                1.0
            } else {
                -cfg.loss_card_weight * g.count(p) as f32 / 13.0
            };
        }
        let n_new = tr.chosen.len() - start_dec;
        tr.adv.resize(tr.chosen.len(), 0.0);
        for i in start_dec..tr.chosen.len() {
            tr.reward.push(reward[tr.seat[i] as usize]);
        }
        tr.ret.resize(tr.chosen.len(), 0.0);
        for p in 0..4 {
            if !learner[p] {
                continue;
            }
            let idxs: Vec<usize> = (start_dec..start_dec + n_new).filter(|&i| tr.seat[i] as usize == p).collect();
            let mut next_v = 0.0f32;
            let mut gae = 0.0f32;
            for (k, &i) in idxs.iter().enumerate().rev() {
                let last = k + 1 == idxs.len();
                let r = if last { reward[p] } else { 0.0 };
                let nv = if last { 0.0 } else { next_v };
                let delta = r + cfg.gamma * nv - tr.value[i];
                gae = delta + cfg.gamma * cfg.lam * if last { 0.0 } else { gae };
                tr.adv[i] = gae;
                tr.ret[i] = gae + tr.value[i];
                next_v = tr.value[i];
            }
            tr.learner_games += 1.0;
            if g.winner as usize == p {
                tr.learner_wins += 1.0;
            }
        }
        if opp_agents[pi].is_some() {
            let name = cfg.pool[pi].0.clone();
            let w = learner.iter().enumerate().filter(|(p, l)| **l && *p == g.winner as usize).count() as f32;
            let lg = learner.iter().filter(|l| **l).count() as f32;
            if let Some(e) = tr.opp_games.iter_mut().find(|e| e.0 == name) {
                e.1 += lg;
                e.2 += w;
            } else {
                tr.opp_games.push((name, lg, w));
            }
        }
        tr.games += 1;
    }
    debug_assert_eq!(tr.states.len(), tr.chosen.len() * net.model.input_dim());
    let _ = sd;
    tr
}

pub fn run_selfplay(model: Arc<Model>, cache: &ModelCache, cfg: &SelfPlayConfig) -> Traj {
    let threads = cfg.threads.max(1);
    let per = cfg.games.div_ceil(threads);
    let results: Vec<Traj> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let model = model.clone();
                let cache = cache.clone();
                let n = per.min(cfg.games.saturating_sub(t * per));
                let seed = cfg.seed.wrapping_mul(1_000_003).wrapping_add(t as u64 * 7919 + 1);
                s.spawn(move || worker(model, cache, cfg, n, seed))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all = Traj::default();
    for r in results {
        all.append(r);
    }
    all
}
