//! Batched network inference (Apple Accelerate sgemm) and lockstep rollouts.

use std::sync::Arc;

use crate::features::{action_dim, encode_action, encode_state, spec, state_dim};
use crate::game::Game;
use crate::nn::{Dense, Model};
use crate::rng::Rng;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;

/// y[rows x out] = x[rows x in] * W^T + b, then optional ReLU.
fn dense_batch(d: &Dense, x: &[f32], rows: usize, y: &mut Vec<f32>, relu: bool) {
    y.resize(rows * d.out, 0.0);
    for r in 0..rows {
        y[r * d.out..(r + 1) * d.out].copy_from_slice(&d.b);
    }
    if rows == 0 {
        return;
    }
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            rows as i32,
            d.out as i32,
            d.inp as i32,
            1.0,
            x.as_ptr(),
            d.inp as i32,
            d.wt.as_ptr(),
            d.out as i32,
            1.0,
            y.as_mut_ptr(),
            d.out as i32,
        );
    }
    if relu {
        for v in y.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

/// Dense layer on u8 feature rows: x = u8 * scale materialised as f32, then sgemm.
fn u8_batch(d: &Dense, x: &[u8], scale: &[f32], rows: usize, tmp: &mut Vec<f32>, y: &mut Vec<f32>, bias: bool, relu: bool) {
    tmp.resize(rows * d.inp, 0.0);
    for r in 0..rows {
        let xr = &x[r * d.inp..(r + 1) * d.inp];
        let tr = &mut tmp[r * d.inp..(r + 1) * d.inp];
        for i in 0..d.inp {
            tr[i] = xr[i] as f32 * scale[i];
        }
    }
    dense_batch(d, tmp, rows, y, relu);
    if !bias {
        // pa has no bias in the model (its b is zeros), so nothing to undo.
        debug_assert!(d.b.iter().all(|&b| b == 0.0));
    }
}

#[derive(Default)]
pub struct BatchBufs {
    h: Vec<f32>,
    h2: Vec<f32>,
    ph: Vec<f32>,
    z: Vec<f32>,
    z2: Vec<f32>,
    tmp: Vec<f32>,
}

/// Values [rows] and logits [cands] for a batch; `owner[c]` is the row of candidate c.
pub fn forward_batch(
    m: &Model,
    states: &[u8],
    rows: usize,
    cands: &[u8],
    owner: &[u32],
    bufs: &mut BatchBufs,
    values: &mut Vec<f32>,
    logits: &mut Vec<f32>,
) {
    let sp = spec();
    let scale = if m.ext { &sp.ext_scale } else { &sp.state_scale };
    u8_batch(&m.tower[0], states, scale, rows, &mut bufs.tmp, &mut bufs.h, true, true);
    for d in &m.tower[1..] {
        dense_batch(d, &bufs.h, rows, &mut bufs.h2, true);
        std::mem::swap(&mut bufs.h, &mut bufs.h2);
    }
    let hid = m.hidden;
    values.clear();
    for r in 0..rows {
        values.push(m.value.b[0] + crate::nn::dot(&m.value.wt, &bufs.h[r * hid..(r + 1) * hid]));
    }
    dense_batch(&m.ph, &bufs.h, rows, &mut bufs.ph, false);
    let nc = owner.len();
    u8_batch(&m.pa, cands, &sp.action_scale, nc, &mut bufs.tmp, &mut bufs.z, false, false);
    let j = m.joint;
    for c in 0..nc {
        let o = owner[c] as usize;
        let zr = &mut bufs.z[c * j..(c + 1) * j];
        let pr = &bufs.ph[o * j..(o + 1) * j];
        for (z, p) in zr.iter_mut().zip(pr) {
            *z += p;
            if *z < 0.0 {
                *z = 0.0;
            }
        }
    }
    let nh = m.head.len();
    for d in &m.head[..nh - 1] {
        dense_batch(d, &bufs.z, nc, &mut bufs.z2, true);
        std::mem::swap(&mut bufs.z, &mut bufs.z2);
    }
    let last = &m.head[nh - 1];
    let w = last.inp;
    logits.clear();
    for c in 0..nc {
        logits.push(last.b[0] + crate::nn::dot(&last.wt[..w], &bufs.z[c * w..(c + 1) * w]));
    }
}

/// Runs many games in lockstep, batching every network decision.
pub struct BatchRoller {
    pub model: Arc<Model>,
    pub extra: Vec<Arc<Model>>,
    bufs: BatchBufs,
    states: Vec<u8>,
    cands: Vec<u8>,
    owner: Vec<u32>,
    values: Vec<f32>,
    logits: Vec<f32>,
    legal: Vec<Vec<u32>>,
}

impl BatchRoller {
    pub fn new(model: Arc<Model>) -> Self {
        BatchRoller {
            model,
            extra: Vec::new(),
            bufs: BatchBufs::default(),
            states: Vec::new(),
            cands: Vec::new(),
            owner: Vec::new(),
            values: Vec::new(),
            logits: Vec::new(),
            legal: Vec::new(),
        }
    }

    /// Play every game to completion (or truncation) and return `me[i]`'s outcome per game.
    /// depth < 0: play to the end. Otherwise stop at me's `depth`-th future decision and use the value head.
    pub fn rollout(&mut self, games: &mut [Game], me: &[u8], depth: i32, temp: f32, lw: f32, rngs: &mut [Rng]) -> Vec<f32> {
        self.rollout_mixed(games, me, &[], depth, temp, lw, rngs)
    }

    /// Like `rollout`, but `seat_model[i][seat]` selects which model plays each seat of game i
    /// (0 = `self.model`, j = `self.extra[j-1]`). Empty = main model everywhere.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_mixed(&mut self, games: &mut [Game], me: &[u8], seat_model: &[[u8; 4]], depth: i32, temp: f32, lw: f32, rngs: &mut [Rng]) -> Vec<f32> {
        let n = games.len();
        let (sd, ad) = (state_dim(), action_dim());
        let mut out = vec![f32::NAN; n];
        let mut my_dec = vec![0i32; n];
        let mut active: Vec<usize> = (0..n).collect();
        self.legal.resize_with(n, Vec::new);
        let mut legal_turn = vec![255u8; n];
        let mut need: Vec<usize> = Vec::with_capacity(n);
        let mut trunc: Vec<bool> = Vec::with_capacity(n);
        while !active.is_empty() {
            need.clear();
            trunc.clear();
            // Advance forced moves; collect games needing a network call.
            active.retain(|&i| {
                let g = &mut games[i];
                loop {
                    if g.done {
                        let m = me[i] as usize;
                        out[i] = if g.winner as usize == m { 1.0 } else { -lw * g.count(m) as f32 / 13.0 };
                        return false;
                    }
                    g.legal_moves(&mut self.legal[i]);
                    if self.legal[i].len() == 1 {
                        g.step(self.legal[i][0]);
                        continue;
                    }
                    legal_turn[i] = g.turn;
                    break;
                }
                true
            });
            for &i in &active {
                let g = &games[i];
                let is_me = g.turn == me[i];
                let t = is_me && depth >= 0 && my_dec[i] >= depth;
                if is_me && !t {
                    my_dec[i] += 1;
                }
                need.push(i);
                trunc.push(t);
            }
            if need.is_empty() {
                break;
            }
            let mut finished = Vec::new();
            let nmodels = 1 + self.extra.len();
            // Decide every row's model before any game is stepped (stepping changes `turn`).
            let row_model: Vec<usize> = need
                .iter()
                .map(|&i| if seat_model.is_empty() { 0 } else { seat_model[i][games[i].turn as usize] as usize })
                .collect();
            for mi in 0..nmodels {
                // Rows whose acting seat is played by model `mi`.
                let group: Vec<(usize, bool)> = need
                    .iter()
                    .zip(&trunc)
                    .zip(&row_model)
                    .filter(|(_, m)| **m == mi)
                    .map(|((&i, &t), _)| (i, t))
                    .collect();
                if group.is_empty() {
                    continue;
                }
                let rows = group.len();
                let model = if mi == 0 { self.model.clone() } else { self.extra[mi - 1].clone() };
                let sdm = if model.ext { crate::features::ext_state_dim() } else { sd };
                self.states.resize(rows * sdm, 0);
                self.cands.clear();
                self.owner.clear();
                for (r, &(i, t)) in group.iter().enumerate() {
                    let info = games[i].info();
                    if model.ext {
                        crate::features::encode_state_ext(&info, &mut self.states[r * sdm..(r + 1) * sdm]);
                    } else {
                        encode_state(&info, &mut self.states[r * sdm..(r + 1) * sdm]);
                    }
                    if t {
                        continue;
                    }
                    for &mv in &self.legal[i] {
                        let off = self.cands.len();
                        self.cands.resize(off + ad, 0);
                        encode_action(&info, mv, &mut self.cands[off..off + ad]);
                        self.owner.push(r as u32);
                    }
                }
                forward_batch(&model, &self.states, rows, &self.cands, &self.owner, &mut self.bufs, &mut self.values, &mut self.logits);
                let mut c = 0;
                for (r, &(i, t)) in group.iter().enumerate() {
                    if t {
                        out[i] = self.values[r];
                        finished.push(i);
                        continue;
                    }
                    let k = self.legal[i].len();
                    let lg = &self.logits[c..c + k];
                    c += k;
                    let idx = if temp <= 0.0 {
                        let mut b = 0;
                        for j in 1..k {
                            if lg[j] > lg[b] {
                                b = j;
                            }
                        }
                        b
                    } else {
                        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0;
                        let mut ps = [0f32; 512];
                        let ps = &mut ps[..k.min(512)];
                        for (j, p) in ps.iter_mut().enumerate() {
                            *p = ((lg[j] - mx) / temp).exp();
                            sum += *p;
                        }
                        let u = rngs[i].uniform() * sum;
                        let mut acc = 0.0;
                        let mut pick = k - 1;
                        for (j, p) in ps.iter().enumerate() {
                            acc += p;
                            if u < acc {
                                pick = j;
                                break;
                            }
                        }
                        pick
                    };
                    assert_eq!(games[i].turn, legal_turn[i], "stale legal list in rollout");
                    games[i].step(self.legal[i][idx]);
                }
            }
            if !finished.is_empty() {
                active.retain(|i| !finished.contains(i));
            }
        }
        out
    }
}

/// Log-likelihood of the opponents' public actions under the policy for each hypothesised
/// world (current hands), replaying all worlds in lockstep with batched inference.
pub fn history_loglik_batch(
    model: &Model,
    info: &crate::info::Info,
    hist: &[crate::info::Action],
    worlds: &[[u64; 4]],
    bufs: &mut BatchBufs,
) -> Vec<f32> {
    history_loglik_per_player(model, info, hist, worlds, bufs).0.iter().map(|r| r.iter().sum()).collect()
}

/// Per world, per player: log-likelihood of that player's non-forced public actions under `model`.
pub fn history_loglik_per_player(
    model: &Model,
    info: &crate::info::Info,
    hist: &[crate::info::Action],
    worlds: &[[u64; 4]],
    bufs: &mut BatchBufs,
) -> (Vec<[f32; 4]>, [f32; 4]) {
    let sd = if model.ext { crate::features::ext_state_dim() } else { state_dim() };
    let ad = action_dim();
    let me = info.me as usize;
    let n = worlds.len();
    let mut games: Vec<Game> = worlds
        .iter()
        .map(|w| {
            let mut init = [0u64; 4];
            for p in 0..4 {
                init[p] = w[p] | info.played[p];
            }
            Game::from_hands(init)
        })
        .collect();
    let mut ll = vec![[0f32; 4]; n];
    let mut decisions = [0f32; 4];
    let mut legal = Vec::with_capacity(128);
    let mut states = Vec::new();
    let mut cands = Vec::new();
    let mut owner = Vec::new();
    let mut chosen_flat: Vec<(usize, usize, usize)> = Vec::new(); // (world, cand_start, count/chosen)
    let mut chosen_idx = Vec::new();
    let (mut values, mut logits) = (Vec::new(), Vec::new());
    for a in hist {
        let p = a.actor as usize;
        if p != me {
            states.clear();
            cands.clear();
            owner.clear();
            chosen_flat.clear();
            chosen_idx.clear();
            for (wi, g) in games.iter().enumerate() {
                g.legal_moves(&mut legal);
                if legal.len() <= 1 {
                    continue;
                }
                let info_p = g.info();
                let r = chosen_flat.len();
                let off = states.len();
                states.resize(off + sd, 0);
                if model.ext {
                    crate::features::encode_state_ext(&info_p, &mut states[off..]);
                } else {
                    encode_state(&info_p, &mut states[off..]);
                }
                let cs = owner.len();
                for &m in &legal {
                    let o = cands.len();
                    cands.resize(o + ad, 0);
                    encode_action(&info_p, m, &mut cands[o..]);
                    owner.push(r as u32);
                }
                let ci = legal.iter().position(|&m| m == a.mv).unwrap_or(0);
                chosen_flat.push((wi, cs, legal.len()));
                chosen_idx.push(ci);
            }
            if !chosen_flat.is_empty() {
                forward_batch(model, &states, chosen_flat.len(), &cands, &owner, bufs, &mut values, &mut logits);
                for (r, &(wi, cs, k)) in chosen_flat.iter().enumerate() {
                    let lg = &logits[cs..cs + k];
                    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let lse = mx + lg.iter().map(|l| (l - mx).exp()).sum::<f32>().ln();
                    ll[wi][p] += (lg[chosen_idx[r]] - lse).max(-14.0);
                    decisions[p] += 1.0 / n as f32;
                }
            }
        }
        for g in games.iter_mut() {
            g.step(a.mv);
        }
    }
    (ll, decisions)
}
