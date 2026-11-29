//! `smart_v2`: a deterministic rule-based Big 2 player (no search, no network, no randomness).
//!
//! Uses only legal information (own hand + public history summarised in `Info`):
//! 1. **Card counting.** For every combo size it lists the combos the *unseen* cards could form, so it knows how
//!    many unseen combos beat any of its own ("beaters"); a combo with no beaters is a *winner*.
//! 2. **Hand planning.** An exact dynamic programme over all subsets of the hand finds the partition into
//!    singles / pairs / triples / five-card hands with the lowest cost, where each combo costs one turn minus a
//!    credit for how likely it is to win its trick (winners earn the full credit).
//! 3. **Move choice.** Every legal move is scored by the plan cost of the hand it leaves, plus terms for winning
//!    the lead when following, holding back winners early, and danger when an opponent is close to going out.
//!    Special cases: go out when possible; when every remaining combo but one is a winner, cash winners first.
//! All weights live in [`Params`] (overridable from the agent spec for tuning).

use crate::game::{gen_fives, gen_pairs, gen_singles, gen_triples};
use crate::info::Info;
use crate::tables::{NONE, PASS, tables};

#[derive(Clone, Debug)]
pub struct Params {
    /// Credit for a combo's control (1 = winner). Cost of a combo = 1 - lambda * ctrl.
    pub lambda: f32,
    /// Control of a beatable combo = mu * exp(-beaters / tau[class]).
    pub mu: f32,
    pub tau1: f32,
    pub tau2: f32,
    pub tau3: f32,
    pub tau5: f32,
    /// Following: value of (probably) winning the trick, scaled by the move's control.
    pub v_lead: f32,
    /// Following: extra lead value per unit of danger.
    pub v_danger: f32,
    /// Penalty for spending a winner while every opponent still has more than `early` cards.
    pub hold: f32,
    pub early: f32,
    /// Leading: penalty per unit of (1 - ctrl) for leading a size an endangered opponent could go out on.
    pub d_lead: f32,
    /// Passing: penalty when the trick's owner (who leads next if everyone passes) has few cards.
    pub d_pass: f32,
    /// Danger weights for an opponent with 1 / 2 / 3 cards left.
    pub w1: f32,
    pub w2: f32,
    pub w3: f32,
    /// Leading tie-breaks: prefer dumping more cards, and lower combos.
    pub e_cards: f32,
    pub e_low: f32,
}

/// Defaults = coordinate-descent tuned values (`experiments/smart_v2/tune.py`, seed 202, see LOG).
impl Default for Params {
    fn default() -> Self {
        Params {
            lambda: 1.5,
            mu: 1.2,
            tau1: 5.0,
            tau2: 3.0,
            tau3: 2.0,
            tau5: 30.0,
            v_lead: 0.2,
            v_danger: 1.0,
            hold: 0.3,
            early: 6.0,
            d_lead: 1.3333,
            d_pass: 0.5,
            w1: 1.0,
            w2: 0.5,
            w3: 0.2,
            e_cards: 0.02,
            e_low: 0.01,
        }
    }
}

impl Params {
    pub fn set(&mut self, k: &str, v: f32) {
        match k {
            "lambda" => self.lambda = v,
            "mu" => self.mu = v,
            "tau1" => self.tau1 = v,
            "tau2" => self.tau2 = v,
            "tau3" => self.tau3 = v,
            "tau5" => self.tau5 = v,
            "v_lead" => self.v_lead = v,
            "v_danger" => self.v_danger = v,
            "hold" => self.hold = v,
            "early" => self.early = v,
            "d_lead" => self.d_lead = v,
            "d_pass" => self.d_pass = v,
            "w1" => self.w1 = v,
            "w2" => self.w2 = v,
            "w3" => self.w3 = v,
            "e_cards" => self.e_cards = v,
            "e_low" => self.e_low = v,
            other => panic!("unknown smart_v2 param {other}"),
        }
    }

    /// Parse `k=v+k=v...` overrides.
    pub fn from_spec(s: &str) -> Params {
        let mut p = Params::default();
        for kv in s.split('+').filter(|x| !x.is_empty()) {
            let (k, v) = kv.split_once('=').expect("smart_v2 params are k=v");
            p.set(k, v.parse().expect("numeric smart_v2 param"));
        }
        p
    }
}

fn class(ncards: u8) -> usize {
    match ncards {
        1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}

/// Sorted keys of every combo the unseen cards could form, per size class.
struct Unseen {
    keys: [Vec<u32>; 4],
    /// Some opponent holds at least this many cards (per class) — otherwise that class is unbeatable.
    possible: [bool; 4],
}

impl Unseen {
    fn new(info: &Info) -> Unseen {
        let t = tables();
        let u = info.unknown();
        let me = info.me as usize;
        let max_opp = (0..4).filter(|&p| p != me).map(|p| info.counts[p]).max().unwrap_or(0);
        let mut ids = Vec::with_capacity(4096);
        let mut keys: [Vec<u32>; 4] = Default::default();
        gen_singles(u, 0, &mut ids);
        keys[0] = ids.iter().map(|&m| t.key[m as usize]).collect();
        ids.clear();
        gen_pairs(t, u, 0, &mut ids);
        keys[1] = ids.iter().map(|&m| t.key[m as usize]).collect();
        ids.clear();
        gen_triples(t, u, 0, &mut ids);
        keys[2] = ids.iter().map(|&m| t.key[m as usize]).collect();
        ids.clear();
        if max_opp >= 5 {
            gen_fives(t, u, 0, &mut ids);
        }
        keys[3] = ids.iter().map(|&m| t.key[m as usize]).collect();
        for k in keys.iter_mut() {
            k.sort_unstable();
        }
        let possible = [max_opp >= 1, max_opp >= 2, max_opp >= 3, max_opp >= 5];
        Unseen { keys, possible }
    }

    fn beaters(&self, mv: u32) -> usize {
        let t = tables();
        let c = class(t.ncards[mv as usize]);
        if !self.possible[c] {
            return 0;
        }
        let k = t.key[mv as usize];
        let v = &self.keys[c];
        v.len() - v.partition_point(|&x| x <= k)
    }
}

struct Ctx<'a> {
    p: &'a Params,
    unseen: Unseen,
}

impl Ctx<'_> {
    fn ctrl(&self, mv: u32) -> f32 {
        let t = tables();
        let b = self.unseen.beaters(mv);
        if b == 0 {
            return 1.0;
        }
        let tau = match class(t.ncards[mv as usize]) {
            0 => self.p.tau1,
            1 => self.p.tau2,
            2 => self.p.tau3,
            _ => self.p.tau5,
        };
        self.p.mu * (-(b as f32) / tau).exp()
    }

    fn cost(&self, mv: u32) -> f32 {
        1.0 - self.p.lambda * self.ctrl(mv)
    }
}

/// Optimal plan cost for every subset of the hand.
struct Plan {
    cards: Vec<u32>,
    f: Vec<f32>,
    choice: Vec<u32>,
}

impl Plan {
    fn new(hand: u64, ctx: &Ctx) -> Plan {
        let t = tables();
        let mut cards = Vec::with_capacity(13);
        let mut h = hand;
        while h != 0 {
            cards.push(h.trailing_zeros());
            h &= h - 1;
        }
        let n = cards.len();
        let local = |mask: u64| -> usize {
            let mut l = 0usize;
            for (i, &c) in cards.iter().enumerate() {
                if mask >> c & 1 != 0 {
                    l |= 1 << i;
                }
            }
            l
        };
        let mut ids = Vec::with_capacity(512);
        gen_singles(hand, 0, &mut ids);
        gen_pairs(t, hand, 0, &mut ids);
        gen_triples(t, hand, 0, &mut ids);
        gen_fives(t, hand, 0, &mut ids);
        // Combos grouped by their lowest local card.
        let mut by_low: Vec<Vec<(usize, f32, u32)>> = vec![Vec::new(); n];
        for &m in &ids {
            let lm = local(t.mask[m as usize]);
            by_low[lm.trailing_zeros() as usize].push((lm, ctx.cost(m), m));
        }
        let size = 1usize << n;
        let mut f = vec![0f32; size];
        let mut choice = vec![NONE; size];
        for mask in 1..size {
            let low = mask.trailing_zeros() as usize;
            let mut best = f32::INFINITY;
            let mut bc = NONE;
            for &(lm, c, m) in &by_low[low] {
                if lm & !mask == 0 {
                    let v = c + f[mask ^ lm];
                    if v < best {
                        best = v;
                        bc = m;
                    }
                }
            }
            f[mask] = best;
            choice[mask] = bc;
        }
        Plan { cards, f, choice }
    }

    fn local(&self, mask: u64) -> usize {
        let mut l = 0usize;
        for (i, &c) in self.cards.iter().enumerate() {
            if mask >> c & 1 != 0 {
                l |= 1 << i;
            }
        }
        l
    }

    fn cost_of(&self, mask: u64) -> f32 {
        self.f[self.local(mask)]
    }

    /// The combos of the optimal plan for `mask`.
    fn combos(&self, mask: u64) -> Vec<u32> {
        let t = tables();
        let mut out = Vec::new();
        let mut m = mask;
        while m != 0 {
            let c = self.choice[self.local(m)];
            out.push(c);
            m &= !t.mask[c as usize];
        }
        out
    }
}

pub fn smart_v2_move(info: &Info, legal: &[u32], p: &Params) -> u32 {
    if legal.len() == 1 {
        return legal[0];
    }
    let t = tables();
    let me = info.me as usize;
    let hand = info.hand;
    let n = hand.count_ones() as u8;
    // 1. Go out whenever possible.
    if let Some(&m) = legal.iter().find(|&&m| m != PASS && t.ncards[m as usize] == n) {
        return m;
    }
    let ctx = Ctx { p, unseen: Unseen::new(info) };
    let plan = Plan::new(hand, &ctx);
    let opp: Vec<usize> = (1..4).map(|r| (me + r) % 4).collect();
    let min_opp = opp.iter().map(|&q| info.counts[q]).min().unwrap() as f32;
    let danger_w = |k: u8| match k {
        1 => p.w1,
        2 => p.w2,
        3 => p.w3,
        _ => 0.0,
    };
    let danger: f32 = opp.iter().map(|&q| danger_w(info.counts[q])).sum();
    let lead = info.last_move == NONE;

    if lead {
        // 2. Run-out: every planned combo but at most one is a winner → cash a winner first.
        let combos = plan.combos(hand);
        let losers = combos.iter().filter(|&&c| ctx.ctrl(c) < 1.0).count();
        if combos.len() > 1 && losers <= 1 {
            let mut best: Option<(u32, (u8, u32))> = None;
            for &c in &combos {
                if ctx.ctrl(c) >= 1.0 && legal.contains(&c) {
                    // Prefer the biggest combo, then the lowest.
                    let k = (5 - t.ncards[c as usize], t.key[c as usize]);
                    if best.is_none_or(|(_, bk)| k < bk) {
                        best = Some((c, k));
                    }
                }
            }
            if let Some((c, _)) = best {
                return c;
            }
        }
        // 3. Lead the move that leaves the best plan.
        let mut best = (f32::INFINITY, legal[0]);
        for &m in legal {
            let i = m as usize;
            let size = t.ncards[i];
            let ctrl = ctx.ctrl(m);
            let mut s = plan.cost_of(hand & !t.mask[i]);
            // Danger: an opponent whose card count equals this size might go out on it.
            let d: f32 = opp.iter().filter(|&&q| info.counts[q] == size).map(|&q| danger_w(info.counts[q])).sum();
            s += p.d_lead * d * (1.0 - ctrl);
            s -= p.e_cards * size as f32;
            s += p.e_low * (t.key[i] & 0xFF) as f32 / 64.0;
            if s < best.0 {
                best = (s, m);
            }
        }
        return best.1;
    }

    // 4. Following.
    let owner = info.last_actor as usize;
    let mut best = (f32::INFINITY, legal[0]);
    for &m in legal {
        let s = if m == PASS {
            let mut s = plan.cost_of(hand);
            if owner != me {
                s += p.d_pass * danger_w(info.counts[owner]);
            }
            s
        } else {
            let i = m as usize;
            let ctrl = ctx.ctrl(m);
            let mut s = plan.cost_of(hand & !t.mask[i]);
            s -= (p.v_lead + p.v_danger * danger) * ctrl;
            if ctrl >= 1.0 && min_opp > p.early {
                s += p.hold;
            }
            s
        };
        if s < best.0 {
            best = (s, m);
        }
    }
    best.1
}
