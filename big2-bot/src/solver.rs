//! Exact single-agent solver: can `me` force a win when every opponent plays a known deterministic policy?
//!
//! Used for perfect-information upper bounds (`oracle`), realisable best-response search, and exact endgame
//! evaluation inside the search (opponents played by the argmax of their selected model).

use std::collections::HashSet;

use crate::game::Game;
use crate::tables::{PASS, tables};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Res {
    Win,
    Lose,
    Unknown,
}

/// Deterministic opponent policy: (game, legal moves, per-player non-forced decision counts) -> move.
pub trait OppPolicy {
    fn choose(&mut self, g: &Game, legal: &[u32], dec: &[u8; 4]) -> u32;
    /// Whether the policy depends on decision counts (stochastic policies with pre-drawn randomness).
    fn uses_counts(&self) -> bool {
        false
    }
}

pub struct Solver<'a, P: OppPolicy> {
    pub policy: &'a mut P,
    pub me: usize,
    pub nodes: u64,
    pub budget: u64,
    failed: HashSet<u64>,
    legal: Vec<Vec<u32>>,
}

fn mix(mut h: u64, v: u64) -> u64 {
    h ^= v.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
    h
}

impl<'a, P: OppPolicy> Solver<'a, P> {
    pub fn new(policy: &'a mut P, me: usize, budget: u64) -> Self {
        Solver { policy, me, nodes: 0, budget, failed: HashSet::new(), legal: vec![Vec::new(); 2] }
    }

    fn key(&self, g: &Game, dec: &[u8; 4]) -> u64 {
        let mut h = 0u64;
        for p in 0..4 {
            h = mix(h, g.hands[p]);
        }
        h = mix(h, g.last_move as u64);
        h = mix(h, ((g.turn as u64) << 8) | g.passed as u64 | ((g.first_turn as u64) << 16));
        if self.policy.uses_counts() {
            h = mix(h, u64::from_le_bytes([dec[0], dec[1], dec[2], dec[3], 0, 0, 0, 0]));
        }
        h
    }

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
            let mv = if legal.len() == 1 { legal[0] } else { self.policy.choose(g, &legal, dec) };
            if legal.len() > 1 {
                dec[p] = dec[p].saturating_add(1);
            }
            g.step(mv);
        };
        self.legal[depth] = legal;
        r
    }

    pub fn solve(&mut self, g: Game) -> Res {
        self.solve_rec(g, [0; 4], 0)
    }

    fn solve_rec(&mut self, mut g: Game, mut dec: [u8; 4], depth: usize) -> Res {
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
        moves.sort_by_key(|&m| if m == PASS { (1, 0, 0) } else { (0, 5 - t.ncards[m as usize] as i32, t.key[m as usize] as i32) });
        let mut unknown = false;
        for mv in moves {
            let mut c = g;
            c.step(mv);
            match self.solve_rec(c, dec, depth + 1) {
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
