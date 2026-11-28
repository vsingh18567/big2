//! Exact ports of the benchmark opponents in `big2/benchmarks/opponents.py`.
//!
//! Tie-breaking follows Python's `min` over candidates in ascending move-ID order
//! (the reference legal list order), so results match the Python harness move for move.

use crate::info::Info;
use crate::rng::Rng;
use crate::tables::{NONE, PASS, tables};

pub fn random_move(legal: &[u32], rng: &mut Rng) -> u32 {
    legal[rng.below(legal.len() as u32) as usize]
}

pub fn greedy_move(legal: &[u32]) -> u32 {
    let t = tables();
    let mut best: Option<(u32, (u8, u8, u8, u8))> = None;
    for &m in legal {
        if m == PASS {
            continue;
        }
        let i = m as usize;
        let k = (t.kind[i], t.primary_rank[i], t.high_suit[i], t.ncards[i]);
        if best.is_none_or(|(_, bk)| k < bk) {
            best = Some((m, k));
        }
    }
    best.map(|(m, _)| m).unwrap_or(legal[0])
}

pub fn smart_move(info: &Info, legal: &[u32]) -> u32 {
    let t = tables();
    let non_pass: Vec<u32> = legal.iter().copied().filter(|&m| m != PASS).collect();
    if non_pass.is_empty() {
        return legal[0];
    }
    let cards_remaining = info.counts[info.me as usize] as i32;
    for &m in &non_pass {
        if t.ncards[m as usize] as i32 >= cards_remaining {
            return m;
        }
    }
    let active_kind = if info.last_move == NONE { 0 } else { t.kind[info.last_move as usize] };
    let can_pass = legal.contains(&PASS);
    if can_pass && active_kind >= 7 {
        return PASS;
    }
    let mut best: Option<(u32, (f64, u8, u8))> = None;
    for &m in &non_pass {
        let i = m as usize;
        let mut penalty = 0.0f64;
        if cards_remaining > 8 && t.primary_rank[i] >= 10 {
            penalty += 20.0;
        }
        if cards_remaining <= 5 {
            penalty -= t.ncards[i] as f64 * 5.0;
        } else {
            penalty -= t.ncards[i] as f64 * 2.0;
        }
        let k = (penalty + t.primary_rank[i] as f64, t.kind[i], t.high_suit[i]);
        let better = match &best {
            None => true,
            Some((_, bk)) => k.partial_cmp(bk) == Some(std::cmp::Ordering::Less),
        };
        if better {
            best = Some((m, k));
        }
    }
    best.unwrap().0
}
