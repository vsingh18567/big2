//! Per-player play-style statistics from public actions (for the learned opponent model).
//!
//! Everything here is computed from public information only: what each player did,
//! whether they were leading or responding, and the move they responded to.

use crate::features::FeatWriter;
use crate::tables::{NONE, PASS, Tables};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Style {
    pub resp: u8,
    pub resp_pass: u8,
    pub overshoot_sum: u16,
    pub overshoot_n: u8,
    pub leads: [u8; 4],
    pub lead_rank_sum: u16,
    pub plays: u8,
    pub high_early: u8,
}

pub const STYLE_DIM: usize = 11;

#[inline]
fn class(nc: u8) -> usize {
    match nc {
        1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}

/// Update `s` for an action `mv` taken facing `last_move` (NONE = leading) with `count_before` cards in hand.
pub fn update(s: &mut Style, t: &Tables, last_move: u32, mv: u32, count_before: u32) {
    if last_move == NONE {
        if mv != PASS {
            let c = class(t.ncards[mv as usize]);
            s.leads[c] = s.leads[c].saturating_add(1);
            s.lead_rank_sum = s.lead_rank_sum.saturating_add(t.primary_rank[mv as usize] as u16);
        }
    } else {
        s.resp = s.resp.saturating_add(1);
        if mv == PASS {
            s.resp_pass = s.resp_pass.saturating_add(1);
        } else {
            let (m, l) = (mv as usize, last_move as usize);
            let gap = if t.ncards[m] < 5 {
                (t.key[m] - t.key[l]).min(52)
            } else if t.kind[m] == t.kind[l] {
                ((t.primary_rank[m] as u32).saturating_sub(t.primary_rank[l] as u32) * 4).min(52)
            } else {
                52
            };
            s.overshoot_sum = s.overshoot_sum.saturating_add(gap as u16);
            s.overshoot_n = s.overshoot_n.saturating_add(1);
        }
    }
    if mv != PASS {
        s.plays = s.plays.saturating_add(1);
        if t.primary_rank[mv as usize] >= 11 && count_before > 8 {
            s.high_early = s.high_early.saturating_add(1);
        }
    }
}

pub fn write<W: FeatWriter>(s: &Style, w: &mut W) {
    let nlead: u32 = s.leads.iter().map(|&x| x as u32).sum();
    let q = |num: u32, den: u32| if den == 0 { 0 } else { (20 * num + den / 2) / den };
    w.scalar((s.resp as u32 + nlead).min(40), 40.0);
    w.scalar(q(s.resp_pass as u32, s.resp as u32), 20.0);
    w.scalar(if s.overshoot_n == 0 { 0 } else { (s.overshoot_sum as u32 / s.overshoot_n as u32).min(40) }, 40.0);
    for c in 0..4 {
        w.scalar(q(s.leads[c] as u32, nlead), 20.0);
    }
    w.scalar(if nlead == 0 { 0 } else { (s.lead_rank_sum as u32 + nlead / 2) / nlead }, 12.0);
    w.scalar(q(s.high_early as u32, s.plays as u32), 20.0);
    w.bin(s.resp > 0);
    w.bin(nlead > 0);
}
