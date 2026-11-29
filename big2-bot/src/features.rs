//! Feature encoding for the policy/value network.
//!
//! Features are small non-negative integers stored as `u8`, multiplied by a fixed
//! per-feature scale before entering the network. The same `write_*` functions
//! drive both value encoding and scale-spec export, so Rust and Python cannot drift.

use std::sync::OnceLock;

use crate::game::class_of;
use crate::game::strength_byte;
use crate::info::Info;
use crate::tables::{NONE, PASS, tables};

pub trait FeatWriter {
    fn put(&mut self, v: u8, scale: f32);

    #[inline]
    fn bin(&mut self, b: bool) {
        self.put(b as u8, 1.0);
    }
    #[inline]
    fn bits52(&mut self, m: u64) {
        for c in 0..52 {
            self.put(((m >> c) & 1) as u8, 1.0);
        }
    }
    #[inline]
    fn onehot(&mut self, idx: Option<usize>, n: usize) {
        for i in 0..n {
            self.put((Some(i) == idx) as u8, 1.0);
        }
    }
    #[inline]
    fn scalar(&mut self, v: u32, denom: f32) {
        self.put(v.min(255) as u8, 1.0 / denom);
    }
}

pub struct ValueWriter<'a> {
    pub out: &'a mut [u8],
    pub pos: usize,
}

impl FeatWriter for ValueWriter<'_> {
    #[inline]
    fn put(&mut self, v: u8, _scale: f32) {
        self.out[self.pos] = v;
        self.pos += 1;
    }
}

#[derive(Default)]
pub struct SpecWriter {
    pub scales: Vec<f32>,
}

impl FeatWriter for SpecWriter {
    fn put(&mut self, _v: u8, scale: f32) {
        self.scales.push(scale);
    }
}

#[inline]
fn rank_suits(hand: u64, r: usize) -> u8 {
    ((hand >> (4 * r)) & 0xF) as u8
}

struct Structure {
    pairs: u32,
    triples: u32,
    quads: u32,
    distinct: u32,
    singletons: u32,
    straight_starts: u32,
    flush_suits: u32,
    full_house: bool,
}

fn structure(hand: u64) -> Structure {
    let mut s = Structure {
        pairs: 0,
        triples: 0,
        quads: 0,
        distinct: 0,
        singletons: 0,
        straight_starts: 0,
        flush_suits: 0,
        full_house: false,
    };
    let mut rc = [0u32; 13];
    for (r, c) in rc.iter_mut().enumerate() {
        *c = rank_suits(hand, r).count_ones();
        match *c {
            0 => {}
            1 => s.singletons += 1,
            2 => s.pairs += 1,
            3 => s.triples += 1,
            _ => s.quads += 1,
        }
        if *c > 0 {
            s.distinct += 1;
        }
    }
    for st in 0..=7 {
        if (st..st + 5).all(|r| rc[r] > 0) {
            s.straight_starts += 1;
        }
    }
    for suit in 0..4 {
        if (hand & (0x1111_1111_1111_1u64 << suit)).count_ones() >= 5 {
            s.flush_suits += 1;
        }
    }
    let trips = s.triples + s.quads;
    s.full_house = trips >= 1 && (s.pairs + s.triples + s.quads) >= 2;
    s
}

fn write_structure<W: FeatWriter>(w: &mut W, s: &Structure) {
    w.scalar(s.pairs, 6.0);
    w.scalar(s.triples, 4.0);
    w.scalar(s.quads, 3.0);
    w.scalar(s.distinct, 13.0);
    w.scalar(s.singletons, 13.0);
    w.scalar(s.straight_starts, 8.0);
    w.scalar(s.flush_suits, 4.0);
    w.bin(s.full_house);
}

/// Number of my cards strictly above every unknown card (guaranteed single winners).
fn top_singles(hand: u64, unknown: u64) -> u32 {
    if unknown == 0 {
        return hand.count_ones();
    }
    let top_unknown = 63 - unknown.leading_zeros();
    (hand >> (top_unknown + 1)).count_ones()
}

pub fn write_state<W: FeatWriter>(info: &Info, w: &mut W) {
    let t = tables();
    let me = info.me as usize;
    let unknown = info.unknown();
    w.bits52(info.hand);
    w.bits52(unknown);
    for rel in 1..4 {
        w.bits52(info.played[(me + rel) % 4]);
    }
    for rel in 0..4 {
        w.onehot(Some(info.counts[(me + rel) % 4] as usize), 14);
    }
    for rel in 0..4 {
        w.scalar(info.counts[(me + rel) % 4] as u32, 13.0);
    }
    let free = info.last_move == NONE;
    w.bin(free);
    let lm = if free { None } else { Some(info.last_move as usize) };
    w.bits52(lm.map_or(0, |m| t.mask[m]));
    w.onehot(lm.map(|m| t.kind[m] as usize), 9);
    w.onehot(lm.map(|m| class_of(t.ncards[m])), 4);
    w.onehot(lm.map(|m| t.primary_rank[m] as usize), 13);
    w.onehot(lm.map(|m| t.high_suit[m] as usize), 4);
    w.scalar(lm.map_or(0, |m| strength_byte(t, m as u32) as u32), 64.0);
    w.onehot(if free { None } else { Some(info.rel(info.last_actor as usize)) }, 4);
    for rel in 0..4 {
        w.bin(info.passed & (1 << ((me + rel) % 4)) != 0);
    }
    w.bin(info.first_turn);
    for r in 0..13 {
        w.scalar(rank_suits(info.hand, r).count_ones(), 4.0);
    }
    for suit in 0..4 {
        w.scalar((info.hand & (0x1111_1111_1111_1u64 << suit)).count_ones(), 13.0);
    }
    write_structure(w, &structure(info.hand));
    for r in 0..13 {
        w.scalar(rank_suits(unknown, r).count_ones(), 4.0);
    }
    w.scalar(top_singles(info.hand, unknown), 4.0);
    for rel in 1..4 {
        let p = (me + rel) % 4;
        for c in 0..4 {
            let s = info.pass_min[p][c];
            w.bin(s != crate::game::NO_PASS);
            w.scalar(if s == crate::game::NO_PASS { 0 } else { s as u32 + 1 }, 65.0);
        }
    }
    w.scalar(info.n_actions as u32, 100.0);
}

/// Count of combinations of the move's size among `unknown` that beat `mv`
/// (only for 1-3 card moves; five-card moves return 0).
fn beaters(unknown: u64, mv: u32) -> u32 {
    let t = tables();
    let m = mv as usize;
    let key = t.key[m];
    match t.ncards[m] {
        1 => (unknown >> (key + 1).min(63)).count_ones() * (key < 51) as u32,
        2 | 3 => {
            let need = t.ncards[m] as u32;
            let mut n = 0;
            for r in 0..13usize {
                let s = rank_suits(unknown, r);
                if s.count_ones() < need {
                    continue;
                }
                // Highest-suit card of the best combo at this rank is the top unknown suit.
                let best_key = (r as u32) * 4 + (7 - s.leading_zeros());
                if best_key > key {
                    n += match (need, s.count_ones()) {
                        (2, 2) => 1,
                        (2, 3) => 3,
                        (2, 4) => 6,
                        (3, 3) => 1,
                        (3, 4) => 4,
                        _ => 0,
                    };
                }
            }
            n
        }
        _ => 0,
    }
}

pub fn write_action<W: FeatWriter>(info: &Info, mv: u32, w: &mut W) {
    let t = tables();
    let m = mv as usize;
    let is_pass = mv == PASS;
    let mask = t.mask[m];
    let after = info.hand & !mask;
    let unknown = info.unknown();
    w.bits52(mask);
    w.onehot(Some(t.kind[m] as usize), 9);
    w.scalar(t.ncards[m] as u32, 5.0);
    w.onehot(if is_pass { None } else { Some(t.primary_rank[m] as usize) }, 13);
    w.onehot(if is_pass { None } else { Some(t.high_suit[m] as usize) }, 4);
    w.scalar(if is_pass { 0 } else { strength_byte(t, mv) as u32 + 1 }, 65.0);
    let left = after.count_ones();
    w.onehot(Some(left as usize), 14);
    w.bin(left == 0);
    write_structure(w, &structure(after));
    // Cards left at the ranks this move touches (splitting pairs/triples).
    let mut split = 0;
    for r in 0..13 {
        if rank_suits(mask, r) != 0 {
            split += rank_suits(after, r).count_ones();
        }
    }
    w.scalar(split, 4.0);
    let nb = if is_pass { 0 } else { beaters(unknown, mv) };
    w.scalar(nb, 20.0);
    w.bin(!is_pass && t.ncards[m] < 5 && nb == 0);
    let low = if is_pass { 0 } else { (info.hand & ((1u64 << (4 * t.primary_rank[m] as u32)) - 1)).count_ones() };
    w.scalar(low, 13.0);
    w.scalar(top_singles(after, unknown), 4.0);
    w.bin(info.last_move == NONE);
}

pub struct Spec {
    pub state_scale: Vec<f32>,
    pub action_scale: Vec<f32>,
    /// state_scale followed by the acting player's style-feature scales (opponent-model input).
    pub ext_scale: Vec<f32>,
    /// state_scale followed by the three opponents' style-feature scales (style-aware policy input).
    pub opp_scale: Vec<f32>,
}

static SPEC: OnceLock<Spec> = OnceLock::new();

pub fn spec() -> &'static Spec {
    SPEC.get_or_init(|| {
        let g = crate::game::Game::from_reference_seed(1);
        let info = g.info();
        let mut s = SpecWriter::default();
        write_state(&info, &mut s);
        let mut a = SpecWriter::default();
        write_action(&info, 1, &mut a);
        let mut e = SpecWriter { scales: s.scales.clone() };
        crate::style::write(&info.style[0], &mut e);
        let mut o = SpecWriter { scales: s.scales.clone() };
        for rel in 1..4 {
            crate::style::write(&info.style[rel], &mut o);
        }
        Spec { state_scale: s.scales, action_scale: a.scales, ext_scale: e.scales, opp_scale: o.scales }
    })
}

pub fn state_dim() -> usize {
    spec().state_scale.len()
}

pub fn action_dim() -> usize {
    spec().action_scale.len()
}

pub fn encode_state(info: &Info, out: &mut [u8]) {
    let mut w = ValueWriter { out, pos: 0 };
    write_state(info, &mut w);
    debug_assert_eq!(w.pos, state_dim());
}

pub fn ext_state_dim() -> usize {
    spec().ext_scale.len()
}

/// State features plus the acting player's own style features (opponent-model input).
pub fn encode_state_ext(info: &Info, out: &mut [u8]) {
    let mut w = ValueWriter { out, pos: 0 };
    write_state(info, &mut w);
    crate::style::write(&info.style[info.me as usize], &mut w);
    debug_assert_eq!(w.pos, ext_state_dim());
}

pub fn opp_state_dim() -> usize {
    spec().opp_scale.len()
}

/// State features plus the three opponents' style features, relative order (style-aware policy input).
pub fn encode_state_opp(info: &Info, out: &mut [u8]) {
    let mut w = ValueWriter { out, pos: 0 };
    write_state(info, &mut w);
    for rel in 1..4 {
        crate::style::write(&info.style[(info.me as usize + rel) % 4], &mut w);
    }
    debug_assert_eq!(w.pos, opp_state_dim());
}

pub fn encode_action(info: &Info, mv: u32, out: &mut [u8]) {
    let mut w = ValueWriter { out, pos: 0 };
    write_action(info, mv, &mut w);
    debug_assert_eq!(w.pos, action_dim());
}
