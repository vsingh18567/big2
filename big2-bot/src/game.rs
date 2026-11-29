//! Fast, copyable Big 2 game state using reference catalog move IDs.
//!
//! Semantics mirror `big2_rust::Big2Env` with the default `RulesConfig`
//! (3♦ opens, no wheel, no 2 in straights, game ends on first out, a pass only
//! skips the turn and three consecutive passes clear the trick). The lockstep
//! test in `tests/lockstep.rs` checks this against the reference engine.

use crate::tables::{NONE, PASS, Tables, tables};

pub const PLAYERS: usize = 4;
/// Pass-signal "no pass recorded" sentinel.
pub const NO_PASS: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Game {
    pub hands: [u64; 4],
    pub played: [u64; 4],
    pub turn: u8,
    /// Move currently on the table, or `NONE` when the player to act leads freely.
    pub last_move: u32,
    pub last_actor: u8,
    pub passed: u8,
    pub first_turn: bool,
    pub done: bool,
    pub winner: u8,
    pub n_actions: u16,
    /// pass_min[player][class]: the weakest move (strength byte) this player passed on,
    /// classes = singles, pairs, triples, five-card. `NO_PASS` if none.
    pub pass_min: [[u8; 4]; 4],
    /// Public play-style statistics per player.
    pub style: [crate::style::Style; 4],
}

#[inline]
pub fn class_of(ncards: u8) -> usize {
    match ncards {
        1 => 0,
        2 => 1,
        3 => 2,
        _ => 3,
    }
}

/// Strength byte of a non-pass move, monotone with the comparison key inside its class.
#[inline]
pub fn strength_byte(t: &Tables, mv: u32) -> u8 {
    let m = mv as usize;
    if t.ncards[m] == 5 {
        ((t.kind[m] - 4) * 13 + t.primary_rank[m]) as u8
    } else {
        t.key[m] as u8
    }
}

impl Game {
    /// Deal using the reference engine's shuffle so seeds match `Big2Env::new(seed)`.
    pub fn from_reference_seed(seed: u64) -> Self {
        let env = big2_rust::Big2Env::new(seed);
        Self::from_hands(env.state.hands)
    }

    pub fn from_hands(hands: [u64; 4]) -> Self {
        let turn = hands.iter().position(|h| h & 1 != 0).unwrap_or(0) as u8;
        Game {
            hands,
            played: [0; 4],
            turn,
            last_move: NONE,
            last_actor: turn,
            passed: 0,
            first_turn: true,
            done: false,
            winner: 255,
            n_actions: 0,
            pass_min: [[NO_PASS; 4]; 4],
            style: [crate::style::Style::default(); 4],
        }
    }

    /// Uniform random deal from a 64-bit seed (fast path for self-play).
    pub fn random_deal(rng: &mut crate::rng::Rng) -> Self {
        let mut deck: [u8; 52] = std::array::from_fn(|i| i as u8);
        for i in (1..52).rev() {
            let j = rng.below(i as u32 + 1) as usize;
            deck.swap(i, j);
        }
        let mut hands = [0u64; 4];
        for (i, &c) in deck.iter().enumerate() {
            hands[i / 13] |= 1u64 << c;
        }
        Self::from_hands(hands)
    }

    #[inline]
    pub fn count(&self, p: usize) -> u32 {
        self.hands[p].count_ones()
    }

    pub fn legal_moves(&self, out: &mut Vec<u32>) {
        out.clear();
        if self.done {
            return;
        }
        let t = tables();
        let p = self.turn as usize;
        let hand = self.hands[p];
        if self.last_move == NONE {
            gen_singles(hand, 0, out);
            gen_pairs(t, hand, 0, out);
            gen_triples(t, hand, 0, out);
            gen_fives(t, hand, 0, out);
            if self.first_turn {
                out.retain(|&m| t.mask[m as usize] & 1 != 0);
            }
            return;
        }
        out.push(PASS);
        if self.passed & (1 << p) != 0 {
            return;
        }
        let lm = self.last_move as usize;
        let key = t.key[lm];
        match t.ncards[lm] {
            1 => gen_singles(hand, key + 1, out),
            2 => gen_pairs(t, hand, key + 1, out),
            3 => gen_triples(t, hand, key + 1, out),
            _ => gen_fives(t, hand, key + 1, out),
        }
    }

    pub fn step(&mut self, mv: u32) {
        debug_assert!(!self.done);
        let t = tables();
        let p = self.turn as usize;
        crate::style::update(&mut self.style[p], t, self.last_move, mv, self.hands[p].count_ones());
        if mv == PASS {
            if self.last_move != NONE {
                let c = class_of(t.ncards[self.last_move as usize]);
                let s = strength_byte(t, self.last_move);
                if s < self.pass_min[p][c] {
                    self.pass_min[p][c] = s;
                }
            }
            self.passed |= 1 << p;
            if self.passed.count_ones() >= 3 {
                self.last_move = NONE;
                self.passed = 0;
            }
        } else {
            let m = t.mask[mv as usize];
            debug_assert_eq!(self.hands[p] & m, m);
            self.hands[p] &= !m;
            self.played[p] |= m;
            self.last_move = mv;
            self.last_actor = p as u8;
            self.passed = 0;
            self.first_turn = false;
            if self.hands[p] == 0 {
                self.done = true;
                self.winner = p as u8;
                self.n_actions += 1;
                return;
            }
        }
        self.turn = ((p + 1) % PLAYERS) as u8;
        self.n_actions += 1;
    }

    /// Reference reward: winner +1, others -cards_remaining/13.
    pub fn rewards(&self) -> [f32; 4] {
        let mut r = [0f32; 4];
        if !self.done {
            return r;
        }
        for (p, v) in r.iter_mut().enumerate() {
            *v = if p == self.winner as usize {
                1.0
            } else {
                -(self.count(p) as f32) / 13.0
            };
        }
        r
    }
}

#[inline]
pub(crate) fn gen_singles(hand: u64, min_key: u32, out: &mut Vec<u32>) {
    let mut h = if min_key >= 52 { 0 } else { hand & (!0u64 << min_key) };
    while h != 0 {
        let c = h.trailing_zeros();
        out.push(1 + c);
        h &= h - 1;
    }
}

const PAIR_SUITS: [u8; 6] = [0b0011, 0b0101, 0b1001, 0b0110, 0b1010, 0b1100];
const TRIPLE_SUITS: [u8; 4] = [0b0111, 0b1011, 0b1101, 0b1110];

#[inline]
pub(crate) fn gen_pairs(t: &Tables, hand: u64, min_key: u32, out: &mut Vec<u32>) {
    for r in 0..13usize {
        let s = ((hand >> (4 * r)) & 0xF) as u8;
        if s.count_ones() < 2 {
            continue;
        }
        for &ps in &PAIR_SUITS {
            if s & ps == ps {
                let high_suit = 7 - ps.leading_zeros(); // ps is u8
                let key = (r as u32) * 4 + high_suit;
                if key >= min_key {
                    out.push(t.pair_id[r][ps as usize]);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn gen_triples(t: &Tables, hand: u64, min_key: u32, out: &mut Vec<u32>) {
    for r in 0..13usize {
        let s = ((hand >> (4 * r)) & 0xF) as u8;
        if s.count_ones() < 3 {
            continue;
        }
        for &ts in &TRIPLE_SUITS {
            if s & ts == ts {
                let high_suit = 7 - ts.leading_zeros();
                let key = (r as u32) * 4 + high_suit;
                if key >= min_key {
                    out.push(t.triple_id[r][ts as usize]);
                }
            }
        }
    }
}

/// Generate every five-card move in `hand` with key >= `min_key`, ascending by ID.
pub(crate) fn gen_fives(t: &Tables, hand: u64, min_key: u32, out: &mut Vec<u32>) {
    if hand.count_ones() < 5 {
        return;
    }
    let start = out.len();
    let min_kind = min_key >> 24;
    let mut rs = [0u8; 13];
    let mut rc = [0u8; 13];
    for r in 0..13 {
        rs[r] = ((hand >> (4 * r)) & 0xF) as u8;
        rc[r] = rs[r].count_ones() as u8;
    }
    let push = |mask: u64, out: &mut Vec<u32>| {
        let id = t.five_id(mask);
        debug_assert!(id != NONE);
        if t.key[id as usize] >= min_key {
            out.push(id);
        }
    };
    // Straights and straight flushes (kinds 4 and 8): ranks s..s+4, top rank <= Ace (11).
    if min_kind <= 8 {
        for s in 0..=7usize {
            if (s..s + 5).all(|r| rc[r] > 0) {
                if min_kind > 4 {
                    // Only straight flushes can qualify.
                    for suit in 0..4 {
                        if (s..s + 5).all(|r| rs[r] & (1 << suit) != 0) {
                            let mut m = 0u64;
                            for r in s..s + 5 {
                                m |= 1u64 << (4 * r + suit);
                            }
                            push(m, out);
                        }
                    }
                    continue;
                }
                let bits = |r: usize| rs[r];
                let mut b0 = bits(s);
                while b0 != 0 {
                    let c0 = (4 * s) as u32 + b0.trailing_zeros();
                    b0 &= b0 - 1;
                    let mut b1 = bits(s + 1);
                    while b1 != 0 {
                        let c1 = (4 * (s + 1)) as u32 + b1.trailing_zeros();
                        b1 &= b1 - 1;
                        let mut b2 = bits(s + 2);
                        while b2 != 0 {
                            let c2 = (4 * (s + 2)) as u32 + b2.trailing_zeros();
                            b2 &= b2 - 1;
                            let mut b3 = bits(s + 3);
                            while b3 != 0 {
                                let c3 = (4 * (s + 3)) as u32 + b3.trailing_zeros();
                                b3 &= b3 - 1;
                                let mut b4 = bits(s + 4);
                                while b4 != 0 {
                                    let c4 = (4 * (s + 4)) as u32 + b4.trailing_zeros();
                                    b4 &= b4 - 1;
                                    let m = (1u64 << c0)
                                        | (1u64 << c1)
                                        | (1u64 << c2)
                                        | (1u64 << c3)
                                        | (1u64 << c4);
                                    push(m, out);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Flushes (kind 5), excluding straight flushes already generated above.
    if min_kind <= 5 {
        for suit in 0..4 {
            let suit_cards: u64 = hand & (0x1111_1111_1111_1u64 << suit);
            let n = suit_cards.count_ones();
            if n < 5 {
                continue;
            }
            let mut cards = [0u8; 13];
            let mut k = 0;
            let mut sc = suit_cards;
            while sc != 0 {
                cards[k] = sc.trailing_zeros() as u8;
                k += 1;
                sc &= sc - 1;
            }
            let n = n as usize;
            for a in 0..n {
                for b in a + 1..n {
                    for c in b + 1..n {
                        for d in c + 1..n {
                            for e in d + 1..n {
                                let m = (1u64 << cards[a])
                                    | (1u64 << cards[b])
                                    | (1u64 << cards[c])
                                    | (1u64 << cards[d])
                                    | (1u64 << cards[e]);
                                let id = t.five_id(m);
                                if t.kind[id as usize] == 5 && t.key[id as usize] >= min_key {
                                    out.push(id);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Full houses (kind 6).
    if min_kind <= 6 {
        for tr in 0..13usize {
            if rc[tr] < 3 {
                continue;
            }
            for &ts in &TRIPLE_SUITS {
                if rs[tr] & ts != ts {
                    continue;
                }
                let tm = (ts as u64) << (4 * tr);
                for pr in 0..13usize {
                    if pr == tr || rc[pr] < 2 {
                        continue;
                    }
                    for &ps in &PAIR_SUITS {
                        if rs[pr] & ps == ps {
                            push(tm | ((ps as u64) << (4 * pr)), out);
                        }
                    }
                }
            }
        }
    }
    // Four of a kind plus kicker (kind 7).
    if min_kind <= 7 {
        for q in 0..13usize {
            if rc[q] != 4 {
                continue;
            }
            let qm = 0xFu64 << (4 * q);
            let mut rest = hand & !qm;
            while rest != 0 {
                let c = rest.trailing_zeros();
                rest &= rest - 1;
                push(qm | (1u64 << c), out);
            }
        }
    }
    out[start..].sort_unstable();
}
