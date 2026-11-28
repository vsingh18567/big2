//! Precomputed move tables derived from the reference `big2_rust::ActionCatalog`.
//!
//! Every move is identified by its reference catalog `MoveId`, so the bot always
//! speaks the simulator's action language. Comparison keys are derived from the
//! catalog's own metadata and are verified against `ActionCatalog::beats` in tests.

use std::sync::OnceLock;

use big2_rust::{ActionCatalog, MoveKind};

pub const PASS: u32 = 0;
pub const NONE: u32 = u32::MAX;

/// C(52,5) colex index space for five-card masks.
const FIVE_SPACE: usize = 2_598_960;

pub struct Tables {
    pub catalog: ActionCatalog,
    pub num_moves: usize,
    pub mask: Vec<u64>,
    pub kind: Vec<u8>,
    pub ncards: Vec<u8>,
    pub primary_rank: Vec<u8>,
    pub secondary_rank: Vec<u8>,
    pub high_suit: Vec<u8>,
    /// Comparison key, meaningful only between moves with the same card count.
    pub key: Vec<u32>,
    /// pair_id[rank][suit_bits] (suit_bits has exactly two bits set)
    pub pair_id: [[u32; 16]; 13],
    /// triple_id[rank][suit_bits] (suit_bits has exactly three bits set)
    pub triple_id: [[u32; 16]; 13],
    five_id: Vec<u32>,
    binom: [[u32; 6]; 53],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::build)
}

fn binomials() -> [[u32; 6]; 53] {
    let mut b = [[0u32; 6]; 53];
    for n in 0..53 {
        b[n][0] = 1;
        for k in 1..6 {
            if n >= 1 {
                b[n][k] = b[n - 1][k - 1] + b[n - 1][k];
            }
        }
    }
    b
}

impl Tables {
    fn build() -> Self {
        let catalog = ActionCatalog::new();
        let moves = catalog.all_moves();
        let n = moves.len();
        let binom = binomials();
        let mut t = Tables {
            num_moves: n,
            mask: Vec::with_capacity(n),
            kind: Vec::with_capacity(n),
            ncards: Vec::with_capacity(n),
            primary_rank: Vec::with_capacity(n),
            secondary_rank: Vec::with_capacity(n),
            high_suit: Vec::with_capacity(n),
            key: Vec::with_capacity(n),
            pair_id: [[NONE; 16]; 13],
            triple_id: [[NONE; 16]; 13],
            five_id: vec![NONE; FIVE_SPACE],
            binom,
            catalog: ActionCatalog::new(),
        };
        for (idx, m) in moves.iter().enumerate() {
            assert_eq!(m.id as usize, idx);
            t.mask.push(m.mask);
            t.kind.push(m.kind as u8);
            t.ncards.push(m.num_cards);
            t.primary_rank.push(m.primary_rank);
            t.secondary_rank.push(m.secondary_rank);
            t.high_suit.push(m.high_suit);
            let within = match m.kind {
                MoveKind::Pass => 0,
                MoveKind::Single
                | MoveKind::Pair
                | MoveKind::Triple
                | MoveKind::Straight
                | MoveKind::StraightFlush => (m.primary_rank as u32) * 4 + m.high_suit as u32,
                MoveKind::Flush => {
                    let mut k = 0u32;
                    for r in m.ranks_desc {
                        k = (k << 4) | r as u32;
                    }
                    (k << 2) | m.high_suit as u32
                }
                MoveKind::FullHouse | MoveKind::FourOfKind => m.primary_rank as u32,
            };
            let key = if m.num_cards == 5 {
                ((m.kind as u32) << 24) | within
            } else {
                within
            };
            t.key.push(key);
            match m.kind {
                MoveKind::Pair | MoveKind::Triple => {
                    let rank = m.primary_rank as usize;
                    let suits = ((m.mask >> (4 * rank)) & 0xF) as usize;
                    if m.kind == MoveKind::Pair {
                        t.pair_id[rank][suits] = m.id;
                    } else {
                        t.triple_id[rank][suits] = m.id;
                    }
                }
                _ => {}
            }
            if m.num_cards == 5 {
                let ci = colex5(&t.binom, m.mask);
                t.five_id[ci] = m.id;
            }
        }
        t.catalog = catalog;
        t
    }

    #[inline]
    pub fn five_id(&self, mask: u64) -> u32 {
        self.five_id[colex5(&self.binom, mask)]
    }

    #[inline]
    pub fn single_id(&self, card: u32) -> u32 {
        1 + card
    }

    #[inline]
    pub fn beats(&self, cand: u32, prev: u32) -> bool {
        let (c, p) = (cand as usize, prev as usize);
        cand != PASS && self.ncards[c] == self.ncards[p] && self.key[c] > self.key[p]
    }

    pub fn id_for_mask(&self, mask: u64) -> Option<u32> {
        self.catalog.move_id_for_mask(mask)
    }
}

#[inline]
fn colex5(binom: &[[u32; 6]; 53], mask: u64) -> usize {
    debug_assert_eq!(mask.count_ones(), 5);
    let mut m = mask;
    let mut idx = 0u32;
    let mut k = 1;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        idx += binom[c][k];
        k += 1;
        m &= m - 1;
    }
    idx as usize
}
