//! Information-state view: everything the acting player may legally know.
//!
//! Agents only ever receive an `Info` (plus the public action history), never a
//! `Game`, so they cannot read opponents' hands.

use crate::game::Game;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub actor: u8,
    pub mv: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub me: u8,
    pub hand: u64,
    pub played: [u64; 4],
    pub counts: [u8; 4],
    pub last_move: u32,
    pub last_actor: u8,
    pub passed: u8,
    pub first_turn: bool,
    pub n_actions: u16,
    pub pass_min: [[u8; 4]; 4],
}

impl Info {
    #[inline]
    pub fn all_played(&self) -> u64 {
        self.played[0] | self.played[1] | self.played[2] | self.played[3]
    }

    /// Cards whose location is unknown to me (held by some opponent).
    #[inline]
    pub fn unknown(&self) -> u64 {
        ((1u64 << 52) - 1) & !self.hand & !self.all_played()
    }

    #[inline]
    pub fn rel(&self, abs: usize) -> usize {
        (abs + 4 - self.me as usize) % 4
    }
}

impl Game {
    /// Information state of the player to act.
    pub fn info(&self) -> Info {
        self.info_for(self.turn as usize)
    }

    pub fn info_for(&self, p: usize) -> Info {
        let mut counts = [0u8; 4];
        for (q, c) in counts.iter_mut().enumerate() {
            *c = self.hands[q].count_ones() as u8;
        }
        Info {
            me: p as u8,
            hand: self.hands[p],
            played: self.played,
            counts,
            last_move: self.last_move,
            last_actor: self.last_actor,
            passed: self.passed,
            first_turn: self.first_turn,
            n_actions: self.n_actions,
            pass_min: self.pass_min,
        }
    }

    /// Rebuild a full game from an information state and a guess of the opponents' hands.
    pub fn from_info(info: &Info, hands: [u64; 4]) -> Game {
        Game {
            hands,
            played: info.played,
            turn: info.me,
            last_move: info.last_move,
            last_actor: info.last_actor,
            passed: info.passed,
            first_turn: info.first_turn,
            done: false,
            winner: 255,
            n_actions: info.n_actions,
            pass_min: info.pass_min,
        }
    }
}
