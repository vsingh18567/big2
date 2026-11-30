//! Python binding: a stateless-per-call bot usable from the official harness.
use pyo3::prelude::*;

use std::sync::Arc;

use crate::agent::{Agent, ModelCache, NetEval, make_agent};
use crate::game::Game;
use crate::info::{Action, info_from_history};
use crate::nn::Model;
use crate::rng::Rng;
use crate::tables::{NONE, tables};

#[pyclass(name = "Bot", unsendable)]
pub struct PyBot {
    agent: Box<dyn Agent>,
    rng: Rng,
}

#[pymethods]
impl PyBot {
    #[new]
    #[pyo3(signature = (spec, seed = 0))]
    fn new(spec: &str, seed: u64) -> Self {
        let mut cache = ModelCache::default();
        PyBot { agent: make_agent(spec, &mut cache), rng: Rng::new(seed) }
    }

    /// Choose a move. `history` is the full public action list as (actor, move_id) with
    /// actors labelled relative to the bot (bot = 0); `hand` is the bot's card mask.
    fn choose(&mut self, py: Python<'_>, hand: u64, history: Vec<(u8, u32)>, legal: Vec<u32>) -> u32 {
        let hist: Vec<Action> = history.into_iter().map(|(actor, mv)| Action { actor, mv }).collect();
        let info = info_from_history(0, hand, &hist);
        let agent = &mut self.agent;
        let rng = &mut self.rng;
        py.detach(|| agent.act(&info, &hist, &legal, rng))
    }

    /// Choose a move for the player to act in `game`.
    fn act(&mut self, py: Python<'_>, game: &PyGame) -> u32 {
        let mut legal = Vec::new();
        game.g.legal_moves(&mut legal);
        if legal.len() == 1 {
            return legal[0];
        }
        let info = game.g.info();
        let hist = game.hist.clone();
        let agent = &mut self.agent;
        let rng = &mut self.rng;
        py.detach(|| agent.act(&info, &hist, &legal, rng))
    }
}

/// A full game (all hands known) for local play against bots.
#[pyclass(name = "Game", unsendable)]
pub struct PyGame {
    g: Game,
    hist: Vec<Action>,
}

#[pymethods]
impl PyGame {
    #[new]
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        PyGame { g: Game::random_deal(&mut rng), hist: Vec::new() }
    }
    fn hand(&self, p: usize) -> u64 {
        self.g.hands[p]
    }
    fn counts(&self) -> Vec<u32> {
        (0..4).map(|p| self.g.count(p)).collect()
    }
    #[getter]
    fn turn(&self) -> u8 {
        self.g.turn
    }
    #[getter]
    fn done(&self) -> bool {
        self.g.done
    }
    #[getter]
    fn winner(&self) -> Option<u8> {
        self.g.done.then_some(self.g.winner)
    }
    /// The move to beat (None when the player to act leads).
    #[getter]
    fn last_move(&self) -> Option<u32> {
        (self.g.last_move != NONE).then_some(self.g.last_move)
    }
    fn legal(&self) -> Vec<u32> {
        let mut v = Vec::new();
        self.g.legal_moves(&mut v);
        v
    }
    fn step(&mut self, mv: u32) -> PyResult<()> {
        if !self.legal().contains(&mv) {
            return Err(pyo3::exceptions::PyValueError::new_err("illegal move"));
        }
        self.hist.push(Action { actor: self.g.turn, mv });
        self.g.step(mv);
        Ok(())
    }
    /// Public history as (actor, move_id).
    fn history(&self) -> Vec<(u8, u32)> {
        self.hist.iter().map(|a| (a.actor, a.mv)).collect()
    }
}

/// Policy network probabilities over the legal moves of the player to act.
#[pyclass(name = "Policy", unsendable)]
pub struct PyPolicy {
    eval: NetEval,
}

#[pymethods]
impl PyPolicy {
    #[new]
    fn new(path: &str) -> Self {
        PyPolicy { eval: NetEval::new(Arc::new(Model::load(path))) }
    }
    /// [(move_id, probability)] sorted by probability, plus the network's win estimate.
    fn probs(&mut self, game: &PyGame) -> (Vec<(u32, f32)>, f32) {
        let legal = game.legal();
        let info = game.g.info();
        let v = self.eval.run(&info, &legal);
        self.eval.softmax(1.0);
        let mut out: Vec<(u32, f32)> = legal.iter().copied().zip(self.eval.probs.iter().copied()).collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        (out, v)
    }
}

/// Offline move judge for post-game analysis.
#[pyclass(name = "Judge", unsendable)]
pub struct PyJudge {
    roll: Arc<Model>,
    prior: NetEval,
    cfg: crate::search::SearchConfig,
    worlds: usize,
    topk: usize,
}

#[pymethods]
impl PyJudge {
    /// `opponent`: "smart" (rollout opponents play the smart heuristic) or "net" (they play the rollout net).
    #[new]
    #[pyo3(signature = (rollnet, prior_net, opponent, worlds = 256, topk = 12, threads = 1))]
    fn new(rollnet: &str, prior_net: &str, opponent: &str, worlds: usize, topk: usize, threads: usize) -> Self {
        let mut cfg = crate::search::SearchConfig { lw: 0.0, threads, ..Default::default() };
        if opponent == "smart" {
            cfg.diag = 1;
            cfg.batch = 0;
        } else {
            cfg.batch = 64;
        }
        PyJudge { roll: Arc::new(Model::load(rollnet)), prior: NetEval::new(Arc::new(Model::load(prior_net))), cfg, worlds, topk }
    }

    /// Rebuild the position after `history` in deal `seed`; evaluate the policy's top-k moves plus `extra`.
    /// Returns [(move_id, prior_probability, win_probability)].
    fn evaluate(&mut self, py: Python<'_>, seed: u64, history: Vec<(u8, u32)>, extra: Vec<u32>, judge_seed: u64) -> Vec<(u32, f32, f32)> {
        let mut rng = Rng::new(seed);
        let mut g = Game::random_deal(&mut rng);
        for (_, mv) in &history {
            g.step(*mv);
        }
        let mut legal = Vec::new();
        g.legal_moves(&mut legal);
        let info = g.info();
        self.prior.run(&info, &legal);
        self.prior.softmax(1.0);
        let probs = self.prior.probs.clone();
        let mut order: Vec<usize> = (0..legal.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        let mut cands: Vec<u32> = order.iter().take(self.topk).map(|&i| legal[i]).collect();
        for m in extra {
            if legal.contains(&m) && !cands.contains(&m) {
                cands.push(m);
            }
        }
        let (roll, cfg, worlds) = (self.roll.clone(), self.cfg.clone(), self.worlds);
        let q = py.detach(|| crate::search::judge_q(&roll, &cfg, &info, &cands, worlds, judge_seed));
        cands.iter().zip(q).map(|(&m, v)| (m, probs[legal.iter().position(|&x| x == m).unwrap()], v)).collect()
    }
}

/// Card mask (bit = 4*rank + suit) and kind of a move id.
#[pyfunction]
fn move_info(mv: u32) -> (u64, u8) {
    let t = tables();
    (t.mask[mv as usize], t.kind[mv as usize])
}

/// Move id for a card mask, if it is a valid combination.
#[pyfunction]
fn move_for_mask(mask: u64) -> Option<u32> {
    tables().id_for_mask(mask)
}

#[pymodule]
pub fn big2_bot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBot>()?;
    m.add_class::<PyGame>()?;
    m.add_class::<PyPolicy>()?;
    m.add_class::<PyJudge>()?;
    m.add_function(wrap_pyfunction!(move_info, m)?)?;
    m.add_function(wrap_pyfunction!(move_for_mask, m)?)?;
    Ok(())
}
