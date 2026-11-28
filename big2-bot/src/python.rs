//! Python binding: a stateless-per-call bot usable from the official harness.
use pyo3::prelude::*;

use crate::agent::{Agent, ModelCache, make_agent};
use crate::info::{Action, info_from_history};
use crate::rng::Rng;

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
}

#[pymodule]
pub fn big2_bot(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBot>()?;
    Ok(())
}
