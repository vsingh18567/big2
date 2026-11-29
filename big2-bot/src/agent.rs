//! Agents: fixed heuristics and network policies behind one interface.

use std::sync::Arc;

use crate::features::{action_dim, encode_action};
use crate::heuristics::{greedy_move, random_move, smart_move};
use crate::info::{Action, Info};
use crate::nn::{Model, Scratch};
use crate::rng::Rng;

pub trait Agent: Send {
    fn act(&mut self, info: &Info, hist: &[Action], legal: &[u32], rng: &mut Rng) -> u32;
    fn name(&self) -> String;
}

pub struct RandomAgent;
pub struct GreedyAgent;
pub struct SmartAgent;

impl Agent for RandomAgent {
    fn act(&mut self, _: &Info, _: &[Action], legal: &[u32], rng: &mut Rng) -> u32 {
        random_move(legal, rng)
    }
    fn name(&self) -> String {
        "random".into()
    }
}

impl Agent for GreedyAgent {
    fn act(&mut self, _: &Info, _: &[Action], legal: &[u32], _: &mut Rng) -> u32 {
        greedy_move(legal)
    }
    fn name(&self) -> String {
        "greedy".into()
    }
}

impl Agent for SmartAgent {
    fn act(&mut self, info: &Info, _: &[Action], legal: &[u32], _: &mut Rng) -> u32 {
        smart_move(info, legal)
    }
    fn name(&self) -> String {
        "smart".into()
    }
}

/// Deterministic rule-based player (`smart_v2[:k=v+k=v...]`), see `smart_v2.rs`.
pub struct SmartV2Agent {
    pub params: crate::smart_v2::Params,
    pub label: String,
}

impl Agent for SmartV2Agent {
    fn act(&mut self, info: &Info, _: &[Action], legal: &[u32], _: &mut Rng) -> u32 {
        crate::smart_v2::smart_v2_move(info, legal, &self.params)
    }
    fn name(&self) -> String {
        self.label.clone()
    }
}

/// Reusable buffers for running the network on one decision.
pub struct NetEval {
    pub model: Arc<Model>,
    pub scratch: Scratch,
    pub state: Vec<u8>,
    pub cands: Vec<u8>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
}

impl NetEval {
    pub fn new(model: Arc<Model>) -> Self {
        let sd = model.input_dim();
        NetEval {
            model,
            scratch: Scratch::default(),
            state: vec![0; sd],
            cands: Vec::new(),
            logits: Vec::new(),
            probs: Vec::new(),
        }
    }

    /// Encode and evaluate; returns the value. Logits land in `self.logits`.
    pub fn run(&mut self, info: &Info, legal: &[u32]) -> f32 {
        let a = action_dim();
        self.model.encode(info, &mut self.state);
        self.cands.resize(legal.len() * a, 0);
        for (i, &m) in legal.iter().enumerate() {
            encode_action(info, m, &mut self.cands[i * a..(i + 1) * a]);
        }
        self.model.evaluate(&self.state, &self.cands, &mut self.logits, &mut self.scratch)
    }

    /// Value only (still needs the state tower).
    pub fn value(&mut self, info: &Info) -> f32 {
        self.model.encode(info, &mut self.state);
        self.model.state_forward(&self.state, &mut self.scratch)
    }

    /// Softmax of the current logits at temperature `temp` into `self.probs`.
    pub fn softmax(&mut self, temp: f32) {
        let mx = self.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        self.probs.clear();
        let mut sum = 0.0;
        for &l in &self.logits {
            let e = ((l - mx) / temp).exp();
            self.probs.push(e);
            sum += e;
        }
        for p in self.probs.iter_mut() {
            *p /= sum;
        }
    }

    pub fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.uniform();
        let mut acc = 0.0;
        for (i, &p) in self.probs.iter().enumerate() {
            acc += p;
            if u < acc {
                return i;
            }
        }
        self.probs.len() - 1
    }

    pub fn argmax(&self) -> usize {
        let mut best = 0;
        for i in 1..self.logits.len() {
            if self.logits[i] > self.logits[best] {
                best = i;
            }
        }
        best
    }
}

pub struct NetAgent {
    pub eval: NetEval,
    /// 0 = argmax, otherwise sampling temperature.
    pub temp: f32,
    pub label: String,
}

impl Agent for NetAgent {
    fn act(&mut self, info: &Info, _: &[Action], legal: &[u32], rng: &mut Rng) -> u32 {
        if legal.len() == 1 {
            return legal[0];
        }
        self.eval.run(info, legal);
        let idx = if self.temp <= 0.0 {
            self.eval.argmax()
        } else {
            self.eval.softmax(self.temp);
            self.eval.sample(rng)
        };
        legal[idx]
    }
    fn name(&self) -> String {
        self.label.clone()
    }
}

/// Parse an agent spec: random | greedy | smart | net:PATH[:TEMP] | search:... (see search.rs)
pub fn make_agent(spec: &str, cache: &mut ModelCache) -> Box<dyn Agent> {
    let parts: Vec<&str> = spec.split(':').collect();
    match parts[0] {
        "random" => Box::new(RandomAgent),
        "greedy" => Box::new(GreedyAgent),
        "smart" => Box::new(SmartAgent),
        "smart_v2" => Box::new(SmartV2Agent {
            params: crate::smart_v2::Params::from_spec(parts.get(1).copied().unwrap_or("")),
            label: spec.to_string(),
        }),
        "net" => {
            let model = cache.get(parts[1]);
            let temp = parts.get(2).map_or(0.0, |s| s.parse().unwrap());
            Box::new(NetAgent { eval: NetEval::new(model), temp, label: spec.to_string() })
        }
        "search" => crate::search::make_search_agent(&parts[1..], cache, spec),
        other => panic!("unknown agent spec {other}"),
    }
}

#[derive(Default, Clone)]
pub struct ModelCache {
    models: Vec<(String, Arc<Model>)>,
}

impl ModelCache {
    pub fn get(&mut self, path: &str) -> Arc<Model> {
        if let Some((_, m)) = self.models.iter().find(|(p, _)| p == path) {
            return m.clone();
        }
        let m = Arc::new(Model::load(path));
        self.models.push((path.to_string(), m.clone()));
        m
    }
}
