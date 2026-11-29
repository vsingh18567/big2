//! CPU inference for the policy/value network trained in `big2/bot/model.py`.
//!
//! Architecture (all ReLU):
//!   h = tower(state * state_scale)                       [H]
//!   value = v(h)                                         scalar
//!   z_c = relu(ph(h) + pa(action_c * action_scale))      [J] per candidate
//!   logit_c = head(z_c)                                  MLP ending in 1 output
//!
//! Weights are stored transposed (`[in][out]`) so every layer is an axpy over the
//! non-zero inputs, which exploits sparse binary features and ReLU zeros.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::features::{action_dim, spec, state_dim};
#[allow(unused_imports)]
use crate::features::ext_state_dim;

pub struct Dense {
    pub inp: usize,
    pub out: usize,
    /// Transposed weights, `[inp][out]`.
    pub wt: Vec<f32>,
    pub b: Vec<f32>,
}

#[inline]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let n = a.len() / 16 * 16;
    for i in (0..n).step_by(16) {
        for k in 0..16 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

impl Dense {
    fn from_torch(w: &Tensor, b: Option<&Tensor>) -> Dense {
        assert_eq!(w.dims.len(), 2);
        let (out, inp) = (w.dims[0], w.dims[1]);
        let mut wt = vec![0f32; inp * out];
        for o in 0..out {
            for i in 0..inp {
                wt[i * out + o] = w.data[o * inp + i];
            }
        }
        let b = match b {
            Some(b) => {
                assert_eq!(b.data.len(), out);
                b.data.clone()
            }
            None => vec![0f32; out],
        };
        Dense { inp, out, wt, b }
    }

    /// y = b + W x, skipping zero inputs.
    #[inline]
    pub fn forward(&self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        for (i, &v) in x.iter().enumerate() {
            if v != 0.0 {
                axpy(v, &self.wt[i * self.out..(i + 1) * self.out], y);
            }
        }
    }

    /// y = b + W (x_u8 * scale), skipping zero inputs.
    #[inline]
    pub fn forward_u8(&self, x: &[u8], scale: &[f32], y: &mut [f32], add_bias: bool) {
        if add_bias {
            y.copy_from_slice(&self.b);
        } else {
            y.fill(0.0);
        }
        for (i, &v) in x.iter().enumerate() {
            if v != 0 {
                axpy(v as f32 * scale[i], &self.wt[i * self.out..(i + 1) * self.out], y);
            }
        }
    }
}

#[inline]
fn relu(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

struct Tensor {
    name: String,
    dims: Vec<usize>,
    data: Vec<f32>,
}

pub struct Model {
    pub tower: Vec<Dense>,
    pub value: Dense,
    pub ph: Dense,
    pub pa: Dense,
    /// Head layers after z; the last one has a single output.
    pub head: Vec<Dense>,
    pub hidden: usize,
    pub joint: usize,
    /// Input includes the acting player's style features (opponent model).
    pub ext: bool,
    /// Input includes the three opponents' style features (style-aware policy).
    pub opp: bool,
}

impl Model {
    pub fn input_dim(&self) -> usize {
        self.tower[0].inp
    }

    pub fn scale(&self) -> &'static [f32] {
        let sp = spec();
        if self.ext {
            &sp.ext_scale
        } else if self.opp {
            &sp.opp_scale
        } else {
            &sp.state_scale
        }
    }

    /// Encode the state features this model expects.
    pub fn encode(&self, info: &crate::info::Info, out: &mut [u8]) {
        if self.ext {
            crate::features::encode_state_ext(info, out);
        } else if self.opp {
            crate::features::encode_state_opp(info, out);
        } else {
            crate::features::encode_state(info, out);
        }
    }
}

/// Per-thread scratch buffers.
#[derive(Default)]
pub struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    ph: Vec<f32>,
    z: Vec<f32>,
    z2: Vec<f32>,
}

fn read_u32(r: &mut impl Read) -> u32 {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).expect("truncated weights file");
    u32::from_le_bytes(buf)
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Model {
        let path = path.as_ref();
        let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"B2NN", "bad weights magic");
        let _version = read_u32(&mut r);
        let n = read_u32(&mut r) as usize;
        let mut tensors = Vec::with_capacity(n);
        for _ in 0..n {
            let len = read_u32(&mut r) as usize;
            let mut name = vec![0u8; len];
            r.read_exact(&mut name).unwrap();
            let ndim = read_u32(&mut r) as usize;
            let dims: Vec<usize> = (0..ndim).map(|_| read_u32(&mut r) as usize).collect();
            let count: usize = dims.iter().product();
            let mut bytes = vec![0u8; count * 4];
            r.read_exact(&mut bytes).unwrap();
            let data = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            tensors.push(Tensor { name: String::from_utf8(name).unwrap(), dims, data });
        }
        let get = |name: &str| tensors.iter().find(|t| t.name == name);
        let need = |name: &str| get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let mut tower = Vec::new();
        for i in 0.. {
            let Some(w) = get(&format!("tower.{i}.weight")) else { break };
            tower.push(Dense::from_torch(w, get(&format!("tower.{i}.bias"))));
        }
        let mut head = Vec::new();
        for i in 0.. {
            let Some(w) = get(&format!("head.{i}.weight")) else { break };
            head.push(Dense::from_torch(w, get(&format!("head.{i}.bias"))));
        }
        let value = Dense::from_torch(need("value.weight"), get("value.bias"));
        let ph = Dense::from_torch(need("ph.weight"), get("ph.bias"));
        let pa = Dense::from_torch(need("pa.weight"), None);
        let ext = tower[0].inp == crate::features::ext_state_dim();
        let opp = tower[0].inp == crate::features::opp_state_dim();
        assert!(ext || opp || tower[0].inp == state_dim(), "state dim mismatch: retrain or re-export");
        assert_eq!(pa.inp, action_dim(), "action dim mismatch");
        assert_eq!(head.last().unwrap().out, 1);
        let hidden = tower.last().unwrap().out;
        let joint = ph.out;
        Model { tower, value, ph, pa, head, hidden, joint, ext, opp }
    }

    /// Run the state tower; returns the value and leaves `ph(h)` in scratch.
    pub fn state_forward(&self, state: &[u8], s: &mut Scratch) -> f32 {
        let sp = spec();
        let maxw = self.tower.iter().map(|d| d.out).max().unwrap();
        s.a.resize(maxw, 0.0);
        s.b.resize(maxw, 0.0);
        let first = &self.tower[0];
        let _ = &sp;
        first.forward_u8(state, self.scale(), &mut s.a[..first.out], true);
        relu(&mut s.a[..first.out]);
        let mut width = first.out;
        for d in &self.tower[1..] {
            d.forward(&s.a[..width], &mut s.b[..d.out]);
            relu(&mut s.b[..d.out]);
            std::mem::swap(&mut s.a, &mut s.b);
            width = d.out;
        }
        let mut v = [0f32];
        self.value.forward(&s.a[..width], &mut v);
        s.ph.resize(self.joint, 0.0);
        self.ph.forward(&s.a[..width], &mut s.ph);
        v[0]
    }

    /// Logit of one candidate given the state pass already run into `s`.
    pub fn action_logit(&self, action: &[u8], s: &mut Scratch) -> f32 {
        let sp = spec();
        s.z.resize(self.joint, 0.0);
        self.pa.forward_u8(action, &sp.action_scale, &mut s.z, false);
        for (z, p) in s.z.iter_mut().zip(&s.ph) {
            *z += p;
            if *z < 0.0 {
                *z = 0.0;
            }
        }
        let mut width = self.joint;
        let nh = self.head.len();
        for (li, d) in self.head.iter().enumerate() {
            if li + 1 == nh {
                return d.b[0] + dot(&d.wt[..width], &s.z[..width]);
            }
            s.z2.resize(d.out, 0.0);
            d.forward(&s.z[..width], &mut s.z2);
            relu(&mut s.z2);
            std::mem::swap(&mut s.z, &mut s.z2);
            width = d.out;
        }
        unreachable!()
    }

    /// Value and logits for a state and its flattened candidate features.
    pub fn evaluate(&self, state: &[u8], cands: &[u8], logits: &mut Vec<f32>, s: &mut Scratch) -> f32 {
        let a = action_dim();
        let v = self.state_forward(state, s);
        logits.clear();
        for c in cands.chunks_exact(a) {
            logits.push(self.action_logit(c, s));
        }
        v
    }
}
