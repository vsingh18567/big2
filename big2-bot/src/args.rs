//! Tiny `--key value` argument parser.
use std::collections::HashMap;

pub struct Args(pub HashMap<String, String>);

impl Args {
    pub fn parse() -> Args {
        let v: Vec<String> = std::env::args().skip(1).collect();
        let mut m = HashMap::new();
        let mut i = 0;
        while i < v.len() {
            let k = v[i].trim_start_matches("--").to_string();
            if i + 1 < v.len() && !v[i + 1].starts_with("--") {
                m.insert(k, v[i + 1].clone());
                i += 2;
            } else {
                m.insert(k, "1".into());
                i += 1;
            }
        }
        Args(m)
    }
    pub fn get<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.0.get(k).map(|s| s.parse().ok().unwrap_or_else(|| panic!("bad --{k}"))).unwrap_or(default)
    }
    pub fn str(&self, k: &str, default: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| default.to_string())
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
}
