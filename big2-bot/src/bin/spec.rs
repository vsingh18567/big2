//! Print the feature spec (dims and scales) as JSON for the Python trainer.
use big2_bot::features::spec;

fn main() {
    let s = spec();
    let f = |v: &[f32]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
    println!(
        "{{\"state_dim\": {}, \"action_dim\": {}, \"state_scale\": [{}], \"action_scale\": [{}]}}",
        s.state_scale.len(),
        s.action_scale.len(),
        f(&s.state_scale),
        f(&s.action_scale)
    );
}
