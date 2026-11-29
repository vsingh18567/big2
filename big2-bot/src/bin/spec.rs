//! Print the feature spec (dims and scales) as JSON for the Python trainer.
use big2_bot::features::spec;

fn main() {
    let s = spec();
    let f = |v: &[f32]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",");
    println!(
        "{{\"state_dim\": {}, \"action_dim\": {}, \"ext_state_dim\": {}, \"state_scale\": [{}], \"action_scale\": [{}], \"ext_scale\": [{}], \"opp_state_dim\": {}, \"opp_scale\": [{}]}}",
        s.state_scale.len(),
        s.action_scale.len(),
        s.ext_scale.len(),
        f(&s.state_scale),
        f(&s.action_scale),
        f(&s.ext_scale),
        s.opp_scale.len(),
        f(&s.opp_scale)
    );
}
