//! Lockstep equivalence between the fast engine and the reference `Big2Env`.

use big2_bot::game::Game;
use big2_bot::rng::Rng;
use big2_bot::tables::{NONE, tables};
use big2_rust::Big2Env;

#[test]
fn beats_matches_reference_catalog() {
    let t = tables();
    let mut rng = Rng::new(1);
    let n = t.num_moves as u32;
    for _ in 0..2_000_000 {
        let a = rng.below(n);
        let b = 1 + rng.below(n - 1);
        assert_eq!(t.beats(a, b), t.catalog.beats(a, b), "a={a} b={b}");
    }
    // Exhaustive among same-size five-card moves of different kinds near boundaries.
    for a in (0..n).step_by(97) {
        for b in (1..n).step_by(89) {
            assert_eq!(t.beats(a, b), t.catalog.beats(a, b));
        }
    }
}

#[test]
fn legal_moves_and_transitions_match_reference() {
    let t = tables();
    let mut rng = Rng::new(7);
    let mut legal = Vec::new();
    let mut games = 0;
    let mut steps = 0usize;
    for seed in 0..3000u64 {
        let mut env = Big2Env::new(seed * 7919 + 3);
        let mut g = Game::from_hands(env.state.hands);
        assert_eq!(g.turn, env.state.current_player);
        while !env.state.done {
            let reference = env.legal_move_ids(&t.catalog);
            g.legal_moves(&mut legal);
            assert_eq!(legal, reference, "seed {seed} step {steps}");
            // Bias toward playing cards so games reach five-card fights and endings.
            let mv = if reference.len() > 1 && rng.below(4) != 0 {
                reference[1 + rng.below(reference.len() as u32 - 1) as usize]
            } else {
                reference[rng.below(reference.len() as u32) as usize]
            };
            env.step(mv, &t.catalog).unwrap();
            g.step(mv);
            steps += 1;
            assert_eq!(g.hands, env.state.hands);
            assert_eq!(g.done, env.state.done);
            if !g.done {
                assert_eq!(g.turn, env.state.current_player);
            }
            assert_eq!(g.last_move == NONE, env.state.last_move_id.is_none());
        }
        let env_rewards = big2_rust::terminal_rewards(&env);
        assert_eq!(g.rewards(), env_rewards);
        games += 1;
    }
    assert!(games == 3000 && steps > 50_000);
}

#[test]
fn reference_seed_deal_matches() {
    for seed in [1u64, 2, 99, 123456789] {
        let env = Big2Env::new(seed);
        let g = Game::from_reference_seed(seed);
        assert_eq!(g.hands, env.state.hands);
    }
}

#[test]
fn info_from_history_matches_game_info() {
    use big2_bot::info::{Action, info_from_history};
    let mut rng = Rng::new(11);
    let mut legal = Vec::new();
    for _ in 0..500 {
        let mut g = Game::random_deal(&mut rng);
        let mut hist = Vec::new();
        while !g.done {
            g.legal_moves(&mut legal);
            let info = g.info();
            // Relabel seats relative to the actor to mimic the Python harness frame.
            let me = info.me;
            let rel: Vec<Action> = hist.iter().map(|a: &Action| Action { actor: (a.actor + 4 - me) % 4, mv: a.mv }).collect();
            let r = info_from_history(0, info.hand, &rel);
            for p in 0..4usize {
                let q = (p + me as usize) % 4;
                assert_eq!(r.played[p], info.played[q]);
                assert_eq!(r.counts[p], info.counts[q]);
                assert_eq!(r.pass_min[p], info.pass_min[q]);
                assert_eq!(r.style[p], info.style[q]);
                assert_eq!(r.passed & (1 << p) != 0, info.passed & (1 << q) != 0);
            }
            assert_eq!(r.last_move, info.last_move);
            assert_eq!(r.first_turn, info.first_turn);
            assert_eq!(r.n_actions, info.n_actions);
            if r.last_move != big2_bot::tables::NONE {
                assert_eq!((r.last_actor + me) % 4, info.last_actor);
            }
            let mv = legal[rng.below(legal.len() as u32) as usize];
            hist.push(Action { actor: g.turn, mv });
            g.step(mv);
        }
    }
}
