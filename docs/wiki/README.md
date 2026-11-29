# Big 2 simulator and benchmarks

The [main project goal](../../README.md) is to build a strong Big 2 bot without prescribing its architecture.

- [Rust environment](rust-env.md): game engine, legal moves, observations, and rewards.
- [Rust Python API](rust-python-api.md): Python access to the simulator.
- [Test and benchmark runbook](test-runbook.md): development setup, tests, and evaluation.
- [Bot](bot.md): the trained bot — engine, network, training, search, learned opponent model, usage.

Rust owns game rules, simulation, legal move generation, public observation encoding, and terminal rewards. The Python benchmark package only adapts Rust output and selects legal moves. New bots can choose their own architecture and use the fixed benchmark opponents to compare performance.
