# Play against the bots

```sh
cargo build --release --manifest-path big2-bot/Cargo.toml && uv pip install -e ./big2-bot
(cd play/web && npm install && npm run build)
.venv/bin/python -m play.server   # http://127.0.0.1:8765
```

Space: next bot move · click cards + Enter: play · P: pass · H: bot probabilities · N: new game
