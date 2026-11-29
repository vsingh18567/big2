import { useCallback, useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { api, type Bots, type Move, type Play, type State } from './api'
import { Card, CardBack } from './Card'

const NAMES = ['You', 'Bot 1', 'Bot 2', 'Bot 3']
const BOT_LABELS: Record<Bots, string> = { fast: 'Network', best: 'Search', smart_v2: 'smart_v2' }
const sameCards = (a: number[], b: number[]) => a.length === b.length && a.every((c) => b.includes(c))

export default function App() {
  const [state, setState] = useState<State | null>(null)
  const [selected, setSelected] = useState<number[]>([])
  const [busy, setBusy] = useState(false)
  const [showHints, setShowHints] = useState(() => localStorage.getItem('hints') !== 'off')

  const run = useCallback(
    async (fn: () => Promise<State>) => {
      if (busy) return
      ;(document.activeElement as HTMLElement | null)?.blur()
      setBusy(true)
      try {
        const s = await fn()
        setState(s)
        setSelected([])
      } finally {
        setBusy(false)
      }
    },
    [busy],
  )

  useEffect(() => {
    api.state().then(setState)
  }, [])

  useEffect(() => localStorage.setItem('hints', showHints ? 'on' : 'off'), [showHints])

  const myTurn = !!state && !state.done && state.turn === 0
  const canPass = myTurn && state.legal.some((m) => m.id === 0)
  const match: Move | undefined = useMemo(
    () => (myTurn ? state.legal.find((m) => m.id !== 0 && sameCards(m.cards, selected)) : undefined),
    [myTurn, state, selected],
  )

  const step = useCallback(() => run(api.step), [run])
  const pass = useCallback(() => canPass && run(() => api.play(0)), [canPass, run])
  const playSelected = useCallback(() => match && run(() => api.play(match.id)), [match, run])
  const newGame = useCallback((bots: Bots) => run(() => api.newGame(bots)), [run])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!state || e.target instanceof HTMLSelectElement) return
      if (e.code === 'Space') {
        e.preventDefault()
        if (state.done) return
        if (state.turn !== 0) step()
        else if (state.legal.length === 1 && state.legal[0].id === 0) pass()
      } else if (e.key === 'Enter') {
        e.preventDefault()
        playSelected()
      }
      else if (e.key === 'p' || e.key === 'P') pass()
      else if (e.key === 'h' || e.key === 'H') setShowHints((v) => !v)
      else if (e.key === 'Escape') setSelected([])
      else if ((e.key === 'n' || e.key === 'N') && state.done) newGame(state.bots)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [state, step, pass, playSelected, newGame])

  if (!state) return null

  const toggle = (c: number) =>
    myTurn && setSelected((s) => (s.includes(c) ? s.filter((x) => x !== c) : [...s, c]))

  return (
    <div className="app">
      <header>
        <span className="title">Big 2</span>
        <div className="header-controls">
          <select value={state.bots} onChange={(e) => newGame(e.target.value as Bots)}>
            {(Object.keys(BOT_LABELS) as Bots[]).map((b) => (
              <option key={b} value={b}>
                vs {BOT_LABELS[b]}
              </option>
            ))}
          </select>
          <button onClick={() => newGame(state.bots)}>New game</button>
          <button className={showHints ? 'on' : ''} onClick={() => setShowHints((v) => !v)}>
            Bot probabilities <kbd>H</kbd>
          </button>
        </div>
      </header>

      <main className="table">
        {[1, 2, 3].map((p) => (
          <Seat key={p} player={p} state={state} thinking={busy && state.turn === p} />
        ))}
        <Pile trick={state.trick} previous={state.previousTrick} />
        <div className="status">
          {!state.done &&
            (myTurn ? (
              <span className="your-turn">{state.leading ? 'Your lead' : 'Your turn'}</span>
            ) : (
              <span>
                <kbd>Space</kbd> {NAMES[state.turn]}
              </span>
            ))}
        </div>
      </main>

      <section className={`me ${myTurn ? 'active' : ''}`}>
        <div className="hand">
          <AnimatePresence initial={false}>
            {state.hand.map((c) => (
              <motion.div key={c} layout exit={{ opacity: 0, y: -40 }} transition={{ duration: 0.2 }}>
                <Card card={c} selected={selected.includes(c)} onClick={myTurn ? () => toggle(c) : undefined} />
              </motion.div>
            ))}
          </AnimatePresence>
        </div>
        <div className="actions">
          <button className="primary" disabled={!match || busy} onClick={playSelected}>
            Play <kbd>Enter</kbd>
          </button>
          <button disabled={!canPass || busy} onClick={pass}>
            Pass <kbd>P</kbd>
          </button>
        </div>
      </section>

      {showHints && myTurn && state.probs && (
        <aside className="hints">
          <h3>Bot would play</h3>
          {state.probs.moves.filter((m, i) => i === 0 || m.p >= 0.01).map((m) => (
            <button key={m.id} className="hint" onClick={() => (m.id === 0 ? pass() : setSelected(m.cards))}>
              <span className="hint-cards">
                {m.id === 0 ? <span className="pass-label">Pass</span> : m.cards.map((c) => <Card key={c} card={c} size="sm" />)}
              </span>
              <span className="bar">
                <span style={{ width: `${m.p * 100}%` }} />
              </span>
              <span className="pct">{(m.p * 100).toFixed(m.p < 0.1 ? 1 : 0)}%</span>
            </button>
          ))}
        </aside>
      )}

      {state.done && <GameOver state={state} onNew={() => newGame(state.bots)} />}
    </div>
  )
}

function Seat({ player, state, thinking }: { player: number; state: State; thinking: boolean }) {
  const count = state.counts[player]
  const action = state.lastAction[String(player)]
  const active = !state.done && state.turn === player
  return (
    <div className={`seat seat-${player} ${active ? 'active' : ''}`}>
      <div className="seat-name">
        {NAMES[player]}
        <span className="count">{count}</span>
      </div>
      <div className="backs">
        {Array.from({ length: count }, (_, i) => (
          <CardBack key={i} />
        ))}
      </div>
      <div className="seat-action">
        {thinking ? <span className="thinking">thinking…</span> : action === 'pass' ? <span className="passed">Pass</span> : null}
      </div>
    </div>
  )
}

function Pile({ trick, previous }: { trick: Play[]; previous: Play[] }) {
  const plays = trick.length ? trick : previous.slice(-1)
  const stale = !trick.length
  return (
    <div className={`pile ${stale ? 'stale' : ''}`}>
      <AnimatePresence>
        {plays.map((play, i) => {
          const depth = plays.length - 1 - i
          return (
            <motion.div
              key={`${play.player}-${play.cards.join(',')}`}
              className="pile-play"
              initial={{ opacity: 0, scale: 0.8, y: 30 }}
              animate={{ opacity: depth === 0 ? 1 : Math.max(0.25, 0.7 - depth * 0.15), scale: 1 - depth * 0.06, y: -depth * 34 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
              style={{ zIndex: i }}
            >
              <div className="pile-cards">
                {play.cards.map((c) => (
                  <Card key={c} card={c} size="md" />
                ))}
              </div>
              {depth === 0 && <div className="pile-who">{NAMES[play.player]}</div>}
            </motion.div>
          )
        })}
      </AnimatePresence>
    </div>
  )
}

function GameOver({ state, onNew }: { state: State; onNew: () => void }) {
  const won = state.winner === 0
  return (
    <div className="overlay">
      <motion.div className="result" initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
        <h2>{won ? 'You win' : `${NAMES[state.winner ?? 0]} wins`}</h2>
        {state.hands?.map((h, p) =>
          p === state.winner || p === 0 ? null : (
            <div key={p} className="result-row">
              <span className="result-name">{NAMES[p]}</span>
              <span className="result-cards">
                {h.map((c) => (
                  <Card key={c} card={c} size="sm" />
                ))}
              </span>
            </div>
          ),
        )}
        <button className="primary" onClick={onNew}>
          New game <kbd>N</kbd>
        </button>
      </motion.div>
    </div>
  )
}
