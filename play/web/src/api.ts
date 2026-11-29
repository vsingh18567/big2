export type Move = { id: number; cards: number[] }
export type Play = { player: number; cards: number[] }
export type Bots = 'fast' | 'best' | 'smart_v2'

export type State = {
  bots: Bots
  hand: number[]
  counts: number[]
  turn: number
  done: boolean
  winner: number | null
  trick: Play[]
  previousTrick: Play[]
  lastAction: Record<string, 'pass' | 'play'>
  leading: boolean
  legal: Move[]
  probs: { moves: (Move & { p: number })[] } | null
  hands: number[][] | null
}

async function call(path: string, body?: unknown): Promise<State> {
  const res = await fetch(`/api/${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export const api = {
  state: () => call('state'),
  newGame: (bots: Bots) => call('new', { bots }),
  step: () => call('step', {}),
  play: (move: number) => call('play', { move }),
}
