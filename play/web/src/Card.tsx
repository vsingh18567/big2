const RANKS = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2']
const SUITS = ['♦', '♣', '♥', '♠']

type Props = {
  card: number
  size?: 'lg' | 'md' | 'sm'
  selected?: boolean
  onClick?: () => void
}

export function Card({ card, size = 'lg', selected, onClick }: Props) {
  const rank = RANKS[card >> 2]
  const suit = SUITS[card & 3]
  const red = (card & 3) === 0 || (card & 3) === 2
  return (
    <div
      className={`card card-${size} ${red ? 'red' : ''} ${selected ? 'selected' : ''} ${onClick ? 'clickable' : ''}`}
      onClick={onClick}
    >
      <span className="corner">
        {rank}
        <br />
        {suit}
      </span>
      <span className="pip">{suit}</span>
    </div>
  )
}

export function CardBack({ size = 'sm' }: { size?: 'sm' | 'md' }) {
  return <div className={`card card-${size} back`} />
}
