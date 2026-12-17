import { ArrowDownUp, ArrowLeftRight, Banknote, GitFork, Hash, Repeat2, Waypoints } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { detectPatterns, patternKinds, rankEntities, type PatternExample, type PatternKind, type RankingRow } from './analytics'
import { number, type Transaction } from './data'

const nominal = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 2 })
const compact = new Intl.NumberFormat('id-ID', { notation: 'compact', maximumFractionDigits: 2 })
const descriptions: Record<PatternKind, { name: string; rule: string }> = {
  fanOut: { name: 'Fan-out', rule: 'Satu akun mengirim ke minimal tiga akun berbeda. Dihitung sekali per akun pengirim per hari.' },
  fanIn: { name: 'Fan-in', rule: 'Minimal tiga akun berbeda mengirim ke satu akun. Dihitung sekali per akun penerima per hari.' },
  reciprocal: { name: 'Transfer dua arah', rule: 'Dua akun saling mengirim. Dihitung sekali per pasangan akun per hari.' },
  cycle: { name: 'Siklus tiga akun', rule: 'Dana mengalir A ke B, B ke C, lalu kembali ke A dalam urutan waktu yang ketat. Dihitung sekali per siklus berarah per hari, tanpa membedakan akun awal.' },
}
const patternIcons = { fanOut: GitFork, fanIn: ArrowDownUp, reciprocal: ArrowLeftRight, cycle: Repeat2 }
type Rankings = ReturnType<typeof rankEntities>
const byCases = (a: RankingRow, b: RankingRow) => b.cases - a.cases || a.name.localeCompare(b.name, 'id', { numeric: true })

function Ranking({ title, rows, measure, currency }: { title: string; rows: RankingRow[]; measure: 'cases' | 'volume'; currency?: string }) {
  const volume = measure === 'volume'
  const top = rows.filter((row) => !volume || (currency && row.volume.has(currency)))
    .map((row) => ({ name: row.name, value: volume ? row.volume.get(currency!)! : row.cases }))
    .sort((a, b) => b.value - a.value || a.name.localeCompare(b.name, 'id', { numeric: true })).slice(0, 10)
  const max = Math.max(0, ...top.map(({ value }) => value))
  const min = Math.min(0, ...top.map(({ value }) => value))
  const span = max - min || 1
  const heading = useId()
  const Icon = volume ? Banknote : Hash
  return (
    <section className={`ranking ${volume ? 'ranking-volume' : ''}`} aria-labelledby={heading}>
      <header className="ranking-head">
        <span className="ranking-icon"><Icon size={18} aria-hidden="true" /></span>
        <div><h3 id={heading}>{title}</h3><p>{volume ? `Volume transaksi · ${currency ?? 'Tidak ada mata uang'}` : 'Jumlah transaksi · Label 1'}</p></div>
        <span className="ranking-badge">TOP 10</span>
      </header>
      {top.length ? <ol role="list">{top.map(({ name, value }, i) => {
        const unit = volume ? currency : 'transaksi'
        const exact = `${nominal.format(value)} ${unit}`
        return <li key={name} title={`${name}: ${exact}`}>
          <span className="ranking-position" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
          <span className="ranking-name">{name}</span>
          <div className="ranking-plot" aria-hidden="true"><div className="ranking-track"><span style={{ left: `${(Math.min(0, value) - min) / span * 100}%`, width: `${Math.abs(value) / span * 100}%` }} /><span className="ranking-value" style={{ left: `${(Math.max(0, value) - min) / span * 100}%` }}>{volume ? compact.format(value) : `${number.format(value)} transaksi`}</span></div></div>
          <span className="sr-only">{exact}</span>
        </li>
      })}</ol> : <p className="analytics-empty">Tidak ada transaksi label 1 untuk peringkat ini.</p>}
    </section>
  )
}

const letter = (index: number) => String.fromCharCode(65 + index)

function PatternGraph({ kind, sample }: { kind: PatternKind; sample: PatternExample }) {
  const markerId = useId()
  const fan = kind === 'fanOut' || kind === 'fanIn'
  const height = fan ? Math.max(155, sample.accounts.length * 27) : 155
  const points = sample.accounts.map((_, i) => {
    if (fan) return i === 0 ? { x: kind === 'fanOut' ? 55 : 265, y: height / 2 } :
      { x: kind === 'fanOut' ? 265 : 55, y: 22 + (i - 1) * (height - 44) / (sample.accounts.length - 2) }
    return (kind === 'cycle' ? [{ x: 65, y: 118 }, { x: 160, y: 31 }, { x: 255, y: 118 }] : [{ x: 70, y: 78 }, { x: 250, y: 78 }])[i]
  })

  return <>
    <figure className="pattern-figure category-enter" key={sample.edges.map((edge) => edge.exampleId).join(':')}>
    <svg className="pattern-svg" viewBox={`0 0 320 ${height}`} role="img" aria-label={`Graf ${descriptions[kind].name}. Arah dan detail transfer tersedia pada daftar detail.`}>
      <defs>{['normal', 'flagged'].map((tone) => <marker key={tone} id={`${markerId}-${tone}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 Z" className={`pattern-arrow ${tone}`} /></marker>)}</defs>
      {sample.edges.map(({ from, to, flagged }) => {
        const a = points[from]
        const b = points[to]
        const length = Math.hypot(b.x - a.x, b.y - a.y)
        const dx = (b.x - a.x) / length
        const dy = (b.y - a.y) / length
        const tone = flagged ? 'flagged' : 'normal'
        const bend = kind === 'reciprocal' ? 55 : 0
        const path = `M ${a.x + dx * 12 - dy * (bend ? 9 : 0)},${a.y + dy * 12 + dx * (bend ? 9 : 0)} Q ${(a.x + b.x) / 2 - dy * bend},${(a.y + b.y) / 2 + dx * bend} ${b.x - dx * 13 - dy * (bend ? 10 : 0)},${b.y - dy * 13 + dx * (bend ? 10 : 0)}`
        return <path key={`${from}-${to}`} d={path} className={`pattern-edge ${tone}`} markerEnd={`url(#${markerId}-${tone})`} />
      })}
      {points.map(({ x, y }, i) => <g key={i}><circle cx={x} cy={y} r="12" /><text x={x} y={y} textAnchor="middle" dominantBaseline="central">{letter(i)}</text></g>)}
    </svg>
    <figcaption className="pattern-legend"><span><i className="flagged" /> Memuat label 1</span><span><i /> Hanya label 0</span>{sample.omitted > 0 && <span>+{number.format(sample.omitted)} akun tidak digambar</span>}</figcaption>
    </figure>
    <details className="pattern-details">
      <summary>Lihat akun dan transfer pembentuk</summary>
      <ul>{sample.accounts.map((account, i) => <li key={i}><strong>{letter(i)}</strong> {account.account} (Bank {account.bank})</li>)}</ul>
      <ul>{sample.edges.map((edge) => <li key={`${edge.from}-${edge.to}`}><strong>{letter(edge.from)} &rarr; {letter(edge.to)}</strong>: {number.format(edge.count)} transfer, {number.format(edge.flagged)} label 1 (contoh TX-{edge.exampleId})</li>)}</ul>
    </details>
  </>
}

function PatternCard({ kind, result }: { kind: PatternKind; result: ReturnType<typeof detectPatterns>[PatternKind] }) {
  const [selected, setSelected] = useState(0)
  const sample = result.examples[selected] ?? result.examples[0]
  return <article className="pattern-card category-enter">
    <div className="pattern-info">
    <p className="eyebrow index">GRAF / CONTOH TRANSAKSI</p>
    <h3>{descriptions[kind].name}</h3>
    <p>{descriptions[kind].rule}</p>
    <dl className="pattern-counts">
      <div><dt>Kemunculan pola</dt><dd>{number.format(result.occurrences)}</dd></div>
      <div><dt>Transaksi label 1 unik</dt><dd>{number.format(result.flagged)}</dd></div>
    </dl>
    {sample ? (
      <label className="analytics-select">Contoh {descriptions[kind].name}
        <select value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
          {result.examples.map((example, i) => <option key={i} value={i}>Contoh {i + 1} · {example.date}</option>)}
        </select>
      </label>
    ) : <p className="analytics-empty">Tidak ada contoh yang memenuhi aturan di sampel ini.</p>}
    </div>
    {sample && <PatternGraph kind={kind} sample={sample} />}
  </article>
}

export function RankingPreview({ rankings, onOpen }: { rankings: Rankings; onOpen: () => void }) {
  return <section className="panel overview-rankings" aria-labelledby="overview-title">
    <div className="panel-head"><div><p className="eyebrow index">PERINGKAT / LABEL 1</p><h2 id="overview-title">Entitas paling sering terlibat</h2></div><button className="primary" type="button" onClick={onOpen}>Buka peringkat</button></div>
    <div className="overview-grid">{([{ title: 'Bank teratas', rows: rankings.banks }, { title: 'Rekening teratas', rows: rankings.accounts }]).map(({ title, rows }) => (
      <section key={title}><h3>{title}</h3>{rows.length ? <ol>{[...rows].sort(byCases).slice(0, 3).map((row) => <li key={row.name}><span>{row.name}</span><strong>{number.format(row.cases)} <small>transaksi</small></strong></li>)}</ol> : <p>Tidak ada transaksi label 1.</p>}</section>
    ))}</div>
  </section>
}

export function RankingBoard({ rankings }: { rankings: Rankings }) {
  const [measure, setMeasure] = useState<'cases' | 'volume'>('cases')
  const [chosenCurrency, setCurrency] = useState('')
  const currency = rankings.currencies.includes(chosenCurrency) ? chosenCurrency : rankings.currencies[0]
  return (
    <section className="analytics-body" aria-label="Peringkat bank dan rekening">
        <div className="analytics-toolbar">
        <div className="segments ranking-switch" role="group" aria-label="Metrik peringkat">
          <button type="button" aria-pressed={measure === 'cases'} onClick={() => setMeasure('cases')}>Jumlah transaksi</button>
          <button type="button" aria-pressed={measure === 'volume'} onClick={() => setMeasure('volume')}>Volume transaksi</button>
        </div>
        {measure === 'volume' && <label className="analytics-select currency-select">Mata uang pembayaran
          <select value={currency ?? ''} onChange={(event) => setCurrency(event.target.value)} disabled={!currency}>
            {!currency && <option value="">Tidak tersedia</option>}
            {rankings.currencies.map((unit) => <option key={unit} value={unit}>{unit}</option>)}
          </select>
        </label>}
        </div>
        <div className="analytics-grid category-enter" key={measure === 'volume' ? `volume:${currency}` : 'cases'}>
          <Ranking title="Bank teratas" rows={rankings.banks} measure={measure} currency={currency} />
          <Ranking title="Rekening teratas" rows={rankings.accounts} measure={measure} currency={currency} />
        </div>
        <p className="analytics-note">Cakupan: seluruh sampel label 1, tanpa filter daftar transaksi. Pengirim dan penerima dihitung, dengan satu hitungan per entitas untuk setiap transaksi.{measure === 'volume' && ' Volume memakai nominal dibayar, tanpa konversi kurs.'}</p>
    </section>
  )
}

export function PatternGallery({ rows }: { rows: Transaction[] }) {
  const patterns = useMemo(() => detectPatterns(rows), [rows])
  const [activePattern, setActivePattern] = useState<PatternKind>('fanOut')
  return <section className="analytics-body" aria-label="Galeri pola aliran dana">
        <div className="pattern-picker" role="group" aria-label="Pilih pola aliran dana">
          {patternKinds.map((kind) => {
            const Icon = patternIcons[kind]
            return <button key={kind} type="button" aria-pressed={kind === activePattern} onClick={() => setActivePattern(kind)}>
              <Icon size={18} aria-hidden="true" /><span>{descriptions[kind].name}</span><strong>{number.format(patterns[kind].occurrences)}</strong><small>kemunculan</small>
            </button>
          })}
        </div>
        <PatternCard key={activePattern} kind={activePattern} result={patterns[activePattern]} />
        <p className="analytics-note pattern-note"><Waypoints size={16} aria-hidden="true" /> Pola dicari pada hari yang sama dan melibatkan minimal satu transaksi label 1. Satu transaksi bisa muncul di beberapa pola. Graf adalah petunjuk untuk ditinjau, bukan bukti fraud.</p>
    </section>
}
