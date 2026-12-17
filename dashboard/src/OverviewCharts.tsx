import { useMemo, useState, type CSSProperties } from 'react'
import { summarizeTransactions } from './analytics'
import { number, type Transaction } from './data'

type Summary = ReturnType<typeof summarizeTransactions>
const percent = new Intl.NumberFormat('id-ID', { style: 'percent', maximumFractionDigits: 2 })
const shortDate = new Intl.DateTimeFormat('id-ID', { day: 'numeric', month: 'short', timeZone: 'UTC' })
const fullDate = new Intl.DateTimeFormat('id-ID', { dateStyle: 'long', timeZone: 'UTC' })

function DailyTrend({ daily }: { daily: Summary['daily'] }) {
  const [active, setActive] = useState<number>()
  if (!daily.length) return <p className="overview-empty">Belum ada transaksi.</p>

  const left = 60, right = 750, top = 14, bottom = 122
  const max = daily.reduce((value, day) => Math.max(value, day.total), 1)
  const steps = Math.min(max, 4)
  const interval = Math.ceil(max / steps)
  const x = (i: number) => daily.length === 1 ? (left + right) / 2 : left + (right - left) * i / (daily.length - 1)
  const y = (value: number) => bottom - (bottom - top) * value / (steps * interval)
  const points = (key: 'total' | 'flagged') => daily.map((day, i) => `${x(i)},${y(day[key])}`).join(' ')
  const labelStep = Math.max(1, Math.ceil((daily.length - 1) / 7))
  const describe = ({ date, total, flagged }: Summary['daily'][number]) =>
    `${fullDate.format(new Date(date))}: ${number.format(total)} transaksi, ${number.format(flagged)} label 1${total ? ` (${percent.format(flagged / total)})` : ''}`
  const current = active === undefined ? undefined : daily[active]

  return <>
    <div className="overview-legend"><span><i />Total transaksi</span><span><i />Label 1</span></div>
    <div className="overview-scroll" role="region" aria-label="Area grafik tren harian" tabIndex={0}>
      <svg className="overview-trend" viewBox="0 0 780 154" role="group" aria-label="Grafik jumlah transaksi per hari">
        {Array.from({ length: steps + 1 }, (_, i) => <g key={i} aria-hidden="true">
          <line className="trend-gridline" x1={left} x2={right} y1={y(i * interval)} y2={y(i * interval)} />
          <text x={left - 9} y={y(i * interval)} dy=".35em" textAnchor="end">{number.format(i * interval)}</text>
        </g>)}
        {daily.map(({ date }, i) => (i % labelStep === 0 && (i === 0 || daily.length - 1 - i >= labelStep / 2) || i === daily.length - 1) &&
          <text key={date} x={x(i)} y={bottom + 23} textAnchor="middle" aria-hidden="true">{shortDate.format(new Date(date))}</text>)}
        <polyline className="trend-total" points={points('total')} aria-hidden="true" />
        <polyline className="trend-flagged" points={points('flagged')} aria-hidden="true" />
        {daily.map((day, i) => {
          const hitWidth = Math.min(50, (right - left) / Math.max(1, daily.length - 1))
          return <g key={day.date} className="trend-day" tabIndex={0} role="img" aria-label={describe(day)}
            onFocus={() => setActive(i)} onBlur={() => setActive(undefined)}
            onPointerEnter={() => setActive(i)} onPointerLeave={() => setActive(undefined)}>
            <title>{describe(day)}</title>
            <line className="trend-marker" x1={x(i)} x2={x(i)} y1={top} y2={bottom} />
            <circle className="trend-total" cx={x(i)} cy={y(day.total)} r={daily.length > 30 ? 2 : 4} />
            <circle className="trend-flagged" cx={x(i)} cy={y(day.flagged)} r={daily.length > 30 ? 2 : 4} />
            <rect x={x(i) - hitWidth / 2} y={top - 7} width={hitWidth} height={bottom - top + 14} fill="transparent" />
          </g>
        })}
      </svg>
    </div>
    <p className="overview-chart-note">{current ? describe(current) : 'Arahkan kursor atau fokuskan titik untuk melihat jumlah dan proporsi label 1.'}</p>
  </>
}

function PaymentFormats({ formats }: { formats: Summary['byFormat'] }) {
  if (!formats.length) return <p className="overview-empty">Belum ada transaksi.</p>
  return <>
    <ul className="format-bars">
      {formats.map(({ format, total, flagged, rate }) => <li key={format}>
        <div><strong>{format || 'Tidak diketahui'}</strong><span>{percent.format(rate)}</span></div>
        <div className="format-track" aria-hidden="true"><span style={{ width: `${rate * 100}%` }} /></div>
        <small>{number.format(flagged)} dari {number.format(total)} transaksi berlabel 1</small>
      </li>)}
    </ul>
    <p className="overview-chart-note">Skala batang: 0 hingga 100%. Perhatikan jumlah transaksi tiap format saat membandingkan proporsi.</p>
  </>
}

function BankHeatmap({ heatmap }: { heatmap: Summary['heatmap'] }) {
  const { fromBanks, toBanks, cells, flaggedTotal } = heatmap
  if (!flaggedTotal) return <p className="overview-empty">Tidak ada transaksi berlabel 1.</p>
  const values = cells.flat()
  const peak = Math.max(1, ...values)
  const displayed = values.reduce((sum, count) => sum + count, 0)
  return <>
    <div className="overview-scroll" role="region" aria-label="Matriks bank pengirim dan penerima" tabIndex={0}>
      <table className="bank-heatmap">
        <caption>Baris: bank pengirim. Kolom: bank penerima.</caption>
        <thead><tr><th scope="col">Pengirim</th>{toBanks.map((bank) => <th key={bank} scope="col">Bank {bank}</th>)}</tr></thead>
        <tbody>{fromBanks.map((from, row) => <tr key={from}>
          <th scope="row">Bank {from}</th>
          {toBanks.map((to, column) => {
            const count = cells[row][column]
            const shade = count > 0 ? 0.16 + (count / peak) * 0.84 : 0
            return <td key={to} className={shade >= 0.68 ? 'heatmap-dark' : undefined}
              style={{ '--heat': shade } as CSSProperties}
              title={`Bank ${from} ke Bank ${to}: ${number.format(count)} transaksi label 1`}>{number.format(count)}</td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
    <p className="overview-chart-note">Maksimal 8 bank teratas per arah berdasarkan jumlah label 1. Warna lebih gelap berarti lebih banyak transaksi. Matriks mencakup {number.format(displayed)} dari {number.format(flaggedTotal)} transaksi label 1.</p>
  </>
}

export function OverviewCharts({ rows }: { rows: Transaction[] }) {
  const { daily, byFormat, heatmap } = useMemo(() => summarizeTransactions(rows), [rows])
  return <div className="overview-charts" aria-label="Grafik sampel demo">
    <section className="panel overview-chart overview-chart-wide" aria-labelledby="daily-trend-title">
      <div className="panel-head"><div><p className="eyebrow index">01 / WAKTU</p><h2 id="daily-trend-title">Tren transaksi harian</h2></div></div>
      <div className="overview-chart-body"><DailyTrend daily={daily} /></div>
    </section>
    <section className="panel overview-chart" aria-labelledby="payment-format-title">
      <div className="panel-head"><div><p className="eyebrow index">02 / PEMBAYARAN</p><h2 id="payment-format-title">Label 1 per format pembayaran</h2></div></div>
      <div className="overview-chart-body"><PaymentFormats formats={byFormat} /></div>
    </section>
    <section className="panel overview-chart" aria-labelledby="bank-heatmap-title">
      <div className="panel-head"><div><p className="eyebrow index">03 / ARAH TRANSFER</p><h2 id="bank-heatmap-title">Heatmap transfer antarbank</h2></div></div>
      <div className="overview-chart-body"><BankHeatmap heatmap={heatmap} /></div>
    </section>
  </div>
}
