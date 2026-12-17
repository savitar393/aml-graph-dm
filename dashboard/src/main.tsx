import { Activity, ArrowDownLeft, ArrowDownRight, ArrowRight, BarChart3, ChevronLeft, ChevronRight, Database, ListFilter, Menu, Network, Search, ShieldCheck, X } from 'lucide-react'
import { StrictMode, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import csvUrl from '../../data/sample/demo_upload.csv?url&no-inline'
import { TrainingResults } from './TrainingResults'
import { PatternGallery, RankingBoard, RankingPreview } from './TransactionAnalytics'
import { TransactionGraph } from './TransactionGraph'
import { rankEntities } from './analytics'
import { filterTransactions, localGraph, money, number, parseTransactions, type Filters, type Transaction } from './data'
import './styles.css'

const defaultFilters: Filters = { label: 'flagged', query: '', bank: '', start: '', end: '' }
const pageSize = 8
const tabs = [
  { id: 'ringkasan', label: 'Ringkasan', title: 'Jelajahi aliran dana', description: 'Ikhtisar sampel transaksi dan entitas yang terlibat.' },
  { id: 'transaksi', label: 'Transaksi & Graf', title: 'Transaksi & graf', description: 'Telusuri arah transfer dan hubungan di sekitar rekening terpilih.' },
  { id: 'peringkat', label: 'Peringkat', title: 'Peringkat entitas', description: 'Bandingkan bank dan rekening berdasarkan transaksi berlabel 1.' },
  { id: 'pola', label: 'Pola Aliran', title: 'Pola aliran dana', description: 'Lihat bentuk jaringan dan contoh transfer dari sampel demo.' },
] as const

function Badge({ flagged }: { flagged: boolean }) {
  return <span className={`badge ${flagged ? 'badge-red' : ''}`}><i />{flagged ? 'Label 1' : 'Label 0'}</span>
}

function App() {
  const [data, setData] = useState<Transaction[] | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [filters, setFilters] = useState(defaultFilters)
  const [page, setPage] = useState(0)
  const [chosenId, setChosenId] = useState<number>()
  const [hours, setHours] = useState(24)
  const [inspection, setInspection] = useState<{ graph: ReturnType<typeof localGraph>; edgeId: string }>()
  const [section, setSection] = useState<'explore' | 'model'>('explore')
  const [tab, setTab] = useState(0)
  const drawer = useRef<HTMLDialogElement>(null)
  const currentTab = tabs[tab]
  const exploring = section === 'explore'
  const deferredQuery = useDeferredValue(filters.query)

  useEffect(() => {
    const controller = new AbortController()
    fetch(csvUrl, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`CSV demo tidak dapat dimuat (HTTP ${response.status}).`)
        return response.text()
      })
      .then((csv) => { if (!controller.signal.aborted) setData(parseTransactions(csv)) })
      .catch((reason: unknown) => { if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'CSV demo tidak dapat dimuat.') })
    return () => controller.abort()
  }, [attempt])

  const summary = useMemo(() => {
    const banks = new Set<string>()
    let flagged = 0
    for (const tx of data ?? []) {
      banks.add(tx.from.bank)
      banks.add(tx.to.bank)
      if (tx.flagged) flagged++
    }
    return { banks: [...banks].sort((a, b) => a.localeCompare(b, 'id', { numeric: true })), flagged }
  }, [data])
  const filtered = useMemo(() => filterTransactions(data ?? [], { ...filters, query: deferredQuery }), [data, filters.label, filters.bank, filters.start, filters.end, deferredQuery])
  const selected = filtered.find((tx) => tx.id === chosenId) ?? filtered[0]
  const graph = useMemo(() => data && selected ? localGraph(data, selected, hours) : null, [data, selected, hours])
  const inspected = graph ? graph.transfers.get(inspection?.graph === graph ? inspection.edgeId : graph.selectedKey) : undefined
  const pages = Math.max(1, Math.ceil(filtered.length / pageSize))
  const currentPage = Math.min(page, pages - 1)
  const visible = filtered.slice(currentPage * pageSize, (currentPage + 1) * pageSize)
  const rankings = useMemo(() => data ? rankEntities(data) : null, [data])

  function changeFilter<K extends keyof Filters>(key: K, value: Filters[K]) {
    setFilters({ ...filters, [key]: value })
    setPage(0)
    setChosenId(undefined)
  }

  function resetFilters() {
    setFilters(defaultFilters)
    setPage(0)
    setChosenId(undefined)
  }

  const brand = <div className="app-brand"><img className="brand-mark" src={`${import.meta.env.BASE_URL}mark.svg`} width="68" height="68" alt="" /><span>AML</span></div>
  const nav = <nav className="app-nav" aria-label="Navigasi aplikasi">
    {([{ id: 'explore', label: 'Eksplorasi', Icon: Network }, { id: 'model', label: 'Evaluasi Model', Icon: BarChart3 }] as const).map(({ id, label, Icon }) => (
      <button key={id} type="button" aria-current={section === id ? 'page' : undefined} aria-label={label} title={label} onClick={() => { setSection(id); drawer.current?.close() }}>
        <span><Icon size={21} aria-hidden="true" /></span><small>{label}</small>
      </button>
    ))}
  </nav>
  function renderTabs(inDrawer = false) {
    return <div className="app-tabs" role="tablist" aria-label="Panel eksplorasi" aria-orientation="vertical" onKeyDown={(event) => {
      const next = event.key === 'ArrowDown' ? (tab + 1) % tabs.length : event.key === 'ArrowUp' ? (tab + tabs.length - 1) % tabs.length : event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : -1
      if (next < 0) return
      event.preventDefault()
      setTab(next)
      event.currentTarget.querySelectorAll('button')[next]?.focus()
    }}>
      {tabs.map(({ id, label }, index) => <button type="button" role="tab" key={id} aria-controls="exploration-panel" aria-selected={tab === index} tabIndex={tab === index ? 0 : -1} onClick={() => { setTab(index); if (inDrawer) drawer.current?.close() }}>{label}</button>)}
    </div>
  }

  return (
    <div className="app-frame">
      <aside className="app-sidebar">{brand}{exploring && renderTabs()}</aside>
      <dialog className="app-drawer" ref={drawer} aria-label="Menu aplikasi" onClick={(event) => { if (event.target === event.currentTarget) drawer.current?.close() }}>
        <div className="drawer-inner"><button className="nav-icon drawer-close" type="button" aria-label="Tutup menu" onClick={() => drawer.current?.close()}><X size={20} /></button>{brand}{exploring && renderTabs(true)}</div>
      </dialog>
      <div className="app-main">
        <header className="app-topbar">
          <div className="topbar-brand">{exploring && <button type="button" className="nav-icon menu-toggle" aria-label="Buka tab eksplorasi" onClick={() => drawer.current?.showModal()}><Menu size={21} /></button>}<span>Graph Explorer</span></div>
          {nav}
          <span className="dataset-chip"><span /> Data sintetis</span>
        </header>
        <main className="shell" id="workspace">
          <div className="panel-enter" key={exploring ? currentTab.id : section}>
          <div className="page-heading"><p className="eyebrow index">{exploring ? 'RUANG ANALISIS' : 'VALIDASI / DATA UJI'}</p><h1>{exploring ? currentTab.title : 'Evaluasi model'}</h1><p>{exploring ? currentTab.description : 'Bandingkan performa model pada data uji, bukan pada transaksi demo.'}</p></div>
          {!exploring ? <TrainingResults /> : <div role="tabpanel" id="exploration-panel" aria-label={currentTab.label} tabIndex={0}>
        {error ? <div className="state panel" role="alert"><Database size={30} /><h2>Data tidak bisa dibuka</h2><p>{error}</p><button className="primary" onClick={() => { setError(''); setAttempt(attempt + 1) }}>Coba lagi</button></div> :
          !data || !rankings ? <div className="state panel" role="status"><Activity size={30} /><h2>Memuat data demo</h2><p>Menyiapkan daftar transaksi dan hubungan rekening.</p></div> : <>
            {currentTab.id === 'ringkasan' && <>
            <section className="metrics" aria-label="Ringkasan sampel demo">
              <article className="metric"><div><p>Transaksi dalam sampel</p><strong>{number.format(data.length)}</strong></div><span className="metric-icon"><Activity size={21} /></span></article>
              <article className="metric metric-flagged"><div><p>Berlabel pencucian uang</p><strong>{number.format(summary.flagged)}</strong></div><span className="metric-icon"><ListFilter size={21} /></span></article>
              <article className="metric"><div><p>Bank dalam sampel</p><strong>{number.format(summary.banks.length)}</strong></div><span className="metric-icon"><Database size={21} /></span></article>
            </section>
            <RankingPreview rankings={rankings} onOpen={() => setTab(2)} />
            </>}
            {currentTab.id === 'peringkat' && <RankingBoard rankings={rankings} />}
            {currentTab.id === 'pola' && <PatternGallery rows={data} />}
            {currentTab.id === 'transaksi' && <div className="workspace">
              <section className="panel queue" aria-labelledby="queue-title">
                <div className="panel-head"><div><p className="eyebrow index">01 / DAFTAR</p><h2 id="queue-title">Transaksi</h2></div><button type="button" className="text-button" onClick={resetFilters}>Reset filter</button></div>
                <div className="filters">
                  <div className="segments" role="group" aria-label="Filter label transaksi">
                    {([['flagged', 'Label 1'], ['all', 'Semua'], ['normal', 'Label 0']] as const).map(([key, label]) => <button type="button" key={key} aria-pressed={filters.label === key} onClick={() => changeFilter('label', key)}>{key === 'flagged' && <i />}{label}</button>)}
                  </div>
                  <label className="search"><Search size={16} /><span className="sr-only">Cari rekening, bank, atau ID transaksi</span><input placeholder="Cari rekening, bank, atau ID" value={filters.query} onChange={(event) => changeFilter('query', event.target.value)} /></label>
                  <label className="filter-bank">Bank<select value={filters.bank} onChange={(event) => changeFilter('bank', event.target.value)}><option value="">Semua bank</option>{summary.banks.map((bank) => <option key={bank} value={bank}>Bank {bank}</option>)}</select></label>
                  <div className="date-fields">
                    <label>Dari<input type="date" value={filters.start} max={filters.end || undefined} onChange={(event) => changeFilter('start', event.target.value)} /></label>
                    <label>Sampai<input type="date" value={filters.end} min={filters.start || undefined} onChange={(event) => changeFilter('end', event.target.value)} /></label>
                  </div>
                </div>

                <div className="result-head"><span aria-live="polite">{number.format(filtered.length)} hasil</span><span>Terbaru dulu</span></div>
                <div className="queue-list category-enter" key={filters.label}>
                  {visible.map((tx) => <button type="button" key={tx.id} className={`transaction ${selected?.id === tx.id ? 'chosen' : ''}`} aria-pressed={selected?.id === tx.id} onClick={() => setChosenId(tx.id)}>
                    <span className="tx-id">TX-{tx.id}</span><Badge flagged={tx.flagged} />
                    <span className="tx-route"><span>{tx.from.account}</span><ArrowRight size={13} /><span>{tx.to.account}</span></span><span className="tx-time">{tx.date} {tx.time}</span>
                    <span className="tx-amount">{money(tx)}</span><ArrowDownRight className="tx-icon" size={15} />
                  </button>)}
                  {!visible.length && <div className="mini-state"><Search size={22} /><p>Tidak ada transaksi yang cocok.</p><button className="text-button" onClick={resetFilters}>Reset filter</button></div>}
                </div>
                <div className="pagination"><span>Halaman {number.format(currentPage + 1)} / {number.format(pages)}</span><div><button type="button" aria-label="Halaman sebelumnya" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}><ChevronLeft size={17} /></button><button type="button" aria-label="Halaman berikutnya" disabled={currentPage >= pages - 1} onClick={() => setPage(currentPage + 1)}><ChevronRight size={17} /></button></div></div>
              </section>

              <div className="workspace-main">
                <section className="panel graph-panel" aria-labelledby="graph-title">
                  <div className="panel-head graph-head"><div><p className="eyebrow index">02 / JARINGAN</p><h2 id="graph-title">Graf transaksi</h2></div><label className="window">Jendela waktu<select value={hours} onChange={(event) => setHours(Number(event.target.value))}><option value="6">±6 jam</option><option value="24">±24 jam</option><option value="72">±72 jam</option><option value="168">±7 hari</option></select></label></div>
                  {selected && graph ? <>
                    <div className="graph-info"><span><Network size={15} /> {number.format(graph.accounts.size)} rekening</span><span>{number.format(graph.shown)} dari {number.format(graph.total)} transaksi lokal</span><span className="graph-focus">Fokus TX-{selected.id}</span></div>
                    <TransactionGraph graph={graph} selected={selected} activeEdge={inspected?.id ?? graph.selectedKey} onEdge={(edgeId) => setInspection({ graph, edgeId })} />
                    <div className="legend"><span><i className="line red" /> Memuat label 1</span><span><i className="line" /> Hanya label 0</span><span><i className="line bold" /> Hubungan terpilih</span></div>
                  </> : <div className="state graph-empty"><Network size={30} /><h3>Belum ada transaksi terpilih</h3><p>Ubah filter untuk menemukan transaksi yang bisa dijelajahi.</p></div>}
                </section>

                {selected && graph && inspected && <section className="panel inspection" aria-labelledby="detail-title">
                  <div className="panel-head"><div><p className="eyebrow index">03 / DETAIL</p><h2 id="detail-title">Transaksi terpilih</h2></div><Badge flagged={selected.flagged} /></div>
                  <div className="flow"><div><span>Pengirim · Bank {selected.from.bank}</span><strong>{selected.from.account}</strong></div><ArrowRight size={18} /><div><span>Penerima · Bank {selected.to.bank}</span><strong>{selected.to.account}</strong></div></div>
                  <dl className="facts"><div><dt>Nominal dibayar</dt><dd>{money(selected)}</dd></div><div><dt>Waktu transaksi</dt><dd>{selected.date} {selected.time}</dd></div><div><dt>Metode</dt><dd>{selected.format || '-'}</dd></div></dl>
                  <div className="connection">
                    <label><span><ArrowDownLeft size={15} /> Periksa hubungan</span><select value={inspected.id} onChange={(event) => setInspection({ graph, edgeId: event.target.value })}>{[...graph.transfers.values()].map((edge) => <option key={edge.id} value={edge.id}>{edge.from.account} ({edge.from.bank}) → {edge.to.account} ({edge.to.bank})</option>)}</select></label>
                    <p><strong>{number.format(inspected.flaggedCount)} dari {number.format(inspected.transactions.length)} transfer</strong> pada panah ini berlabel pencucian uang.</p>
                    <details><summary>Lihat transfer pada panah</summary><ul>{inspected.transactions.map((tx) => <li key={tx.id}><span>TX-{tx.id} · {tx.date} {tx.time}</span><span>{money(tx)}</span><Badge flagged={tx.flagged} /></li>)}</ul></details>
                  </div>
                </section>}
              </div>
            </div>}
          </>}
          </div>}
          </div>
          <footer><ShieldCheck size={16} /><p>Label transaksi berasal dari data sintetis, bukan prediksi model atau penilaian terhadap rekening.</p></footer>
        </main>
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
