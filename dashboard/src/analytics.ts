import { accountKey, type Account, type Transaction } from './data.ts'

type LabelCounts = { total: number; flagged: number }
const dayMs = 86_400_000

export function summarizeTransactions(rows: Transaction[], bankLimit = 8) {
  const days = new Map<string, LabelCounts>()
  const formats = new Map<string, LabelCounts>()
  const pairs = new Map<string, Map<string, number>>()
  const senders = new Map<string, number>()
  const receivers = new Map<string, number>()
  let flaggedTotal = 0

  function count(groups: Map<string, LabelCounts>, key: string, flagged: boolean) {
    const counts = groups.get(key) ?? { total: 0, flagged: 0 }
    counts.total++
    counts.flagged += Number(flagged)
    groups.set(key, counts)
  }

  for (const tx of rows) {
    count(days, tx.date, tx.flagged)
    count(formats, tx.format, tx.flagged)
    if (!tx.flagged) continue
    flaggedTotal++
    const from = tx.from.bank
    const to = tx.to.bank
    const targets = pairs.get(from) ?? new Map<string, number>()
    targets.set(to, (targets.get(to) ?? 0) + 1)
    pairs.set(from, targets)
    senders.set(from, (senders.get(from) ?? 0) + 1)
    receivers.set(to, (receivers.get(to) ?? 0) + 1)
  }

  const dates = [...days.keys()].sort()
  const daily = []
  for (let day = Date.parse(dates[0]); day <= Date.parse(dates[dates.length - 1]); day += dayMs) {
    const date = new Date(day).toISOString().slice(0, 10)
    daily.push({ date, ...(days.get(date) ?? { total: 0, flagged: 0 }) })
  }
  const byFormat = [...formats].map(([format, counts]) => ({ format, ...counts, rate: counts.flagged / counts.total }))
    .sort((a, b) => b.rate - a.rate || b.total - a.total || a.format.localeCompare(b.format, 'id'))
  const topBanks = (banks: Map<string, number>) => [...banks]
    .sort(([a, aCount], [b, bCount]) => bCount - aCount || a.localeCompare(b, 'id', { numeric: true }))
    .slice(0, bankLimit).map(([bank]) => bank)
  const fromBanks = topBanks(senders)
  const toBanks = topBanks(receivers)
  const cells = fromBanks.map((from) => toBanks.map((to) => pairs.get(from)?.get(to) ?? 0))
  return { daily, byFormat, heatmap: { fromBanks, toBanks, cells, flaggedTotal } }
}

export type RankingRow = { name: string; cases: number; volume: Map<string, number> }

export function rankEntities(rows: Transaction[]) {
  const banks = new Map<string, RankingRow>()
  const accounts = new Map<string, RankingRow>()
  const currencies = new Map<string, number>()

  function add(groups: Map<string, RankingRow>, id: string, name: string, tx: Transaction) {
    const group = groups.get(id) ?? { name, cases: 0, volume: new Map() }
    group.cases++
    group.volume.set(tx.currency, (group.volume.get(tx.currency) ?? 0) + tx.amount)
    groups.set(id, group)
  }

  for (const tx of rows) {
    if (!tx.flagged) continue
    currencies.set(tx.currency, (currencies.get(tx.currency) ?? 0) + 1)
    const from = accountKey(tx.from)
    const to = accountKey(tx.to)
    add(banks, tx.from.bank, `Bank ${tx.from.bank}`, tx)
    if (tx.from.bank !== tx.to.bank) add(banks, tx.to.bank, `Bank ${tx.to.bank}`, tx)
    add(accounts, from, `${tx.from.account} (Bank ${tx.from.bank})`, tx)
    if (from !== to) add(accounts, to, `${tx.to.account} (Bank ${tx.to.bank})`, tx)
  }
  return {
    banks: [...banks.values()], accounts: [...accounts.values()],
    currencies: [...currencies.keys()].sort((a, b) => currencies.get(b)! - currencies.get(a)! || a.localeCompare(b)),
  }
}

export const patternKinds = ['fanOut', 'fanIn', 'reciprocal', 'cycle'] as const
export type PatternKind = typeof patternKinds[number]
type Edge = { source: string; target: string; rows: Transaction[]; flagged: Transaction[] }
export type PatternExample = {
  date: string
  accounts: Account[]
  edges: { from: number; to: number; count: number; flagged: number; exampleId: number }[]
  omitted: number
}
type PatternSummary = { occurrences: number; flagged: number; examples: PatternExample[] }

export function detectPatterns(rows: Transaction[]): Record<PatternKind, PatternSummary> {
  const summaries = { fanOut: empty(), fanIn: empty(), reciprocal: empty(), cycle: empty() }
  function empty(): PatternSummary { return { occurrences: 0, flagged: 0, examples: [] } }

  const days = new Map<string, Transaction[]>()
  for (const row of rows) {
    const day = days.get(row.date) ?? []
    day.push(row)
    days.set(row.date, day)
  }

  for (const date of [...days.keys()].sort().reverse()) {
    const day = days.get(date)!
    if (!day.some((tx) => tx.flagged)) continue
    const outgoing = new Map<string, Map<string, Edge>>()
    const incoming = new Map<string, Edge[]>()
    const accounts = new Map<string, Account>()
    const flaggedEdges: Edge[] = []
    const ids = { fanOut: new Set<number>(), fanIn: new Set<number>(), reciprocal: new Set<number>(), cycle: new Set<number>() }

    for (const tx of day) {
      const source = accountKey(tx.from)
      const target = accountKey(tx.to)
      if (source === target) continue
      accounts.set(source, tx.from)
      accounts.set(target, tx.to)
      const targets = outgoing.get(source) ?? new Map<string, Edge>()
      outgoing.set(source, targets)
      let edge = targets.get(target)
      if (!edge) {
        edge = { source, target, rows: [], flagged: [] }
        targets.set(target, edge)
        const edges = incoming.get(target) ?? []
        edges.push(edge)
        incoming.set(target, edges)
      }
      edge.rows.push(tx)
      if (tx.flagged) {
        if (!edge.flagged.length) flaggedEdges.push(edge)
        edge.flagged.push(tx)
      }
    }

    function record(kind: PatternKind, nodes: string[], edges: Edge[], witness?: Transaction[]) {
      const summary = summaries[kind]
      summary.occurrences++
      if (!witness) for (const edge of edges) for (const tx of edge.flagged) ids[kind].add(tx.id)
      if (summary.examples.length >= 5) return
      const shown = nodes.slice(0, 7)
      const visible = witness ? edges : edges.filter((edge) => shown.includes(edge.source) && shown.includes(edge.target))
      summary.examples.push({ date, accounts: shown.map((node) => accounts.get(node)!), omitted: nodes.length - shown.length,
        edges: visible.map((edge, index) => ({ from: shown.indexOf(edge.source), to: shown.indexOf(edge.target),
          count: witness ? 1 : edge.rows.length, flagged: witness ? Number(witness[index].flagged) : edge.flagged.length,
          exampleId: (witness?.[index] ?? edge.flagged[0] ?? edge.rows[0]).id })),
      })
    }

    function fans(kind: 'fanOut' | 'fanIn', hub: string, edges: Edge[]) {
      const flagged = edges.find((edge) => edge.flagged.length)
      if (edges.length < 3 || !flagged) return
      const neighbors = [flagged, ...edges.filter((edge) => edge !== flagged)]
      record(kind, [hub, ...neighbors.map((edge) => kind === 'fanOut' ? edge.target : edge.source)], neighbors)
    }
    for (const [hub, edges] of outgoing) fans('fanOut', hub, [...edges.values()])
    for (const [hub, edges] of incoming) fans('fanIn', hub, edges)

    const sortedEdges = new Set<Edge>()
    function sorted(edge: Edge) {
      if (!sortedEdges.has(edge)) {
        edge.rows.sort((a, b) => a.timestamp - b.timestamp || a.id - b.id)
        sortedEdges.add(edge)
      }
      return edge.rows
    }

    for (const first of flaggedEdges) {
      const { source: a, target: b } = first
      const reverse = outgoing.get(b)?.get(a)
      if (reverse && (!reverse.flagged.length || a < b)) record('reciprocal', [a, b], [first, reverse])

      for (const second of outgoing.get(b)?.values() ?? []) {
        const c = second.target
        if (c === a) continue
        const third = outgoing.get(c)?.get(a)
        // Scan each directed triangle once, anchored at its smallest labeled source.
        if (!third || (second.flagged.length && b < a) || (third.flagged.length && c < a)) continue
        const triangle = [first, second, third]
        let example: { ordered: Edge[]; rows: Transaction[] } | undefined
        for (let i = 0; i < 3; i++) {
          const ordered = [triangle[i], triangle[(i + 1) % 3], triangle[(i + 2) % 3]]
          const [start, middle, end] = ordered.map(sorted)
          const earliest = start[0]
          const latest = end[end.length - 1]
          const opening = upperBound(middle, earliest.timestamp)
          const closing = lowerBound(middle, latest.timestamp) - 1
          if (opening > closing) continue
          // Any labeled transfer within these bounds can belong to a strictly ordered witness.
          for (let j = 0; j < 3; j++) for (const tx of ordered[j].flagged) {
            if (j === 0 ? tx.timestamp >= middle[closing].timestamp :
                j === 1 ? tx.timestamp <= earliest.timestamp || tx.timestamp >= latest.timestamp :
                tx.timestamp <= middle[opening].timestamp) continue
            ids.cycle.add(tx.id)
            example ??= { ordered, rows: j === 0 ? [tx, middle[closing], latest] :
              j === 1 ? [earliest, tx, latest] : [earliest, middle[opening], tx] }
          }
        }
        if (example) record('cycle', example.ordered.map((edge) => edge.source), example.ordered, example.rows)
      }
    }

    for (const kind of patternKinds) summaries[kind].flagged += ids[kind].size
  }
  return summaries
}

function lowerBound(rows: Transaction[], time: number, inclusive = false) {
  let lo = 0
  let hi = rows.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (rows[mid].timestamp < time || (inclusive && rows[mid].timestamp === time)) lo = mid + 1
    else hi = mid
  }
  return lo
}

const upperBound = (rows: Transaction[], time: number) => lowerBound(rows, time, true)
