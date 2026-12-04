import Papa from 'papaparse'

export type Account = { bank: string; account: string }
export type Transaction = {
  id: number
  date: string
  time: string
  timestamp: number
  from: Account
  to: Account
  amount: number
  currency: string
  format: string
  flagged: boolean
}

export type Filters = { label: 'flagged' | 'all' | 'normal'; query: string; bank: string; start: string; end: string }
export type Transfer = { id: string; from: Account; to: Account; transactions: Transaction[]; flaggedCount: number }

const fields = ['Timestamp', 'From Bank', 'Account', 'To Bank', 'Account.1', 'Amount Paid', 'Payment Currency', 'Payment Format', 'Is Laundering']
export const accountKey = ({ bank, account }: Account) => JSON.stringify([bank, account])
const transferKey = ({ from, to }: Transaction) => JSON.stringify([accountKey(from), accountKey(to)])
const hour = 3_600_000

export function parseTransactions(csv: string): Transaction[] {
  const result = Papa.parse<Record<string, string>>(csv, { header: true, skipEmptyLines: 'greedy', transform: (text) => text.trim() })
  if (!fields.every((field) => result.meta.fields?.includes(field))) throw new Error('Kolom CSV demo tidak lengkap.')
  if (result.errors.length) throw new Error('Format CSV demo tidak valid.')

  return result.data.map((row, index) => {
    const match = /^(\d{4})[/-](\d{2})[/-](\d{2})[ T](\d{2}:\d{2})(?::\d{2})?$/.exec(row.Timestamp)
    const date = match ? `${match[1]}-${match[2]}-${match[3]}` : ''
    const time = match?.[4] ?? ''
    const timestamp = Date.parse(`${row.Timestamp.replaceAll('/', '-').replace(' ', 'T')}Z`)
    const amount = Number(row['Amount Paid'])
    if (!match || !Number.isFinite(timestamp) || !row['Amount Paid'] || !Number.isFinite(amount) ||
      ![row['From Bank'], row.Account, row['To Bank'], row['Account.1'], row['Payment Currency']].every(Boolean) ||
      !['0', '1'].includes(row['Is Laundering'])) throw new Error(`Data tidak valid pada baris ${index + 2}.`)

    return {
      id: index + 1, date, time, timestamp,
      from: { bank: row['From Bank'], account: row.Account },
      to: { bank: row['To Bank'], account: row['Account.1'] },
      amount, currency: row['Payment Currency'], format: row['Payment Format'], flagged: row['Is Laundering'] === '1',
    }
  }).sort((a, b) => b.timestamp - a.timestamp || b.id - a.id)
}

export function filterTransactions(rows: Transaction[], filters: Filters) {
  const query = filters.query.trim().toLowerCase()
  return rows.filter(({ flagged, from, to, date, id }) =>
    (filters.label === 'all' || flagged === (filters.label === 'flagged')) &&
    (!filters.bank || from.bank === filters.bank || to.bank === filters.bank) &&
    (!filters.start || date >= filters.start) && (!filters.end || date <= filters.end) &&
    (!query || [from.bank, from.account, to.bank, to.account, `tx-${id}`].some((value) => value.toLowerCase().includes(query))),
  )
}

export function localGraph(rows: Transaction[], selected: Transaction, hours: number, limit = 120) {
  const endpoints = new Set([accountKey(selected.from), accountKey(selected.to)])
  const related = rows.filter((row) => row.id !== selected.id && Math.abs(row.timestamp - selected.timestamp) <= hours * hour &&
    (endpoints.has(accountKey(row.from)) || endpoints.has(accountKey(row.to))))
  related.sort((a, b) => Math.abs(a.timestamp - selected.timestamp) - Math.abs(b.timestamp - selected.timestamp) || a.id - b.id)
  const shown = [selected, ...related.slice(0, Math.max(0, limit - 1))]
  const accounts = new Map<string, Account>()
  const transfers = new Map<string, Transfer>()

  for (const row of shown) {
    accounts.set(accountKey(row.from), row.from)
    accounts.set(accountKey(row.to), row.to)
    const id = transferKey(row)
    const transfer = transfers.get(id) ?? { id, from: row.from, to: row.to, transactions: [], flaggedCount: 0 }
    transfer.transactions.push(row)
    transfer.flaggedCount += Number(row.flagged)
    transfers.set(id, transfer)
  }

  return { accounts, transfers, selectedKey: transferKey(selected), shown: shown.length, total: related.length + 1 }
}

export const number = new Intl.NumberFormat('id-ID')
const amountNumber = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 2, minimumFractionDigits: 2 })
export const money = (row: Transaction) => `${amountNumber.format(row.amount)} ${row.currency}`
