import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { accountKey, filterTransactions, localGraph, parseTransactions } from '../src/data.ts'

const header = 'Timestamp,From Bank,Account,To Bank,Account.1,Amount Paid,Payment Currency,Payment Format,Is Laundering'
const sample = parseTransactions(`${header}
2022/09/01 12:00,001,A,002,B,25,US Dollar,Wire,1
2022/09/01 13:00,001,A,002,B,120,Euro,Wire,0
2022/09/01 15:00,002,B,001,A,15,US Dollar,Wire,0
2022/09/01 14:00,003,A,004,C,10,US Dollar,Wire,0
2022/09/02 13:00,001,A,005,D,10,US Dollar,Wire,0
2022/09/01 13:30,001,A,001,A,10,US Dollar,Wire,0`)

test('loads the tracked demo, including positive and normal labels', () => {
  const rows = parseTransactions(readFileSync(new URL('../../data/sample/demo_upload.csv', import.meta.url), 'utf8'))
  assert.equal(rows.length, 52_274)
  assert(rows.some((row) => row.flagged))
  assert(rows.some((row) => !row.flagged))
})

test('filters by label, exact bank ID, dates, and case-insensitive transaction search', () => {
  const filters = { label: 'flagged', start: '2022-09-01', end: '2022-09-01', bank: '001', query: 'tx-1' } as const
  const matching = filterTransactions(sample, filters)
  assert.deepEqual(matching.map((row) => row.id), [1])
  assert.equal(matching[0].from.bank, '001')
  assert.equal(filterTransactions(sample, { ...filters, bank: '1' }).length, 0)
})

test('graph retains normal context, direction and loops without merging bank IDs', () => {
  const selected = sample.find((row) => row.id === 1)!
  const graph = localGraph(sample, selected, 24)
  const edge = graph.transfers.get(graph.selectedKey)!
  assert.deepEqual(edge.transactions.map((row) => row.id), [1, 2])
  assert.equal(edge.flaggedCount, 1)
  assert.equal(graph.total, 4)
  assert.equal(graph.transfers.size, 3)
  assert.equal(graph.accounts.has(accountKey({ bank: '003', account: 'A' })), false)
  assert([...graph.transfers.values()].some(({ from, to }) => accountKey(from) === accountKey(to)))
})

test('capping the graph keeps the selected transaction and reports omitted rows', () => {
  const selected = sample.find((row) => row.id === 1)!
  const graph = localGraph(sample, selected, 24, 1)
  assert.equal(graph.total, 4)
  assert.equal(graph.shown, 1)
  assert.deepEqual(graph.transfers.get(graph.selectedKey)?.transactions, [selected])
})
