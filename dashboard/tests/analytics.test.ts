import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { detectPatterns, rankEntities, summarizeTransactions } from '../src/analytics.ts'
import { parseTransactions, type Transaction } from '../src/data.ts'

function tx(id: number, from: string, to: string, flagged = false, timestamp = id, date = '2022-09-01'): Transaction {
  return { id, date, time: '00:00', timestamp, from: { bank: '1', account: from }, to: { bank: '1', account: to }, amount: 10, currency: 'US Dollar', format: 'ACH', flagged }
}

test('summarizes daily counts, format rates and directed label 1 transfers', () => {
  const a = tx(1, 'A', 'B', true)
  const outbound = { ...a, id: 2, to: { bank: '2', account: 'C' }, format: 'Wire', date: '2022-09-03' }
  const inbound = { ...outbound, id: 3, from: outbound.to, to: outbound.from, flagged: false }
  const { daily, byFormat, heatmap } = summarizeTransactions([outbound, inbound, a, tx(4, 'A', 'B')])
  assert.deepEqual(daily, [
    { date: '2022-09-01', total: 2, flagged: 1 },
    { date: '2022-09-02', total: 0, flagged: 0 },
    { date: '2022-09-03', total: 2, flagged: 1 },
  ])
  assert.deepEqual(byFormat, [
    { format: 'ACH', total: 2, flagged: 1, rate: 0.5 },
    { format: 'Wire', total: 2, flagged: 1, rate: 0.5 },
  ])
  assert.deepEqual(heatmap, { fromBanks: ['1'], toBanks: ['1', '2'], cells: [[1, 1]], flaggedTotal: 2 })
  assert.deepEqual(summarizeTransactions([outbound, a], 1).heatmap, {
    fromBanks: ['1'], toBanks: ['1'], cells: [[1]], flaggedTotal: 2,
  })
  assert.deepEqual(summarizeTransactions([]).daily, [])
  assert.deepEqual(summarizeTransactions([inbound]).heatmap, { fromBanks: [], toBanks: [], cells: [], flaggedTotal: 0 })
})

test('ranks labeled endpoint involvements, deduplicates same endpoints and keeps currencies separate', () => {
  const crossBank = { ...tx(2, 'A', 'A', true), to: { bank: '2', account: 'A' }, currency: 'Euro' }
  const { banks, accounts, currencies } = rankEntities([tx(1, 'A', 'A', true), crossBank, tx(3, 'A', 'B', true), tx(4, 'C', 'B')])
  assert.deepEqual(banks, [
    { name: 'Bank 1', cases: 3, volume: new Map([['US Dollar', 20], ['Euro', 10]]) },
    { name: 'Bank 2', cases: 1, volume: new Map([['Euro', 10]]) },
  ])
  assert.deepEqual(accounts.map(({ name, cases }) => [name, cases]), [['A (Bank 1)', 3], ['A (Bank 2)', 1], ['B (Bank 1)', 1]])
  assert.deepEqual(currencies, ['US Dollar', 'Euro'])
})

test('counts daily fans and reciprocal pairs only when they include a label 1', () => {
  const result = detectPatterns([
    tx(1, 'A', 'B', true), tx(2, 'A', 'B', true), tx(3, 'A', 'C'), tx(4, 'A', 'D'), tx(5, 'A', 'A', true),
    tx(6, 'X', 'B'), tx(7, 'Y', 'B'), tx(8, 'B', 'A', true),
    tx(9, 'N', 'P'), tx(10, 'N', 'Q'), tx(11, 'N', 'R'), tx(12, 'P', 'N'),
    tx(13, 'S', 'T', true), tx(14, 'T', 'S', true, 14, '2022-09-02'),
  ])
  assert.deepEqual([result.fanOut.occurrences, result.fanOut.flagged], [1, 2])
  assert.deepEqual([result.fanIn.occurrences, result.fanIn.flagged], [1, 2])
  assert.deepEqual([result.reciprocal.occurrences, result.reciprocal.flagged], [1, 3])
  assert.ok(result.fanOut.examples[0].edges.some((edge) => edge.count === 2 && edge.flagged === 2))
  assert.equal(result.cycle.occurrences, 0)
})

test('counts a directed cycle once across rotations and only includes eligible label 1 transfers', () => {
  const result = detectPatterns([
    tx(1, 'A', 'B', true, 1), tx(2, 'B', 'C', true, 2), tx(3, 'C', 'A', false, 3),
    tx(4, 'A', 'B', true, 2), // a tie with the only B to C transfer cannot form a strict sequence
    tx(5, 'D', 'E', true, 1), tx(6, 'E', 'F', false, 3), tx(7, 'F', 'D', false, 2),
    tx(8, 'G', 'H', true, 1), tx(9, 'H', 'I', false, 2), tx(10, 'I', 'G', false, 3, '2022-09-02'),
  ]).cycle
  assert.equal(result.occurrences, 1)
  assert.equal(result.flagged, 2)
  assert.deepEqual(result.examples[0].edges.map((edge) => edge.exampleId), [1, 2, 3])
})

test('creates rankings and traceable graph examples from the tracked demo', () => {
  const rows = parseTransactions(readFileSync(new URL('../../data/sample/demo_upload.csv', import.meta.url), 'utf8'))
  const { banks, accounts, currencies } = rankEntities(rows)
  assert.ok(banks.length >= 10 && accounts.length >= 10 && currencies.length > 1)
  const patterns = detectPatterns(rows)
  assert.ok(patterns.fanOut.occurrences > 0 && patterns.fanIn.occurrences > 0 && patterns.reciprocal.occurrences > 0)
  const byId = new Map(rows.map((row) => [row.id, row]))
  for (const result of Object.values(patterns)) {
    assert.ok((result.occurrences > 0) === (result.examples.length > 0))
    for (const example of result.examples) {
      assert.ok(example.edges.some((edge) => edge.flagged > 0))
      for (const edge of example.edges) {
        const tx = byId.get(edge.exampleId)!
        assert.equal(tx.date, example.date)
        assert.deepEqual(tx.from, example.accounts[edge.from])
        assert.deepEqual(tx.to, example.accounts[edge.to])
        assert.equal(tx.flagged, edge.flagged > 0)
      }
    }
  }
})
