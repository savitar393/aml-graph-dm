import cytoscape from 'cytoscape'
import { Maximize, Minus, Plus } from 'lucide-react'
import { useEffect, useEffectEvent, useRef } from 'react'
import { accountKey, type localGraph, type Transaction } from './data'

type Props = {
  graph: ReturnType<typeof localGraph>
  selected: Transaction
  activeEdge: string
  onEdge: (id: string) => void
}

function fitGraph(cy: cytoscape.Core) {
  cy.resize()
  cy.fit(cy.elements(), 54)
  if (cy.zoom() > 1.35) cy.zoom({ level: 1.35, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } })
}

export function TransactionGraph({ graph, selected, activeEdge, onEdge }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const chart = useRef<cytoscape.Core | null>(null)
  const openEdge = useEffectEvent((id: string) => onEdge(id))

  useEffect(() => {
    if (!host.current) return
    const from = accountKey(selected.from)
    const to = accountKey(selected.to)
    const neighbors = [...graph.accounts.keys()].filter((id) => id !== from && id !== to)
    const radius = Math.max(195, neighbors.length * 11)
    const cy = cytoscape({
      container: host.current,
      minZoom: 0.08,
      maxZoom: 2.6,
      boxSelectionEnabled: false,
      autounselectify: true,
      elements: [
        ...[...graph.accounts].map(([id, account]) => {
          const angle = (neighbors.indexOf(id) / Math.max(1, neighbors.length)) * 2 * Math.PI - Math.PI / 2
          const focus = id === from || id === to
          return {
            data: { id, label: focus || graph.accounts.size < 12 ? account.account : '' },
            classes: [focus ? 'focus' : '', id === to && id !== from ? 'destination' : ''].join(' '),
            position: focus ? { x: from === to ? 0 : id === from ? -115 : 115, y: 0 } :
              { x: radius * Math.cos(angle), y: radius * 0.75 * Math.sin(angle) },
          }
        }),
        ...[...graph.transfers.values()].map((edge) => ({
          data: { id: edge.id, source: accountKey(edge.from), target: accountKey(edge.to), label: edge.transactions.length > 1 ? String(edge.transactions.length) : '' },
          classes: [edge.flaggedCount ? 'flagged' : '', edge.id === graph.selectedKey ? 'selected-transfer' : ''].join(' '),
        })),
      ],
      style: [
        { selector: 'node', style: { width: 25, height: 25, 'background-color': '#a9bdc2', 'border-width': 2, 'border-color': '#ffffff', label: 'data(label)', color: '#405257', 'font-size': 11, 'text-valign': 'bottom', 'text-margin-y': 7, 'font-family': 'monospace' } },
        { selector: 'node.focus', style: { width: 46, height: 46, 'border-width': 3, 'border-color': '#8a7900', 'background-color': '#ffe715', color: '#18232b', 'font-weight': 700 } },
        { selector: 'node.destination', style: { 'background-color': '#fff4a2' } },
        { selector: 'edge', style: { width: 1.7, 'line-color': '#9babad', 'target-arrow-color': '#9babad', 'target-arrow-shape': 'triangle', 'curve-style': 'bezier', 'arrow-scale': 1.05, 'loop-direction': '-45deg', 'loop-sweep': '65deg', label: 'data(label)', color: '#536263', 'font-size': 10, 'text-background-color': '#f8faf8', 'text-background-opacity': 0.96, 'text-background-padding': '3px', 'text-margin-y': -8 } },
        { selector: 'edge.flagged', style: { 'line-color': '#c24751', 'target-arrow-color': '#c24751', color: '#9d2e38' } },
        { selector: 'edge.selected-transfer', style: { width: 4, 'arrow-scale': 1.3, 'z-index': 2 } },
        { selector: 'edge.selected-transfer, edge.inspect', style: { 'underlay-color': '#ffe715', 'underlay-padding': '5px', 'underlay-opacity': 0.7 } },
      ],
      layout: { name: 'preset', fit: false },
    })
    chart.current = cy
    cy.on('tap', 'edge', (event) => openEdge(event.target.id()))
    fitGraph(cy)
    const observer = new ResizeObserver(() => fitGraph(cy))
    observer.observe(host.current)
    return () => {
      observer.disconnect()
      cy.destroy()
      chart.current = null
    }
  }, [graph, selected])

  useEffect(() => {
    chart.current?.edges().removeClass('inspect')
    if (activeEdge !== graph.selectedKey) chart.current?.getElementById(activeEdge).addClass('inspect')
  }, [activeEdge, graph])

  function changeZoom(factor: number) {
    const cy = chart.current
    if (cy) cy.zoom({ level: cy.zoom() * factor, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } })
  }

  return (
    <div className="graph-stage">
      <div className="graph-canvas" ref={host} role="img" aria-label="Graf arah transfer antar rekening. Gunakan daftar hubungan untuk melihat detail tanpa graf." />
      <div className="graph-controls" aria-label="Kontrol graf">
        <button type="button" aria-label="Perbesar graf" title="Perbesar graf" onClick={() => changeZoom(1.25)}><Plus size={17} /></button>
        <button type="button" aria-label="Perkecil graf" title="Perkecil graf" onClick={() => changeZoom(0.8)}><Minus size={17} /></button>
        <button type="button" aria-label="Tampilkan seluruh graf" title="Tampilkan seluruh graf" onClick={() => { if (chart.current) fitGraph(chart.current) }}><Maximize size={15} /></button>
      </div>
      <span className="graph-help">Geser untuk menjelajahi, klik panah untuk melihat detail</span>
    </div>
  )
}
