import { BarChart3 } from 'lucide-react'

// Snapshot of results/temporal_history/{mlp_tuned/,}test_metrics.csv and the original GraphSAGE benchmark.
const experiments = [
  { name: 'MLP + riwayat (hasil tuning)', validationAp: 0.5263898256768307, testAp: 0.5936269676237406, top100: 0.98, f1: 0.537618, precision: 0.839433, recall: 0.395439, alerts: 847 },
  { name: 'MLP + riwayat (sebelum tuning)', validationAp: 0.5046900843424029, testAp: 0.5681600870882575, top100: 0.98, f1: 0.508159, precision: 0.842784, recall: 0.363737, alerts: 776 },
  { name: 'LightGBM + riwayat', validationAp: 0.539353, testAp: 0.564657, top100: 0.96, f1: 0.592213, precision: 0.767257, recall: 0.482202, alerts: 1130 },
  { name: 'GraphSAGE lama', validationAp: 0.162264, testAp: 0.200421, top100: 0.58, f1: 0.273487, precision: 0.251046, recall: 0.300334, alerts: 2151 },
  { name: 'MLP lama', validationAp: 0.045598, testAp: 0.087625, top100: 0.39, f1: 0.169789, precision: 0.145347, recall: 0.204116, alerts: 2525 },
]
const [tuned, baseline] = experiments
const count = new Intl.NumberFormat('id-ID')
const percentage = new Intl.NumberFormat('id-ID', { style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2 })
const points = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

export function TrainingResults() {
  return (
    <section className="panel training" id="hasil-training" aria-labelledby="training-title">
      <div className="panel-head">
        <div><p className="eyebrow index">04 / EVALUASI MODEL</p><h2 id="training-title">Hasil pengujian terbaru</h2></div>
        <span className="metric-icon" aria-hidden="true"><BarChart3 size={21} /></span>
      </div>
      <div className="training-body">
        <p><strong>{tuned.name}</strong> mencatat Average Precision (AP) uji tertinggi dalam perbandingan ini, naik {points.format((tuned.testAp - baseline.testAp) * 100)} poin persentase dari MLP sebelum tuning.</p>
        <dl className="training-metrics">
          <div><dt>AP uji</dt><dd>{percentage.format(tuned.testAp)}</dd></div>
          <div><dt>Precision@100</dt><dd>{percentage.format(tuned.top100)}</dd></div>
          <div><dt>Recall</dt><dd>{percentage.format(tuned.recall)}</dd></div>
          <div><dt>F1-score</dt><dd>{percentage.format(tuned.f1)}</dd></div>
        </dl>
        <div className="training-table" role="region" aria-labelledby="training-caption" tabIndex={0}>
          <table>
            <caption id="training-caption">Perbandingan model pada split waktu yang sama</caption>
            <thead><tr><th scope="col">Model</th><th scope="col">AP validasi</th><th scope="col">AP uji</th><th scope="col">Precision@100</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-score</th><th scope="col">Peringatan</th></tr></thead>
            <tbody>{experiments.map((row) => (
              <tr key={row.name} className={row === tuned ? 'training-best' : undefined}>
                <th scope="row">{row.name}</th><td>{percentage.format(row.validationAp)}</td><td>{percentage.format(row.testAp)}</td><td>{percentage.format(row.top100)}</td><td>{percentage.format(row.precision)}</td><td>{percentage.format(row.recall)}</td><td>{percentage.format(row.f1)}</td><td>{count.format(row.alerts)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="training-note"><strong>Tuning MLP:</strong> 12 konfigurasi dibandingkan berdasarkan AP validasi. Konfigurasi terpilih menggunakan bobot kelas positif 1× (sebelumnya 10×), dengan checkpoint terbaik pada epoch ke-11.</p>
        <p className="training-note">Data uji berisi {count.format(1015882)} transaksi, termasuk {count.format(1798)} berlabel pencucian uang. Precision@100 mengukur proporsi positif di antara 100 skor tertinggi. Ambang peringatan dipilih dari validasi. Dashboard menampilkan hasil evaluasi tersimpan, bukan prediksi untuk transaksi demo.</p>
      </div>
    </section>
  )
}
