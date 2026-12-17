"""Generate the Indonesian 16:9 AML project deck from saved benchmark artifacts."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_hex
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'Presentasi-Proyek-AML.pdf'
SLIDE_COUNT = 13
HISTORY = ROOT / 'results' / 'temporal_history'
GRAPH = ROOT / 'results' / 'graphsage_optuna_gpu' / '1aea58c1e0af745e'
PAPER, INK, MUTED, TEAL, LIGHT, WHITE = '#f5f7f5', '#122820', '#425c52', '#006c53', '#e4eee8', '#ffffff'
DARK, MINT = '#102d24', '#aef0cd'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})


def rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def number(value):
    return f'{int(value):,}'.replace(',', '.')


def decimal(value, places=2):
    return f'{float(value):.{places}f}'.replace('.', ',')


def pct(value, places=2):
    return decimal(100 * float(value), places) + '%'


def text(ax, x, y, value, size=17, color=INK, bold=False, align='left'):
    return ax.text(x, y, value, fontsize=size, color=color, va='top', ha=align,
                   fontweight='bold' if bold else 'normal', linespacing=1.42)


def box(ax, x, y, w, h, color=WHITE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.14',
                                linewidth=0, facecolor=color))


def slide(n, section, title=None, subtitle=None, dark=False):
    bg, fg, accent = (DARK, WHITE, MINT) if dark else (PAPER, INK, TEAL)
    fig, ax = plt.subplots(figsize=(13.333, 7.5), facecolor=bg)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 16), ylim=(0, 9))
    ax.axis('off')
    text(ax, .75, 8.42, section, 11, accent, True)
    if title:
        text(ax, .75, 7.78, title, 30, fg, True)
    if subtitle:
        text(ax, .75, 6.94, subtitle, 13, MUTED)
    ax.plot([.75, 15.25], [.62, .62], color='#547367' if dark else '#cddbd3', lw=.8)
    text(ax, .75, .45, 'AML GRAPH DATA MINING  /  PROYEK BUSINESS INTELLIGENCE', 9, accent, True)
    text(ax, 15.25, .45, f'{n:02d} / {SLIDE_COUNT}', 9, accent, True, 'right')
    return fig, ax


def card(ax, x, y, w, h, title, body, color=WHITE):
    box(ax, x, y, w, h, color)
    text(ax, x + .3, y + h - .3, title, 17, TEAL, True)
    text(ax, x + .3, y + h - .95, body, 14, INK)


def save(pdf, fig):
    # Check that all manually positioned text still fits the physical slide.
    fig.canvas.draw()
    for artist in fig.axes[0].texts:
        extent = artist.get_window_extent()
        if not (0 <= extent.x0 <= extent.x1 <= fig.bbox.width and
                0 <= extent.y0 <= extent.y1 <= fig.bbox.height):
            raise ValueError(f'Text outside slide: {artist.get_text()}')
    pdf.savefig(fig)
    plt.close(fig)


def export_powerpoint(fig, deck):
    from pptx.dml.color import RGBColor
    from pptx.util import Pt

    page = deck.slides.add_slide(deck.slide_layouts[6])
    artists = fig.axes[0].texts
    bounds = [artist.get_window_extent() for artist in artists]
    # Keep the graphics as a backdrop and overlay native, editable text boxes.
    for artist in artists:
        artist.set_visible(False)
    try:
        backdrop = BytesIO()
        fig.savefig(backdrop, format='png', dpi=144)
        backdrop.seek(0)
        page.shapes.add_picture(backdrop, 0, 0, deck.slide_width, deck.slide_height)
    finally:
        for artist in artists:
            artist.set_visible(True)
    sx = deck.slide_width / fig.bbox.width
    sy = deck.slide_height / fig.bbox.height
    for artist, bound in zip(artists, bounds):
        left = round(bound.x0 * sx)
        top = round((fig.bbox.height - bound.y1) * sy)
        width = min(deck.slide_width - left, round(bound.width * sx) + Pt(18))
        height = min(deck.slide_height - top, round(bound.height * sy) + Pt(6))
        frame = page.shapes.add_textbox(left, top, width, height).text_frame
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        frame.word_wrap = False
        paragraph = frame.paragraphs[0]
        for i, line in enumerate(artist.get_text().split('\n')):
            if i:
                paragraph.add_line_break()
            paragraph.add_run().text = line
        paragraph.font.name = 'Arial'
        paragraph.font.size = Pt(artist.get_fontsize())
        paragraph.font.bold = artist.get_fontweight() == 'bold'
        paragraph.font.color.rgb = RGBColor.from_string(to_hex(artist.get_color())[1:].upper())
        paragraph.line_spacing = Pt(artist.get_fontsize() * 1.42)


def main(with_powerpoint=False):
    deck = None
    if with_powerpoint:
        from pptx import Presentation
        from pptx.util import Inches

        deck = Presentation()
        deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
        deck.core_properties.title = 'Deteksi Pencucian Uang Berbasis Graf'

    def finish(pdf, fig):
        if deck is not None:
            fig.canvas.draw()
            export_powerpoint(fig, deck)
        save(pdf, fig)

    tuned, = rows(HISTORY / 'mlp_tuned' / 'test_metrics.csv')
    baseline, lgb = rows(HISTORY / 'test_metrics.csv')
    sage, old_mlp, _ = rows(GRAPH / 'test_metrics.csv')
    splits = rows(GRAPH / 'split_audit.csv')
    test = splits[-1]
    train_positives = int(splits[0]['positives'])
    sampled_negatives = min(int(splits[0]['rows']) - train_positives, 100 * train_positives)
    config = json.loads((HISTORY / 'mlp_tuned' / 'best_mlp.json').read_text(encoding='utf-8'))
    trials = rows(HISTORY / 'mlp_tuned' / 'mlp_trials.csv')
    gain = decimal(100 * (float(tuned['test_ap']) - float(baseline['test_ap'])))
    with PdfPages(OUT, metadata={'Title': 'Deteksi Pencucian Uang Berbasis Graf',
                                 'Subject': 'Presentasi proyek AML Graph Data Mining'}) as pdf:
        fig, ax = slide(1, 'PRESENTASI PROYEK  /  ANTI-MONEY LAUNDERING', dark=True)
        text(ax, .75, 7.24, 'Deteksi Pencucian\nUang Berbasis Graf', 42, WHITE, True)
        text(ax, .8, 4.4, 'Memprioritaskan transaksi untuk ditinjau\ndengan fitur riwayat dan model deep learning.', 20, MINT)
        for x, title, value in [(0.8, 'TRANSAKSI SINTETIS', number(sum(int(r['rows']) for r in splits))),
                                 (5.7, 'AP UJI MLP SETELAH TUNING', pct(tuned['test_ap'])),
                                 (10.6, 'PRECISION@100', pct(tuned['precision_at_100'], 0))]:
            box(ax, x, 1.28, 4.6, 1.56, '#204638')
            text(ax, x + .25, 2.59, title, 10, MINT, True)
            text(ax, x + .25, 2.17, value, 25, WHITE, True)
        finish(pdf, fig)

        fig, ax = slide(2, '01  /  OVERVIEW', 'Mengapa riwayat transaksi penting?',
                        'Transaksi yang tampak biasa secara individu bisa menjadi penting ketika konteksnya terlihat.')
        card(ax, .75, 2.75, 6.95, 3.4, 'Tantangan AML',
             'Kasus positif jauh lebih jarang\ndaripada transaksi normal.\n\nAkurasi keseluruhan dapat terlihat tinggi\nmeski banyak kasus positif terlewat.')
        card(ax, 8, 2.75, 7.25, 3.4, 'Cara proyek membaca data',
             'Rekening adalah simpul; transfer adalah\nsisi berarah dengan waktu dan nominal.\n\nRiwayat aliran dana menambah konteks\nuntuk menilai transaksi berikutnya.', LIGHT)
        text(ax, .75, 1.92, 'Keluaran: peringkat risiko untuk pemeriksaan, bukan penetapan tindak pidana.', 16, TEAL, True)
        finish(pdf, fig)

        fig, ax = slide(3, '02  /  TUJUAN & MANFAAT', 'Dari deteksi ke prioritas pemeriksaan')
        card(ax, .75, 1.55, 6.95, 4.95, 'Tujuan proyek',
             '01  Membangun fitur riwayat transaksi\n       tanpa memakai informasi masa depan.\n\n02  Membandingkan model pada split waktu\n       yang sama dan menyetel MLP.\n\n03  Menyajikan hasil uji dan konteks graf\n       pada dashboard eksplorasi.')
        card(ax, 8, 1.55, 7.25, 4.95, 'Manfaat bagi pengguna',
             '01  Memprioritaskan transaksi dengan skor\n       tertinggi saat kapasitas tinjauan terbatas.\n\n02  Melihat hubungan antarrekening untuk\n       memberi konteks pada peninjauan.\n\n03  Membandingkan cakupan deteksi dan\n       volume peringatan.', LIGHT)
        finish(pdf, fig)

        fig, ax = slide(4, '03  /  DATASET', 'IBM AML: data sintetis HI-Small',
                        'Input mencakup waktu, rekening/bank, nominal, mata uang, format pembayaran, dan label.')
        for i, (r, label, dates) in enumerate(zip(splits, ('LATIH', 'VALIDASI', 'UJI'),
                                                 ('1-6 September', '6-8 September', '8-18 September'))):
            x = .75 + 4.88 * i
            box(ax, x, 2.9, 4.68, 3.27, LIGHT if i == 2 else WHITE)
            text(ax, x + .28, 5.88, label, 12, TEAL, True)
            text(ax, x + .28, 5.24, number(r['rows']), 28, INK, True)
            text(ax, x + .28, 4.42, f"{number(r['positives'])} positif  /  {pct(r['prevalence'], 3)}", 13, MUTED)
            text(ax, x + .28, 3.74, dates + ' 2022', 13, MUTED)
            positives = int(r['positives'])
            negatives_per_positive = round((int(r['rows']) - positives) / positives)
            text(ax, x + .28, 3.28, f'Rasio asli: 1 : {number(negatives_per_positive)} (perkiraan)', 12, TEAL, True)
        text(ax, .75, 2.54, 'Rasio di atas: positif : negatif. Split waktu sekitar 60% / 20% / 20%; menit yang sama tidak dipisah.', 13, MUTED)
        text(ax, .75, 2.01, 'Random undersampling pada data latih: rasio menjadi 1 positif : 100 negatif.', 15, TEAL, True)
        text(ax, .75, 1.46, f'Semua {number(train_positives)} positif dipertahankan; {number(sampled_negatives)} negatif dipilih acak tanpa pengembalian.\nValidasi dan uji tetap memakai distribusi asli.', 12, MUTED)
        finish(pdf, fig)

        fig, ax = slide(5, '04  /  METODOLOGI', 'Alur eksperimen berkerangka CRISP-DM')
        steps = [('01', 'Pahami masalah', 'Fokus pada prioritas\npemeriksaan AML.'),
                 ('02', 'Pahami data', 'Audit data, waktu,\ndan distribusi label.'),
                 ('03', 'Siapkan data', 'Split kronologis dan\nbangun fitur riwayat.'),
                 ('04', 'Pemodelan', 'Bandingkan GraphSAGE,\nMLP, dan LightGBM.'),
                 ('05', 'Evaluasi', 'Pilih dari validasi,\nlaporkan pada uji.'),
                 ('06', 'Penyajian', 'Sajikan metrik dan\ngraf pada dashboard.')]
        for i, (num, title, body) in enumerate(steps):
            x, y = .75 + (i % 3) * 4.88, 4.1 - (i // 3) * 2.57
            box(ax, x, y, 4.68, 2.35, LIGHT if i >= 3 else WHITE)
            text(ax, x + .27, y + 2.09, num, 11, TEAL, True)
            text(ax, x + .27, y + 1.65, title, 17, INK, True)
            text(ax, x + .27, y + 1.02, body, 13, MUTED)
        finish(pdf, fig)

        fig, ax = slide(6, '04  /  PREPROCESSING', 'Dari CSV ke masukan model',
                        'Praproses benchmark dengan fitur riwayat. Sampling hanya diterapkan pada data latih.')
        card(ax, .75, 3.85, 6.95, 2.45, '01  Validasi dan rapikan data',
             'Periksa kolom dan nilai wajib. Bersihkan ID bank\ndan rekening sebagai teks agar nol awal tetap utuh.\nKategori kosong dipetakan ke __MISSING__.')
        card(ax, 8, 3.85, 7.25, 2.45, '02  Bagi menurut waktu',
             'Urutkan per menit, lalu bagi latih, validasi, dan uji.\nLatih: semua positif dan 100 negatif acak per positif.\nValidasi dan uji: pertahankan distribusi asli.', LIGHT)
        card(ax, .75, 1.12, 6.95, 2.45, '03  Transformasi transaksi',
             'Nominal: signed log1p. Jam: pasangan sin dan cos.\nMata uang dan format: one-hot dari data latih.\nKategori baru diabaikan oleh encoder.')
        card(ax, 8, 1.12, 7.25, 2.45, '04  Sesuaikan skala per model',
             'MLP + riwayat: StandardScaler pada seluruh fitur.\nLightGBM + riwayat: fitur yang sama, tanpa scaling.\nEncoder dan scaler di-fit pada sampel latih.', LIGHT)
        finish(pdf, fig)

        fig, ax = slide(7, '04  /  FITUR MODEL', 'Apa yang dilihat setiap model?',
                        'ID bank dan rekening dipakai sebagai kunci graf atau riwayat, bukan sebagai prediktor mentah.')
        card(ax, .75, 3.52, 6.95, 2.67, 'Fitur transaksi saat ini',
             'Nominal dibayar dan diterima (signed log1p).\nJam dalam sehari (sin dan cos).\nIndikator lintas bank dan lintas mata uang.\nOne-hot mata uang bayar, terima, dan format.')
        card(ax, 8, 3.52, 7.25, 2.67, 'MLP dan LightGBM + riwayat',
             'Fitur transaksi saat ini ditambah 26 fitur riwayat.\nTidak memakai embedding graf.\nMLP dan LightGBM awal hanya memakai\nfitur transaksi saat ini.', LIGHT)
        card(ax, .75, 1.05, 14.5, 2.18, 'GraphSAGE pada benchmark awal',
             'Fitur transaksi saat ini + embedding rekening pengirim dan penerima dari graf transfer sebelumnya.\nGraphSAGE membaca tetangga masuk dan keluar hingga dua hop, tanpa 26 fitur riwayat terancang.')
        finish(pdf, fig)

        fig, ax = slide(8, '04  /  FITUR RIWAYAT', '26 fitur riwayat tanpa melihat masa depan',
                        'MLP dan LightGBM memakai ringkasan aktivitas dari transaksi yang lebih awal.')
        card(ax, .75, 3.40, 4.68, 2.75, '16 | Aktivitas rekening',
             'Pengirim dan penerima: hitung\naktivitas masuk/keluar dalam\n1 jam, 24 jam, dan 7 hari, serta\nwaktu sejak aktivitas terakhir.')
        card(ax, 5.63, 3.40, 4.68, 2.75, '6 | Pasangan rekening',
             'Untuk arah langsung dan balik:\nhitung transfer dalam 1 jam\ndan 24 jam, serta waktu sejak\ntransfer terakhir.')
        card(ax, 10.51, 3.40, 4.68, 2.75, '4 | Konteks nominal',
             'Selisih nominal log dan jeda\nterhadap penerimaan pengirim\nserta pembayaran penerima\nterakhir dalam mata uang sama.')
        ax.add_patch(FancyArrowPatch((1, 2.62), (15, 2.62), arrowstyle='-|>', mutation_scale=14, color=TEAL))
        ax.scatter([8.35], [2.62], s=95, color=TEAL, zorder=3)
        text(ax, 8.35, 3.14, 'Menit yang dinilai', 12, TEAL, True, 'center')
        text(ax, 2.8, 2.25, 'Riwayat sebelumnya: boleh', 13, MUTED)
        text(ax, 8.68, 2.25, 'Menit yang sama dan setelahnya: dikecualikan', 13, MUTED)
        text(ax, .75, 1.27, 'Fitur riwayat tidak membaca label pencucian uang dari transaksi sebelumnya.', 13, MUTED)
        finish(pdf, fig)

        fig, ax = slide(9, '04  /  FOKUS TUNING', 'Mengapa tuning lanjutan fokus pada MLP?',
                        'Tujuannya mengukur dampak tuning pada satu model, bukan mencari pemenang dengan anggaran tuning setara.')
        card(ax, .75, 3.12, 6.95, 3.14, 'Uji efek tuning secara langsung',
             'Bandingkan MLP sebelum dan sesudah tuning\ndengan fitur riwayat, split, dan sampling yang sama.\n\nBobot positif 10x diuji kembali karena data latih\nsudah di-undersample menjadi 1 : 100.')
        card(ax, 8, 3.12, 7.25, 3.14, 'Peran model pembanding',
             'GraphSAGE sudah menjalani 12 trial Optuna pada\nbenchmark awal; tidak dilatih ulang di tahap ini.\n\nLightGBM + riwayat tetap pembanding; jumlah\npohon dipilih lewat validasi tanpa pencarian setara.', LIGHT)
        text(ax, .75, 2.37, 'Fokus pada MLP bukan karena AP validasinya paling tinggi.', 17, TEAL, True)
        text(ax, .75, 1.76, f"AP validasi LightGBM + riwayat {pct(lgb['validation_ap'])}, di atas MLP setelah tuning ({pct(tuned['validation_ap'])}).\nHasil ini tidak cukup untuk menyimpulkan MLP lebih baik secara umum.", 13, MUTED)
        finish(pdf, fig)

        fig, ax = slide(10, '04  /  METODOLOGI', 'Hyperparameter tuning pada MLP',
                        f'{len(trials)} konfigurasi dibandingkan berdasarkan Average Precision (AP) validasi.')
        card(ax, .75, 2.04, 6.95, 4.32, 'Parameter yang diuji',
             'Ukuran dan jumlah hidden layer\nLearning rate dan batch size\nRegularisasi L2 dan bobot kelas positif\n\nAmbang peringatan dipilih untuk\nmemaksimalkan F1 pada validasi.')
        card(ax, 8, 2.04, 7.25, 4.32, 'Konfigurasi terpilih',
             f"Hidden layers: {tuple(config['hidden_layer_sizes'])}\nLearning rate: {decimal(config['learning_rate_init'], 3)}  |  Batch: {config['batch_size']}\nRegularisasi L2: {decimal(config['alpha'], 4)}\nBobot positif: 1x, sebelumnya 10x\nCheckpoint: epoch ke-{config['best_epoch']}\nAP validasi: {pct(config['validation_ap'])}", LIGHT)
        text(ax, .75, 1.65, 'MLP terbaik tetap memakai undersampling 1 : 100, tanpa bobot positif tambahan.\nKonfigurasi dan ambang dikunci sebelum evaluasi uji.', 13, TEAL, True)
        finish(pdf, fig)

        fig, ax = slide(11, '05  /  HASIL', 'MLP hasil tuning unggul pada AP uji',
                        f'AP naik {gain} poin persentase dibanding MLP berfitur sama sebelum tuning.')
        text(ax, 4.66, 6.38, 'AP uji', 12, TEAL, True)
        text(ax, 11, 6.38, 'Top 100', 12, TEAL, True, 'right')
        text(ax, 12.95, 6.38, 'Recall', 12, TEAL, True, 'right')
        text(ax, 15.15, 6.38, 'F1-score', 12, TEAL, True, 'right')
        models = [('MLP + riwayat (tuning)', tuned), ('MLP + riwayat (awal)', baseline),
                  ('LightGBM + riwayat', lgb), ('GraphSAGE lama', sage), ('MLP lama', old_mlp)]
        for i, (label, model) in enumerate(models):
            y = 5.59 - i * .83
            color = TEAL if i == 0 else MUTED
            text(ax, .75, y + .18, label, 13, color, i == 0)
            ax.barh(y, float(model['test_ap']) * 6.6, height=.2, left=4.66, color=TEAL if i == 0 else '#86aa99')
            text(ax, 9.73, y + .18, pct(model['test_ap']), 12, color, i == 0, 'right')
            for x, key in [(11, 'precision_at_100'), (12.95, 'recall'), (15.15, 'f1')]:
                text(ax, x, y + .18, pct(model[key]), 12, color, i == 0, 'right')
        text(ax, .75, 1.44, 'AP menilai kualitas peringkat; recall dan F1 dihitung pada ambang validasi masing-masing model.', 12, MUTED)
        finish(pdf, fig)

        fig, ax = slide(12, '05  /  HASIL & DASHBOARD', 'Peringkat dan cakupan bukan hal yang sama')
        card(ax, .75, 3.02, 6.95, 3.48, 'MLP setelah tuning',
             f"{pct(tuned['precision_at_100'], 0)} positif dalam 100 skor tertinggi.\n{number(tuned['alert_count'])} peringatan pada ambang validasi.\nPrecision {pct(tuned['precision'])}; recall {pct(tuned['recall'])}.\n\nCocok untuk memprioritaskan tinjauan.")
        card(ax, 8, 3.02, 7.25, 3.48, 'LightGBM + riwayat',
             f"{number(lgb['alert_count'])} peringatan pada ambangnya sendiri.\nRecall {pct(lgb['recall'])}; F1 {pct(lgb['f1'])}.\n\nMenangkap lebih banyak kasus positif,\ndengan beban pemeriksaan lebih tinggi.", LIGHT)
        text(ax, .75, 2.47, 'Dashboard AML / Graph Explorer', 16, TEAL, True)
        text(ax, .75, 1.91, 'Tab Evaluasi Model menampilkan benchmark tersimpan. Tab Eksplorasi menampilkan graf dan label demo,\nbukan skor prediksi MLP pada transaksi baru.', 13, MUTED)
        finish(pdf, fig)

        fig, ax = slide(13, '06  /  KESIMPULAN', 'Model membantu menyusun prioritas', dark=True)
        text(ax, .75, 6.45, f'MLP berfitur riwayat mencapai AP uji {pct(tuned["test_ap"])} setelah tuning.', 20, MINT, True)
        text(ax, .75, 5.62, f"Dengan recall {pct(tuned['recall'])}, sebagian besar kasus positif masih tidak terjaring pada ambang ini.\nHasil berasal dari data sintetis dan split uji yang sudah dipakai untuk laporan sebelumnya.", 15, WHITE)
        text(ax, .75, 4.25, 'Langkah berikutnya', 17, MINT, True)
        text(ax, .75, 3.65, '01  Konfirmasi hasil pada periode uji kronologis yang baru.\n02  Ukur precision dan recall pada anggaran peringatan yang sama.\n03  Ekspor pipeline dan verifikasi fitur tersedia saat transaksi dinilai.', 15, WHITE)
        text(ax, .75, 1.57, f"Sumber: IBM AML HI-Small ({number(test['rows'])} transaksi uji); artefak results/temporal_history/ dan results/graphsage_optuna_gpu/.", 10, MINT)
        finish(pdf, fig)
    print(OUT)
    if deck is not None:
        deck.save(OUT.with_suffix('.pptx'))
        print(OUT.with_suffix('.pptx'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pptx', action='store_true', help='also export editable PowerPoint text (requires python-pptx)')
    main(parser.parse_args().pptx)
