"""Susun laporan tahap 3 langsung dari hasil yang telah diverifikasi."""
import json

import polars as pl

from explain_fraud import inspect_errors
from verify_comparison import compare_days, review


def fmt(x, digits=0):
    return f"{x:,.{digits}f}".translate(str.maketrans(".,", ",."))


def pct(x):
    return fmt(100*x, 2)+"%"


def make_report(out, features, source):
    best_name = review(out, features)
    compare_days(out)
    pair = inspect_errors(out, features, source, best_name)
    examples = pl.read_csv(out / "examples.csv")
    rows = pl.read_csv(out / "scores.csv").to_dicts()
    by_name = {r["model"]: r for r in rows}
    best = by_name[best_name]
    ap_best = max(rows, key=lambda r: r["ap"])
    daily = pl.read_csv(out / "daily.csv").filter(pl.col("model") == best_name)
    low = daily.sort("recall").row(0, named=True)
    high = daily.sort("recall", descending=True).row(0, named=True)
    pairs = pl.read_csv(out / "paired.csv").to_dicts()
    setup = json.loads((out / "settings.json").read_text())
    sel = json.loads((out / "selection.json").read_text())
    details = pl.read_csv(out / "filter.csv")
    removed = details.filter(pl.col("reason") == "correlated").height
    constant = details.filter(pl.col("reason") == "constant").height
    n = setup["validation_positives"]
    narrow, wide = by_name["B-kecil"], by_name["B-besar"]
    gain = wide["tp"] - narrow["tp"]
    before, after = by_name["A"], by_name["B"]
    changes = "tetap sama" if ap_best == best else "berubah"
    lines = [
        "# Seleksi fitur dan perbandingan LightGBM untuk deteksi fraud",
        "",
        f"**{best_name}** memberi recall gabungan tertinggi, {pct(best['recall'])}. "
        f"Dari {fmt(n)} transaksi fraud, tim menemukan {fmt(best['tp'])} "
        f"dan melewatkan {fmt(best['fn'])}. Sebanyak {fmt(best['fp'])} dari "
        "5.000 pemeriksaan terpakai untuk transaksi sah.",
        "",
        "## Prosedur yang ditetapkan sebelum membandingkan model",
        "",
        "Setiap hari, urutkan probabilitas dari terbesar ke terkecil. Bila seri, dahulukan "
        "event_id terkecil. Pilih 250 transaksi per hari, kemudian gabungkan 20 antrean. "
        "Recall@250 gabungan adalah jumlah fraud terpilih dibagi seluruh fraud validasi. "
        "Precision@250 membagi jumlah fraud terpilih dengan 5.000. Kapasitas tetap membuat "
        "keduanya memberi urutan model yang sama. Recall menjawab berapa bagian kasus "
        "yang dapat dijangkau. Rerata recall harian memberi bobot sama kepada tiap hari.",
        "",
        "Average precision (AP) menggunakan seluruh 500.000 baris dalam satu perhitungan. "
        "AP menjumlahkan precision pada setiap ambang berbobot kenaikan recall. "
        "AP mengukur peringkat pada banyak ambang, sedangkan tim hanya meninjau 250 "
        "transaksi per hari. AP di sini memakai definisi bertangga, tanpa interpolasi linier.",
        "",
        "## Seleksi hanya dalam periode latih",
        "",
        "Set A memuat 80 prediktor dasar dan 16 indikator pembacaan hilang. "
        "Set B menambahkan 13 fitur riwayat akun. B-besar memperluas B dengan 426 dari "
        "432 kolom riwayat bawaan. Enam sisanya identik setelah penyamaan satuan "
        "untuk jumlah dan total nominal 1, 7 dan 30 hari. ID, hari, detik dan target "
        "tidak masuk sebagai prediktor. Sinyal yang hilang disimpan sebagai NaN.",
        "",
        "Untuk membatasi penggunaan RAM, 10.000 dari 25.000 baris per hari dipilih acak "
        "tanpa pengembalian dan tanpa melihat label. Generator NumPy memakai seed [42, hari]. "
        "Latih internal memakai 1.400.000 baris hari 1–140. Hari 141–160 memakai 500.000 "
        "baris utuh untuk pemeriksaan internal. Semua model pembanding memakai 1.600.000 "
        f"baris yang sama dari hari 1–160, termasuk {fmt(setup['train_positives'])} fraud. "
        "Validasi hari 161–180 memakai semua baris tanpa penyeimbangan kelas. "
        "Transaksi uji hari 181–200 tidak dibaca dalam tahap ini.",
        "",
        f"Pada latih internal, {constant} kolom konstan dan {removed} kolom berkorelasi "
        f"tinggi disisihkan dari {details.height} kandidat. Untuk korelasi Pearson, diambil "
        "1.000 baris acak per hari dari sampel internal (140.000 total), dengan seed "
        "[42, hari, 1]. Hanya untuk korelasi, NaN diganti rerata sampel kolom. "
        "Kolom diperiksa berurutan dari set B lalu kamus riwayat. Kolom yang berkorelasi "
        "absolut ≥ 0,98 dengan kolom yang dipertahankan dilewati. Ini dapat menghapus "
        "fitur yang tetap berguna untuk interaksi, sehingga B-besar tetap diuji utuh.",
        "",
        f"Model internal memakai {sel['kept']} kandidat. Jumlah pohon dipilih berdasarkan "
        "recall gabungan internal tertinggi, kemudian AP dan jumlah pohon lebih sedikit "
        "bila seri. Peringkat fitur memakai jumlah penurunan fungsi kerugian (gain) "
        f"sampai pohon ke-{sel['best']['trees']}. Ukuran B-kecil ditetapkan 75, di tengah "
        "rentang 50–100. Lima peringkat awal adalah "
        + ", ".join(f"`{c}`" for c in sel["small"][:5]) + ". "
        "Gain menggambarkan penggunaan fitur oleh model dan tidak membuktikan sebab-akibat.",
        "",
        "| Pohon internal | Recall@250 | Precision@250 | AP |",
        "|---:|---:|---:|---:|",
    ]
    for r in pl.read_csv(out / "internal.csv").to_dicts():
        lines.append(f"| {r['trees']} | {pct(r['recall'])} | {pct(r['precision'])} | {fmt(r['ap'], 5)} |")
    lines.extend([
        "",
        "## Hasil validasi hari 161–180",
        "",
        f"LightGBM {setup['lightgbm']} dengan objektif biner memakai 160 pohon, 31 daun, "
        "learning rate 0,075, minimum 100 baris per daun, L2 sebesar 2, feature fraction "
        "0,8, maksimum 63 bin, 6 thread CPU, mode deterministik dan seed 42. Semua fitur "
        "dikodekan numerik sesuai data asal. Model tidak mempelajari pengodean dari validasi. "
        "Waktu latih mencakup konstruksi Dataset dan fitting. Persiapan matriks, prediksi "
        "dan verifikasi terpisah.",
        "",
        "| Set | Fitur | TP | FP | FN | Recall@250 | Precision@250 | Rerata recall harian | AP | Latih (detik) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        lines.append(f"| {r['model']} | {r['features']} | {fmt(r['tp'])} | {fmt(r['fp'])} | "
                     f"{fmt(r['fn'])} | {pct(r['recall'])} | {pct(r['precision'])} | "
                     f"{pct(r['daily_recall'])} | {fmt(r['ap'], 5)} | {fmt(r['train_seconds'], 2)} |")
    lines.extend(["", "## Perbedaan pada hari yang sama", "",
                  "Nilai positif berarti set kedua menangkap lebih banyak fraud. "
                  "Menang, seri, dan kalah dihitung per hari dari jumlah fraud dalam antrean.",
                  "", "| Perubahan | Selisih TP | Selisih recall (poin persentase) | Menang | Seri | Kalah |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in pairs:
        lines.append(f"| {r['baseline']} → {r['candidate']} | {r['delta_tp']:+d} | "
                     f"{format(r['delta_pp'], '+.3f').replace('.', ',')} | {r['wins']} | {r['ties']} | {r['losses']} |")
    lines.extend([
        "",
        f"Penambahan riwayat akun dari A ke B mengubah jumlah fraud yang ditemukan "
        f"sebesar {after['tp']-before['tp']:+d} kasus. Perubahan ini tidak merata di semua hari. "
        f"B-besar dibanding B-kecil memberi selisih {gain:+d} kasus pada kuota yang sama "
        f"dan memerlukan {fmt(wide['train_seconds']/narrow['train_seconds'], 2)} kali waktu latih. "
        f"Jika prioritasnya menemukan fraud sebanyak mungkin dalam kuota, pilih {best_name} "
        "untuk diuji bersama classifier kedua. Waktu latih tidak mengukur latensi prediksi.",
        "",
        f"Jika AP menjadi metrik utama, pilihan {changes}. AP tertinggi diperoleh "
        f"{ap_best['model']} ({fmt(ap_best['ap'], 5)}). Recall gabungan menyembunyikan "
        f"variasi harian. Pada hari {low['day']}, {best_name} menemukan {low['tp']} "
        f"dari {low['fraud']} kasus ({pct(low['recall'])}). Pada hari {high['day']}, "
        f"model menemukan {high['tp']} dari {high['fraud']} kasus ({pct(high['recall'])}). "
        "Satu periode validasi belum cukup untuk menyatakan selisih kecil akan bertahan.",
        "",
        "## Batas eksperimen dan verifikasi",
        "",
        "Anggaran komputasi membatasi sampel latih menjadi 40%. LightGBM memperingatkan "
        "bahwa sampel 30.000 baris untuk membangun bin dapat mengurangi akurasi. "
        "Jumlah ini hanya berlaku untuk penetapan batas bin. Model belajar dari seluruh "
        "sampel latih. Hasil tidak menetapkan kinerja pelatihan dengan 4 juta baris.",
        "",
        f"Waktu latih internal {fmt(sel['train_seconds'], 2)} detik. Mesin eksperimen awal "
        f"menggunakan Windows 11, AMD Ryzen 7 5800HS, RAM terbaca 15,4 GiB. "
        f"Puncak working set proses pelatihan {fmt(setup['peak_process_mib'], 1)} MiB. "
        "Setiap peringkat diperiksa ulang dengan NumPy terhadap ID dan label sumber "
        "validasi. AP dihitung ulang dengan mengelompokkan skor seri. "
        "Tahap ini membandingkan fitur pada satu algoritma. Perbandingan classifier "
        "kedua dan keputusan model akhir menjadi bagian tim pemodelan.",
    ])
    lines.extend(["", "## Dua keputusan di dekat batas pemeriksaan", "",
                  f"Pada hari {pair[0]['day']}, dipilih satu transaksi sah yang masuk antrean "
                  "dan satu fraud yang lolos. Pasangan ini dipilih karena jarak peringkatnya "
                  "paling dekat di sekitar batas 250 dari seluruh hari validasi. "
                  "Kontribusi lokal LightGBM berikut bekerja pada skala log-odds. "
                  "Arah positif menaikkan skor dan arah negatif menurunkannya."])
    for kind, label, r in zip(["false_alarm", "missed_fraud"], ["Alarm palsu", "Fraud terlewat"], pair):
        parts = examples.filter(pl.col("kind") == kind).to_dicts()[:4]
        terms = ", ".join(f"`{p['feature']}` ({p['contribution']:+.3f})" for p in parts)
        lines.extend(["", f"**{label}** pada peringkat {r['rank']} memiliki probabilitas "
                      f"{fmt(r['probability'], 6)}. Empat kontribusi terbesar menurut nilai "
                      f"absolut adalah {terms}."])
    def effect(kind, feature):
        part = examples.filter((pl.col("kind") == kind) & (pl.col("feature") == feature))
        return part.row(0, named=True) if part.height else None

    f = effect("false_alarm", "session_seconds")
    m = effect("missed_fraud", "session_seconds")
    if f and m and f["contribution"] > 0 > m["contribution"]:
        lines.extend(["", f"Sesi transaksi sah berlangsung {fmt(f['value'])} detik sebelum pembayaran "
                      f"dan mendorong skor naik. Sesi fraud berlangsung {fmt(m['value'])} detik "
                      "dan menurunkan skor. Sinyal sesi yang berlawanan ini ikut menjelaskan "
                      "mengapa transaksi sah dapat mengungguli fraud dalam antrean."])
    gap = pair[0]["probability"] - pair[1]["probability"]
    lines.extend(["", f"Selisih skor hanya {fmt(gap, 6)} sehingga perbedaan kecil pada urutan "
                  "dapat mengubah transaksi mana yang diperiksa. Kontribusi menjelaskan "
                  "keputusan model pada kedua baris ini, tanpa menetapkan penyebab fraud."])
    (out / "perbandingan_fraud.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return best_name
