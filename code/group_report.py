"""Laporan kelompok untuk ketiga tugas. Angka hasil dibaca dari tabel keluaran, bukan diketik."""
import argparse
from pathlib import Path

from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from academic_report import csvrows, fmt, pct, read
from report_kit import LEADING, REG, SIZE, Sheet, register_fonts, render

HARDWARE = "Windows 11, Intel Core i5-13420H (12 prosesor logis), RAM 16 GB, tanpa GPU"
MEASURES = dict(
    orders_30d=("pesanan per 30 hari", lambda v: fmt(v, 2)), spend_30d=("belanja per 30 hari", lambda v: rupiah(v)),
    recency=("hari sejak pesanan", lambda v: fmt(v)), avg_bill=("nilai per pesanan", lambda v: rupiah(v)),
    voucher_share=("pesanan bervoucher", lambda v: whole(v)), night_share=("pesanan pukul 00-06", lambda v: whole(v)),
    avg_units=("unit per pesanan", lambda v: fmt(v, 2)), sessions_30d=("sesi per 30 hari", lambda v: fmt(v, 2)),
    no_orders=("tanpa pesanan", lambda v: whole(v)), 
    age_days=("hari teramati", lambda v: fmt(v)), cart_view_ratio=("keranjang per tampilan", lambda v: fmt(v, 2)),
    top_category_share=("porsi kategori favorit", lambda v: whole(v)))


def whole(v):
    return fmt(100*float(v))+"%"


def one(v):
    return fmt(100*float(v), 1)+"%"


def signed(v, d=2):
    return ("+" if float(v) > 0 else "")+fmt(v, d)


def rupiah(v):
    v = float(v)
    if v >= 1e9:
        return "Rp"+fmt(v/1e9, 2)+" miliar"
    if v >= 1e6:
        return "Rp"+fmt(v/1e6, 2)+" juta"
    return "Rp"+fmt(v/1e3)+" ribu"


def top(rows, key, reverse=True):
    return sorted(rows, key=lambda r: float(r[key]), reverse=reverse)[0]


def find(rows, **want):
    return next(r for r in rows if all(r[k] == v for k, v in want.items()))


def reduced(s):
    """Keterangan ruang clustering untuk kalimat."""
    return f" yang diringkas PCA menjadi {s['selection']['components']}" if s["method"] == "PCA" else " berskala"


def label(r):
    return f"{r['model']} {r['feature_set']}"


def opening(c, d):
    f, r, s = d["fraud"], d["retail"], d["segment"]
    best, retail_best = f["best"], find(d["retail_scores"], model=r["best"])
    baseline = find(d["retail_scores"], model="Rerata 4 pekan")
    p = Sheet(c, 1, "Laporan UAS Machine Learning 2026", "Fraud, permintaan toko dan segmen pelanggan")
    p.wrapped("Anggota dan pembagian tugas Kelompok 11",
              ["Nama", "NIM", "Bagian"], [
        ["Muhammad Habibie Rabbani", "101032300005", "Audit, fitur dan pembanding LightGBM Tugas 1. Agregasi, RFM, PCA dan UMAP Tugas 3."],
        ["Azmi Aziz syah Putra", "101032300216", "Classifier kedua dan prediksi akhir Tugas 1. Seluruh Tugas 2. Clustering, stabilitas dan tindakan Tugas 3."]],
        [30, 16, 54])
    p.head("Hasil utama")
    p.wrapped("Ringkasan hasil validasi ketiga tugas",
              ["Tugas", "Model akhir", "Metrik utama", "Hasil validasi", "Pembanding"], [
        ["1. Fraud", f"Rerata log-odds regresi logistik dan LightGBM, Set {best['feature_set']} ({best['features']} fitur)",
         "Recall pada 250 pemeriksaan per hari", f"{pct(best['recall'])} ({fmt(best['tp'])} dari {fmt(best['tp']+best['fn'])} fraud)",
         f"Acak 1,00%. LightGBM tahap awal {pct(top(d['early'], 'recall')['recall'])}"],
        ["2. Ritel", f"{r['best']}, {retail_best['features']} fitur, {r['trees']} pohon", "WAPE empat pekan",
         fmt(retail_best["wape"], 2)+"%", f"Rerata empat pekan {fmt(baseline['wape'], 2)}%"],
        ["3. Segmen", f"{s['algorithm']} pada {len(d['habit_names'])} fitur{reduced(s)}, {s['k']} segmen",
         "R² masa depan gabungan", fmt(s["score"]["score"], 3), f"RFM dengan {s['k']} segmen {fmt(s['rfm']['score'], 3)}"]],
        [11, 30, 21, 20, 22])
    p.head("Yang perlu diketahui sebelum memakai hasil ini")
    gap = find(d["gaps"], first="LightGBM A", second="LightGBM B")
    slow = find(d["slices"], group="Lambat", model=r["best"])
    p.para(f"Fraud. Pada kapasitas 250 per hari, {fmt(best['fn'])} dari {fmt(best['tp']+best['fn'])} fraud tetap terlewat. "
           f"Riwayat akun menambah {gap['tp_gap']} temuan pada LightGBM, tetapi selang bootstrap harian "
           f"{gap['low'].split('.')[0]} sampai {gap['high'].split('.')[0]} masih memuat nol. Selisih antar model terbaik lebih kecil daripada variasi harian.")
    p.para(f"Ritel. Ramalan lebih dapat dipercaya untuk produk laku. WAPE produk lambat {fmt(slow['wape'], 1)}%. "
           "Pekan 23 Desember bertumpu pada asumsi musim yang tidak dapat diuji dengan validasi November.")
    p.para(f"Segmen. Pembagian stabil saat pelanggan diambil ulang (ARI rata-rata {fmt(s['ari'], 2)}), tetapi {whole(1-s['drift']['frozen_same'])} "
           "pelanggan berpindah segmen antara hari 540 dan 630. Segmen perlu dihitung ulang sebelum tiap kampanye.")
    p.head("Aturan yang berlaku untuk semua tugas")
    p.para("Hanya data dari dosen yang dipakai. Data uji tidak pernah dipakai memilih model. Dalam satu tugas, semua model dinilai "
           "pada baris yang sama dengan fungsi metrik yang sama. Skor validasi Tugas 1 dan 2 sudah dipakai untuk memilih model, "
           "sehingga cenderung sedikit lebih baik daripada hasil pada data uji. Pada Tugas 3 pemilihan dan penilaian memakai periode berbeda.")
    p.small("Panduan baca. Tugas 1 membahas fraud, Tugas 2 membahas penjualan ritel, dan Tugas 3 membahas "
            "segmentasi pelanggan. Lampiran memuat petunjuk reproduksi, penggunaan AI dan rujukan.")
    p.finish()


def fraud_data(c, d):
    rates, f = d["rates"], d["fraud"]
    p = Sheet(c, 2, "Tugas 1    /    Data dan pembagian waktu", "Data dan informasi yang tersedia saat pembayaran")
    p.para("Pertanyaannya adalah 250 pembayaran mana yang diperiksa tiap hari. Setiap pembayaran diberi peluang fraud memakai "
           "informasi yang ada pada detik pembayaran itu terjadi. [1]")
    p.table("Distribusi transaksi dan kasus fraud menurut periode",
            ["Periode", "Hari", "Transaksi", "Fraud", "Proporsi", "Ada sinyal -1"],
            [[name, f"{r['first_day']}-{r['last_day']}", fmt(r["rows"]), fmt(r["fraud"]) if r["fraud"] else "-",
              fmt(r["fraud_pct"], 3)+"%" if r["fraud"] else "-", fmt(r["affected_pct"], 1)+"%"]
             for name, r in zip(["Latih", "Validasi", "Uji"], rates)], [15, 13, 19, 14, 18, 21])
    rise = 100*(float(rates[1]["fraud_pct"])/float(rates[0]["fraud_pct"])-1)
    p.para(f"Proporsi fraud validasi {fmt(rise, 1)}% lebih tinggi daripada latih. Peluang yang dipelajari dari hari 1-160 karena itu "
           "sedikit terlalu rendah untuk periode berikutnya. Urutan antrean tidak berubah oleh pergeseran ini, tetapi nilai "
           "peluangnya berubah. Kalibrasi dibahas pada bagian analisis kesalahan. Validasi tetap memakai proporsi aslinya.")
    p.head("Nilai -1 pada 16 sinyal")
    worst, least = top(d["missing"], "train_pct"), top(d["missing"], "train_pct", False)
    p.para(f"Kamus menyatakan -1 berarti pembacaan hilang. Hanya signal_01 sampai signal_16 yang memuatnya, dari {fmt(least['train_pct'], 1)}% "
           f"({least['column']}) sampai {fmt(worst['train_pct'], 1)}% ({worst['column']}) baris latih. Proporsinya hampir sama pada ketiga periode. "
           f"Membuang baris yang terkena akan menghapus {fmt(rates[0]['affected_pct'], 1)}% data latih, sehingga semua baris dipertahankan. "
           "LightGBM menerima NaN. Regresi logistik menerima median latih. Keduanya mendapat 16 indikator hilang.")
    p.head("Set fitur")
    by = {r["model"]: r for r in d["early"]}
    p.wrapped("Kelompok fitur untuk deteksi fraud",
              ["Set", "Fitur", "Isi"], [
        ["A", by["A"]["features"], "80 fitur transaksi dan profil, ditambah 16 indikator sinyal hilang."],
        ["B", by["B"]["features"], "A ditambah 13 fitur riwayat akun buatan sendiri: jumlah dan nominal 1 jam, 24 jam, 7 hari, 30 hari, jeda, rasio nominal, merchant baru, perangkat baru."],
        ["B-kecil", by["B-kecil"]["features"], "Peringkat gain LightGBM pada hari 1-140, dengan jumlah pohon ditentukan pada hari 141-160. Fitur berkorelasi di atas 0,98 dibuang lebih dahulu."],
        ["B-besar", by["B-besar"]["features"], "B ditambah 426 fitur riwayat bawaan dosen setelah enam duplikat dibuang."]], [11, 9, 80])
    checks = d["history"]
    p.para("Riwayat akun memakai jendela [t - w, t). Pembayaran pada detik yang sama tidak ikut dihitung, dan label fraud lama tidak "
           f"dipakai karena waktu konfirmasinya tidak diketahui. Perhitungan ulang dari nol pada 100 pembayaran memberi {fmt(checks['comparisons'])} "
           f"perbandingan dengan {checks['mismatches']} perbedaan. event_id, hari dan detik tidak menjadi prediktor.")
    p.head("Sampel latih")
    p.para(f"Model dalam tabel perbandingan memakai semua {fmt(f['train_positives'])} fraud hari 1-160 dan {whole(f['keep'])} transaksi sah yang diambil acak "
           f"(seed {f['seed']}), total {fmt(f['best']['train_rows'])} baris. Bobot 1/{fmt(f['keep'], 2)} pada transaksi sah mengembalikan peluang ke skala "
           "asli. LightGBM tahap awal memakai sampel seragam 1,6 juta baris yang hanya memuat 16.108 fraud. Validasi dan uji tidak pernah disampel.")
    p.finish()


def fraud_metric(c, d):
    f, quota = d["fraud"], d["quota"]
    best = f["best"]
    p = Sheet(c, 3, "Tugas 1    /    Metrik dan pemilihan", "Mengapa recall pada 250 pemeriksaan")
    p.head("Metrik utama")
    p.para("Untuk tiap hari, urutkan peluang dari yang terbesar. Bila sama, event_id lebih kecil didahulukan. Ambil 250 teratas. "
           "Recall@250 adalah jumlah fraud dalam semua antrean dibagi jumlah seluruh fraud selama 20 hari validasi. "
           "Precision@250 memakai pembilang yang sama dibagi 5.000 pemeriksaan.")
    p.note(f"Recall@250 = {fmt(best['tp'])} / {fmt(best['tp']+best['fn'])} = {pct(best['recall'])}.     Precision@250 = {fmt(best['tp'])} / 5.000 = {pct(best['precision'])}.")
    p.head("Alasan")
    p.para("Tim selalu memeriksa 250 pembayaran, berapa pun peluangnya. Yang dapat diubah model hanya isi antrean. Karena jumlah "
           "pemeriksaan dan jumlah fraud sama untuk semua model, recall dan precision pada kuota ini memberi urutan model yang sama. Recall "
           "dipilih karena langsung menjawab berapa banyak fraud yang tertangkap. Akurasi tidak berguna di sini. Menyatakan semua "
           f"transaksi sah sudah memberi akurasi {fmt(100-float(d['rates'][1]['fraud_pct']), 1)}%.")
    full = sum(int(r["fraud"]) > 250 for r in d["daily"] if r["model"] == label(best))
    p.para(f"Batas atas recall bukan 100%. Pada {full} dari 20 hari validasi jumlah fraud melebihi 250, sehingga antrean sempurna pun hanya "
           f"mencapai {one(f['ceiling'])}.")
    p.head("Keterbatasan")
    a = f["amount"]
    p.para("Recall@250 memberi bobot sama pada fraud Rp7.000 dan Rp19 juta, dan tidak membedakan fraud di peringkat 251 dari fraud di peringkat 25.000. "
           f"Contoh pada validasi adalah event {a['largest_missed']['event_id']} hari {a['largest_missed']['day']}. Fraud senilai {rupiah(a['largest_missed']['amount_rp'])} "
           f"itu berada di peringkat {fmt(a['largest_missed']['rank'])} dan hanya dihitung sebagai satu kasus. Dihitung menurut nilai, antrean menangkap "
           f"{one(a['recall_rp'])} rupiah fraud, lebih tinggi dari recall jumlah kasus.")
    p.head("Apakah metrik lain mengubah pilihan?")
    ap, chosen = top(d["scores"], "ap"), label(best)
    p.para(f"Ya. Average precision (AP) menilai seluruh peringkat dan memilih {label(ap)} ({fmt(ap['ap'], 4)} dibanding {fmt(best['ap'], 4)} untuk {chosen}). "
           f"Recall@250 model itu {pct(ap['recall'])}. AP menghargai perbaikan pada posisi yang tidak akan pernah diperiksa tim, "
           "sehingga recall@250 tetap menjadi penentu.")
    p.head("Urutan pemilihan")
    trials = d["fraud_tuning"]
    p.wrapped("Tahapan pemilihan model dan fitur",
              ["Langkah", "Data", "Keputusan"], [
        ["Pengaturan LightGBM", "Latih hari 1-140, nilai hari 141-160", f"{len({r['setting'] for r in trials})} pengaturan dan beberapa jumlah pohon. Terpilih {f['setting']}, {f['trees']} pohon (recall {pct(top(trials, 'recall')['recall'])})."],
        ["Fitur B-kecil", "Hari 1-160 saja", "75 fitur dipilih sebelum validasi dibuka."],
        ["Set fitur dan algoritme", "Latih hari 1-160, nilai hari 161-180", f"Recall@250 terbesar, yaitu {chosen}."],
        ["Prediksi uji", "Latih ulang hari 1-180", "Pengaturan dikunci. Tidak ada pilihan baru."]], [22, 33, 45])
    p.finish()


def fraud_scores(c, d):
    f, rows = d["fraud"], d["scores"]
    best = f["best"]
    p = Sheet(c, 4, "Tugas 1    /    Perbandingan model", "Hasil semua model pada validasi hari 161-180")
    table = [["LightGBM awal", r["model"], r["features"], "1.600.000", fmt(r["train_seconds"], 0), fmt(r["tp"]), fmt(r["fp"]), fmt(r["fn"]),
              pct(r["recall"]), pct(r["precision"]), fmt(r["ap"], 4)] for r in d["early"]]
    for model in ("Regresi logistik", "LightGBM", "Gabungan"):
        table += [[model, r["feature_set"], r["features"], fmt(r["train_rows"]), fmt(r["train_seconds"], 0), fmt(r["tp"]), fmt(r["fp"]), fmt(r["fn"]),
                   pct(r["recall"]), pct(r["precision"]), fmt(r["ap"], 4)] for r in rows if r["model"] == model]
    p.table("Perbandingan model pada validasi hari 161–180",
            ["Model", "Set", "Fitur", "Baris latih", "Detik", "TP", "FP", "FN", "Recall", "Precision", "AP"], table,
            [19, 11, 8, 14, 8, 8, 8, 8, 11, 12, 9.5], left=(0, 1))
    p.small(f"TP, FP dan FN dihitung pada 5.000 pemeriksaan. Perangkat: {HARDWARE}. LightGBM awal: 31 daun, laju 0,075, 160 pohon. "
            f"Regresi logistik: L2 20, metode Newton. LightGBM: {f['setting']}, {f['trees']} pohon. Gabungan: rerata log-odds kedua model dengan bobot sama. "
            "Detik hanya perkiraan karena laptop juga dipakai (regresi logistik A: 21 detik pada 29 Desember). [2, 3]")
    p.head("Seberapa pasti selisihnya?")
    p.para("Hari validasi diambil ulang 5.000 kali. Selisih positif berarti model kedua menemukan lebih banyak fraud.")
    p.table("Selisih jumlah fraud yang terdeteksi dan selang kepercayaan 95%",
            ["Model pertama", "Model kedua", "Selisih TP", "Selang 95%"],
            [[g["first"], g["second"], signed(g["tp_gap"], 0), f"{fmt(g['low'])} sampai {fmt(g['high'])}"] for g in d["gaps"]],
            [34, 34, 14, 18], left=(0, 1))
    g = {(r["first"], r["second"]): r for r in d["gaps"]}
    hist, large = g["LightGBM A", "LightGBM B"], g["LightGBM B", "LightGBM B-besar"]
    small = g["LightGBM B-kecil", "LightGBM B-besar"]
    lr = {r["feature_set"]: r for r in rows if r["model"] == "Regresi logistik"}
    p.para(f"Menambah riwayat akun. LightGBM naik {hist['tp_gap']} temuan dari A ke B, sedangkan regresi logistik berubah "
           f"{signed(int(lr['B']['tp'])-int(lr['A']['tp']), 0)}. Manfaatnya kecil dan belum pasti.")
    p.para(f"75 fitur atau 535 fitur. LightGBM B-besar menemukan {signed(small['tp_gap'], 0)} kasus dibanding B-kecil dan {signed(large['tp_gap'], 0)} "
           "dibanding B. Kedua selang memuat nol, padahal waktu latihnya lebih lama.")
    algo, wide, mix = g["Regresi logistik B", "LightGBM B"], g["Regresi logistik B-besar", "LightGBM B-besar"], g["LightGBM B", "Gabungan B"]
    p.para(f"Mengganti algoritme. LightGBM menemukan {signed(algo['tp_gap'], 0)} kasus dibanding regresi logistik pada B dan {signed(wide['tp_gap'], 0)} pada B-besar. Kedua selang tidak memuat nol, "
           f"sehingga inilah satu-satunya perbedaan yang jelas. Gabungan pada B menambah {signed(mix['tp_gap'], 0)} lagi, yang belum pasti.")
    p.note(f"Pilihan akhir adalah {label(best)}. Recall tertinggi, hanya {best['features']} fitur, dan total waktu latih sekitar {fmt(best['train_seconds'], 0)} detik. "
           "Keunggulannya atas model terdekat belum tentu terulang pada hari 181-200.")
    p.finish()


def fraud_queue(c, d):
    f, quota = d["fraud"], d["quota"]
    best = f["best"]
    days = [r for r in d["daily"] if r["model"] == label(best)]
    low, high = top(days, "recall", False), top(days, "recall")
    p = Sheet(c, 5, "Tugas 1    /    Simulasi antrean", "Antrean 250 pembayaran selama 20 hari")
    p.para(f"Angka berasal dari {label(best)}. Recall harian berkisar dari {one(low['recall'])} (hari {low['day']}) sampai {one(high['recall'])} (hari {high['day']}), "
           f"dengan rerata {one(best['daily_recall'])}.")
    p.table("Hasil pemeriksaan 250 pembayaran per hari",
            ["Hari", "Fraud", "TP", "FP", "FN", "Recall", "Prec."]*2,
            [[v for r in pair for v in (r["day"], r["fraud"], r["tp"], r["fp"], r["fn"], one(r["recall"]), one(r["precision"]))]
             for pair in zip(days[:10], days[10:])], [7, 8, 7, 7, 7, 10, 10]*2, left=(0, 7))
    p.head("Recall dan precision menurut kapasitas")
    names = [q["quota"] for q in quota]
    p.lines("Recall dan precision menurut kapasitas pemeriksaan", names, [("Recall", [float(q["recall"]) for q in quota]), ("Precision", [float(q["precision"]) for q in quota])],
            122, 0, .6, (0, .2, .4, .6), whole, "Pemeriksaan per hari (jarak antar titik tidak berskala)")
    p.table("Pengaruh kapasitas pemeriksaan terhadap temuan fraud",
            ["Pemeriksaan per hari", "TP", "FP", "Recall", "Precision", "Precision tambahan"],
            [[q["quota"], fmt(q["tp"]), fmt(q["fp"]), one(q["recall"]), one(q["precision"]), one(q["marginal_precision"])] for q in quota],
            [24, 12, 12, 14, 16, 22])
    p.head("Pertukaran antara memeriksa pembayaran sah dan melewatkan fraud")
    at = next(i for i, q in enumerate(quota) if q["quota"] == "250")
    now, more = quota[at], quota[at+1]
    extra_fp, extra_tp = int(more["fp"])-int(now["fp"]), int(more["tp"])-int(now["tp"])
    p.para(f"Pada kuota 250, tiap fraud yang ditemukan disertai {fmt(int(now['fp'])/int(now['tp']), 1)} pembayaran sah yang ikut diperiksa. "
           f"Menaikkan kuota ke {more['quota']} menemukan {fmt(extra_tp)} fraud lagi dengan {fmt(extra_fp)} pemeriksaan sah tambahan, "
           f"yaitu {fmt(extra_fp/extra_tp, 1)} pemeriksaan sah per fraud. Penambahan kapasitas layak bila kerugian rata-rata satu fraud "
           "lebih besar daripada biaya pemeriksaan sebanyak itu. Data biaya tidak tersedia, sehingga laporan ini tidak menetapkan kuota baru.")
    p.finish()


def fraud_errors(c, d):
    f, examples = d["fraud"], d["examples"]
    a, best = f["amount"], f["best"]
    alarm = [r for r in examples if r["kind"] == "alarm_palsu"]
    missed = [r for r in examples if r["kind"] == "fraud_terlewat"]
    p = Sheet(c, 6, "Tugas 1    /    Analisis kesalahan", "Satu alarm palsu dan satu fraud yang terlewat")
    p.para("Contoh dipilih dengan aturan tetap. Alarm palsu adalah pembayaran sah dengan peluang tertinggi. Fraud terlewat adalah "
           "fraud dengan peringkat terendah. Peringkat, peluang dan kontribusi (log-odds) dihitung pada komponen LightGBM. [2]")
    for title, group in (("Alarm palsu", alarm), ("Fraud terlewat", missed)):
        r = group[0]
        p.head(f"{title}: event {r['event_id']}, hari {r['day']}, peringkat {fmt(r['rank'])}, peluang {fmt(100*float(r['probability']), 2)}%")
        p.table(f"Kontribusi fitur pada kasus {title.lower()}",
                ["Fitur", "Nilai", "Kontribusi"], [[x["feature"], fmt(x["value"]), signed(x["contribution"])] for x in group],
                [50, 25, 25])
        v = {x["feature"]: x for x in group}
        if group is alarm:
            p.para(f"Sulit dibedakan karena hampir semua tanda risiko muncul bersamaan. Umur pasangan akun dan merchant {fmt(v['pair_age_days']['value'])} hari, "
                   f"perangkat tamu, sesi {fmt(v['session_seconds']['value'])} detik, dan dua sinyal bernilai tinggi. Pelanggan sah yang belanja cepat di merchant baru "
                   "dari perangkat lain terlihat sama. Fitur yang ada tidak memuat hasil konfirmasi pelanggan.")
        else:
            p.para(f"Sulit ditemukan karena pembayarannya kecil ({rupiah(v['amount_rp']['value'])}) dan sinyal sesi rendah. Hampir semua kontribusi menurunkan skor. "
                   "Dari data satu pembayaran, kasus ini tampak seperti transaksi biasa. Laporan pelanggan lebih mungkin menemukannya daripada antrean.")
    p.head("Fraud mana yang tertangkap")
    p.para(f"Median nilai fraud yang tertangkap {rupiah(a['median_caught'])}, sedangkan yang terlewat {rupiah(a['median_missed'])}. Model cenderung melewatkan fraud kecil. "
           f"Nilai fraud yang terlewat selama 20 hari berjumlah {rupiah(a['missed_rp'])}.")
    p.head("Kalibrasi")
    last, first = d["calibration"][-1], d["calibration"][0]
    p.para(f"Pada sepersepuluh transaksi berpeluang tertinggi, rerata peluang {pct(last['predicted'])} dan proporsi fraud sebenarnya {pct(last['observed'])}. "
           f"Pada sepersepuluh terbawah, peluang {fmt(100*float(first['predicted']), 3)}% terlalu rendah dibanding {fmt(100*float(first['observed']), 3)}%. "
           "Peluang cocok untuk menyusun antrean. Untuk menghitung kerugian pada transaksi berisiko rendah, peluangnya perlu dikalibrasi ulang.")
    p.head("Model akhir")
    p.para(f"Kedua model dilatih ulang pada hari 1-180 dengan {fmt(f['refit_rows'])} baris ({fmt(f['refit_seconds'], 0)} detik). prediksi_klasifikasi.csv berisi "
           f"500.000 peluang dengan rerata {pct(f['test_mean'])}. Nilai ini dekat dengan proporsi fraud validasi ({fmt(d['rates'][1]['fraud_pct'], 2)}%).")
    p.finish()


def retail_method(c, d):
    r, scores, miss = d["retail"], d["retail_scores"], d["miss"]
    p = Sheet(c, 7, "Tugas 2    /    Data, metrik dan fitur", "Ramalan empat pekan dari satu titik asal")
    p.para("Data memuat 1.000 produk di 32 cabang, yaitu 32.000 pasangan selama 156 pekan. Keempat pekan sasaran diramal sekaligus. Pada 3 November, "
           "penjualan 4 November belum diketahui sehingga tidak dipakai untuk meramal 11 November. Harga, diskon, pajangan dan acara "
           "cabang sudah direncanakan, sehingga boleh dipakai. id dan stok.csv tidak masuk model. [1]")
    p.table("Periode penjualan yang tersedia dan pekan sasaran",
            ["Tahap", "Penjualan terakhir yang diketahui", "Pekan yang diramal"], [
        ["Memilih pengaturan", "Pekan 30 September 2024", "7, 14, 21, 28 Oktober"], ["Validasi", "Pekan 28 Oktober 2024", "4, 11, 18, 25 November"],
        ["Prediksi akhir", "Pekan 25 November 2024", "2, 9, 16, 23 Desember"]], [24, 40, 36], left=(0, 1, 2))
    p.head("Metrik utama")
    p.note("WAPE = 100 x jumlah |aktual - ramalan| / jumlah aktual, dihitung sekali pada 128.000 baris validasi.")
    p.para(f"WAPE menyatakan berapa unit salah untuk setiap 100 unit terjual. Pembagi berupa total penjualan, sehingga {fmt(miss['zero_rows'])} baris dengan penjualan nol "
           "tetap dapat dihitung. MAPE tidak terdefinisi pada baris itu dan membesar pada produk yang laku satu unit. Setiap unit salah "
           "bernilai sama, sehingga produk bervolume besar lebih berpengaruh. Ini sesuai dengan keputusan pengisian stok yang dihitung dalam unit.")
    p.para(f"Keterbatasan. Produk lambat hampir tidak terlihat dalam WAPE. Pada validasi, {fmt(miss['slow_pairs'])} pasangan lambat hanya menyumbang "
           f"{one(miss['slow_unit_share'])} unit. WAPE mereka {fmt(miss['slow_wape'], 1)}%, tetapi hampir tidak mengubah angka gabungan. MAE, RMSE dan bias karena itu juga dilaporkan.")
    p.head("Fitur")
    p.wrapped("Kelompok fitur peramalan penjualan",
              ["Kelompok", "Isi", "Contoh"], [
        ["Level (10)", "Rerata penjualan 4, 8, 26 dan 52 pekan setelah efek promo dikeluarkan, porsi pekan nol", "ratio_4, zero_13"],
        ["Agregat (4)", "Momentum produk di semua cabang, cabang, kategori, dan pekan sama tahun lalu", "product_momentum"],
        ["Rencana (7)", "Diskon, pajangan, acara, efek promo dan perubahan harga", "promo_effect"],
        ["Musim (6)", "Rasio kategori pada pekan yang sama tahun lalu, posisi pekan dalam tahun", "season_ratio"],
        ["Lain (2)", "Jarak ramalan (1-4 pekan) dan cabang", "horizon"]], [16, 62, 22])
    p.para("Model tidak meramal unit secara langsung. Setiap baris lebih dahulu diberi nilai dasar, yaitu level pasangan dikali musim kategori dan "
           "pengali promo. Model lalu mempelajari koreksi terhadap nilai dasar itu dengan bobot sebesar nilai dasar. Jumlah galat absolut yang "
           "diminimalkan dengan cara ini sama dengan pembilang WAPE.")
    p.para("Pengali promo hanya dipelajari dari 52 pekan pertama, sebelum pekan sasaran latih mana pun. Setiap baris latih memakai titik asal "
           "satu sampai empat pekan sebelum sasarannya, persis seperti saat prediksi. Tes otomatis mengubah penjualan setelah titik "
           "asal dan memastikan tidak ada fitur yang ikut berubah.")
    p.finish()


def retail_scores(c, d):
    r, scores, ablation = d["retail"], d["retail_scores"], d["ablation"]
    best, base = find(scores, model=r["best"]), find(scores, model="Rerata 4 pekan")
    p = Sheet(c, 8, "Tugas 2    /    Perbandingan model", "Hasil pada empat pekan November")
    p.wrapped("Perbandingan model peramalan pada validasi November",
              ["Model", "Fitur", "Pengaturan", "Baris latih", "Detik", "WAPE", "MAE", "RMSE", "Bias"],
              [[x["model"], x["features"], x["setting"], fmt(x["train_rows"]) if x["train_rows"] != "0" else "-", fmt(x["train_seconds"], 1),
                fmt(x["wape"], 2)+"%", fmt(x["mae"], 2), fmt(x["rmse"], 1), signed(x["bias"], 1)+"%"] for x in scores],
              [20, 7, 22, 12, 8, 10, 8, 8, 8])
    p.small(f"Baris latih adalah {whole(r['share'])} pasangan per pekan sasaran, diambil acak ulang tiap pekan (seed {r['seed']}). Perangkat: {HARDWARE}. "
            "Bias adalah jumlah selisih ramalan dibagi jumlah aktual. [2, 3]")
    gain = 100*(1-float(best["wape"])/float(base["wape"]))
    formula = find(scores, model="Level x musim x promo")
    p.para(f"{r['best']} menurunkan WAPE dari {fmt(base['wape'], 2)}% menjadi {fmt(best['wape'], 2)}%, atau {fmt(gain, 0)}% lebih kecil dari rerata empat pekan. "
           f"Sebagian besar perbaikan datang dari rumus dasar ({fmt(formula['wape'], 2)}%), karena rerata empat pekan tidak mengenal kenaikan November dan promo. "
           "Koreksi yang dipelajari model memberi sisa perbaikannya.")
    rmse = top([x for x in scores if x["model"] in ("Ridge log", "LightGBM")], "rmse", False)
    change = ("RMSE memilih model yang sama." if rmse["model"] == r["best"] else
              f"RMSE akan memilih {rmse['model']} ({fmt(rmse['rmse'], 1)} dibanding {fmt(best['rmse'], 1)}) karena kuadrat galat memberi bobot sangat besar pada beberapa lonjakan.")
    p.para(f"Apakah metrik lain mengubah pilihan? MAE selalu memberi urutan yang sama dengan WAPE karena pembaginya tetap. {change} "
           "WAPE tetap dipakai karena keputusan stok dibuat untuk ribuan produk, bukan untuk beberapa lonjakan.")
    p.head("Menghapus satu kelompok fitur")
    p.table("Perubahan galat setelah satu kelompok fitur dihapus",
            ["Kelompok yang dihapus", "Fitur tersisa", "WAPE", "Perubahan WAPE", "MAE"],
            [[x["removed"].capitalize(), x["features"], fmt(x["wape"], 2)+"%", signed(x["wape_change"])+" poin", fmt(x["mae"], 2)] for x in ablation],
            [30, 16, 16, 22, 16])
    worst = top(ablation, "wape")
    p.para("Model dilatih ulang tanpa kelompok itu, dan komponen yang sama juga dikeluarkan dari nilai dasar. Kelompok "
           f"{worst['removed']} paling penting. Tanpa kelompok itu WAPE naik {fmt(worst['wape_change'], 2)} poin.")
    p.head("Pemilihan pengaturan")
    tune = top(d["retail_tuning"], "wape", False)
    p.para(f"Daun dan jumlah pohon dipilih pada ramalan Oktober, sebelum validasi dibuka. Terpilih {tune['setting']} dan {tune['trees']} pohon "
           f"(WAPE Oktober {fmt(tune['wape'], 2)}%). Jumlah pohon terbaik adalah batas atas yang dicoba, sehingga pohon tambahan mungkin masih memberi sedikit perbaikan.")
    p.head("Hasil tiap pekan")
    weeks = [x for x in d["slices"] if x["group"].startswith("Pekan ")]
    names = list(dict.fromkeys(x["group"] for x in weeks))
    p.table("Galat peramalan per pekan pada November 2024",
            ["Pekan", "Rerata unit", "WAPE "+r["best"], "WAPE rerata 4 pekan", "Bias "+r["best"]],
            [[n[6:], fmt(find(weeks, group=n, model=r["best"])["mean_unit"], 1), fmt(find(weeks, group=n, model=r["best"])["wape"], 1)+"%",
              fmt(find(weeks, group=n, model="Rerata 4 pekan")["wape"], 1)+"%", signed(find(weeks, group=n, model=r["best"])["bias"], 1)+"%"] for n in names],
            [20, 16, 21, 24, 19])
    late = [find(weeks, group=n, model=r["best"]) for n in names]
    p.para(f"Bias terbesar muncul pada pekan {top(late, 'bias', False)['group'][6:]} ({signed(top(late, 'bias', False)['bias'], 1)}%). Kenaikan penjualan akhir November lebih besar daripada pola tahun sebelumnya, sehingga ramalan cenderung terlalu rendah.")
    p.finish()


def retail_errors(c, d):
    r, m, slices = d["retail"], d["miss"], d["slices"]
    p = Sheet(c, 9, "Tugas 2    /    Analisis kesalahan", "Produk lambat, promo dan satu kesalahan besar")
    p.para(f"Produk lambat adalah pasangan produk dan cabang dengan rerata paling banyak lima unit per pekan pada 52 pekan terakhir data latih. Ada {fmt(m['slow_pairs'])} "
           "pasangan. Batas ini ditetapkan tanpa melihat validasi. Baris promo memiliki diskon atau pajangan.")
    groups = ["Lambat", "Tidak lambat", "Promo", "Tanpa promo", "Lambat dan promo"]
    p.table("Galat menurut kecepatan penjualan dan status promosi",
            ["Kelompok", "Baris", "Rerata unit", "WAPE "+r["best"], "MAE", "Bias", "WAPE rerata 4 pekan"],
            [[g, fmt(x["rows"]), fmt(x["mean_unit"], 1), fmt(x["wape"], 1)+"%", fmt(x["mae"], 2), signed(x["bias"], 1)+"%",
              fmt(find(slices, group=g, model="Rerata 4 pekan")["wape"], 1)+"%"] for g in groups for x in [find(slices, group=g, model=r["best"])]],
            [20, 12, 13, 18, 9, 11, 22])
    slow, fast, promo = (find(slices, group=g, model=r["best"]) for g in ("Lambat", "Tidak lambat", "Promo"))
    p.para(f"WAPE produk lambat {fmt(float(slow['wape'])/float(fast['wape']), 1)} kali produk lain, padahal kesalahan rata-ratanya hanya {fmt(slow['mae'], 2)} unit. Pada penjualan satu atau dua unit, "
           f"selisih satu unit sudah besar secara persentase. Ramalan promo memiliki bias {signed(promo['bias'], 1)}%.")
    p.head("Satu kesalahan terbesar")
    promo_text = f"diskon {fmt(m['discount'])}%, {'dengan' if m['display'] else 'tanpa'} pajangan, {'ada' if m['event'] else 'tanpa'} acara cabang"
    p.para(f"{m['product']} di {m['branch']}, pekan {m['week']} ({promo_text}). Terjual {fmt(m['actual'])} unit, diramal {fmt(m['forecast'])}. "
           f"Delapan pekan sebelumnya terjual {', '.join(fmt(v) for v in m['recent'])} unit.")
    p.para(f"Kesalahan itu hanya {fmt(100*m['share_of_error'], 2)}% dari seluruh galat absolut. Tanpa baris tersebut WAPE menjadi {fmt(m['wape_without'], 2)}% dan RMSE menjadi {fmt(m['rmse_without'], 1)} "
           f"(semula {fmt(find(d['retail_scores'], model=r['best'])['rmse'], 1)}). WAPE hampir tidak berubah, padahal bagi cabang itu kesalahannya nyata. Inilah yang dapat luput dari metrik utama. "
           f"Satu persen baris dengan galat terbesar menyumbang {one(m['top1pct_share'])} galat.")
    p.head("Ramalan Desember dan risikonya")
    totals = r["test_week_totals"]
    p.table("Total ramalan penjualan per pekan pada Desember 2024",
            ["Pekan", "2 Desember", "9 Desember", "16 Desember", "23 Desember"], [["Total ramalan (unit)", *[fmt(v) for v in totals]]], [28, 18, 18, 18, 18])
    p.para("Model dilatih ulang sampai pekan 25 November dengan pengaturan yang sama. Penjualan tahun-tahun sebelumnya tinggi pada pekan ISO 47-51 dan turun pada pekan 52. "
           "Pekan 23 Desember 2024 adalah pekan 52, sehingga model meramal penurunan. Bila lonjakan mengikuti tanggal Natal dan bukan nomor pekan, "
           "ramalan pekan terakhir akan terlalu rendah. Dua tahun riwayat tidak cukup untuk memastikan salah satunya.")
    p.head("Latihan opsional: stok")
    p.table("Perbandingan kebijakan pemesanan stok",
            ["Kebijakan", "Dipesan", "Biaya rerata", "Sisa unit", "Permintaan tak terpenuhi"],
            [[x["policy"], fmt(x["ordered_units"]), rupiah(x["cost_mean"]), fmt(x["leftover"]), fmt(x["unmet"])] for x in d["restock"]],
            [30, 15, 18, 14, 23])
    p.small("Satu pesanan karton penuh per pasangan, dikurangi stok awal. Biaya simpan Rp1.000 dan biaya kehabisan Rp4.000 per unit. Permintaan disimulasikan dari "
            "rasio galat validasi. stok.csv hanya dipakai setelah ramalan selesai.")
    p.finish()


def segment_data(c, d):
    s, profiles, checks = d["segment"], d["profiles"], d["checks"]
    p = Sheet(c, 10, "Tugas 3    /    Data dan fitur", "Dari 25 juta baris menjadi satu baris per pelanggan")
    p.para("Penggabungan dimulai dari daftar pelanggan. Pesanan, sesi aplikasi dan ulasan diringkas terpisah per pelanggan, lalu digabung dengan left join. "
           "Dengan urutan ini satu pesanan tidak terhitung ganda karena pelanggan memiliki banyak sesi. [1]")
    names = dict(orders="Pesanan", paid_rp="Pembayaran (Rp)", sessions="Sesi", reviews="Ulasan")
    p.table("Rekonsiliasi data sebelum dan sesudah penggabungan",
            ["Hari", "Ukuran", "Sumber", "Setelah join", "Selisih", "Pelanggan berbeda"],
            [[x["period"], names[x["metric"]], fmt(x["raw"]), fmt(x["joined"]), x["difference"], x["mismatched_customers"]]
             for x in checks if x["period"] in ("540", "630") and x["metric"] in names], [8, 22, 23, 23, 10, 18], left=(0, 1))
    e, l = profiles
    p.head("Pelanggan baru dan tanpa aktivitas")
    p.para(f"Dari 500.000 pelanggan, {fmt(l['no_orders'])} belum pernah memesan dan {fmt(l['inactive'])} tidak memiliki aktivitas apa pun. Semuanya dipertahankan. Jumlah pesanan dan belanja mereka nol, "
           f"dan recency diisi batas hari ditambah satu. {fmt(l['new_accounts'])} akun berumur paling lama 30 hari. Laju dihitung per hari teramati agar akun baru tidak tampak pasif.")
    p.para("Porsi seperti porsi voucher tidak stabil bila pesanannya sedikit. Nilainya ditarik ke rerata populasi dengan bobot setara lima pesanan. Pelanggan dengan satu pesanan bervoucher "
           "tidak langsung dianggap pemburu voucher.")
    p.head("Tiga set fitur")
    p.wrapped("Kelompok fitur untuk segmentasi pelanggan",
              ["Set", "Fitur", "Isi"], [
        ["RFM", 3, "Hari sejak pesanan terakhir, jumlah pesanan, total belanja."],
        ["Lengkap", d["full_inputs"], "Seluruh agregat intensitas, tren, diskon, aplikasi dan ulasan setelah fitur kembar dibuang."],
        ["Kebiasaan", len(d["habit_names"]), "Tujuh fitur aktivitas dan 16 fitur kebiasaan dari empat sumber. Pesanan: kategori favorit, jam, harga, unit, voucher, COD. Aplikasi: keranjang, wishlist, berbagi, lama sesi. Ulasan: bintang dan frekuensi. Daftar pelanggan: umur akun."]],
        [13, 8, 79])
    p.para("Fitur dengan ekor panjang diberi log(1+x), dibatasi pada persentil 0,5 dan 99,5, lalu dibagi simpangan baku. Pada set Kebiasaan, kelompok aktivitas dan "
           "kelompok kebiasaan diberi total bobot yang sama. Tanpa bobot ini 16 fitur kebiasaan akan mendominasi jarak.")
    p.head("Reduksi dimensi")
    q = {(x["feature_set"], x["method"]): x for x in d["quality"] if x["cutoff"] == "540"}
    p.para(f"PCA mempertahankan sedikitnya 90% varians ({q['full', 'pca']['dimensions']} komponen pada set Lengkap). UMAP memakai {q['full', 'umap']['dimensions']} dimensi dan dilatih pada 12.000 pelanggan acak. "
           f"PCA mempertahankan {one(q['full', 'pca']['overlap_15'])} dari 15 tetangga terdekat, UMAP {one(q['full', 'umap']['overlap_15'])}. UMAP memerlukan {fmt(q['full', 'umap']['seconds'], 0)} detik, PCA {fmt(q['full', 'pca']['seconds'], 0)} detik. [4]")
    p.finish()


def segment_metric(c, d):
    s, runs = d["segment"], d["experiments"]
    p = Sheet(c, 11, "Tugas 3    /    Metrik dan perbandingan", "Segmen dinilai dari perilaku 90 hari berikutnya")
    p.head("Metrik utama: R² masa depan gabungan")
    p.para("Konfigurasi dipilih dari segmen hari 1-450 dan perilaku hari 451-540. Hari 541-630 baru dibuka setelah pilihan dikunci (lihat bagian validasi waktu). R² dihitung untuk dua kelompok hasil, lalu dirata-ratakan. "
           "(1) Belanja: log(1+x) jumlah pesanan, pembayaran dan hari belanja untuk semua pelanggan. "
           f"(2) Kebiasaan: porsi voucher, harga, jam belanja dan porsi kategori favorit untuk {fmt(s['selection']['habit_customers'])} pelanggan dengan minimal tiga pesanan.")
    p.para("Ramalan tiap pelanggan adalah rerata segmennya. Rerata dipelajari pada separuh pelanggan dan diuji pada separuh lain, lalu ditukar.")
    p.para("Alasan. Tawaran yang sama hanya masuk akal bila anggota segmen akan berperilaku mirip. Belanja menentukan siapa yang layak dihubungi, kebiasaan menentukan isi pesannya. ")
    p.head("Hasil terbaik tiap representasi dan algoritme")
    table = []
    for key in dict.fromkeys((x["feature_set"], x["method"], x["dimensions"]) for x in runs):
        for algorithm in ("KMeans", "GMM", "Ward"):
            part = [x for x in runs if (x["feature_set"], x["method"], x["algorithm"]) == (*key[:2], algorithm) and x["k"] in ("4", "8", "12")]
            x = top(part, "score")
            table.append([key[0], key[1], key[2], algorithm, *[fmt(find(part, k=k)["score"], 3) for k in ("4", "8", "12")], fmt(x["r2_spending"], 3), fmt(x["r2_habits"], 3), fmt(x["silhouette"], 2), fmt(x["seconds"], 1)])
    p.table("Perbandingan fitur, representasi, dan algoritme pengelompokan",
            ["Fitur", "Ruang", "Dim.", "Algoritme", "k=4", "k=8", "k=12", "Belanja", "Kebiasaan", "Silh.", "Detik"], table,
            [12, 11, 7, 12, 8, 8, 8, 10, 12, 8, 8], left=(0, 1, 3))
    p.small(f"Dinilai pada {fmt(s['sample'])} dari {fmt(s['selection']['customers'])} pelanggan hari 450, acak dan sama untuk semua. GMM dilatih pada 20.000 dan Ward pada 6.000 di antaranya. Belanja, kebiasaan, silhouette dan detik berasal dari k terbaik pada baris itu. "
            f"Perangkat: {HARDWARE}. [3, 4]")
    rfm = top([x for x in runs if x["feature_set"] == "RFM"], "score")
    best = find(runs, feature_set=s["feature_set"], method=s["method"], algorithm=s["algorithm"], k=str(s["k"]))
    sil = top([x for x in runs if x["silhouette"]], "silhouette")
    pca, scaled, flat = (find(runs, feature_set="Kebiasaan", method=m, algorithm="KMeans", k="12") for m in ("PCA", "Berskala", "UMAP"))
    word = "sedikit lebih baik" if float(rfm["r2_spending"]) > float(best["r2_spending"]) else "hampir sama baiknya"
    p.para(f"RFM {word} untuk belanja ({fmt(rfm['r2_spending'], 3)} pada k={rfm['k']}), tetapi hanya menjelaskan {one(rfm['r2_habits'])} kebiasaan mendatang. Set Kebiasaan pada k={s['k']} mencapai {fmt(best['r2_spending'], 3)} dan {one(best['r2_habits'])}. "
           f"Pada set ini PCA dan fitur berskala hampir setara (KMeans k=12: {fmt(pca['score'], 3)} dan {fmt(scaled['score'], 3)}). UMAP lebih rendah ({fmt(flat['score'], 3)}) karena jarak antar kelompok jauh tidak terjaga.")
    p.para(f"Metrik lain akan mengubah pilihan. Silhouette tertinggi ({fmt(sil['silhouette'], 2)}) dimiliki {sil['feature_set']} {sil['method']} dengan {sil['algorithm']} k={sil['k']}, yang skor masa depannya hanya {fmt(sil['score'], 3)}. Silhouette mengukur bentuk ruang fitur, bukan perilaku berikutnya.")
    p.finish()


def segment_count(c, d):
    s, counts = d["segment"], d["counts"]
    p = Sheet(c, 12, "Tugas 3    /    Jumlah segmen dan stabilitas", f"Mengapa {s['k']} segmen")
    p.para(f"Resep terbaik ({s['feature_set']}, {s['method']}, {s['algorithm']}) diulang untuk k = {counts[0]['k']} sampai {counts[-1]['k']}. Untuk tiap k, delapan model dilatih pada delapan subsampel acak yang masing-masing berisi separuh pelanggan. Setiap model lalu memberi label pada semua {fmt(s['selection']['customers'])} pelanggan hari 450, "
           "sehingga ada 28 pasangan hasil yang dapat dibandingkan. Nomor segmen tidak berpengaruh.")
    p.table("Kinerja dan stabilitas menurut jumlah segmen",
            ["k", "R² masa depan", "Belanja", "Kebiasaan", "Silhouette", "Segmen terkecil", "ARI rerata", "ARI terendah", "Tetap bersama"],
            [[x["k"], fmt(x["score"], 3), fmt(x["r2_spending"], 3), fmt(x["r2_habits"], 3), fmt(x["silhouette"], 3), one(x["smallest"]), fmt(x["ari"], 3), fmt(x["ari_min"], 3), one(x["together"])] for x in counts],
            [5, 13, 9, 11, 11, 15, 11, 13, 14])
    p.head("Stabilitas menurut jumlah segmen")
    p.lines("Stabilitas segmen dan R² menurut jumlah kelompok", [x["k"] for x in counts], [("ARI rerata", [float(x["ari"]) for x in counts]), ("ARI terendah", [float(x["ari_min"]) for x in counts]),
                                       ("R² masa depan", [float(x["score"]) for x in counts])], 100, 0, 1, (0, .2, .4, .6, .8, 1), lambda v: fmt(v, 1), "Jumlah segmen")
    p.head("Aturan pemilihan")
    failed = [x["k"] for x in counts if float(x["ari_min"]) < d["min_stability"]]
    higher = [x for x in counts if int(x["k"]) > s["k"]]
    p.para(f"Pilih R² masa depan tertinggi di antara k yang ARI terendahnya minimal {fmt(d['min_stability'], 2)} dan segmen terkecilnya minimal 2% pelanggan. Batas atas {counts[-1]['k']} menjaga jumlah kampanye. Hasilnya k = {s['k']}. "
           + (f"k = {' dan '.join(filter(None, [', '.join(failed[:-1]), failed[-1]]))} gugur karena pembagiannya berganti antar subsampel." if failed else "")
           + (f" k = {higher[-1]['k']} memberi R² {fmt(higher[-1]['score'], 3)}, tetapi ARI terendahnya hanya {fmt(higher[-1]['ari_min'], 3)}." if higher else ""))
    p.para("Riwayat. Pada versi pertama, resep, fitur dan k dipilih langsung dengan hasil hari 541-630 (12 segmen, R² 0,257). Setelah ditinjau Habibie, pemilihan diulang seluruhnya dengan data sampai hari 540. Batas ARI, batas atas k dan daftar fitur "
           "tetap dari versi pertama. Karena itu hari 541-630 bukan data yang sepenuhnya baru bagi kelompok, walau tidak lagi dipakai memilih.")
    p.para(f"Pilihan yang terkunci diulang pada {fmt(477031)} pelanggan hari 540. ARI rerata {fmt(s['ari'], 3)}, terendah {fmt(s['ari_min'], 3)}, dan dua pelanggan dalam satu segmen tetap bersama pada {one(s['together'])} kasus. ARI 1 berarti identik, 0 setara acak.")
    p.head("Bagaimana setiap pelanggan mendapat segmen")
    p.para(f"Model akhir dimulai dari pusat ulangan dengan galat terkecil, lalu dilatih pada semua pelanggan ({fmt(s['fit_seconds'], 1)} detik). Setiap pelanggan masuk ke segmen dengan pusat terdekat. Tidak ada label -1. "
           "Pelanggan tanpa pesanan ikut proses yang sama dan hampir semuanya berkumpul dalam satu segmen.")
    p.finish()


def segment_time(c, d):
    s, future, moves = d["segment"], d["future"], d["moves"]
    named = {x["cluster"]: x for x in d["segments"]}
    p = Sheet(c, 13, "Tugas 3    /    Validasi waktu", "Apakah segmen hari 540 berguna 90 hari kemudian?")
    a, b = s["score"], s["rfm"]
    p.table("Perbandingan hasil segmentasi dengan model RFM",
            ["Semua 477.031 pelanggan", "Gabungan", "Belanja", "Kebiasaan", "Pesanan", "Pembayaran", "Hari belanja"],
            [["Segmen terpilih", *[fmt(a[k], 3) for k in ("score", "r2_spending", "r2_habits", "r2_orders", "r2_paid_rp", "r2_order_days")]],
             [f"RFM, KMeans k={s['k']}", *[fmt(b[k], 3) for k in ("score", "r2_spending", "r2_habits", "r2_orders", "r2_paid_rp", "r2_order_days")]]],
            [30, 12, 11, 12, 11, 13, 14])
    p.head("Hasil hari 541-630 menurut segmen yang dibentuk pada hari 540")
    order = sorted(future, key=lambda x: -float(x["paid"]))
    p.table("Perilaku pelanggan pada hari 541–630 menurut segmen",
            ["Segmen", "Pelanggan", "Pesanan", "Belanja", "Hari belanja", "Masih memesan", "Tetap di segmen"],
            [[named[x["cluster"]]["name"], fmt(x["customers"]), fmt(x["orders"], 2), rupiah(x["paid"]), fmt(x["days"], 2), one(x["active"]), whole(find(moves, cluster=x["cluster"])["frozen_same"])] for x in order],
            [25, 13, 11, 16, 14, 16, 17])
    first, last = order[0], order[-1]
    p.small("Pesanan, belanja dan hari belanja adalah rerata per pelanggan selama 90 hari, termasuk yang tidak memesan. Tetap di segmen memakai model yang dibekukan.")
    p.para(f"{named[first['cluster']]['name']} membelanjakan {fmt(float(first['paid'])/float(last['paid']), 1)} kali lipat segmen {named[last['cluster']]['name'].lower()} pada 90 hari berikutnya. "
           f"Skor gabungan {fmt(a['score'], 3)} dekat dengan skor saat pemilihan ({fmt(s['selection']['score'], 3)} pada hari 451-540), sehingga tidak ada tanda pilihan terlalu menyesuaikan diri dengan periode pemilihan.")
    p.head("Membangun ulang pada hari 630")
    drift, loose = s["drift"], top(moves, "frozen_same", False)
    p.para(f"Untuk mengukur perpindahan, seluruh model hari 540 dibekukan: rerata penghalusan, batas ekor, skala, sumbu PCA dan pusat. Di antara pelanggan lama, {whole(drift['frozen_same'])} tetap berada di segmen yang sama pada hari 630 (ARI {fmt(drift['frozen_ari'], 2)}). "
           f"Aturannya tidak berubah, jadi {whole(1-drift['frozen_same'])} lainnya berpindah karena data mereka berubah. Paling jarang bertahan adalah {named[loose['cluster']]['name'].lower()} ({whole(loose['frozen_same'])}).")
    p.para(f"Untuk cluster.csv, semua 500.000 pelanggan dikelompokkan ulang dari hari 1-630 dengan pusat hari 540 sebagai titik awal agar arti segmen tetap sama. Hasilnya sama dengan model beku pada {whole(drift['agree'])} pelanggan. Dengan model ini {whole(drift['same'])} pelanggan lama tetap di segmennya.")
    t = s["trend"]
    p.para(f"Fitur tren pesanan tidak dipakai demi kestabilan, bukan demi skor. Pada data sampai hari 540, R² hampir sama tanpa tren ({fmt(t['without']['score'], 3)}) dan dengan tren ({fmt(t['with']['score'], 3)}). Namun, pelanggan yang tetap di segmennya dari hari 450 ke 540 turun dari {whole(t['without']['same'])} menjadi {whole(t['with']['same'])}. "
           "Pada pelanggan yang jarang memesan, tren 90 hari lebih banyak berisi kebetulan.")
    p.head("Yang dapat luput dari metrik ini")
    pairs = [(abs(float(x["orders"])-float(y["orders"])), x, y) for i, x in enumerate(future) for y in future[i+1:]
             if named[x["cluster"]]["action"] != named[y["cluster"]]["action"]]
    _, x, y = min(pairs, key=lambda t: t[0])
    nx, ny = named[x["cluster"]], named[y["cluster"]]
    p.para(f"R² mengukur kemiripan perilaku, bukan tanggapan terhadap tawaran. {nx['name']} dan {ny['name'].lower()} memesan hampir sama banyak ({fmt(x['orders'], 2)} dan {fmt(y['orders'], 2)}), tetapi tindakannya berbeda "
           f"({nx['action'].lower()} dan {ny['action'].lower()}). Data ini tidak memuat pelanggan yang diberi tawaran secara acak, sehingga manfaat tindakan harus diuji.")
    p.finish()


def segment_actions(c, d):
    s, named = d["segment"], d["segments"]
    prof = {x["cluster"]: x for x in d["profile"]}
    everyone = prof["-1"]
    p = Sheet(c, 14, "Tugas 3    /    Profil dan tindakan", f"{s['k']} segmen dari 500.000 pelanggan")
    rows = []
    for x in named:
        texts = []
        for key in (x["first"], x["second"]):
            name, show = MEASURES[key]
            texts.append(f"{name} {show(prof[x['cluster']][key])} ({show(everyone[key])})")
        rows.append([x["cluster"], x["name"], f"{fmt(x['customers'])} ({one(float(x['customers'])/500000)})", "; ".join(texts), f"{x['action']}: {x['detail'][0].lower()}{x['detail'][1:]}", fmt(100*float(x["detectable"]), 1)])
    p.wrapped("Profil pelanggan dan usulan tindakan untuk setiap segmen",
              ["No", "Segmen", "Pelanggan", "Pembeda (populasi)", "Tindakan yang diuji", "Beda"], rows, [5, 15, 13, 30, 32, 7])
    p.small("Angka dalam kurung adalah nilai populasi. Porsi memakai rerata, ukuran lain median. Porsi kategori favorit sudah ditarik ke rerata. "
            "Beda adalah selisih porsi pelanggan aktif (poin persen) yang dapat dideteksi.")
    p.head("Dua segmen yang serupa menurut RFM")
    a, b = (str(v) for v in s["twins"])
    name = {x["cluster"]: x["name"] for x in named}
    keys = ["recency", "orders_30d", "spend_30d", "night_share", "voucher_share", "avg_units", "cart_view_ratio"]
    p.table("Perbandingan dua segmen dengan karakteristik RFM yang serupa",
            ["Segmen", *["Recency", "Pesanan/30h", "Belanja/30h", "Malam", "Voucher", "Unit", "Keranjang"]],
            [[name[i], *[MEASURES[k][1](prof[i][k]) for k in keys]] for i in (a, b)], [22, 10, 13, 15, 9, 10, 8, 12])
    p.head("Rancangan uji")
    p.para("Di tiap segmen, acak pelanggan menjadi dua bagian sama besar. Satu bagian menerima tindakan, bagian lain tidak. Setelah 90 hari, bandingkan porsi yang memesan dan belanja bersih setelah diskon. "
           "Lanjutkan hanya bila selang 95% belanja bersih berada di atas nol. Untuk segmen yang tidak dihubungi, perlakuannya dibalik: sebagian kecil tetap dikirimi pesan untuk memastikan penghentian tidak merugikan. Kolom Beda mengasumsikan dua bagian sama besar, alfa 5% dan daya 80%.")
    p.finish()


def closing(c, d):
    v = d["versions"]
    p = Sheet(c, 15, "Lampiran", "Reproduksi, penggunaan AI dan rujukan")
    p.head("Menjalankan ulang")
    p.note("python -B code/run_kelompok.py")
    p.para(f"Letakkan tiga ZIP dosen di ../datasets dan pasang code/requirements.txt pada Python {v['python']}. Perintah ini menjalankan tes, membuat fitur, melatih semua model, memeriksa tiga CSV terhadap template, lalu membuat tabel dan laporan ini. "
           f"Seed utama 42. Perangkat acuan: {HARDWARE}. LightGBM {v['lightgbm']}, scikit-learn {v['sklearn']}, Polars {v['polars']}, NumPy {v['numpy']}, umap-learn {v['umap']}. Perangkat lain dapat memberi selisih kecil karena urutan operasi pecahan. Menit di bawah adalah waktu jam dinding, termasuk saat laptop dipakai atau standby.")
    if d["timing"]:
        p.table("Waktu pemrosesan dan penggunaan memori",
                ["Tahap", "Menit", "Puncak RAM"], [[x["name"], fmt(x["seconds"]/60, 1), (fmt(x["peak_gb"], 1)+" GB") if x.get("peak_gb") else "-"] for x in d["timing"]], [50, 25, 25])
    p.head("Keterbatasan yang tersisa")
    p.para("Validasi Tugas 1 dan 2 dipakai untuk memilih model, sehingga skornya sedikit optimistis. Hari 541-630 pada Tugas 3 pernah terlihat saat pengembangan versi pertama. Selisih antar model fraud terbaik kecil. Ramalan Desember bergantung pada dua tahun riwayat. "
           "Tindakan segmen adalah usulan yang belum diuji pada pelanggan.")
    p.head("Penggunaan AI")
    p.para("OpenAI Codex membantu Habibie menyusun kode, pengujian, dokumentasi dan draf bagiannya. Claude Code (Anthropic) membantu Azmi memeriksa PR bagian Habibie, menulis kode pemodelan, menjalankan eksperimen dan menyusun draf laporan ini. "
           "Pemeriksaannya meliputi tes batas waktu, pencocokan regresi logistik dengan scikit-learn, pencocokan ID dengan template dosen, dan pembuatan ulang hasil dari environment bersih. Rinciannya ada di kontribusi.md.")
    p.head("Rujukan")
    for t in ("[1] Tim pengampu Machine Learning (2026). Soal UAS dan paket Fraud, Ritel, Segmentasi, termasuk fitur.csv, KAMUS.md, TUGAS.md dan notebook awal.",
              "[2] Ke, G. dkk. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30. Kontribusi fitur memakai Booster.predict(pred_contrib=True).",
              "[3] Pedregosa, F. dkk. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830. KMeans, GaussianMixture, AgglomerativeClustering, PCA, adjusted_rand_score, silhouette_score dan average_precision_score.",
              "[4] McInnes, L., Healy, J. dan Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426.",
              "[5] King, G. dan Zeng, L. (2001). Logistic Regression in Rare Events Data. Political Analysis 9(2), 137-163. Dasar koreksi bobot untuk sampel transaksi sah.",
              "[6] Hyndman, R. dan Koehler, A. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4), 679-688. Masalah MAPE pada nilai nol."):
        p.para(t)
    p.finish()


def load(habibie, out):
    fraud, retail, segment = out/"fraud", out/"retail", out/"segment"
    for folder in (fraud, retail, segment, habibie/"segment", habibie/"comparison", habibie/"representations"):
        if not read(folder/"status.json")["passed"]:
            raise ValueError(f"Hasil belum lulus di {folder}")
    from segment_habits import NAMES
    from segment_models import MIN_STABILITY
    runtime = read(habibie/"representations/runtime.json")
    timing = read(out/"timing.json") if (out/"timing.json").exists() else []
    return dict(
        fraud=read(fraud/"status.json"), scores=csvrows(fraud/"scores.csv"), quota=csvrows(fraud/"quota.csv"),
        daily=csvrows(fraud/"daily.csv"), gaps=csvrows(fraud/"gaps.csv"), examples=csvrows(fraud/"examples.csv"),
        calibration=csvrows(fraud/"calibration.csv"), fraud_tuning=csvrows(fraud/"tuning.csv"),
        early=csvrows(habibie/"comparison/scores.csv"), rates=csvrows(habibie/"audit_fraud/ringkasan.csv"),
        missing=csvrows(habibie/"audit_fraud/minus_satu.csv"), history=read(habibie/"features_fraud/status.json")["checks"],
        retail=read(retail/"status.json"), retail_scores=csvrows(retail/"scores.csv"), ablation=csvrows(retail/"ablation.csv"),
        slices=csvrows(retail/"slices.csv"), miss=read(retail/"miss.json"), restock=csvrows(retail/"restock.csv"),
        retail_tuning=csvrows(retail/"tuning.csv"),
        segment=read(segment/"status.json"), experiments=csvrows(segment/"experiments.csv"), counts=csvrows(segment/"counts.csv"),
        future=csvrows(segment/"future_profile.csv"), moves=csvrows(segment/"moves.csv"), segments=csvrows(segment/"segments.csv"),
        profile=csvrows(segment/"profile_630.csv"), profiles=csvrows(habibie/"segment/profiles.csv"),
        checks=csvrows(habibie/"segment/checks.csv"), quality=csvrows(habibie/"representations/quality.csv"),
        full_inputs=next(r["inputs"] for r in csvrows(habibie/"representations/quality.csv")
                         if (r["cutoff"], r["feature_set"]) == ("540", "full")),
        habit_names=NAMES, min_stability=MIN_STABILITY, timing=timing,
        versions={**runtime, "lightgbm": read(fraud/"status.json")["lightgbm"]})


PAGES = (opening, fraud_data, fraud_metric, fraud_scores, fraud_queue, fraud_errors, retail_method, retail_scores,
         retail_errors, segment_data, segment_metric, segment_count, segment_time, segment_actions, closing)


def build(habibie, out, only=None):
    data = load(habibie, out)
    path = out/"laporan.pdf"
    rl_config.useA85 = 0    # Aliran biner agar Git di Windows tidak mengubah akhir baris PDF.
    register_fonts()
    c = Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1,
               initialFontName=REG, initialFontSize=SIZE, initialLeading=LEADING)
    c.setAuthor("Muhammad Habibie Rabbani, Azmi Aziz syah Putra")
    c.setTitle("Fraud, permintaan toko dan segmen pelanggan | UAS Machine Learning Kelompok 11")
    report = []
    for section in PAGES:
        section(report, data)
    total = render(c, report)
    c.save()
    pages = PdfReader(path).pages
    if len(pages) != total or any(len(page.extract_text()) < 160 for page in pages):
        raise ValueError("PDF tidak lengkap")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--habibie", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    build(a.habibie.resolve(), a.out.resolve())
