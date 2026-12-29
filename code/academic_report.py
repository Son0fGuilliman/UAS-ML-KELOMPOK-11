"""Laporan kontribusi Habibie. Seluruh tabel hasil dibaca dari keluaran pipeline."""
import argparse
import csv
import json
from pathlib import Path

from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

W, H = A4
M, B = 44, W-88
INK, BLUE, TEAL = "#142C40", "#284964", "#006C63"
MUTED, PAPER, RULE, AMBER = "#435F71", "#F1F6F7", "#CEDDE0", "#A24C19"
SANS, BOLD, SERIF = "Helvetica", "Helvetica-Bold", "Times-Bold"


def fmt(n, d=0):
    return f"{float(n):,.{d}f}".translate(str.maketrans(".,", ",."))


def pct(n):
    return fmt(float(n)*100, 2)+"%"


def csvrows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Page:
    def __init__(self, c, index, section, title):
        self.c = c
        self.i = index
        self.text(M, 38, "TELKOM UNIVERSITY    /    MACHINE LEARNING", 9, BOLD, TEAL)
        self.text(W-M, 38, "KELOMPOK 11    /    UAS", 9, BOLD, BLUE, True)
        self.rule(51)
        self.text(M, 82, section.upper(), 10, BOLD, AMBER)
        if stringWidth(title, SERIF, 25) > B:
            raise ValueError(title)
        self.text(M, 114, title, 25, SERIF)
        self.y = 137
        c.bookmarkPage("s"+str(index))
        c.addOutlineEntry(title, "s"+str(index))
        self.rule(786)
        self.text(M, 806, "DRAF AKADEMIK    /    BAGIAN HABIBIE    /    TUGAS 1 DAN 3", 8, BOLD, MUTED)
        self.text(W-M, 806, f"{index:02}   /   08", 9, BOLD, TEAL, True)

    def text(self, x, y, s, size=11, font=SANS, color=INK, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        (self.c.drawRightString if right else self.c.drawString)(x, H-y, str(s))

    def rule(self, y):
        self.c.setStrokeColor(HexColor(RULE))
        self.c.setLineWidth(.65)
        self.c.line(M, H-y, W-M, H-y)

    def rect(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H-y-height, width, height, stroke=0, fill=1)

    def para(self, s, size=10.8, color=INK):
        for line in simpleSplit(s, SANS, size, B):
            self.text(M, self.y, line, size, SANS, color)
            self.y += size*1.4
        self.y += 8

    def head(self, s):
        self.y += 7
        self.text(M, self.y, s, 13.4, BOLD, TEAL)
        self.y += 20

    def note(self, s):
        lines = simpleSplit(s, SANS, 10.5, B-30)
        h = 18+14*len(lines)
        self.rect(M, self.y-5, B, h, "#E4F3EE")
        self.rect(M, self.y-5, 3, h, TEAL)
        for i, line in enumerate(lines):
            self.text(M+15, self.y+13+14*i, line, 10.5, SANS, INK)
        self.y += h+14

    def table(self, headers, rows, widths, size=9.4, line=21, left=(0,)):
        widths = [B*w/sum(widths) for w in widths]
        self.y -= 4
        for i, row in enumerate([headers, *rows]):
            x = M
            self.rect(x, self.y, B, line, BLUE if not i else PAPER if i%2 else "#FFFFFF")
            for j, (item, w) in enumerate(zip(row, widths, strict=True)):
                font = BOLD if i == 0 or j == 0 else SANS
                col = "#FFFFFF" if not i else INK
                if stringWidth(str(item), font, size) > w-10:
                    raise ValueError(f"Halaman {self.i}, kolom {j} terlalu sempit untuk {item}")
                self.text(x+6 if j in left else x+w-6, self.y+line/2+.34*size,
                          item, size, font, col, j not in left)
                x += w
            self.y += line
        self.rule(self.y)
        self.y += 18

    def finish(self):
        print("Halaman", self.i, "akhir", round(self.y))
        if self.y > 791:
            raise ValueError(f"Halaman {self.i} melewati margin")
        self.c.showPage()


def build(root):
    audit, hist = root/"audit_fraud", root/"features_fraud"
    seg, rep, comp = root/"segment", root/"representations", root/"comparison"
    for folder in (hist, seg, rep, comp):
        if not read(folder/"status.json")["passed"]:
            raise ValueError(f"Hasil belum terverifikasi di {folder}")
    rates = csvrows(audit/"ringkasan.csv")
    missing = csvrows(audit/"minus_satu.csv")
    profiles = csvrows(seg/"profiles.csv")
    result = csvrows(comp/"scores.csv")
    by = {r["model"]: r for r in result}
    best = by[read(comp/"status.json")["best"]]
    settings = read(comp/"settings.json")
    selection = read(comp/"selection.json")
    daily = csvrows(comp/"daily.csv")
    quality = csvrows(rep/"quality.csv")
    s = read(seg/"status.json")
    rt = read(rep/"runtime.json")
    history = read(hist/"status.json")["checks"]
    out = root/"laporan_habibie.pdf"
    # Gunakan stream biner agar Git di Windows tidak mengonversi akhir baris PDF.
    rl_config.useA85 = 0
    c = Canvas(str(out), pagesize=A4, invariant=1, pageCompression=1)
    c.setAuthor("Muhammad Habibie Rabbani")
    c.setTitle("Deteksi fraud dan representasi pelanggan | UAS Machine Learning Kelompok 11")
    p = Page(c, 1, "Ringkasan penelitian", "Deteksi fraud dan representasi pelanggan")
    p.para("Bagaimana riwayat pembayaran memengaruhi prioritas pemeriksaan, dan seberapa baik reduksi dimensi mempertahankan kemiripan perilaku pelanggan?", 13, BLUE)
    p.head("Anggota kelompok")
    p.table(["Nama", "NIM", "Peran dalam dokumen ini"],
            [["Muhammad Habibie Rabbani", "101032300005", "Penyusun analisis dan kode"],
             ["Azmi Aziz syah Putra", "101032300216", "Rekan kelompok"]], [39, 22, 39], left=(0, 1, 2))
    p.head("Abstrak")
    p.para("Penelitian ini menguji empat set fitur dengan LightGBM pada urutan waktu yang sama dan menyiapkan dua representasi perilaku untuk segmentasi. Seluruh data berasal dari paket dosen. Pembayaran diberi skor saat terjadi. Segmen nantinya dibentuk dari riwayat yang tersedia hingga batas pengamatan.")
    p.note(f"Pada validasi 20 hari, {best['model']} menemukan {fmt(best['tp'])} dari {fmt(settings['validation_positives'])} kasus fraud pada kuota 250 pemeriksaan per hari. Recall gabungannya {pct(best['recall'])}.")
    q = next(r for r in quality if r["feature_set"] == "full" and r["method"] == "pca" and r["cutoff"] == "540")
    p.para(f"Untuk segmentasi, {fmt(profiles[0]['customers'])} akun terdaftar hingga hari ke-540 dan {fmt(profiles[1]['customers'])} hingga hari ke-630. Pada hari ke-540, PCA merangkum {q['inputs']} fitur menjadi {q['dimensions']} komponen dan mempertahankan {pct(q['variance'])} varians. Pemeriksaan geometri memberi dasar untuk membandingkan representasi sebelum clustering.")
    p.head("Implikasi untuk tim")
    p.para(f"Dengan kapasitas yang sama, riwayat akun buatan menambah {int(by['B']['tp']) - int(by['A']['tp'])} temuan dibandingkan data dasar. Memperluasnya dengan riwayat bawaan menambah {int(best['tp']) - int(by['B']['tp'])} temuan lagi. Untuk segmentasi, memulai dari daftar akun mempertahankan {fmt(profiles[1]['no_orders'])} pelanggan tanpa pesanan. Sebanyak {fmt(profiles[1]['active_nonbuyers'])} di antaranya masih menggunakan aplikasi sehingga perilaku mereka dapat dibedakan dari akun pasif.")
    p.head("Batas laporan")
    p.para("Draf ini mencakup kontribusi Habibie pada Tugas 1 dan 3. Laporan kelompok masih memerlukan perbandingan classifier kedua, penetapan model akhir, peramalan penjualan Tugas 2, serta clustering, validasi segmen dan rekomendasi tindakan. Tidak ada klaim performa pada data uji tersembunyi.")
    p.para("Panduan baca   /   Fraud hlm. 2-4     /     Segmentasi hlm. 5-7     /     Reproduksi dan rujukan hlm. 8", 9.6, MUTED)
    p.finish()

    p = Page(c, 2, "Tugas 1    /    Audit data", "Perubahan proporsi fraud dan nilai hilang")
    p.para("Pemeriksaan mencakup 20 berkas Parquet dengan 25.000 pembayaran per hari. Data diurutkan menurut hari dan detik. Lima juta event_id unik dipertahankan sebagai kunci. Seluruh ID uji cocok dengan template. Tidak ditemukan null asli maupun kolom konstan. [1]")
    p.table(["Periode", "Hari", "Transaksi", "Fraud", "Proporsi", "Ada sinyal hilang"],
            [[label, f"{r['first_day']}-{r['last_day']}", fmt(r["rows"]), fmt(r["fraud"]) if r["fraud"] else "-",
              fmt(r["fraud_pct"], 6)+"%" if r["fraud"] else "-", fmt(r["affected_pct"], 2)+"%"]
             for label, r in zip(["Latih", "Validasi", "Uji"], rates)], [15, 13, 19, 14, 18, 24])
    delta = float(rates[1]["fraud_pct"])-float(rates[0]["fraud_pct"])
    p.para(f"Proporsi fraud naik {fmt(delta, 6)} poin persentase dari latih ke validasi. Perubahan ini membatasi generalisasi skor ke periode lain. Distribusi kelas validasi dipertahankan. Pengajar menyimpan label uji.")
    p.head("Pembacaan telemetri yang tidak tersedia")
    p.para("Kamus menetapkan 0 sampai 100 sebagai nilai sah dan -1 sebagai pembacaan hilang. Tabel menunjukkan persentase -1 terhadap semua baris pada setiap periode. Median dihitung dari nilai sah hari 1-160.", 10.5)
    def cells(row):
        return [row["column"], fmt(row["train_pct"], 3)+"%", fmt(row["validation_pct"], 3)+"%", fmt(row["train_median"])]
    p.table(["Sinyal", "Latih", "Validasi", "Median"]*2,
            [cells(a)+cells(b) for a, b in zip(missing[:8], missing[8:])],
            [16, 12, 13, 11]*2, 9, 20, (0, 4))
    p.note(f"Menghapus baris dengan satu saja sinyal yang hilang akan membuang {fmt(rates[0]['rows_with_missing_signal'])} transaksi latih. Karena itu semua baris dipertahankan.")
    p.para("Jalur LightGBM mengubah -1 menjadi NaN. Untuk regresi logistik, median latih menggantikan nilai hilang. Keduanya menyertakan indikator biner agar model dapat membedakan nilai asli dan nilai yang hilang. Manfaat indikator belum diuji secara terpisah.")
    p.para("Sumber tabel   /   audit_fraud/ringkasan.csv dan minus_satu.csv. Tanda - berarti label tidak tersedia.", 9, MUTED)
    p.finish()

    p = Page(c, 3, "Tugas 1    /    Metode", "Fitur yang tersedia pada waktu pembayaran")
    p.head("Protokol temporal")
    p.para("Untuk pembayaran pada waktu t, riwayat akun hanya mencakup waktu dalam [t - w, t). Pembayaran pada detik yang sama dikeluarkan bersama transaksi saat ini. Riwayat dapat melintasi periode karena pembayaran sebelumnya telah terjadi. Label terdahulu tidak digunakan. ID, hari dan detik dipisahkan dari prediktor.")
    p.table(["Set", "Fitur", "Konstruksi"], [
        ["A", by["A"]["features"], "80 fitur transaksi dan profil ditambah 16 indikator telemetri."],
        ["B", by["B"]["features"], "A ditambah 13 fitur dari pembayaran terdahulu pada akun yang sama."],
        ["B-kecil", by["B-kecil"]["features"], "Peringkat gain dari kandidat yang lolos penyaringan internal."],
        ["B-besar", by["B-besar"]["features"], "B ditambah 426 fitur riwayat bawaan setelah enam duplikat dibuang."]],
        [14, 10, 76], 9.5, 23, (0, 2))
    p.para("Tiga belas fitur baru mencakup jumlah dan nominal transaksi untuk jendela 1 jam, 24 jam, 7 hari dan 30 hari. Sisanya adalah jeda, rasio nominal terhadap rerata sebelumnya, penanda merchant baru, perangkat baru, dan akun tanpa riwayat.")
    p.para(f"Lima transaksi acak per berkas diperiksa melalui hitungan langsung. Sebanyak {fmt(history['comparisons'])} perbandingan pada 100 transaksi menghasilkan {history['mismatches']} perbedaan di luar toleransi. Enam agregat juga cocok pada {fmt(history['provided_comparisons'])} nilai acuan. Transaksi serentak diuji dengan contoh buatan.")
    p.head("Seleksi hanya pada hari 1-160")
    p.para(f"Sampel acak tanpa pengembalian mengambil 10.000 baris per hari tanpa melihat label. Dari 1,4 juta baris hari 1-140, tidak ada fitur konstan. Pada subsampel 1.000 baris per hari, ambang absolut Pearson 0,98 menyisakan {selection['kept']} kandidat. Untuk menghitung korelasi saja, nilai kosong diganti rerata subsampel.")
    p.table(["Jumlah pohon", "Recall@250", "Precision@250", "AP"],
            [[r["trees"], pct(r["recall"]), pct(r["precision"]), fmt(r["ap"], 5)] for r in csvrows(comp/"internal.csv")],
            [27, 24, 27, 22], 9.5, 20)
    p.para(f"Seluruh 500.000 transaksi hari 141-160 menentukan titik peringkat terbaik pada pohon ke-{selection['best']['trees']}. Sebanyak 75 fitur dipilih menurut total penurunan loss dari percabangan. Lima teratas adalah " + ", ".join(selection["small"][:5]) + ". [3]")
    p.finish()

    p = Page(c, 4, "Tugas 1    /    Validasi hari 161-180", "Hasil pada kuota 250 pemeriksaan per hari")
    p.para("Urutkan probabilitas dari terbesar, lalu event_id terkecil saat seri. Ambil 250 pertama tiap hari. Recall@250 gabungan membagi jumlah fraud terjaring dengan seluruh fraud selama 20 hari. Ini mengutamakan jumlah kasus yang ditemukan pada kapasitas tetap. Precision membagi temuan dengan 5.000 pemeriksaan.")
    p.para("LightGBM memakai 1,6 juta baris latih (10.000 per hari), 160 pohon, 31 daun, laju 0,075, L2 sebesar 2, minimal 100 baris per daun, 63 bin dan fraksi fitur 0,8. Semua model dinilai pada 500.000 baris yang sama. Waktu latih dalam detik pada CPU di hlm. 8. [2]")
    p.table(["Set", "Fitur", "Detik", "TP", "FP", "FN", "Recall", "Precision", "AP"],
            [[r["model"], r["features"], fmt(r["train_seconds"], 1), fmt(r["tp"]), fmt(r["fp"]), fmt(r["fn"]),
              pct(r["recall"]), pct(r["precision"]), fmt(r["ap"], 5)] for r in result],
            [13, 9, 10, 10, 10, 10, 13, 15, 12], 9, 20)
    p.para(f"B menemukan {int(by['B']['tp'])-int(by['A']['tp'])} kasus lebih banyak dari A. B-besar menemukan {int(best['tp'])-int(by['B-kecil']['tp'])} kasus lebih banyak dari B-kecil dengan waktu latih {fmt(float(best['train_seconds'])/float(by['B-kecil']['train_seconds']), 1)} kali lipat. Pada B-besar, {fmt(best['fp'])} transaksi sah ikut diperiksa (FP) dan {fmt(best['fn'])} fraud terlewat (FN). TP adalah fraud yang ditemukan.")
    p.head("Recall harian B-besar")
    days = [r for r in daily if r["model"] == "B-besar"]
    for i, r in enumerate(days):
        x = M + i*B/20
        h = float(r["recall"])*164
        p.rect(x+1, p.y+62-h, B/20-4, h, TEAL)
        p.text(x+3, p.y+57-h, fmt(100*float(r["recall"]), 1), 8, BOLD)
        p.text(x+4, p.y+74, r["day"], 8, SANS, MUTED)
    p.y += 93
    p.para(f"Angka di atas batang menunjukkan persen dan angka di bawah menunjukkan hari. Rerata harian {pct(best['daily_recall'])} memberi bobot sama ke tiap hari. Average precision (AP) merangkum precision berbobot kenaikan recall sepanjang peringkat. Keduanya juga menempatkan B-besar di urutan pertama. [3]", 9.8, MUTED)
    p.head("Dua kasus dekat batas antrean")
    examples = [r for r in csvrows(comp/"examples.csv") if r["feature"] == "session_seconds"]
    a, b = sorted(examples, key=lambda r: int(r["rank"]))
    p.para(f"Hari {a['day']}, transaksi sah urutan {a['rank']} (skor {fmt(a['probability'], 4)}) mengungguli fraud urutan {b['rank']} ({fmt(b['probability'], 4)}). Keduanya memiliki pair_age_days nol. Sesi {fmt(a['value'])} detik menaikkan skor mentah transaksi sah sebesar {fmt(a['contribution'], 3)}, sedangkan sesi {fmt(b['value'])} detik memberi kontribusi {fmt(b['contribution'], 3)} pada fraud. Kontribusi model ini tidak membuktikan sebab akibat.")
    p.note("Recall memperlakukan fraud peringkat 253 sama dengan fraud peringkat terakhir. Metrik ini juga mengabaikan nilai rupiah yang berisiko dan kalibrasi probabilitas.")
    p.finish()

    p = Page(c, 5, "Tugas 3    /    Integritas data", "Penggabungan pada tingkat pelanggan")
    p.para("Mulai dari akun terdaftar hingga batas hari. Saring setiap sumber menurut waktu, lalu ringkas pesanan, sesi aplikasi dan ulasan secara terpisah per pelanggan. Gabungkan setiap ringkasan dengan left join. Langkah ini menjaga agar banyaknya interaksi aplikasi tidak menggandakan nilai pesanan. [1]")
    p.table(["Kelompok", "Hari 540", "Hari 630"],
            [[label, *[fmt(row[key]) for row in profiles]] for key, label in [
                ("unique_customers", "Pelanggan unik"), ("no_orders", "Tanpa pesanan"),
                ("no_sessions", "Tanpa sesi"), ("no_reviews", "Tanpa ulasan"),
                ("inactive", "Tanpa aktivitas"), ("active_nonbuyers", "Aktif tanpa membeli"),
                ("new_accounts", "Teramati hingga 30 hari")]], [48, 26, 26], line=19)
    p.head("Rekonsiliasi terhadap sumber")
    labels = dict(orders="Pesanan", paid_rp="Pembayaran (Rp)", app_events="Interaksi aplikasi",
                  sessions="Sesi", reviews="Ulasan")
    checks = csvrows(seg/"checks.csv")
    p.table(["Hari", "Ukuran", "Sumber", "Agregat", "Setelah join", "Selisih"],
            [[r["period"], labels[r["metric"]], *[fmt(r[k]) for k in ("raw","aggregated","joined","difference")]]
             for r in checks if r["period"] in ("540","630") and r["metric"] in labels
             and (r["period"] == "630" or r["metric"] in ("orders","paid_rp"))],
            [9, 19, 21, 21, 21, 9], 8.8, 19, (0, 1))
    p.para(f"Selisih juga nol per pelanggan. Sebanyak {fmt(s['delayed_reviews'])} ulasan yang baru muncul setelah hari 540 untuk pesanan terdahulu dikeluarkan dari fitur hari 540. Atribut profil yang berpotensi mencerminkan kondisi terakhir tidak digunakan.")
    p.head("Jendela evaluasi hari 541-630")
    p.note(f"Untuk kohor hari 540, berkas evaluasi terpisah mencatat {fmt(s['evaluation']['orders'])} pesanan senilai Rp{fmt(s['evaluation']['paid_rp'])}. Sebanyak {fmt(s['evaluation_zero'])} pelanggan tanpa pesanan lanjutan tetap tercakup. Aktivitas akun yang baru terdaftar sesudah hari 540 dikecualikan dari evaluasi kohor.")
    p.finish()

    p = Page(c, 6, "Tugas 3    /    Representasi", "Dari RFM ke perilaku lintas sumber")
    p.para("Recency adalah selisih batas hari dan hari pesanan terakhir. Frequency menghitung pesanan. Monetary menjumlahkan pembayaran. Untuk akun tanpa pesanan, recency bernilai batas hari ditambah satu, sedangkan frekuensi dan pembayaran nol. Pelanggan baru memiliki masa pengamatan paling lama 30 hari.")
    p.head("Set lengkap dengan 38 kandidat")
    p.para("Fitur pesanan mencakup jeda, pola diskon dan tren. Sesi dan hari aktif menggambarkan penggunaan aplikasi. Jumlah serta nilai rating merangkum ulasan. Empat indikator membedakan ketiadaan pesanan, sesi, ulasan dan akun baru. Kamus fitur mencatat sumber dan isian setiap kolom.")
    p.para("Laju bulanan membagi jumlah aktivitas dengan hari pengamatan inklusif lalu mengalikan 30. Tren membagi selisih dua jendela 90 hari dengan jumlah keduanya. Tren nol jika jumlah nol atau riwayat kurang dari 180 hari. Penanda short_history membedakan jendela yang belum lengkap. Jeda dan rating yang tak teramati memakai median.")
    p.head("Prapemrosesan per batas waktu")
    p.para("Batasi nilai tertentu pada persentil 99,5 dan terapkan log(1+x) untuk menekan pengaruh ekor kanan. Pusatkan fitur dan bagi dengan simpangan baku populasi. Buang fitur konstan serta fitur dengan korelasi absolut minimal 0,98 terhadap fitur yang dipertahankan. max_bill tersisih pada kedua periode dan spend_30d juga tersisih pada hari 630. [3]")
    p.table(["Hari", "Set", "Pelanggan", "Berskala", "PCA", "Varians", "UMAP", "Fit UMAP"],
            [[a["cutoff"], "RFM" if a["feature_set"]=="rfm" else "Lengkap", fmt(a["rows"]), a["inputs"],
              a["dimensions"], pct(a["variance"]), b["dimensions"], fmt(b["train_rows"])]
             for a,b in zip(quality[::2], quality[1::2])], [9, 14, 16, 13, 9, 13, 11, 15], 9, 21, (0, 1))
    p.para("PCA menggunakan semua pelanggan. Set lengkap memakai jumlah minimum komponen untuk mempertahankan sedikitnya 90% varians. RFM memakai dua komponen untuk visualisasi.")
    p.para("UMAP memakai 12.000 ID acak tanpa pengembalian per periode. Vektor identik diwakili sekali. Jarak Euclidean, 20 tetangga, min_dist 0,1 dan 90 epoch ditetapkan sebelum pengujian. Vektor unik ditransformasi dalam batch 25.000 dan dikembalikan ke seluruh ID. [4]")
    p.note("Dua periode, dua set dan tiga representasi menghasilkan 12 matriks. Parameter dipelajari ulang per periode sehingga sumbu PCA dan koordinat UMAP tidak dapat dipertukarkan.")
    p.finish()

    p = Page(c, 7, "Tugas 3    /    Diagnostik reduksi dimensi", "Seberapa banyak tetangga yang bertahan?")
    p.para("Untuk tiap periode, ambil 2.000 ID acak di luar sampel pelatihan UMAP. Gunakan ID yang sama antarset. PCA dan standardisasi telah melihat semua pelanggan pada periode itu. Nilai di bawah mengukur bentuk ruang fitur. Validasi perilaku mendatang memerlukan segmen yang sudah terbentuk.")
    p.head("Kriteria utama untuk reduksi dimensi")
    p.para("Untuk tiap pelanggan, hitung banyaknya anggota yang sama dalam dua daftar 15 tetangga terdekat sebelum dan setelah reduksi. Bagi dengan 15 lalu ratakan. Irisan tinggi berguna bila pelanggan dengan perilaku serupa perlu menerima tawaran serupa. Profil identik dapat menimbulkan seri.")
    p.table(["Hari", "Set", "Metode", "Dim.", "Irisan", "Trust@15", "Spearman", "Detik"],
            [[r["cutoff"], "RFM" if r["feature_set"]=="rfm" else "Lengkap", r["method"].upper(), r["dimensions"],
              pct(r["overlap_15"]), fmt(r["trustworthiness_15"], 4), fmt(r["spearman"], 4), fmt(r["seconds"], 2)]
             for r in quality], [9, 14, 13, 9, 13, 14, 15, 13], 9, 20, (0, 1, 2))
    p.para("Trustworthiness menghukum tetangga baru yang semula jauh. Spearman mengukur korelasi peringkat jarak 50.000 pasangan acak. Waktu pengolahan tiap metode mencakup efek kompilasi awal UMAP. Hari 630 hanya mendokumentasikan pembangunan ulang. [3, 4]", 10, MUTED)
    m = csvrows(rep/"540"/"matched_pca.csv")[0]
    u = next(r for r in quality if r["cutoff"]=="540" and r["feature_set"]=="full" and r["method"]=="umap")
    p.head("Kontrol jumlah dimensi pada hari 540")
    p.para(f"Set lengkap dengan PCA 16 dimensi mempertahankan {pct(q['overlap_15'])} tetangga. Jika keduanya dibatasi lima dimensi, UMAP mempertahankan {pct(u['overlap_15'])} dan PCA {pct(m['overlap_15'])}. Spearman justru lebih tinggi pada PCA ({fmt(m['spearman'], 4)} dibanding {fmt(u['spearman'], 4)}). Memilih menurut jarak global akan mengubah pilihan pada lima dimensi.")
    p.note("PCA 16 dimensi layak menjadi pembanding awal bersama fitur berskala dan UMAP. Irisan tinggi dapat mempertahankan variasi yang tidak relevan dengan pembelian.")
    p.head("Uji lanjutan untuk kelompok")
    p.para("Bandingkan tiga algoritme dan beberapa jumlah segmen pada hari 540. Periksa ukuran, silhouette dan stabilitas pasangan dengan adjusted Rand index pada sedikitnya tiga pengulangan. Setelah pilihan dikunci, bandingkan pesanan serta belanja per segmen hari 541-630. Bangun ulang pada hari 630.")
    p.finish()

    p = Page(c, 8, "Lampiran    /    Transparansi", "Reproduksi dan sumber")
    p.head("Lingkungan eksperimen")
    p.para(f"Mesin acuan Habibie menggunakan Windows 11, AMD Ryzen 7 5800HS, 16 prosesor logis dan sekitar 15,4 GiB RAM. Python {rt['python']}, NumPy {rt['numpy']}, Polars {rt['polars']}, LightGBM {settings['lightgbm']}, scikit-learn {rt['sklearn']} dan umap-learn {rt['umap']}. Seed utama 42. Versi lengkap tercantum di code/requirements.txt.")
    p.para("Dari direktori utama repositori, siapkan environment sesuai code/README.md. Tempatkan dua ZIP di ../datasets. Perintah di bawah memakai interpreter environment tersebut.")
    p.note("python -B code/run_habibie.py --parallel")
    p.para("Perintah memeriksa versi, menghitung SHA-256 arsip, menjalankan pengujian dan membuat ulang tabel serta PDF. Waktu dipengaruhi beban CPU, akses disk dan kompilasi UMAP. Lokasi baku hasil dan log adalah ../hasil_habibie. ID tidak menjadi prediktor.")
    p.head("Keterbatasan dan verifikasi")
    p.para("LightGBM memperingatkan bahwa sampel 30.000 baris untuk menentukan batas bin dapat mengurangi ketelitian. Pengaturan ini sama pada empat set. Keunggulan yang kecil perlu dikonfirmasi dengan classifier lain dan pengujian sensitivitas. Perbandingan ini belum mengukur dampak mengganti algoritme.")
    p.para("OpenAI Codex membantu menyusun kode, pengujian, dokumentasi dan draf laporan. Pemeriksaan otomatis meliputi perhitungan ulang riwayat, rekonsiliasi per pelanggan, pengecekan ID dan pembacaan kembali PDF. Peninjauan isi oleh anggota kelompok dilakukan terpisah.")
    p.head("Rujukan data, kode dan metode")
    p.para("[1] Tim pengampu Machine Learning. Soal UAS, Fraud_Mahasiswa.zip dan Segmentasi_Mahasiswa.zip. Rujukan meliputi fitur.csv, KAMUS.md, TUGAS.md, Mulai_Fraud.ipynb dan Mulai_Clustering.ipynb.", 10)
    p.para("[2] Ke, G. dkk. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 30. Implementasi merujuk dokumentasi LightGBM untuk Sequence dan Booster.predict.", 10)
    p.para("[3] Pedregosa, F. dkk. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830. Dokumentasi StandardScaler, PCA, average_precision_score dan trustworthiness.", 10)
    p.para("[4] McInnes, L., Healy, J. dan Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426. Dokumentasi transformasi umap-learn. Tautan kode dan API tercantum di code/README.md.", 10)
    p.finish()
    c.save()
    pages = PdfReader(out).pages
    if len(pages) != 8 or any(len(page.extract_text()) < 600 for page in pages):
        raise ValueError("PDF tidak lengkap")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args().out.resolve())
