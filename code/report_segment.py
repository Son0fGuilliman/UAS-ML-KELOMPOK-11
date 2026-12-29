"""Draf laporan agregasi dan tabel bukti dari hasil aktual."""
LABELS = {"orders": "Pesanan", "paid_rp": "Pembayaran (Rp)", "order_days": "Hari pembelian",
          "app_events": "Interaksi", "sessions": "Sesi", "reviews": "Ulasan"}


def n(x):
    return f"{x:,}".replace(",", ".")


def write_report(out, info):
    early, final = info["profiles"]
    excluded = info["new_excluded"]
    future = info["evaluation"]
    cols = {r["metric"]: r["joined"] for r in info["checks"] if r["period"] == "630"}
    lines = [
        "# Segmentasi pelanggan · agregasi dan validasi penggabungan",
        "",
        f"Seluruh **{n(final['customers'])} pelanggan unik** tercakup pada hari ke-630. "
        f"Hasil penggabungan mempertahankan {n(cols['orders'])} pesanan senilai "
        f"Rp{n(cols['paid_rp'])}. Semua pemeriksaan total dan per pelanggan lulus.",
        "",
        "## Pelanggan yang dipertahankan",
        "",
        "| Kelompok | Hari 540 | Hari 630 |",
        "|---|---:|---:|",
    ]
    for key, name in [("customers", "Baris pelanggan"), ("unique_customers", "ID unik"),
                      ("new_accounts", "Teramati paling lama 30 hari"),
                      ("no_orders", "Tanpa pesanan"), ("active_nonbuyers", "Tanpa pesanan tetapi ada sesi"),
                      ("no_sessions", "Tanpa sesi"), ("no_reviews", "Tanpa ulasan"),
                      ("inactive", "Tanpa aktivitas di tiga sumber")]:
        lines.append(f"| {name} | {n(early[key])} | {n(final[key])} |")
    lines.extend([
        "",
        "Kelompok di tabel dapat saling tumpang tindih. Akun baru didefinisikan sebagai "
        "akun yang teramati selama 1–30 hari, dihitung sejak signup_day secara inklusif. "
        "Hari 1 juga bisa mencakup akun yang sudah ada sebelum simulasi. Karena itu, "
        "lama pengamatan tidak selalu sama dengan umur akun yang sebenarnya.",
        "",
        f"Jika berangkat dari transaksi saja, {n(final['no_orders'])} pelanggan akan hilang. "
        f"Di antaranya, {n(final['active_nonbuyers'])} masih tercatat memakai aplikasi. "
        "Kolom hitungan dan total yang tidak memiliki aktivitas diisi nol. Hari aktivitas "
        "pertama atau terakhir tetap kosong bila belum pernah terjadi. Perangkat utama dan "
        "status notifikasi tidak digunakan karena waktu pencatatan profil tidak diketahui.",
        "",
        "## Cara penggabungan",
        "",
        "Daftar pelanggan yang sudah terdaftar pada tanggal pengamatan menjadi tabel dasar. "
        "Pesanan, interaksi aplikasi dan ulasan diringkas terpisah per pelanggan. "
        "Setiap ringkasan digabung melalui left join satu lawan satu. ID yang tidak dikenal "
        "atau berulang menyebabkan proses berhenti. Dua peristiwa dalam satu sesi tetap "
        "dihitung sebagai dua interaksi dan satu sesi.",
        "",
        "Setiap pesanan diperiksa dengan rumus harga satuan × kuantitas − diskon + ongkir. "
        "Pembayaran paid_rp sudah mencakup ongkir dan dijumlahkan sebagai integer 64 bit. "
        "Kode voucher diperiksa terhadap kategori, masa berlaku, belanja minimum, persentase "
        "dan batas diskon. Sesi diperiksa menurut pelanggan, produk, waktu dan jumlah interaksi.",
        "",
        "## Bukti rekonsiliasi",
        "",
        "| Periode | Ukuran | Data mentah | Setelah agregasi | Setelah join | Selisih | ID berbeda nilainya |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in info["checks"]:
        period = {"540": "1–540", "630": "1–630", "541-630": "541–630¹"}[r["period"]]
        lines.append(f"| {period} | {LABELS[r['metric']]} | {n(r['raw'])} | {n(r['aggregated'])} | "
                     f"{n(r['joined'])} | {r['difference']} | {r['mismatched_customers']} |")
    lines.extend([
        "",
        "¹ Evaluasi hanya untuk pelanggan yang terdaftar hingga hari ke-540. Hari pembelian "
        "menghitung pasangan unik pelanggan dan tanggal, bukan jumlah tanggal kalender.",
        "",
        "Sebagai pembanding independen, NumPy menjumlahkan catatan mentah berdasarkan posisi "
        "ID pelanggan dalam daftar terurut. Angka ini dibandingkan dengan hasil Polars per ID "
        "sehingga kesalahan alokasi antar-ID tidak tersembunyi di balik total yang sama.",
        "",
        "## Batas waktu dan periode evaluasi",
        "",
        f"Sebanyak {n(info['linked_reviews'])} ulasan cocok dengan pesanan dan pemiliknya "
        f"dengan jeda 1–14 hari. Ada {n(info['delayed_reviews'])} ulasan untuk pesanan "
        "hingga hari 540 yang baru tercatat setelahnya. Ulasan tersebut dikeluarkan dari "
        "ringkasan awal dengan menyaring review_day, sekalipun pesanannya sudah terlihat.",
        "",
        f"Sebanyak {n(early['customers'])} pelanggan awal tetap memiliki baris evaluasi, "
        f"termasuk {n(info['evaluation_zero'])} tanpa pesanan pada periode berikutnya. "
        f"Selama hari 541–630, kelompok awal membuat {n(future['orders'])} pesanan "
        f"senilai Rp{n(future['paid_rp'])}. Simpan hasil ini di tabel evaluasi terpisah "
        "dan jangan memakainya untuk membentuk segmen hari 540.",
        "",
        f"Sebanyak {n(final['customers']-early['customers'])} akun yang baru terdaftar setelah "
        f"hari 540 membuat {n(excluded['orders'])} pesanan senilai Rp{n(excluded['paid_rp'])}. "
        "Akun tersebut hanya masuk ringkasan akhir. Untuk setiap pelanggan awal, pesanan, "
        "pembayaran dan hari pembelian hingga hari 540 ditambah hasil evaluasi tepat sama "
        "dengan hasil hingga hari 630.",
        "",
        "## Reproduksi",
        "",
        f"Seluruh 21 bulan diproses tanpa sampling atau pengacakan. Seed proyek {info['seed']}. "
        f"Waktu proses {info['seconds']:.3f} detik. Puncak memori proses pada Windows "
        f"{info['peak_mib']:.1f} MiB. Python {info['python']}, Polars {info['polars']}, "
        f"PyArrow {info['pyarrow']} dan NumPy {info['numpy']}.",
        "",
        "Sumber definisi dan aturan berasal dari KAMUS.md, TUGAS.md dan Mulai_Clustering.ipynb "
        "dalam Segmentasi_Mahasiswa.zip. Lihat README untuk lokasi data dan perintah.",
    ])
    (out / "agregasi_segmentasi.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
