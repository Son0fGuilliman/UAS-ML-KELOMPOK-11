"""Tugas 3. Nama, tindakan dan uji untuk tiap segmen.

Nama tidak diikat ke nomor cluster. Tiap templat memuat ciri z yang diharapkan, lalu templat dan
segmen dipasangkan satu-satu agar jumlah kecocokan terbesar. Program berhenti bila cirinya tidak cocok.
"""
import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from checks import require

# nama, ciri (fitur: arah), dua ukuran pembeda, tindakan, isi tindakan
TEMPLATES = [
    ("Pelanggan inti", {"orders_30d": 1, "buy_day_share": 1}, ("orders_30d", "spend_30d"),
     "Tidak dihubungi", "Tanpa voucher. Mereka sudah membeli, sehingga diskon terutama memotong margin."),
    ("Setia satu kategori, sering", {"top_category_share": 1, "category_spread": -1, "orders_30d": 1},
     ("top_category_share", "spend_30d"),
     "Rekomendasi produk", "Produk baru di kategori favorit, tanpa diskon."),
    ("Setia satu kategori, jarang", {"top_category_share": 1, "category_spread": -1, "sessions_30d": -1},
     ("top_category_share", "orders_30d"),
     "Pengingat", "Isi ulang kategori favorit, lewat pesan karena mereka jarang membuka aplikasi."),
    ("Pembeli malam", {"night_share": 1, "hour_cos": 1}, ("night_share", "orders_30d"),
     "Pengingat", "Isi keranjang, dikirim sekitar pukul 21.00. Setengah pesanan mereka terjadi pukul 21-03."),
    ("Pembeli harga penuh", {"cart_view_ratio": 1, "voucher_share": -1, "hour_sin": -1},
     ("voucher_share", "cart_view_ratio"),
     "Pengingat", "Isi keranjang, dikirim sekitar pukul 17.00, tanpa voucher."),
    ("Pemburu voucher, sering", {"voucher_share": 1, "discount_share": 1, "orders_30d": 1},
     ("voucher_share", "orders_30d"),
     "Voucher", "Minimum belanja di atas nilai pesanan biasanya."),
    ("Pemburu voucher, jarang", {"voucher_share": 1, "discount_share": 1, "orders_30d": -1},
     ("voucher_share", "recency"),
     "Voucher", "Untuk belanja kembali, dengan masa berlaku pendek."),
    ("Pembeli borongan", {"log_units": 1, "hour_sin": 1}, ("avg_units", "orders_30d"),
     "Rekomendasi produk", "Paket isi banyak dari produk yang pernah dibeli."),
    ("Pelanggan baru", {"age_days": -1, "orders_30d": .5}, ("age_days", "orders_30d"),
     "Rekomendasi produk", "Produk terlaris dari kategori lain setelah pembelian pertama."),
    ("Penjelajah aplikasi", {"sessions_30d": 1, "cart_view_ratio": -1, "log_dwell": 1},
     ("sessions_30d", "orders_30d"),
     "Rekomendasi produk", "Alternatif dari produk yang sering dilihat tetapi belum masuk keranjang."),
    ("Lama tidak aktif", {"recency": 1, "app_recency": 1, "sessions_30d": -.5}, ("recency", "sessions_30d"),
     "Tidak dihubungi", "Hentikan pesan rutin. Hanya sampel uji yang tetap dikirimi."),
    ("Belum pernah membeli", {"no_orders": 5}, ("no_orders", "age_days"),
     "Voucher", "Untuk pembelian pertama."),
]


def assign(centers, profile):
    """Pasangkan templat dengan segmen. `centers` rerata z per segmen, `profile` tabel ukuran mentah."""
    require(centers.height == len(TEMPLATES), f"Ada {centers.height} segmen, templat {len(TEMPLATES)}")
    table = centers.sort("cluster").join(profile.select("cluster", "no_orders"), on="cluster", how="left",
                                         maintain_order="left")
    score = np.array([[sum(table[f][i]*w for f, w in signs.items())/sum(abs(w) for w in signs.values())
                       for i in range(table.height)] for _, signs, *_ in TEMPLATES])
    rows, segments = linear_sum_assignment(-score)
    require(score[rows, segments].min() > .3, "Ciri segmen tidak cocok dengan templat nama")
    return {int(c): TEMPLATES[r] for r, c in zip(rows, segments)}


def test_design(customers, active, contact_share=.5):
    """Selisih proporsi aktif 90 hari yang terdeteksi (alfa 5% dua sisi, daya 80%)."""
    treated, control = customers*contact_share, customers*(1-contact_share)
    return 2.8*np.sqrt(active*(1-active)*(1/treated+1/control))


def action_table(out):
    """Tabel nama, tindakan dan rancangan uji. Dibaca laporan."""
    centers, profile = pl.read_csv(out/"centers_630.csv"), pl.read_csv(out/"profile_630.csv")
    future = pl.read_csv(out/"future_profile.csv")
    named = assign(centers, profile)
    rows = []
    for i in range(centers.height):
        name, _, figures, action, detail = named[i]
        size = profile.filter(pl.col("cluster") == i)["customers"][0]
        active = future.filter(pl.col("cluster") == i)["active"][0]
        rows.append(dict(cluster=i, name=name, customers=size, first=figures[0], second=figures[1], action=action,
                         detail=detail, active_90=active, detectable=float(test_design(size, active))))
    table = pl.DataFrame(rows)
    table.write_csv(out/"segments.csv")
    return table
