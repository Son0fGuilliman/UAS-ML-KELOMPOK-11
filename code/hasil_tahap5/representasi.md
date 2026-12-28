# Representasi pelanggan untuk clustering

Setiap baris mewakili satu pelanggan. Set RFM merangkum waktu sejak pesanan terakhir, jumlah pesanan dan nilai pembayaran. Set lengkap juga membedakan perilaku berbelanja, penggunaan aplikasi dan ulasan. Masing-masing disediakan sebagai matriks standar, PCA dan UMAP. Belum ada label cluster.

## Populasi dan pemrosesan

| Batas hari | Pelanggan | RFM | Lengkap | PCA RFM | PCA lengkap | UMAP RFM | UMAP lengkap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 540 | 477.031 | 3 | 37 | 2 | 16 | 2 | 5 |
| 630 | 500.000 | 3 | 36 | 2 | 16 | 2 | 5 |

Gunakan hari 540 untuk eksperimen. Aktivitas hari 541–630 hanya untuk menilai segmen yang telah terbentuk. Matriks 630 merupakan pembangunan ulang terpisah untuk semua pelanggan. Parameter dan sumbu kedua periode tidak dapat ditukar. Nomor pelanggan, nomor transaksi, serta kolom evaluasi tidak masuk model.

Recency dihitung dari cutoff dikurangi hari pesanan terakhir. Bagi akun tanpa pesanan, nilainya 541 atau 631, sedangkan frekuensi dan pembayaran bernilai nol. Kode penanda yang sama dipakai bila tidak ada sesi atau ulasan. Empat indikator membedakan akun tanpa pesanan, sesi, ulasan dan akun berusia pengamatan ≤30 hari.

Laju bulanan adalah total dibagi lama pengamatan inklusif lalu dikali 30. Tren dihitung dari selisih nilai 90 hari terakhir dan 90 hari sebelumnya, dibagi jumlah keduanya. Nilai nol dipakai jika penyebut nol atau pengamatan kurang dari 180 hari. Indikator short_history membedakan jendela yang belum lengkap. Jeda pesanan bagi akun dengan kurang dari dua pesanan serta rating tanpa ulasan diisi median teramati. Rasio lain dengan penyebut nol diisi nol.

Nilai kontinu terpilih dibatasi pada persentil 99,5 sebelum log1p untuk mengurangi pengaruh ekor kanan. Frekuensi dan pembayaran pada RFM juga dibatasi. Ini penyesuaian terhadap notebook awal yang menggunakan log1p dan standardisasi. Nilai rupiah asli tetap utuh di raw.parquet. StandardScaler memusatkan dan membagi setiap kolom dengan simpangan baku populasi. Fitur konstan atau berkorelasi absolut ≥0,98 dengan fitur yang sudah dipertahankan disisihkan.

- Hari 540 mengeluarkan `max_bill` dengan `avg_bill` (r = 0,9850).
- Hari 630 mengeluarkan `spend_30d` dengan `monetary` (r = 0,9800) dan `max_bill` dengan `avg_bill` (r = 0,9858).

## Apa yang dipertahankan oleh reduksi

PCA memakai semua pelanggan pada batas hari terkait. Dua komponen RFM memudahkan visualisasi. Untuk set lengkap dipilih jumlah minimum komponen yang melampaui 90% varians. PCA linear dapat menghilangkan perilaku langka yang bervariasi kecil.

UMAP memakai sampel acak tanpa pengembalian sebanyak 12.000 pelanggan per periode dengan seed 42. Pemilihan ID sama untuk RFM dan lengkap. Setiap vektor identik di dalam sampel hanya diwakili satu kali. Seluruh vektor unik ditransformasi dalam batch 25.000 dan dipetakan kembali ke semua ID. Pengaturan tetap menggunakan jarak Euclidean, 20 tetangga, min_dist 0,1, 90 epoch dan satu thread. Dua dimensi digunakan untuk RFM dan lima dimensi untuk set lengkap agar ada lebih banyak ruang bagi variasi perilaku.

| Hari | Set | Metode | Dimensi | Baris fit | Varians PCA | Trust@15 | Irisan 15 tetangga | Spearman | Detik |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 540 | RFM | PCA | 2 | 477.031 | 92,13% | 0,9882 | 58,38% | 0,9941 | 0,13 |
| 540 | RFM | UMAP | 2 | 11.579 | — | 0,9867 | 55,76% | 0,9117 | 313,20 |
| 540 | Lengkap | PCA | 16 | 477.031 | 90,66% | 0,9972 | 73,87% | 0,9910 | 1,93 |
| 540 | Lengkap | UMAP | 5 | 11.914 | — | 0,9380 | 31,19% | 0,5969 | 107,51 |
| 630 | RFM | PCA | 2 | 500.000 | 92,34% | 0,9899 | 61,09% | 0,9952 | 0,15 |
| 630 | RFM | UMAP | 2 | 11.512 | — | 0,9885 | 58,03% | 0,8906 | 54,18 |
| 630 | Lengkap | PCA | 16 | 500.000 | 90,68% | 0,9978 | 76,20% | 0,9928 | 1,99 |
| 630 | Lengkap | UMAP | 5 | 11.889 | — | 0,9447 | 32,01% | 0,6071 | 71,27 |

Untuk tiap periode, gunakan 2.000 pelanggan acak yang sama di luar sampel fit UMAP. PCA dan standardisasi memakai seluruh populasi pada cutoff terkait. Pemeriksaan geometri ini terpisah dari evaluasi perilaku masa depan. Trustworthiness mendekati 1 bila tetangga di ruang hasil tidak berasal dari lokasi yang jauh di ruang standar. Irisan adalah rata-rata proporsi 15 tetangga asli yang masih sama. Spearman membandingkan urutan jarak 50.000 pasangan acak dari sampel tersebut. Profil identik dapat membuat urutan tetangga seri. Varians terjelaskan hanya berlaku untuk PCA.

- Hari 540, RFM memiliki irisan tetangga terbesar dengan PCA (58,38%). Urutan jarak pasangan paling terjaga dengan PCA (ρ = 0,9941).
- Hari 540, Lengkap memiliki irisan tetangga terbesar dengan PCA (73,87%). Urutan jarak pasangan paling terjaga dengan PCA (ρ = 0,9910).

### Pemeriksaan tambahan pada dimensi yang sama

Pada set lengkap, jumlah komponen PCA berdasarkan varians lebih besar daripada jumlah koordinat UMAP. Untuk memeriksa pengaruh dimensi, gunakan lima sumbu PCA pertama dari matriks yang sama, tanpa fitting ulang.

| Hari | Metode | Trust@15 | Irisan tetangga | Spearman |
|---|---|---:|---:|---:|
| 540 | PCA 5 | 0,9094 | 27,75% | 0,8269 |
| 540 | UMAP 5 | 0,9380 | 31,19% | 0,5969 |
| 630 | PCA 5 | 0,9072 | 28,96% | 0,8161 |
| 630 | UMAP 5 | 0,9447 | 32,01% | 0,6071 |

Pada hari 540 dengan lima dimensi, UMAP mempertahankan lebih banyak tetangga dekat, sedangkan PCA lebih menjaga urutan jarak secara keseluruhan. PCA 16 komponen layak diuji lebih dulu bersama fitur standar pada eksperimen clustering karena kedekatan lokal dan urutan jaraknya lebih terjaga.

Kualitas geometri saja belum menentukan segmentasi yang paling berguna. UMAP dapat mengubah kepadatan dan jarak antarkelompok. Bandingkan stabilitas, ukuran segmen, dan perbedaan perilaku 90 hari selanjutnya sebelum memilih model.

## Pemeriksaan dan reproduksi

Semua matriks diperiksa untuk ID unik yang lengkap dan urut, nilai berhingga, serta koordinat yang sama pada profil identik. Parameter prapemrosesan dan proyeksi PCA diterapkan ulang untuk memeriksa konsistensi hasil. UMAP dapat dibuat ulang dengan perintah, versi paket dan seed dalam README.

Durasi pembuatan matriks 565,80 detik dengan puncak memori proses 1.941,4 MiB pada Windows. Waktu pertama UMAP mencakup kompilasi Numba sehingga perbandingan kecepatan perlu hati-hati. Waktu per metode mencakup fit dan transformasi. Pengukuran PCA juga mencakup penulisan hasil. Pemeriksaan kualitas dilakukan terpisah.
