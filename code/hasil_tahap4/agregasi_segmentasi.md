# Segmentasi pelanggan · agregasi dan validasi penggabungan

Seluruh **500.000 pelanggan unik** tercakup pada hari ke-630. Hasil penggabungan mempertahankan 10.000.000 pesanan senilai Rp2.003.907.675.250. Semua pemeriksaan total dan per pelanggan lulus.

## Pelanggan yang dipertahankan

| Kelompok | Hari 540 | Hari 630 |
|---|---:|---:|
| Baris pelanggan | 477.031 | 500.000 |
| ID unik | 477.031 | 500.000 |
| Teramati paling lama 30 hari | 7.734 | 7.569 |
| Tanpa pesanan | 16.032 | 18.229 |
| Tanpa pesanan tetapi ada sesi | 9.363 | 9.918 |
| Tanpa sesi | 13.267 | 15.124 |
| Tanpa ulasan | 128.227 | 125.200 |
| Tanpa aktivitas di tiga sumber | 6.669 | 8.311 |

Kelompok di tabel dapat saling tumpang tindih. Akun baru didefinisikan sebagai akun yang teramati selama 1–30 hari, dihitung sejak signup_day secara inklusif. Hari 1 juga bisa mencakup akun yang sudah ada sebelum simulasi. Karena itu, lama pengamatan tidak selalu sama dengan umur akun yang sebenarnya.

Jika berangkat dari transaksi saja, 18.229 pelanggan akan hilang. Di antaranya, 9.918 masih tercatat memakai aplikasi. Kolom hitungan dan total yang tidak memiliki aktivitas diisi nol. Hari aktivitas pertama atau terakhir tetap kosong bila belum pernah terjadi. Perangkat utama dan status notifikasi tidak digunakan karena waktu pencatatan profil tidak diketahui.

## Cara penggabungan

Daftar pelanggan yang sudah terdaftar pada tanggal pengamatan menjadi tabel dasar. Pesanan, interaksi aplikasi dan ulasan diringkas terpisah per pelanggan. Setiap ringkasan digabung melalui left join satu lawan satu. ID yang tidak dikenal atau berulang menyebabkan proses berhenti. Dua peristiwa dalam satu sesi tetap dihitung sebagai dua interaksi dan satu sesi.

Setiap pesanan diperiksa dengan rumus harga satuan × kuantitas − diskon + ongkir. Pembayaran paid_rp sudah mencakup ongkir dan dijumlahkan sebagai integer 64 bit. Kode voucher diperiksa terhadap kategori, masa berlaku, belanja minimum, persentase dan batas diskon. Sesi diperiksa menurut pelanggan, produk, waktu dan jumlah interaksi.

## Bukti rekonsiliasi

| Periode | Ukuran | Data mentah | Setelah agregasi | Setelah join | Selisih | ID berbeda nilainya |
|---|---|---:|---:|---:|---:|---:|
| 1–540 | Pesanan | 8.360.741 | 8.360.741 | 8.360.741 | 0 | 0 |
| 1–540 | Pembayaran (Rp) | 1.670.322.608.650 | 1.670.322.608.650 | 1.670.322.608.650 | 0 | 0 |
| 1–540 | Hari pembelian | 8.001.818 | 8.001.818 | 8.001.818 | 0 | 0 |
| 1–540 | Interaksi | 12.591.263 | 12.591.263 | 12.591.263 | 0 | 0 |
| 1–540 | Sesi | 8.065.820 | 8.065.820 | 8.065.820 | 0 | 0 |
| 1–540 | Ulasan | 1.364.643 | 1.364.643 | 1.364.643 | 0 | 0 |
| 1–630 | Pesanan | 10.000.000 | 10.000.000 | 10.000.000 | 0 | 0 |
| 1–630 | Pembayaran (Rp) | 2.003.907.675.250 | 2.003.907.675.250 | 2.003.907.675.250 | 0 | 0 |
| 1–630 | Hari pembelian | 9.564.981 | 9.564.981 | 9.564.981 | 0 | 0 |
| 1–630 | Interaksi | 15.000.000 | 15.000.000 | 15.000.000 | 0 | 0 |
| 1–630 | Sesi | 9.614.598 | 9.614.598 | 9.614.598 | 0 | 0 |
| 1–630 | Ulasan | 1.642.640 | 1.642.640 | 1.642.640 | 0 | 0 |
| 541–630¹ | Pesanan | 1.600.943 | 1.600.943 | 1.600.943 | 0 | 0 |
| 541–630¹ | Pembayaran (Rp) | 325.717.061.950 | 325.717.061.950 | 325.717.061.950 | 0 | 0 |
| 541–630¹ | Hari pembelian | 1.526.500 | 1.526.500 | 1.526.500 | 0 | 0 |

¹ Evaluasi hanya untuk pelanggan yang terdaftar hingga hari ke-540. Hari pembelian menghitung pasangan unik pelanggan dan tanggal, bukan jumlah tanggal kalender.

Sebagai pembanding independen, NumPy menjumlahkan catatan mentah berdasarkan posisi ID pelanggan dalam daftar terurut. Angka ini dibandingkan dengan hasil Polars per ID sehingga kesalahan alokasi antar-ID tidak tersembunyi di balik total yang sama.

## Batas waktu dan periode evaluasi

Sebanyak 1.642.640 ulasan cocok dengan pesanan dan pemiliknya dengan jeda 1–14 hari. Ada 28.764 ulasan untuk pesanan hingga hari 540 yang baru tercatat setelahnya. Ulasan tersebut dikeluarkan dari ringkasan awal dengan menyaring review_day, sekalipun pesanannya sudah terlihat.

Sebanyak 477.031 pelanggan awal tetap memiliki baris evaluasi, termasuk 113.899 tanpa pesanan pada periode berikutnya. Selama hari 541–630, kelompok awal membuat 1.600.943 pesanan senilai Rp325.717.061.950. Simpan hasil ini di tabel evaluasi terpisah dan jangan memakainya untuk membentuk segmen hari 540.

Sebanyak 22.969 akun yang baru terdaftar setelah hari 540 membuat 38.316 pesanan senilai Rp7.868.004.650. Akun tersebut hanya masuk ringkasan akhir. Untuk setiap pelanggan awal, pesanan, pembayaran dan hari pembelian hingga hari 540 ditambah hasil evaluasi tepat sama dengan hasil hingga hari 630.

## Reproduksi

Seluruh 21 bulan diproses tanpa sampling atau pengacakan. Seed proyek 42. Waktu proses 30.817 detik. Puncak memori proses pada Windows 1001.7 MiB. Python 3.13.0, Polars 2.2.0, PyArrow 27.0.0 dan NumPy 2.5.5.

Sumber definisi dan aturan berasal dari KAMUS.md, TUGAS.md dan Mulai_Clustering.ipynb dalam Segmentasi_Mahasiswa.zip. Lihat README untuk lokasi data dan perintah.
