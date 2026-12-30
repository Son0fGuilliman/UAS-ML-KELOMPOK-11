"""Tugas 2. Fitur peramalan dari satu titik asal, tanpa penjualan setelah titik itu.

Indeks pekan dimulai dari nol (3 Januari 2022). Titik asal `o` adalah pekan terakhir
yang penjualannya diketahui. Pekan sasaran `t` memenuhi o+1 <= t <= o+4.
"""
import io
import zipfile

import numpy as np
import polars as pl
from scipy import sparse

from checks import require

WEEKS, PAIRS, HORIZON = 156, 32000, 4
TRAIN_END, VALID_END = 147, 151
BURN_IN = 52            # Efek promo hanya dipelajari dari tahun pertama.
FIRST_ORIGIN = 60       # Butuh pekan yang sama tahun lalu ditambah delapan pekan sebelumnya.
DISCOUNTS = np.arange(0, 31, 5)

GROUPS = {
    "level": ["log_base", "ratio_4", "ratio_8", "ratio_26", "ratio_52", "raw_ratio_4", "last_ratio",
              "zero_13", "zero_52", "spread_26"],
    "agregat": ["product_momentum", "branch_momentum", "category_momentum", "pair_last_year"],
    "rencana": ["discount", "display", "event", "promo_effect", "product_uplift", "price_change",
                "log_price"],
    "musim": ["season_ratio", "season_2y", "holiday", "week_sin", "week_cos", "category_code"],
    "lain": ["horizon", "branch_code"],
}
FEATURES = [name for names in GROUPS.values() for name in names]
CATEGORICAL = ["category_code", "branch_code"]


class Panel:
    """Tabel 32.000 pasangan x 156 pekan. Unit uji selalu NaN, id hanya untuk pencocokan."""

    def __init__(self, source):
        frames = []
        with zipfile.ZipFile(source) as archive:
            for split in ("train", "validation", "test"):
                frame = pl.read_csv(io.BytesIO(archive.read(split + ".csv")), try_parse_dates=True)
                require(frame.null_count().sum_horizontal()[0] == 0, f"Nilai kosong pada {split}")
                require(("unit" in frame.columns) == (split != "test"), f"Skema {split} salah")
                if split == "test":
                    frame = frame.with_columns(pl.lit(None, dtype=pl.Int64).alias("unit"))
                frames.append(frame.with_columns(pl.lit(split).alias("split")))
            template = pl.read_csv(io.BytesIO(archive.read("sample_submission.csv")))
        data = pl.concat(frames).sort("cabang", "produk", "awal_pekan")
        require(data.height == WEEKS*PAIRS and data["id"].n_unique() == data.height, "Baris atau id salah")
        weeks = data["awal_pekan"].to_numpy().reshape(PAIRS, WEEKS)
        require((weeks == weeks[0]).all() and
                (np.diff(weeks[0]).astype("timedelta64[D]").astype(int) == 7).all(), "Pekan tidak lengkap")
        sizes = data.group_by("split").len().sort("split")["len"].to_list()
        require(sizes == [4*PAIRS, 148*PAIRS, 4*PAIRS], "Pembagian waktu berubah")
        self.weeks = weeks[0].astype("datetime64[D]")
        self.template = template

        def grid(name, dtype=np.float32):
            return data[name].cast(pl.Float32).to_numpy().reshape(PAIRS, WEEKS).astype(dtype)

        self.unit = grid("unit")
        self.discount, self.display = grid("diskon_persen"), grid("pajangan_utama")
        self.event, self.price = grid("acara_cabang"), grid("harga_normal_rp")
        self.id = np.stack([data["id"].gather_every(WEEKS, t).to_numpy() for t in range(TRAIN_END+1, WEEKS)], 1)
        require(np.isnan(self.unit[:, VALID_END+1:]).all() and
                not np.isnan(self.unit[:, :VALID_END+1]).any(), "Target uji harus kosong")
        first = data.gather(range(0, data.height, WEEKS))
        self.pairs = first.select("cabang", "produk", "kategori")
        for key in ("cabang", "produk", "kategori"):
            values, codes = np.unique(self.pairs[key].to_numpy(), return_inverse=True)
            setattr(self, key, codes.astype(np.int32))
            setattr(self, key+"_names", values)
        require(len(self.cabang_names) == 32 and len(self.produk_names) == 1000, "Jumlah kode berubah")
        self.iso = np.array([d.isocalendar()[1] for d in self.weeks.astype(object)])


def group_sum(values, codes, n):
    member = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n, len(codes)))
    return np.asarray(member @ values)


class History:
    """Riwayat yang dibersihkan dari promo. `known` menandai pekan terakhir yang boleh dibaca."""

    def __init__(self, panel, known):
        require(FIRST_ORIGIN <= known <= VALID_END, "Batas riwayat tidak didukung")
        self.p, self.known = panel, known
        self.unit = panel.unit[:, :known+1].astype(np.float64)
        self._promo_effects()
        effect = self.effect[:, :known+1]
        self.clean = self.unit/effect
        self.cumulative = np.concatenate([np.zeros((PAIRS, 1)), np.cumsum(self.clean, axis=1)], axis=1)
        self.raw_cum = np.concatenate([np.zeros((PAIRS, 1)), np.cumsum(self.unit, axis=1)], axis=1)
        self.zero_cum = np.concatenate([np.zeros((PAIRS, 1)), np.cumsum(self.unit == 0, axis=1)], axis=1)
        self.square_cum = np.concatenate([np.zeros((PAIRS, 1)), np.cumsum(self.clean**2, axis=1)], axis=1)
        self.category = group_sum(self.clean, panel.kategori, 6)
        self.product = group_sum(self.clean, panel.produk, 1000)
        self.branch = group_sum(self.clean, panel.cabang, 32)
        # Kenaikan khusus produk. Rasio jumlah unit saat promo terhadap jumlah yang diharapkan.
        promo = (panel.discount[:, :known+1] > 0) | (panel.display[:, :known+1] > 0)
        level = np.full_like(self.clean, np.nan)
        for t in range(13, known+1):
            level[:, t] = (self.cumulative[:, t]-self.cumulative[:, t-13])/13
        use = promo & np.isfinite(level)
        actual = group_sum(np.where(use, self.unit, 0), panel.produk, 1000)
        expected = group_sum(np.where(use, np.nan_to_num(level)*effect, 0), panel.produk, 1000)
        self.uplift = (np.cumsum(actual, axis=1)+200)/(np.cumsum(expected, axis=1)+200)

    def _promo_effects(self):
        """Pengali diskon, pajangan dan acara dari regresi log pada 52 pekan pertama."""
        p = self.p
        y = np.log1p(p.unit[:, :BURN_IN].astype(np.float64))
        design = [p.discount[:, :BURN_IN] == d for d in DISCOUNTS[1:]]
        design += [p.display[:, :BURN_IN] == 1, p.event[:, :BURN_IN] == 1]
        # Efek pasangan dan pekan dihapus dengan rerata dua arah.
        def center(x):
            x = x.astype(np.float64)
            return x-x.mean(1, keepdims=True)-x.mean(0, keepdims=True)+x.mean()
        big = p.unit[:, :BURN_IN].mean(1) >= 10
        x = np.stack([center(d[big]).ravel() for d in design], axis=1)
        self.beta = np.linalg.solve(x.T @ x, x.T @ center(y[big]).ravel())
        self.effect = np.exp(sum(b*d for b, d in zip(self.beta, (
            [p.discount == d for d in DISCOUNTS[1:]] + [p.display == 1, p.event == 1]))))

    def mean(self, cumulative, origin, width):
        lo = max(origin+1-width, 0)
        return (cumulative[:, origin+1]-cumulative[:, lo])/(origin+1-lo)

    def season(self, target, origin, years=1):
        """Penjualan kategori pada pekan sama tahun lalu dibanding delapan pekan sebelum titik asal."""
        shift = 52*years
        if origin-shift-7 < 0:
            return np.full(6, np.nan)
        past = self.category[:, target-shift]
        return past/self.category[:, origin-shift-7:origin-shift+1].mean(1)

    def rows(self, target, horizon):
        """Matriks fitur untuk satu pekan sasaran. Kembalikan (X, dasar)."""
        origin = target-horizon
        require(1 <= horizon <= HORIZON and FIRST_ORIGIN <= origin <= self.known, "Titik asal tidak sah")
        p, eps = self.p, 0.5
        m4, m8, m13, m26, m52 = (self.mean(self.cumulative, origin, w) for w in (4, 8, 13, 26, 52))
        season = self.season(target, origin)[p.kategori]
        # Rerata delapan pekan menjadi level, lalu dikali musim dan rencana promosi.
        level = (0.5*m8+0.3*m13+0.2*m26)+eps
        base = level*season*self.effect[:, target]
        def momentum(table, codes):
            return (table[:, origin-3:origin+1].mean(1)/table[:, origin-25:origin+1].mean(1))[codes]
        # Pasangan sama tahun lalu, tiga pekan di sekitar pekan sasaran, dibagi musim kategorinya.
        year = [t for t in range(target-53, target-50) if 0 <= t <= origin]
        category_year = (self.category[:, year].mean(1) /
                         self.category[:, origin-7:origin+1].mean(1))[p.kategori]
        variance = np.maximum(self.mean(self.square_cum, origin, 26)-m26**2, 0)
        price_mean = p.price[:, origin-12:origin+1].mean(1)
        columns = dict(
            log_base=np.log(level), ratio_4=(m4+eps)/level, ratio_8=(m8+eps)/level,
            ratio_26=(m26+eps)/level, ratio_52=(m52+eps)/level,
            raw_ratio_4=(self.mean(self.raw_cum, origin, 4)+eps)/level,
            last_ratio=(self.clean[:, origin]+eps)/level,
            zero_13=self.mean(self.zero_cum, origin, 13), zero_52=self.mean(self.zero_cum, origin, 52),
            spread_26=np.sqrt(variance)/(m26+eps),
            product_momentum=momentum(self.product, p.produk),
            branch_momentum=momentum(self.branch, p.cabang),
            category_momentum=momentum(self.category, p.kategori),
            pair_last_year=(self.clean[:, year].mean(1)+eps)/category_year/level,
            discount=p.discount[:, target], display=p.display[:, target], event=p.event[:, target],
            promo_effect=self.effect[:, target], product_uplift=self.uplift[p.produk, origin],
            price_change=p.price[:, target]/price_mean, log_price=np.log(p.price[:, target]),
            season_ratio=season, season_2y=self.season(target, origin, 2)[p.kategori],
            holiday=np.full(PAIRS, 47 <= p.iso[target] <= 51),
            week_sin=np.full(PAIRS, np.sin(2*np.pi*p.iso[target]/52)),
            week_cos=np.full(PAIRS, np.cos(2*np.pi*p.iso[target]/52)),
            category_code=p.kategori, horizon=np.full(PAIRS, horizon), branch_code=p.cabang)
        require(list(columns) and set(columns) == set(FEATURES), "Daftar fitur tidak lengkap")
        x = np.empty((PAIRS, len(FEATURES)), np.float32)
        for j, name in enumerate(FEATURES):
            x[:, j] = columns[name]
        return x, base


def training(history, first_target, last_target, share=1.0, seed=42):
    """Setiap pasangan-pekan muncul sekali. Horizon diputar agar keempat horizon seimbang."""
    require(last_target <= history.known, "Target latih melewati batas riwayat")
    require(first_target-HORIZON >= FIRST_ORIGIN, "Riwayat awal belum cukup")
    rng = np.random.default_rng(seed)
    offset = rng.integers(HORIZON, size=PAIRS)
    n = int(PAIRS*share)
    xs, ys, bases = [], [], []
    for target in range(first_target, last_target+1):
        chosen = np.sort(rng.choice(PAIRS, n, replace=False)) if share < 1 else np.arange(PAIRS)
        horizons = (offset+target) % HORIZON+1
        x = np.empty((PAIRS, len(FEATURES)), np.float32)
        base = np.empty(PAIRS)
        for h in range(1, HORIZON+1):
            mask = horizons == h
            block, b = history.rows(target, h)
            x[mask], base[mask] = block[mask], b[mask]
        xs.append(x[chosen])
        ys.append(history.unit[chosen, target])
        bases.append(base[chosen])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(bases)


def forecast_rows(history, origin):
    """Empat pekan sekaligus dari satu titik asal. Bentuk hasil (4, 32.000, fitur)."""
    require(origin == history.known, "Peramalan harus memakai batas riwayat yang sama")
    blocks = [history.rows(origin+h, h) for h in range(1, HORIZON+1)]
    return np.stack([b[0] for b in blocks]), np.stack([b[1] for b in blocks])
