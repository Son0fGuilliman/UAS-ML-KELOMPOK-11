"""Tata letak A4 hitam putih untuk laporan kelompok."""
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

W, H = A4
M = 72
WIDTH = W - 2*M
TOP, BOTTOM = H-M, M
REG, BOLD = "TimesNewRoman", "TimesNewRoman-Bold"
ITALIC = "TimesNewRoman-Italic"
SIZE, LEADING = 11, 14.55
CELL, ROW_STEP = 9.5, 11.5
CHAPTERS = {
    "Tugas 1": "BAB 1 DETEKSI FRAUD PADA PEMBAYARAN",
    "Tugas 2": "BAB 2 PERAMALAN PENJUALAN RITEL",
    "Tugas 3": "BAB 3 SEGMENTASI PELANGGAN",
}


def register_fonts():
    """Pakai berkas asli Times New Roman yang terpasang di komputer pengguna."""
    folder = Path(os.environ.get("UAS_FONT_DIR", Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"))
    for name, filename in [(REG, "times.ttf"), (BOLD, "timesbd.ttf"), (ITALIC, "timesi.ttf")]:
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} tidak tersedia. Atur UAS_FONT_DIR sesuai code/README.md.")
        pdfmetrics.registerFont(TTFont(name, str(path)))


def width(text, font=REG):
    return pdfmetrics.stringWidth(str(text), font, CELL)


def text(c, x, y, s, font=REG, align="left", size=10):
    c.setFillGray(0)
    c.setFont(font, size, leading=size*1.2)
    draw = dict(left=c.drawString, right=c.drawRightString, center=c.drawCentredString)
    draw[align](x, y, str(s))


@dataclass
class Block:
    height: float
    draw: Callable
    kind: str
    label: str = ""
    target: str = ""


def column_widths(rows, weights, padding):
    """Sisakan ruang bagi kata dan angka terpanjang, lalu bagi ruang tambahan."""
    minimum, target = [], []
    for column in zip(*rows, strict=True):
        values = [(str(s), BOLD if not i else REG) for i, s in enumerate(column)]
        minimum.append(max(width(w, f) for s, f in values for w in s.split()) + 2*padding + .3)
        target.append(max(width(s, f) for s, f in values) + 2*padding + .3)
    if sum(minimum) > WIDTH:
        raise ValueError(f"Kolom terlalu lebar pada tabel {rows[0]}")
    sizes = minimum.copy()
    free = WIDTH - sum(sizes)
    while free > .01:
        grow = [i for i, v in enumerate(sizes) if v < target[i] - .01]
        if not grow:
            return [v + free*w/sum(weights) for v, w in zip(sizes, weights, strict=True)]
        total = sum(weights[i] for i in grow)
        for i in grow:
            sizes[i] = min(target[i], sizes[i] + free*weights[i]/total)
        free = WIDTH - sum(sizes)
    return sizes


class Sheet:
    """Subbab, paragraf dan tabel yang dapat mengalir ke beberapa halaman."""

    def __init__(self, report, index, section, title):
        self.report, self.index, self.title = report, index, title
        self.chapter = section.split("/")[0].strip()
        previous = [s for s in report if s.chapter == self.chapter]
        self.prefix = self.chapter[-1] if self.chapter in CHAPTERS else ""
        self.number = f"{self.prefix}.{len(previous)+1}" if self.prefix else ""
        self.tables = sum(s.table_count for s in previous)
        self.figures = sum(s.figure_count for s in previous)
        self.table_count = self.figure_count = 0
        self.blocks = []
        if not previous:
            self.blocks.append(Block(27, self.draw_chapter, "chapter", self.chapter_title, f"chapter-{index}"))
        if self.prefix:
            self.blocks.append(Block(25, self.draw_title, "title", f"{self.number} {title}", f"s{index}"))
        elif self.index == 1:
            self.paragraph(title, "subtitle", TA_CENTER)

    @property
    def chapter_title(self):
        if self.index == 1:
            return "RINGKASAN HASIL UAS MACHINE LEARNING"
        return CHAPTERS.get(self.chapter, self.title.upper())

    def draw_chapter(self, c, y):
        heading = self.chapter_title
        key = f"chapter-{self.index}"
        c.bookmarkHorizontalAbsolute(key, y)
        c.addOutlineEntry(heading, key)
        text(c, W/2, y-13, heading, BOLD, "center", 14)

    def draw_title(self, c, y):
        key = f"s{self.index}"
        title = f"{self.number} {self.title}"
        c.bookmarkHorizontalAbsolute(key, y)
        c.addOutlineEntry(title, key, level=1)
        text(c, M, y-14, title, BOLD, size=12)

    def paragraph(self, value, kind, align=TA_JUSTIFY):
        heading = kind == "heading"
        style = ParagraphStyle(kind, fontName=BOLD if heading else REG,
                               fontSize=SIZE, leading=LEADING, alignment=align,
                               textColor=colors.black, splitLongWords=False)
        p = Paragraph(escape(value), style)
        inset = 8 if kind == "note" else 0
        _, height = p.wrap(WIDTH-2*inset, H)
        gap = 4 if heading else 0

        def draw(c, top):
            p.drawOn(c, M+inset, top-height-gap)

        self.blocks.append(Block(height+gap+(5 if heading else 7), draw, kind))

    def para(self, s):
        self.paragraph(s, "body")

    def small(self, s):
        self.paragraph(s, "caption")

    def head(self, s):
        self.paragraph(s, "heading", TA_LEFT)

    def note(self, s):
        self.paragraph(s, "note", TA_CENTER if len(s) < 96 else TA_LEFT)

    def counter(self, n):
        if self.prefix:
            return f"{self.prefix}.{n}"
        return f"A.{n}" if self.chapter == "Lampiran" else str(n)

    def table(self, title, headers, rows, widths, left=(0,)):
        self.table_count += 1
        caption = f"Tabel {self.counter(self.tables+self.table_count)} {title}"
        pad = 3 if len(headers) >= 10 else 4.8
        sizes = column_widths([headers, *rows], widths, pad)

        def layout(row, header):
            font = BOLD if header else REG
            cells = [simpleSplit(str(v), font, CELL, w-2*pad)
                     for v, w in zip(row, sizes, strict=True)]
            return cells, ROW_STEP * max(map(len, cells)) + 5.8

        heading = layout(headers, True)
        body = [layout(row, False) for row in rows]

        def add_table(part, continued=False):
            height = heading[1] + sum(h for _, h in part)
            label = caption + (" (lanjutan)" if continued else "")

            def draw(c, top):
                text(c, W/2, top-11, label, BOLD, "center")
                top -= 18
                c.setFillGray(.85)
                c.rect(M, top-heading[1], WIDTH, heading[1], stroke=0, fill=1)
                c.setStrokeGray(0)
                c.setLineWidth(.48)
                c.rect(M, top-height, WIDTH, height, stroke=1, fill=0)
                x = M
                for w in sizes[:-1]:
                    x += w
                    c.line(x, top, x, top-height)
                for i, (cells, h) in enumerate([heading, *part]):
                    if i:
                        c.line(M, top, W-M, top)
                    x = M
                    for j, (lines, w) in enumerate(zip(cells, sizes, strict=True)):
                        align = "left" if not i or j in left else "right"
                        x0 = x+pad if align == "left" else x+w-pad
                        for n, line in enumerate(lines):
                            text(c, x0, top-11-ROW_STEP*n, line, REG if i else BOLD, align, CELL)
                        x += w
                    top -= h
            self.blocks.append(Block(height+32, draw, "table"))

        if heading[1] + sum(h for _, h in body) <= 560:
            add_table(body)
        else:
            # Jangan pecah baris. Kelompokkan tiga algoritme untuk setiap representasi.
            step = 3 if len(body) == 27 else 1
            start, used = 0, 0
            for i in range(0, len(body), step):
                h = sum(t[1] for t in body[i:i+step])
                if used and used+h > 410:
                    add_table(body[start:i], start > 0)
                    start, used = i, 0
                used += h
            add_table(body[start:], start > 0)

    def wrapped(self, title, headers, rows, widths):
        self.table(title, headers, rows, widths, left=range(len(headers)))

    def lines(self, title, x_labels, series, height, low, high, ticks, label, x_title):
        """Gaya garis dan penanda tetap dapat dibedakan pada cetak hitam putih."""
        self.figure_count += 1
        number = self.counter(self.figures+self.figure_count)
        left, right = M+38, W-M-100
        xs = [left+(right-left)*i/(len(x_labels)-1) for i in range(len(x_labels))]
        height = max(height, 128)
        def draw(c, top):
            zero = top-height-10
            def pos(v):
                return zero+height*(v-low)/(high-low)
            for t in ticks:
                c.setLineWidth(.4)
                c.setStrokeGray(.7)
                c.line(left, pos(t), right, pos(t))
                text(c, left-9, pos(t)-4, label(t), align="right")
            for x, name in zip(xs, x_labels, strict=True):
                text(c, x, zero-18, name, align="center")
            ends = []
            for i, (name, values) in enumerate(series):
                ys = [pos(v) for v in values]
                c.setStrokeGray(0)
                c.setLineWidth(1.2)
                c.setDash([[], [6, 3], [2, 3]][i])
                for j in range(1, len(xs)):
                    c.line(xs[j-1], ys[j-1], xs[j], ys[j])
                c.setDash()
                c.setFillGray(0 if i == 0 else 1)
                for x, y in zip(xs, ys, strict=True):
                    if i == 1:
                        c.rect(x-2.5, y-2.5, 5, 5, fill=1)
                    else:
                        c.circle(x, y, 2.6, fill=1)
                ends.append((ys[-1], name))
            last = zero-LEADING
            for y, name in sorted(ends):
                last = max(last+LEADING, y)
                c.setLineWidth(.5)
                c.line(right+4, y, right+13, last)
                text(c, right+17, last-4, name)
            text(c, (left+right)/2, zero-36, x_title, align="center")
            tag = f"Gambar {number} "
            start = (W - pdfmetrics.stringWidth(tag, BOLD, 10)
                     - pdfmetrics.stringWidth(title, ITALIC, 10))/2
            text(c, start, zero-55, tag, BOLD)
            text(c, start+pdfmetrics.stringWidth(tag, BOLD, 10), zero-55, title, ITALIC)
        self.blocks.append(Block(height+80, draw, "chart"))

    def finish(self):
        self.report.append(self)


def paginate(blocks):
    """Jaga subjudul, tabel dan penjelasan agar tidak terpisah saat berganti halaman."""
    @lru_cache(None)
    def best(start):
        if start == len(blocks):
            return 0, []
        choices = []
        space = TOP-BOTTOM
        for end in range(start+1, len(blocks)+1):
            space -= blocks[end-1].height
            if space < 0:
                break
            if blocks[end-1].kind in ("chapter", "heading", "title"):
                continue
            cost, tail = best(end)
            if end < len(blocks):
                if blocks[end].kind == "title":
                    cost -= 30000
                elif blocks[end].kind == "heading":
                    cost -= 13000
                elif blocks[end].kind == "caption":
                    cost += 100000
            choices.append((space**2 + cost + 120000, [blocks[start:end], *tail]))
        return min(choices, key=lambda item: item[0], default=(float("inf"), []))

    cost, pages = best(0)
    if cost == float("inf"):
        raise ValueError("Isi terlalu tinggi untuk halaman A4")
    return pages


def cover(c):
    """Sampul tanpa nomor tercetak. Posisi dalam poin dari tepi bawah halaman."""
    def center(y, value, size=12, font=REG):
        text(c, W/2, y, value, font, "center", size)

    center(672.22, "LAPORAN UJIAN AKHIR SEMESTER", 16, BOLD)
    center(652.66, "MACHINE LEARNING", 13, BOLD)
    center(612.70, "Deteksi Fraud pada Pembayaran, Peramalan Penjualan Ritel,", 13)
    center(593.74, "dan Segmentasi Pelanggan", 13)
    logo = Path(__file__).with_name("telkom-university.png")
    c.drawImage(ImageReader(str(logo)), (W-127.5)/2, 416.28, 127.5, 144.75, mask="auto")
    center(380.09, "Disusun oleh:")
    center(358.25, "Muhammad Habibie Rabbani / 101032300005")
    center(340.49, "Azmi Aziz syah Putra / 101032300216")
    center(301.61, "Mata Kuliah: MACHINE LEARNING")
    center(283.85, "Kelompok 11")
    center(245.09, "PROGRAM STUDI S1 TEKNIK KOMPUTER", font=BOLD)
    center(227.21, "UNIVERSITAS TELKOM", font=BOLD)
    center(209.42, "2026", font=BOLD)
    c.showPage()


def contents(c, pages):
    c.bookmarkPage("contents")
    c.addOutlineEntry("Daftar Isi", "contents")
    text(c, W/2, TOP-13, "DAFTAR ISI", BOLD, "center", 14)
    y = TOP-38
    for number, blocks in enumerate(pages, 3):
        for block in blocks:
            if not block.target:
                continue
            x = M if block.kind == "chapter" else M+11
            text(c, x, y, block.label, size=11)
            left = x + pdfmetrics.stringWidth(block.label, REG, 11) + 4
            right = W-M - pdfmetrics.stringWidth(str(number), REG, 11) - 4
            n = int((right-left)/pdfmetrics.stringWidth(".", REG, 11))
            if n < 1 or y < BOTTOM:
                raise ValueError("Judul terlalu panjang untuk daftar isi")
            text(c, right, y, "."*n, REG, "right", 11)
            text(c, W-M, y, str(number), REG, "right", 11)
            c.linkRect("", block.target, (x, y-3, W-M, y+11), thickness=0)
            y -= 17.65
    text(c, W/2, 37.44, 2, align="center")
    c.showPage()


def render(canvas, report):
    pages = []
    for _, sections in groupby(report, key=lambda p: p.chapter):
        blocks = [block for section in sections for block in section.blocks]
        pages.extend(paginate(blocks))
    cover(canvas)
    contents(canvas, pages)
    for number, blocks in enumerate(pages, 3):
        y = TOP
        for block in blocks:
            block.draw(canvas, y)
            y -= block.height
        text(canvas, W/2, 37.44, number, align="center")
        canvas.showPage()
    return len(pages)+2
