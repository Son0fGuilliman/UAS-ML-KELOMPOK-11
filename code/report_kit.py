"""Tata letak A4 hitam putih untuk laporan kelompok."""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from itertools import groupby
from reportlab.platypus import Paragraph

W, H = A4
M = 42
WIDTH = W - 2*M
TOP, BOTTOM = H-58, 55
REG, BOLD = "TimesNewRoman", "TimesNewRoman-Bold"
SIZE, LEADING = 12, 18


def register_fonts():
    """Pakai berkas asli Times New Roman yang terpasang di komputer pengguna."""
    folder = Path(os.environ.get("UAS_FONT_DIR", Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"))
    for name, filename in [(REG, "times.ttf"), (BOLD, "timesbd.ttf")]:
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} tidak tersedia. Atur UAS_FONT_DIR sesuai code/README.md.")
        pdfmetrics.registerFont(TTFont(name, str(path)))


def width(text, font=REG):
    return pdfmetrics.stringWidth(str(text), font, SIZE)


def text(c, x, y, s, font=REG, align="left"):
    c.setFillGray(0)
    c.setFont(font, SIZE, leading=LEADING)
    draw = dict(left=c.drawString, right=c.drawRightString, center=c.drawCentredString)
    draw[align](x, y, str(s))


def rule(c, y, thickness=.6, gray=0):
    c.setLineWidth(thickness)
    c.setStrokeGray(gray)
    c.line(M, y, W-M, y)


@dataclass
class Block:
    height: float
    draw: Callable
    kind: str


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
    """Satu bagian dapat meliputi beberapa halaman tanpa mengecilkan huruf."""

    def __init__(self, report, index, section, title):
        self.report, self.index = report, index
        self.section, self.title = " ".join(section.split()), title
        self.blocks = [Block(37, self.draw_title, "title")]

    def paragraph(self, value, kind, align=TA_JUSTIFY):
        note = kind == "note"
        style = ParagraphStyle(kind, fontName=BOLD if kind == "heading" else REG,
                               fontSize=SIZE, leading=LEADING, alignment=align,
                               textColor=colors.black, splitLongWords=False)
        p = Paragraph(escape(value), style)
        inset = 12 if note else 0
        _, height = p.wrap(WIDTH-2*inset, H)
        def draw(c, top):
            p.drawOn(c, M+inset, top-height)
            if note:
                c.setStrokeGray(0)
                c.setLineWidth(1.6)
                c.line(M+1, top, M+1, top-height)
        self.blocks.append(Block(height + (5 if kind == "heading" else 8), draw, kind))

    def para(self, s):
        self.paragraph(s, "body")

    def small(self, s):
        self.paragraph(s, "caption")

    def head(self, s):
        self.paragraph(s, "heading", TA_LEFT)

    def note(self, s):
        self.paragraph(s, "note", TA_CENTER if len(s) < 96 else TA_LEFT)

    def table(self, headers, rows, widths, left=(0,)):
        pad = 3 if len(headers) >= 10 else 4
        sizes = column_widths([headers, *rows], widths, pad)
        def layout(row, header):
            font = BOLD if header else REG
            cells = [simpleSplit(str(v), font, SIZE, w-2*pad)
                     for v, w in zip(row, sizes, strict=True)]
            height = LEADING * max(map(len, cells)) + (5 if header else 4)
            return cells, height

        heading = layout(headers, True)
        body = [layout(row, False) for row in rows]
        def add_table(part):
            height = heading[1] + sum(h for _, h in part)
            def draw(c, top):
                c.setFillGray(.92)
                c.rect(M, top-heading[1], WIDTH, heading[1], stroke=0, fill=1)
                rule(c, top, .9)
                for i, (cells, h) in enumerate([heading, *part]):
                    x = M
                    for j, (lines, w) in enumerate(zip(cells, sizes, strict=True)):
                        align = "left" if j in left else "right"
                        x0 = x+pad if align == "left" else x+w-pad
                        y = top - (h-LEADING*len(lines))/2 - 13
                        for n, line in enumerate(lines):
                            text(c, x0, y-LEADING*n, line, REG if i else BOLD, align)
                        x += w
                    top -= h
                    if i == len(part) or i == 0:
                        rule(c, top, .7)
                    else:
                        rule(c, top, .35, .68)
            self.blocks.append(Block(height+10, draw, "table"))

        # Ulangi kepala tabel di setiap potongan dan pertahankan seluruh sel per baris.
        if heading[1] + sum(h for _, h in body) <= 590:
            add_table(body)
        else:
            start = 0
            while start < len(body):
                rest = body[start:]
                total = sum(h for _, h in rest)
                count = (total + 539) // 540
                end = start
                target = total / count
                used = 0
                while end < len(body):
                    h = body[end][1]
                    if used and (used + h > 575 or used + h/2 > target):
                        break
                    end += 1
                    used += h
                if len(body) == 27 and end < len(body):
                    end = max(start+1, end-(end-start) % 3)  # Kelompok KMeans, GMM dan Ward
                add_table(body[start:end])
                start = end

    def wrapped(self, headers, rows, widths):
        self.table(headers, rows, widths, left=range(len(headers)))

    def lines(self, x_labels, series, height, low, high, ticks, label, x_title):
        """Gaya garis dan penanda tetap dapat dibedakan pada cetak hitam putih."""
        left, right = M+43, W-M-114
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
        self.blocks.append(Block(height+60, draw, "chart"))

    def draw_title(self, c, y):
        key = f"s{self.index}"
        c.bookmarkHorizontalAbsolute(key, y)
        c.addOutlineEntry(self.title, key)
        text(c, W/2, y-21, self.title.upper(), BOLD, "center")

    def finish(self):
        self.report.append(self)


def paginate(blocks):
    """Seimbangkan panjang halaman dan jaga judul bersama isinya."""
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
            if blocks[end-1].kind in ("heading", "title"):
                continue
            cost, tail = best(end)
            if end < len(blocks):
                if blocks[end].kind == "title":
                    cost -= 35000
                elif blocks[end].kind == "heading":
                    cost -= 14000
                elif blocks[end].kind == "caption":
                    cost += 140000
            choices.append((space**2 + cost, [blocks[start:end], *tail]))
        if not choices:
            return float("inf"), []
        return min(choices, key=lambda item: item[0])

    cost, pages = best(0)
    if cost == float("inf"):
        raise ValueError("Isi terlalu tinggi untuk halaman A4")
    return pages


def render(canvas, report):
    titles = {"Tugas 1": "Tugas 1   /   Deteksi fraud", "Tugas 2": "Tugas 2   /   Peramalan ritel",
              "Tugas 3": "Tugas 3   /   Segmentasi pelanggan"}
    pages = []
    for key, sections in groupby(report, key=lambda p: p.section.split(" / ")[0]):
        blocks = [block for section in sections for block in section.blocks]
        pages.extend((titles.get(key, key), page) for page in paginate(blocks))
    for number, (chapter, blocks) in enumerate(pages, 1):
        text(canvas, M, H-37, chapter.upper(), BOLD)
        text(canvas, W-M, H-37, "Telkom University", REG, "right")
        rule(canvas, H-45, 1)
        y = TOP
        for block in blocks:
            block.draw(canvas, y)
            y -= block.height
        rule(canvas, 49)
        text(canvas, M, 30, "UAS Machine Learning   /   Kelompok 11   /   Habibie dan Azmi")
        text(canvas, W-M, 30, f"{number} / {len(pages)}", REG, "right")
        canvas.showPage()
    return len(pages)
