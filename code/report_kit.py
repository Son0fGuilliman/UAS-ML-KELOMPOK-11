"""Halaman, grafik kecil dan pembacaan tabel untuk laporan kelompok. Gaya mengikuti academic_report."""
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth

from academic_report import (AMBER, B, BLUE, BOLD, H, INK, M, MUTED, PAPER, RULE, SANS, SERIF, TEAL, W, Page)

TOTAL = 15
GREY = "#9DB2BD"


class Sheet(Page):
    """Halaman laporan gabungan. Semua metode teks dan tabel diwarisi dari Page."""

    def __init__(self, canvas, index, section, title):
        self.c, self.i = canvas, index
        self.text(M, 38, "TELKOM UNIVERSITY    /    MACHINE LEARNING", 9, BOLD, TEAL)
        self.text(W-M, 38, "KELOMPOK 11    /    UAS", 9, BOLD, BLUE, True)
        self.rule(51)
        self.text(M, 80, section.upper(), 10, BOLD, AMBER)
        size = 23
        while stringWidth(title, SERIF, size) > B:
            size -= .5
        self.text(M, 109, title, size, SERIF)
        self.y = 130
        canvas.bookmarkPage("s"+str(index))
        canvas.addOutlineEntry(title, "s"+str(index))
        self.rule(786)
        self.text(M, 806, "LAPORAN KELOMPOK    /    HABIBIE DAN AZMI", 8, BOLD, MUTED)
        self.text(W-M, 806, f"{index:02}   /   {TOTAL:02}", 9, BOLD, TEAL, True)

    def para(self, s, size=10, color=INK):
        super().para(s, size, color)
        self.y -= 2

    def head(self, s):
        self.y += 4
        self.text(M, self.y, s, 12.5, BOLD, TEAL)
        self.y += 18

    def small(self, s):
        self.para(s, 8.8, MUTED)

    def wrapped(self, headers, rows, widths, size=8.8):
        """Tabel dengan teks yang dilipat di dalam sel."""
        widths = [B*w/sum(widths) for w in widths]
        self.y -= 4
        for i, row in enumerate([headers, *rows]):
            cells = [simpleSplit(str(v), BOLD if i == 0 or j == 0 else SANS, size, w-12)
                     for j, (v, w) in enumerate(zip(row, widths, strict=True))]
            height = max(len(c) for c in cells)*size*1.3+9
            self.rect(M, self.y, B, height, BLUE if not i else PAPER if i % 2 else "#FFFFFF")
            x = M
            for j, (lines, w) in enumerate(zip(cells, widths)):
                for n, line in enumerate(lines):
                    self.text(x+6, self.y+5+size*(1+1.3*n), line, size, BOLD if i == 0 or j == 0 else SANS,
                              "#FFFFFF" if not i else INK)
                x += w
            self.y += height
        self.rule(self.y)
        self.y += 16

    def table(self, headers, rows, widths, size=9.4, line=21, left=(0,)):
        """Kecilkan huruf sampai semua sel muat, paling kecil 7,6 poin."""
        inner = [B*w/sum(widths)-10 for w in widths]
        while size > 7.6 and any(stringWidth(str(v), BOLD if i == 0 or j == 0 else SANS, size) > inner[j]
                                 for i, row in enumerate([headers, *rows]) for j, v in enumerate(row)):
            size -= .2
        super().table(headers, rows, widths, size, line, left)

    def _axes(self, height, low, high, ticks, label):
        top = self.y+6
        for t in ticks:
            y = top+height*(1-(t-low)/(high-low))
            self.c.setStrokeColor(HexColor(RULE))
            self.c.setLineWidth(.5)
            self.c.line(M+36, H-y, W-M, H-y)
            self.text(M+31, y+3, label(t), 8, SANS, MUTED, True)
        return top

    def lines(self, x_labels, series, height, low, high, ticks, label, x_title):
        """Grafik garis. series = [(nama, nilai, warna)]. Nama ditulis di ujung kanan garis."""
        top = self._axes(height, low, high, ticks, label)
        left, right = M+50, W-M-118
        xs = [left+(right-left)*i/(len(x_labels)-1) for i in range(len(x_labels))]
        for x, name in zip(xs, x_labels):
            self.text(x+8, top+height+13, name, 8, SANS, MUTED, True)
        ends = []
        for name, values, color in series:
            ys = [top+height*(1-(v-low)/(high-low)) for v in values]
            self.c.setStrokeColor(HexColor(color))
            self.c.setLineWidth(2)
            for a in range(len(xs)-1):
                self.c.line(xs[a], H-ys[a], xs[a+1], H-ys[a+1])
            self.c.setFillColor(HexColor(color))
            for x, y in zip(xs, ys):
                self.c.circle(x, H-y, 2.6, stroke=0, fill=1)
            ends.append([ys[-1], name, color])
        ends.sort()
        for a, b in zip(ends, ends[1:]):
            b[0] = max(b[0], a[0]+12)
        for y, name, color in ends:
            self.text(right+9, y+3, name, 8.6, BOLD, color)
        self.text(left, top+height+27, x_title, 8.4, SANS, MUTED)
        self.y = top+height+42

    def bars(self, rows, limit, label, name_width=150, thick=13, color=TEAL):
        """Batang mendatar. rows = [(nama, nilai, warna atau None)]."""
        for name, value, shade in rows:
            self.text(M, self.y+thick-3, name, 8.8, SANS, INK)
            length = max((B-name_width-60)*value/limit, 1)
            self.rect(M+name_width, self.y+1, length, thick-3, shade or color)
            self.text(M+name_width+length+6, self.y+thick-3, label(value), 8.8, BOLD, INK)
            self.y += thick+3
        self.y += 10

    def finish(self):
        if self.y > 790:
            raise ValueError(f"Halaman {self.i} melewati margin ({self.y:.0f})")
        self.c.showPage()
