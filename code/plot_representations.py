"""Halaman lokal untuk membandingkan dua sumbu pertama, tanpa ID pelanggan."""
import json

import numpy as np
import polars as pl


def dashboard(out, metrics):
    data = {}
    for cutoff in (540, 630):
        folder = out / str(cutoff)
        ids = pl.read_parquet(folder / "sample_check.parquet")

        def subset(name, cols):
            df = pl.read_parquet(folder / f"{name}.parquet", columns=["customer_id", *cols])
            return ids.join(df, on="customer_id", how="left", validate="1:1",
                            maintain_order="left").select(cols).to_numpy()

        orders = subset("raw", ["frequency"])[:, 0]
        groups = np.digitize(orders, [1, 10, 30]).tolist()
        for row in metrics:
            if row["cutoff"] != cutoff:
                continue
            method = row["method"]
            key = row["feature_set"]
            axes = ["pc01", "pc02"] if method == "pca" else ["umap1", "umap2"]
            coords = subset(key+"_"+method, axes)
            values = [[round(float(a), 4), round(float(b), 4), g]
                      for (a, b), g in zip(coords, groups)]
            data[f"{cutoff}-{key}-{method}"] = dict(row, points=values)
    html = PAGE.replace("DATA_HERE", json.dumps(data, separators=(",", ":"), allow_nan=False))
    (out / "perbandingan.html").write_text(html, encoding="utf-8")


PAGE = """<!doctype html>
<html lang="id"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perilaku pelanggan · PCA dan UMAP</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f7;color:#17314a;font:16px/1.55 system-ui;margin:0}
main{width:min(1190px,94%);margin:32px auto}header{display:flex;gap:20px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:.12em 0}h2,p{margin:.4em 0}
small{color:#32685f;letter-spacing:.1em;font-weight:700}p{max-width:86ch}select,button{font:inherit;color:inherit;border:1px solid #b9c9cf;background:white;border-radius:8px;padding:7px 12px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}button{cursor:pointer;font-size:14px}button[aria-pressed=true]{border-color:#143855;box-shadow:inset 0 0 0 1px #143855}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
section{display:grid;grid-template-columns:1fr 1fr;gap:18px}article{background:white;border:1px solid #d9e1e6;border-radius:14px;min-width:0;padding:16px 20px}article p,footer{font-size:14px;color:#465b69}
canvas{display:block;width:100%;height:auto}footer{margin:18px 0}b{color:#153c52}
@media(max-width:760px){section{grid-template-columns:1fr}}
</style><main>
<header><div><small>KELOMPOK 11 &nbsp; / &nbsp; SEGMENTASI</small><h1>Kemiripan perilaku pelanggan</h1></div>
<div><select id="day" aria-label="Periode"><option value="540">Hari 540</option><option value="630">Hari 630</option></select>
<select id="set" aria-label="Fitur"><option value="full">Fitur lengkap</option><option value="rfm">RFM</option></select></div></header>
<p>Bandingkan 2.000 pelanggan yang sama pada kedua grafik. Pilih rentang jumlah pesanan untuk menyorot pelanggan dengan tingkat aktivitas berbeda.</p>
<nav id="legend" aria-label="Jumlah pesanan"></nav>
<section><article><h2>PCA</h2><p id="pcaText"></p><canvas id="pca" width="960" height="680" aria-label="PCA komponen satu dan dua"></canvas><p id="pcaStats"></p></article>
<article><h2>UMAP</h2><p id="umapText"></p><canvas id="umap" width="960" height="680" aria-label="UMAP sumbu satu dan dua"></canvas><p id="umapStats"></p></article></section>
<footer><p id="total"></p>
<p>Warna menunjukkan jumlah pesanan hingga batas hari yang dipilih. Titik dengan koordinat sama dapat bertumpuk. Belum ada label segmen. Grafik hanya memakai dua sumbu pertama. Angka di bawah grafik memakai semua dimensi keluaran. Sumbu antarmetode dan antarperiode tidak sebanding.</p>
<p><b>Trust@15</b> menilai apakah tetangga baru juga dekat pada data standar. <b>Irisan</b> mengukur bagian dari 15 tetangga semula yang bertahan. <b>Spearman</b> menilai apakah urutan jarak pasangan pelanggan tetap serupa.</p></footer></main>
<script>
const data=DATA_HERE;
const el=id=>document.getElementById(id);
const palette=['#7c8494','#3065b4','#008975','#da6519'];
const names=['Tanpa pesanan','1–9 pesanan','10–29 pesanan','30+ pesanan','Semua'];
let focusGroup=4;
const fmt=(x,d=3)=>x.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d});
function draw(method){
 const row=data[el('day').value+'-'+el('set').value+'-'+method], points=row.points;
 const ctx=el(method).getContext('2d');ctx.clearRect(0,0,960,680);
 const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
 const left=Math.min(...xs),right=Math.max(...xs),bot=Math.min(...ys),top=Math.max(...ys);
 const scale=Math.min(870/(right-left),595/(top-bot));
 ctx.strokeStyle='#e0e9ec';ctx.lineWidth=2;ctx.strokeRect(45,28,870,595);
 let count=0;
 for(const active of [false,true])for(const [x,y,g] of points){
  if((focusGroup===4||focusGroup===g)!==active)continue;
  ctx.globalAlpha=active ? .62 : .09;ctx.fillStyle=active?palette[g]:'#66869c';
  ctx.beginPath();ctx.arc(480+(x-(right+left)/2)*scale,325-(y-(bot+top)/2)*scale,active?4.7:3,0,Math.PI*2);ctx.fill();if(active)count++;
 }
 ctx.globalAlpha=1;ctx.fillStyle='#506879';ctx.font='23px system-ui';ctx.textAlign='center';
 ctx.fillText('Sumbu 1',480,661);ctx.save();ctx.translate(25,325);ctx.rotate(-Math.PI/2);ctx.fillText('Sumbu 2',0,0);ctx.restore();
 el(method+'Text').textContent=row.inputs+' → '+row.dimensions+' dimensi · '+(method==='pca'?fmt(100*row.variance,2)+'% varians dipertahankan':fmt(row.train_rows,0)+' profil unik untuk pelatihan');
 el(method+'Stats').textContent='Trust@15  '+fmt(row.trustworthiness_15)+'   ·   Irisan  '+fmt(100*row.overlap_15,1)+'%   ·   Spearman  '+fmt(row.spearman);
 el('total').textContent=fmt(count,0)+' dari 2.000 pelanggan sampel disorot.';
}
function show(){draw('pca');draw('umap');Array.from(el('legend').children).forEach((b,g)=>b.setAttribute('aria-pressed',String(g===focusGroup)))}
names.forEach((name,g)=>{const b=document.createElement('button');if(g<4){const mark=document.createElement('i');mark.style.background=palette[g];b.append(mark)}b.append(name);b.onclick=()=>{focusGroup=g;show()};el('legend').append(b)});
el('day').onchange=el('set').onchange=show;show();
</script></html>"""
