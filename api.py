"""FastAPI web service for NIMA image quality scoring."""
from __future__ import annotations

import io
import base64
import tempfile
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

from scorer import NIMAScorer
from classical_metrics import compute as compute_classical

app = FastAPI(title="NIMA Image Quality API", version="1.0")
scorer = NIMAScorer()


def _read_image(upload: UploadFile, data: bytes) -> Path:
    if not upload.content_type or not upload.content_type.startswith("image/"):
        raise HTTPException(400, f"{upload.filename}: not an image")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, f"{upload.filename}: could not decode image")
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name, "JPEG")
    return Path(tmp.name)


def _format_result(filename: str, thumbnail_b64: str, result, classical) -> dict:
    return {
        "filename": filename,
        "thumbnail": thumbnail_b64,
        "aesthetic_score": round(result.aesthetic_score, 4),
        "aesthetic_std": round(result.aesthetic_std, 4),
        "technical_score": round(result.technical_score, 4),
        "technical_std": round(result.technical_std, 4),
        "aesthetic_distribution": [round(x, 6) for x in result.aesthetic_distribution],
        "technical_distribution": [round(x, 6) for x in result.technical_distribution],
        "classical": {
            "sharpness": classical.sharpness,
            "sharpness_score": classical.sharpness_score,
            "noise": classical.noise,
            "noise_score": classical.noise_score,
            "exposure_mean": classical.exposure_mean,
            "underexposed_pct": classical.underexposed_pct,
            "overexposed_pct": classical.overexposed_pct,
            "exposure_score": classical.exposure_score,
            "contrast": classical.contrast,
            "contrast_score": classical.contrast_score,
            "colorfulness": classical.colorfulness,
            "colorfulness_score": classical.colorfulness_score,
            "dominant_colors": classical.dominant_colors,
        },
    }


def _make_thumbnail(data: bytes) -> str:
    img = Image.open(io.BytesIO(data))
    # Apply EXIF orientation before anything else so rotation is correct
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    w, h = img.size
    min_dim = 400
    if min(w, h) < min_dim:
        scale = min_dim / min(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.thumbnail((600, 800))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_UI


@app.post("/score")
async def score_image(file: UploadFile = File(...)):
    data = await file.read()
    tmp = _read_image(file, data)
    try:
        result = scorer.score(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return _format_result(file.filename, _make_thumbnail(data), result, compute_classical(img))


@app.post("/score-batch")
async def score_batch(files: List[UploadFile] = File(...)):
    if len(files) > 50:
        raise HTTPException(400, "Maximum 50 images per batch")
    datas, tmps = [], []
    try:
        for f in files:
            d = await f.read()
            datas.append(d)
            tmps.append(_read_image(f, d))
        results = scorer.score_batch(tmps)
    finally:
        for t in tmps:
            t.unlink(missing_ok=True)
    output = []
    for f, d, r in zip(files, datas, results):
        img = Image.open(io.BytesIO(d))
        img = ImageOps.exif_transpose(img).convert("RGB")
        output.append(_format_result(f.filename, _make_thumbnail(d), r, compute_classical(img)))
    return output


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NIMA Image Quality Scorer</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, -apple-system, sans-serif; background: #0a0a0f; color: #e0e0e0; min-height: 100vh; }

    /* ── Header ── */
    header { background: #13131d; border-bottom: 1px solid #22223a; padding: 1rem 2rem; display: flex; align-items: center; gap: 1.5rem; }
    header h1 { font-size: 1.2rem; font-weight: 700; color: #fff; }
    header p  { font-size: 0.8rem; color: #666; margin-top: 0.15rem; }

    /* ── Layout ── */
    main { max-width: 1100px; margin: 2rem auto; padding: 0 1.5rem; }
    section { margin-bottom: 1.5rem; }

    /* ── Upload card ── */
    .upload-card { background: #13131d; border: 1px solid #22223a; border-radius: 12px; padding: 1.5rem; }
    .drop-zone { border: 2px dashed #2e2e50; border-radius: 8px; padding: 2.5rem 1rem; text-align: center; cursor: pointer; transition: border-color .2s, background .2s; }
    .drop-zone:hover, .drop-zone.over { border-color: #7c6fcd; background: #14132a; }
    .drop-zone input[type=file] { display: none; }
    .drop-zone label { cursor: pointer; display: block; }
    .drop-zone .dz-icon { font-size: 2rem; margin-bottom: 0.4rem; }
    .drop-zone p { color: #777; font-size: 0.88rem; }
    .drop-zone p strong { color: #bbb; }
    #fileQueue { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
    .fq-chip { background: #1e1e30; border: 1px solid #2a2a45; border-radius: 20px; padding: 0.25rem 0.7rem; font-size: 0.78rem; color: #aaa; display: flex; align-items: center; gap: 0.4rem; }
    .fq-chip button { background: none; border: none; color: #555; cursor: pointer; font-size: 0.9rem; line-height: 1; padding: 0; }
    .fq-chip button:hover { color: #f87171; }
    .upload-actions { margin-top: 1rem; display: flex; align-items: center; gap: 1rem; }
    .btn { background: #7c6fcd; color: #fff; border: none; padding: 0.6rem 1.6rem; border-radius: 7px; font-size: 0.9rem; font-weight: 600; cursor: pointer; transition: background .2s; }
    .btn:hover { background: #6a5db5; }
    .btn:disabled { background: #252535; color: #444; cursor: not-allowed; }
    .btn-ghost { background: transparent; border: 1px solid #2e2e50; color: #888; }
    .btn-ghost:hover { border-color: #7c6fcd; color: #c4b9ff; background: transparent; }
    .spinner { display: none; width: 18px; height: 18px; border: 2px solid #333; border-top-color: #7c6fcd; border-radius: 50%; animation: spin .7s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    #progressWrap { display: none; margin-top: 1rem; }
    #progressBar { height: 4px; background: #1e1e30; border-radius: 2px; overflow: hidden; }
    #progressFill { height: 100%; background: #7c6fcd; border-radius: 2px; transition: width .3s; width: 0%; }
    #progressLabel { font-size: 0.75rem; color: #666; margin-top: 0.3rem; }
    .error-msg { color: #f87171; background: #2a1212; border: 1px solid #4a1a1a; padding: 0.7rem 1rem; border-radius: 6px; margin-top: 1rem; display: none; font-size: 0.85rem; }

    /* ── Toolbar ── */
    .toolbar { display: flex; align-items: center; gap: 0.7rem; flex-wrap: wrap; }
    .toolbar-label { font-size: 0.78rem; color: #555; text-transform: uppercase; letter-spacing: .06em; }
    .sort-btn { background: #13131d; border: 1px solid #22223a; color: #888; border-radius: 6px; padding: 0.4rem 0.9rem; font-size: 0.82rem; cursor: pointer; transition: all .15s; }
    .sort-btn:hover { border-color: #7c6fcd; color: #c4b9ff; }
    .sort-btn.active { background: #1e1a38; border-color: #7c6fcd; color: #c4b9ff; font-weight: 600; }
    .sort-dir { background: #13131d; border: 1px solid #22223a; color: #777; border-radius: 6px; padding: 0.4rem 0.7rem; font-size: 0.88rem; cursor: pointer; }
    .sort-dir:hover { border-color: #7c6fcd; color: #c4b9ff; }
    #resultCount { font-size: 0.8rem; color: #555; margin-left: auto; }

    /* ── Results grid ── */
    #resultsGrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 1.2rem; }
    .result-card { background: #13131d; border: 1px solid #22223a; border-radius: 10px; overflow: hidden; cursor: pointer; transition: border-color .15s, transform .15s; position: relative; }
    .result-card:hover { border-color: #7c6fcd; transform: translateY(-2px); }
    .result-card .thumb-wrap { position: relative; aspect-ratio: 3/4; background: #0a0a14; overflow: hidden; }
    .result-card .thumb-wrap img { width: 100%; height: 100%; object-fit: cover; object-position: center; display: block; }
    .result-card .rank-badge { position: absolute; top: 6px; left: 6px; background: rgba(0,0,0,.65); color: #fff; font-size: 0.7rem; font-weight: 700; padding: 2px 7px; border-radius: 10px; }
    .result-card .card-body { padding: 0.75rem; }
    .result-card .filename { font-size: 0.75rem; color: #666; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-bottom: 0.5rem; }
    .score-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; }
    .score-row .sr-label { font-size: 0.68rem; color: #555; text-transform: uppercase; letter-spacing: .05em; }
    .score-row .sr-val { font-size: 0.95rem; font-weight: 700; }
    .sr-aes { color: #a78bfa; }
    .sr-tech { color: #60a5fa; }
    .mini-bar-track { height: 3px; background: #1e1e30; border-radius: 2px; margin-top: 3px; }
    .mini-bar-fill { height: 100%; border-radius: 2px; }
    .pill-sm { display: inline-block; font-size: 0.65rem; font-weight: 700; padding: 1px 6px; border-radius: 8px; margin-top: 0.3rem; }
    .ph { background: #14291f; color: #4ade80; border: 1px solid #1e4a30; }
    .pm { background: #2a1f08; color: #fbbf24; border: 1px solid #4a3510; }
    .pl { background: #2a1212; color: #f87171; border: 1px solid #4a1a1a; }
    .active-sort-glow { box-shadow: 0 0 0 1px #7c6fcd44; }

    /* ── Detail modal ── */
    #modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.75); z-index: 100; padding: 1rem; overflow-y: auto; }
    #modal.open { display: flex; align-items: flex-start; justify-content: center; }
    .modal-box { background: #13131d; border: 1px solid #22223a; border-radius: 14px; width: 100%; max-width: 780px; margin: auto; overflow: hidden; }
    .modal-header { display: flex; align-items: center; justify-content: space-between; padding: 1rem 1.4rem; border-bottom: 1px solid #1e1e30; }
    .modal-header h2 { font-size: 0.95rem; color: #fff; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 80%; }
    .modal-close { background: none; border: none; color: #666; font-size: 1.4rem; cursor: pointer; line-height: 1; }
    .modal-close:hover { color: #fff; }
    .modal-body { display: grid; grid-template-columns: 200px 1fr; gap: 0; }
    .modal-img { padding: 1.2rem; }
    .modal-img img { width: 100%; border-radius: 8px; object-fit: cover; }
    .modal-scores { padding: 1.2rem 1.4rem 1.2rem 0; }
    .summary-row { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-bottom: 1rem; }
    .sc { background: #0d0d14; border: 1px solid #1e1e30; border-radius: 8px; padding: 0.9rem 1rem; }
    .sc .sc-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: .08em; color: #555; margin-bottom: 0.3rem; }
    .sc .sc-num { font-size: 2rem; font-weight: 800; line-height: 1; }
    .sc .sc-num .sc-denom { font-size: 0.85rem; font-weight: 400; color: #444; }
    .sc .sc-meta { font-size: 0.72rem; color: #555; margin-top: 0.25rem; }
    .gauge-track { height: 6px; background: #1e1e2e; border-radius: 3px; overflow: hidden; margin-top: 0.5rem; }
    .gauge-fill { height: 100%; border-radius: 3px; transition: width .5s; }
    .detail-panels { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
    .dp { background: #0d0d14; border: 1px solid #1e1e30; border-radius: 8px; padding: 0.85rem; }
    .dp .dp-title { font-size: 0.68rem; text-transform: uppercase; letter-spacing: .07em; color: #444; margin-bottom: 0.7rem; }
    .dist-bars { display: flex; gap: 3px; align-items: flex-end; height: 64px; }
    .db-col { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 2px; position: relative; }
    .db-bar { width: 100%; border-radius: 2px 2px 0 0; min-height: 2px; }
    .db-tick { font-size: 0.56rem; color: #444; }
    .db-tip { display: none; position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%); background: #222; color: #ddd; font-size: 0.65rem; padding: 2px 5px; border-radius: 3px; white-space: nowrap; pointer-events: none; }
    .db-col:hover .db-tip { display: block; }
    .db-col:hover .db-bar { opacity: 1 !important; }
    .stats-strip { display: grid; grid-template-columns: repeat(3,1fr); gap: 0.4rem; margin-top: 0.6rem; }
    .ss-box { background: #0a0a0f; border: 1px solid #1a1a25; border-radius: 5px; padding: 0.4rem 0.5rem; }
    .ss-box .ss-l { font-size: 0.6rem; color: #444; text-transform: uppercase; letter-spacing: .05em; }
    .ss-box .ss-v { font-size: 0.9rem; font-weight: 700; margin-top: 0.1rem; }

    /* Classical metrics panel */
    .classical-panel { border-top: 1px solid #1e1e30; padding: 1.2rem 1.4rem; }
    .classical-panel .cp-title { font-size: 0.72rem; text-transform: uppercase; letter-spacing: .08em; color: #444; margin-bottom: 1rem; }
    .cm-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.6rem; margin-bottom: 1rem; }
    .cm-row { background: #0d0d14; border: 1px solid #1a1a25; border-radius: 7px; padding: 0.65rem 0.8rem; }
    .cm-row .cm-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: .06em; color: #555; margin-bottom: 0.35rem; display: flex; justify-content: space-between; }
    .cm-row .cm-label span { color: #777; font-size: 0.7rem; font-weight: 600; letter-spacing: 0; text-transform: none; }
    .cm-bar-track { height: 5px; background: #1a1a25; border-radius: 3px; overflow: hidden; }
    .cm-bar-fill  { height: 100%; border-radius: 3px; transition: width .5s; }
    .cm-sub { font-size: 0.65rem; color: #555; margin-top: 0.3rem; }
    .palette-row { display: flex; align-items: center; gap: 0.5rem; margin-top: 0.2rem; }
    .swatch { width: 22px; height: 22px; border-radius: 4px; border: 1px solid rgba(255,255,255,.08); flex-shrink: 0; }
    .swatch-label { font-size: 0.65rem; color: #666; font-family: monospace; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>NIMA Image Quality Scorer</h1>
      <p>Neural Image Assessment — Aesthetic &amp; Technical quality</p>
    </div>
  </header>
  <main>
    <!-- Upload -->
    <section>
      <div class="upload-card">
        <div class="drop-zone" id="dropZone">
          <label for="fileInput">
            <div class="dz-icon">🖼️</div>
            <p><strong>Click to select</strong> or drag &amp; drop images</p>
            <p style="margin-top:.3rem">JPEG · PNG · WebP &nbsp;·&nbsp; up to 50 images at once</p>
          </label>
          <input type="file" id="fileInput" accept="image/*" multiple>
        </div>
        <div id="fileQueue"></div>
        <div class="upload-actions">
          <button class="btn" id="analyzeBtn" disabled>Analyze</button>
          <button class="btn btn-ghost" id="clearBtn" style="display:none">Clear all</button>
          <div class="spinner" id="spinner"></div>
        </div>
        <div id="progressWrap">
          <div id="progressBar"><div id="progressFill"></div></div>
          <div id="progressLabel"></div>
        </div>
        <div class="error-msg" id="errorMsg"></div>
      </div>
    </section>

    <!-- Toolbar + results -->
    <section id="resultsSection" style="display:none">
      <div class="toolbar" style="margin-bottom:1rem">
        <span class="toolbar-label">Sort by</span>
        <button class="sort-btn active" data-key="aesthetic_score">Aesthetic</button>
        <button class="sort-btn" data-key="technical_score">Technical</button>
        <button class="sort-btn" data-key="blended_score">Blended 50/50</button>
        <button class="sort-btn" data-key="filename">Filename</button>
        <button class="sort-dir" id="sortDir" title="Toggle direction">↓</button>
        <span id="resultCount"></span>
      </div>
      <div id="resultsGrid"></div>
    </section>
  </main>

  <!-- Detail modal -->
  <div id="modal">
    <div class="modal-box">
      <div class="modal-header">
        <h2 id="modalTitle"></h2>
        <button class="modal-close" id="modalClose">✕</button>
      </div>
      <div class="modal-body">
        <div class="modal-img"><img id="modalImg" src="" alt=""></div>
        <div class="modal-scores">
          <div class="summary-row">
            <div class="sc">
              <div class="sc-label">Aesthetic</div>
              <div class="sc-num"><span id="mAesNum">—</span><span class="sc-denom">/10</span></div>
              <div class="sc-meta" id="mAesMeta"></div>
              <div id="mAesPill"></div>
              <div class="gauge-track"><div class="gauge-fill" id="mAesGauge"></div></div>
            </div>
            <div class="sc">
              <div class="sc-label">Technical</div>
              <div class="sc-num"><span id="mTechNum">—</span><span class="sc-denom">/10</span></div>
              <div class="sc-meta" id="mTechMeta"></div>
              <div id="mTechPill"></div>
              <div class="gauge-track"><div class="gauge-fill" id="mTechGauge"></div></div>
            </div>
          </div>
          <div class="detail-panels">
            <div class="dp">
              <div class="dp-title">Aesthetic distribution</div>
              <div class="dist-bars" id="mAesDist"></div>
              <div class="stats-strip" id="mAesStats"></div>
            </div>
            <div class="dp">
              <div class="dp-title">Technical distribution</div>
              <div class="dist-bars" id="mTechDist"></div>
              <div class="stats-strip" id="mTechStats"></div>
            </div>
          </div>
        </div>
      </div>
      <div class="classical-panel">
        <div class="cp-title">Classical signal metrics</div>
        <div class="cm-grid" id="mClassical"></div>
        <div style="font-size:.7rem;color:#444">Dominant palette</div>
        <div class="palette-row" id="mPalette" style="margin-top:.5rem"></div>
      </div>
    </div>
  </div>

  <script>
  (() => {
    // ── State ──────────────────────────────────────────────
    let files = [];          // File objects queued
    let results = [];        // scored items from API
    let sortKey = 'aesthetic_score';
    let sortAsc = false;     // descending by default

    // ── DOM refs ───────────────────────────────────────────
    const dropZone    = document.getElementById('dropZone');
    const fileInput   = document.getElementById('fileInput');
    const fileQueue   = document.getElementById('fileQueue');
    const analyzeBtn  = document.getElementById('analyzeBtn');
    const clearBtn    = document.getElementById('clearBtn');
    const spinner     = document.getElementById('spinner');
    const progressWrap= document.getElementById('progressWrap');
    const progressFill= document.getElementById('progressFill');
    const progressLabel=document.getElementById('progressLabel');
    const errorMsg    = document.getElementById('errorMsg');
    const resultsSection = document.getElementById('resultsSection');
    const resultsGrid = document.getElementById('resultsGrid');
    const resultCount = document.getElementById('resultCount');
    const sortDir     = document.getElementById('sortDir');
    const modal       = document.getElementById('modal');

    // ── Drag & drop ─────────────────────────────────────────
    dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('over'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('over'));
    dropZone.addEventListener('drop', e => {
      e.preventDefault(); dropZone.classList.remove('over');
      addFiles([...e.dataTransfer.files]);
    });
    fileInput.addEventListener('change', () => { addFiles([...fileInput.files]); fileInput.value = ''; });

    function addFiles(newFiles) {
      const imgs = newFiles.filter(f => f.type.startsWith('image/'));
      imgs.forEach(f => { if (!files.find(x => x.name === f.name && x.size === f.size)) files.push(f); });
      renderQueue();
    }

    function renderQueue() {
      fileQueue.innerHTML = '';
      files.forEach((f, i) => {
        const chip = document.createElement('div');
        chip.className = 'fq-chip';
        chip.innerHTML = '<span>' + escHtml(f.name) + '</span><button data-i="' + i + '" title="Remove">✕</button>';
        chip.querySelector('button').addEventListener('click', () => { files.splice(i, 1); renderQueue(); });
        fileQueue.appendChild(chip);
      });
      analyzeBtn.disabled = files.length === 0;
      clearBtn.style.display = files.length ? '' : 'none';
    }

    clearBtn.addEventListener('click', () => {
      files = [];
      results = [];
      renderQueue();
      resultsSection.style.display = 'none';
      resultsGrid.innerHTML = '';
      progressWrap.style.display = 'none';
      progressFill.style.width = '0%';
    });

    // ── Analyze ─────────────────────────────────────────────
    analyzeBtn.addEventListener('click', async () => {
      if (!files.length) return;
      analyzeBtn.disabled = true;
      spinner.style.display = 'block';
      errorMsg.style.display = 'none';

      const CHUNK = 10;  // score in chunks to show progress
      const total = files.length;
      let done = 0;
      results = [];

      progressWrap.style.display = 'block';
      progressFill.style.width = '0%';

      try {
        for (let i = 0; i < files.length; i += CHUNK) {
          const chunk = files.slice(i, i + CHUNK);
          const fd = new FormData();
          chunk.forEach(f => fd.append('files', f));
          const res = await fetch(chunk.length === 1 ? '/score-batch' : '/score-batch', { method: 'POST', body: fd });
          if (!res.ok) { const e = await res.json(); throw new Error(e.detail || 'Scoring failed'); }
          const batch = await res.json();
          results.push(...batch);
          done += chunk.length;
          const pct = Math.round(done / total * 100);
          progressFill.style.width = pct + '%';
          progressLabel.textContent = done + ' / ' + total + ' images scored';
          renderGrid();
        }
        progressLabel.textContent = total + ' images scored';
        resultsSection.style.display = '';
      } catch (e) {
        errorMsg.textContent = e.message;
        errorMsg.style.display = 'block';
      } finally {
        analyzeBtn.disabled = false;
        spinner.style.display = 'none';
      }
    });

    // ── Sort ─────────────────────────────────────────────────
    document.querySelectorAll('.sort-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.sort-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        sortKey = btn.dataset.key;
        renderGrid();
      });
    });
    sortDir.addEventListener('click', () => {
      sortAsc = !sortAsc;
      sortDir.textContent = sortAsc ? '↑' : '↓';
      renderGrid();
    });

    // ── Render grid ──────────────────────────────────────────
    function itemScore(item, key) {
      if (key === 'blended_score') return (item.aesthetic_score + item.technical_score) / 2;
      return item[key];
    }

    function sortedResults() {
      return [...results].sort((a, b) => {
        if (sortKey === 'filename') {
          const cmp = a.filename.localeCompare(b.filename);
          return sortAsc ? cmp : -cmp;
        }
        const av = itemScore(a, sortKey), bv = itemScore(b, sortKey);
        return sortAsc ? av - bv : bv - av;
      });
    }

    function renderGrid() {
      const sorted = sortedResults();
      resultCount.textContent = sorted.length + ' image' + (sorted.length !== 1 ? 's' : '');
      resultsGrid.innerHTML = '';
      sorted.forEach((item, rank) => {
        const avg = (item.aesthetic_score + item.technical_score) / 2;
        const activeScore = sortKey === 'avg_score' ? avg
          : sortKey === 'filename' ? item.aesthetic_score
          : item[sortKey];
        const isAes  = sortKey === 'aesthetic_score' || sortKey === 'avg_score' || sortKey === 'filename';

        const card = document.createElement('div');
        card.className = 'result-card' + (sortKey !== 'filename' ? ' active-sort-glow' : '');
        card.innerHTML =
          '<div class="thumb-wrap">' +
            '<img src="' + item.thumbnail + '" alt="">' +
            '<span class="rank-badge">#' + (rank + 1) + '</span>' +
          '</div>' +
          '<div class="card-body">' +
            '<div class="filename" title="' + escHtml(item.filename) + '">' + escHtml(item.filename) + '</div>' +
            '<div class="score-row">' +
              '<span class="sr-label">Aesthetic</span>' +
              '<span class="sr-val sr-aes">' + item.aesthetic_score.toFixed(2) + '</span>' +
            '</div>' +
            '<div class="mini-bar-track"><div class="mini-bar-fill" style="width:' + pct(item.aesthetic_score) + '%;background:#a78bfa"></div></div>' +
            '<div class="score-row" style="margin-top:.4rem">' +
              '<span class="sr-label">Technical</span>' +
              '<span class="sr-val sr-tech">' + item.technical_score.toFixed(2) + '</span>' +
            '</div>' +
            '<div class="mini-bar-track"><div class="mini-bar-fill" style="width:' + pct(item.technical_score) + '%;background:#60a5fa"></div></div>' +
            '<div style="margin-top:.4rem">' +
              pill(item.aesthetic_score, 'Aes') + ' ' + pill(item.technical_score, 'Tech') +
            '</div>' +
          '</div>';
        card.addEventListener('click', () => openModal(item));
        resultsGrid.appendChild(card);
      });
    }

    function pct(score) { return ((score - 1) / 9 * 100).toFixed(1); }
    function pillClass(s) { return s >= 6.5 ? 'ph' : s >= 5.0 ? 'pm' : 'pl'; }
    function pillText(s) { return s >= 6.5 ? 'High' : s >= 5.0 ? 'Med' : 'Low'; }
    function pill(s, prefix) { return '<span class="pill-sm ' + pillClass(s) + '">' + prefix + ' ' + pillText(s) + '</span>'; }
    function gaugeColor(s) { return s >= 6.5 ? '#4ade80' : s >= 5.0 ? '#fbbf24' : '#f87171'; }

    // ── Modal ────────────────────────────────────────────────
    function openModal(item) {
      document.getElementById('modalTitle').textContent = item.filename;
      document.getElementById('modalImg').src = item.thumbnail;

      setModalScore('mAes', item.aesthetic_score, item.aesthetic_std, '#a78bfa');
      setModalScore('mTech', item.technical_score, item.technical_std, '#60a5fa');
      renderModalDist('mAesDist', 'mAesStats', item.aesthetic_distribution, '#a78bfa');
      renderModalDist('mTechDist', 'mTechStats', item.technical_distribution, '#60a5fa');
      renderClassical(item.classical);

      modal.classList.add('open');
    }

    function renderClassical(c) {
      const metrics = [
        { label: 'Sharpness', score: c.sharpness_score, color: '#60a5fa',
          sub: 'Laplacian variance: ' + c.sharpness.toFixed(0) },
        { label: 'Low noise', score: c.noise_score, color: '#34d399',
          sub: 'Estimated σ: ' + c.noise.toFixed(2) + ' (lower = cleaner)' },
        { label: 'Exposure', score: c.exposure_score, color: '#fbbf24',
          sub: 'Mean lum: ' + c.exposure_mean.toFixed(0) + ' · Under: ' + c.underexposed_pct.toFixed(1) + '% · Over: ' + c.overexposed_pct.toFixed(1) + '%' },
        { label: 'Contrast', score: c.contrast_score, color: '#f472b6',
          sub: 'Luminance std dev: ' + c.contrast.toFixed(1) },
        { label: 'Colorfulness', score: c.colorfulness_score, color: '#fb923c',
          sub: 'Hasler & Süsstrunk: ' + c.colorfulness.toFixed(1) },
      ];

      document.getElementById('mClassical').innerHTML = metrics.map(m => {
        const w = ((m.score / 10) * 100).toFixed(1);
        const scoreColor = m.score >= 7 ? '#4ade80' : m.score >= 4.5 ? '#fbbf24' : '#f87171';
        return '<div class="cm-row">' +
          '<div class="cm-label">' + m.label + '<span style="color:' + scoreColor + '">' + m.score.toFixed(1) + '/10</span></div>' +
          '<div class="cm-bar-track"><div class="cm-bar-fill" style="width:' + w + '%;background:' + m.color + '"></div></div>' +
          '<div class="cm-sub">' + m.sub + '</div>' +
          '</div>';
      }).join('');

      document.getElementById('mPalette').innerHTML = c.dominant_colors.map(hex =>
        '<div style="display:flex;align-items:center;gap:.35rem">' +
        '<div class="swatch" style="background:' + hex + '"></div>' +
        '<span class="swatch-label">' + hex + '</span>' +
        '</div>'
      ).join('');
    }

    function setModalScore(prefix, score, std, color) {
      document.getElementById(prefix + 'Num').textContent = score.toFixed(2);
      document.getElementById(prefix + 'Meta').textContent =
        '\\u00b1' + std.toFixed(2) + '  CI [' + Math.max(1, score-std).toFixed(1) + '\\u2013' + Math.min(10, score+std).toFixed(1) + ']';
      const pc = pillClass(score);
      document.getElementById(prefix + 'Pill').innerHTML =
        '<span class="pill-sm ' + pc + '" style="margin-top:.3rem;display:inline-block">' + pillText(score) + '</span>';
      const gauge = document.getElementById(prefix + 'Gauge');
      gauge.style.width = pct(score) + '%';
      gauge.style.background = gaugeColor(score);
    }

    function renderModalDist(barId, statsId, dist, color) {
      const max = Math.max(...dist);
      const peakIdx = dist.indexOf(max);
      document.getElementById(barId).innerHTML = dist.map((v, i) => {
        const h = Math.round((v / max) * 58);
        const isPeak = i === peakIdx;
        return '<div class="db-col">' +
          '<span class="db-tip">' + (v*100).toFixed(1) + '%</span>' +
          '<div class="db-bar" style="height:' + h + 'px;background:' + color + ';opacity:' + (isPeak ? 1 : 0.45) + '"></div>' +
          '<span class="db-tick">' + (i+1) + '</span>' +
          '</div>';
      }).join('');

      let cumLow = 0, cumHigh = 0;
      dist.forEach((v, i) => { if (i < 4) cumLow += v; if (i >= 7) cumHigh += v; });
      document.getElementById(statsId).innerHTML =
        '<div class="ss-box"><div class="ss-l">Peak</div><div class="ss-v">' + (peakIdx+1) + ' <small style="color:#555">(' + (max*100).toFixed(1) + '%)</small></div></div>' +
        '<div class="ss-box"><div class="ss-l">Low 1–4</div><div class="ss-v" style="color:#f87171">' + (cumLow*100).toFixed(1) + '%</div></div>' +
        '<div class="ss-box"><div class="ss-l">High 8–10</div><div class="ss-v" style="color:#4ade80">' + (cumHigh*100).toFixed(1) + '%</div></div>';
    }

    document.getElementById('modalClose').addEventListener('click', () => modal.classList.remove('open'));
    modal.addEventListener('click', e => { if (e.target === modal) modal.classList.remove('open'); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') modal.classList.remove('open'); });

    function escHtml(s) {
      return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }
  })();
  </script>
</body>
</html>
"""
