/* Full Silicon — Interactive Reality Check, Calculator, Receipts & Quickstart */
(function () {
  "use strict";

  /* ── 1. Theme Switch ──────────────────────────────────────────────── */
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");

  function setTheme(mode) {
    if (mode === "dark") {
      root.setAttribute("data-theme", "dark");
    } else {
      root.removeAttribute("data-theme");
    }
    try {
      localStorage.setItem("full-silicon-theme", mode);
    } catch (_) {}
    if (themeBtn) {
      const isDark = mode === "dark";
      themeBtn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
      themeBtn.innerHTML = isDark
        ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"/></svg>'
        : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    }
  }

  (function initTheme() {
    let saved = null;
    try {
      saved = localStorage.getItem("full-silicon-theme");
    } catch (_) {}
    if (saved === "dark" || saved === "light") {
      setTheme(saved);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      setTheme("dark");
    } else {
      setTheme("light");
    }
  })();

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
    });
  }

  /* ── 2. Interactive Chip Flip ("What you tried before" vs "Full Silicon") ── */
  const CHIP_MODES = {
    before: {
      sub: "Normal local chat runners leave most of your Mac asleep.",
      quote:
        "It felt like a toy—so you assumed real batch AI belonged in the cloud and went back to paying per token.",
      tiles: {
        gpu: {
          state: "partial",
          status: "OVERLOADED",
          desc: "Carries every document alone, padded like a single chat window."
        },
        ane: {
          state: "idle",
          status: "ASLEEP · 0%",
          desc: "Your Mac's 16-core Neural Engine sits completely dark."
        },
        cpu: {
          state: "idle",
          status: "IDLE",
          desc: "Fast vector search stays unused while everything fights for GPU RAM."
        },
        mem: {
          state: "cliff",
          status: "HITS A WALL",
          desc: "Spills to disk and freezes your Mac the moment batches get real."
        }
      },
      stats: [
        { k: "1,000,000 docs indexed", v: "3.5 hours", note: "Stock Mac runner on M5", cls: "" },
        { k: "Scanned PDFs & tables", v: "4× slower", note: "Heavy RAM, misses tables", cls: "" },
        { k: "Large batch jobs", v: "Freezes", note: "Spills to disk at half scale", cls: "is-cliff" },
        { k: "What you end up doing", v: "Rent cloud", note: "Monthly bills + data uploads", cls: "is-cliff" }
      ],
      foot: "Measured against unpatched stock MLX on a 24 GB M5 and 48 GB M4 Pro."
    },
    full: {
      sub: "Every engine on the chip works together—inside your Mac's RAM.",
      quote:
        "The quiet thrill of finding out the Mac sitting six inches from your hands was enough all along.",
      tiles: {
        gpu: {
          state: "active",
          status: "FULL BATCHES",
          desc: "Processes long documents in tight, zero-waste batches with shared prompt memory."
        },
        ane: {
          state: "active",
          status: "16 CORES AWAKE",
          desc: "Runs shorter documents, OCR triage, and answer scoring at the same time."
        },
        cpu: {
          state: "active",
          status: "0.09 ms SEARCH",
          desc: "Searches 100,000 documents without using a single byte of GPU memory."
        },
        mem: {
          state: "governed",
          status: "ZERO SWAP",
          desc: "Holds 2× larger batches smoothly in RAM so your Mac stays quiet and responsive."
        }
      },
      stats: [
        { k: "1,000,000 docs indexed", v: "22 minutes", note: "9.5× faster · identical quality", cls: "is-pass" },
        { k: "Scanned PDFs & tables", v: "4.1× faster", note: "Higher accuracy · 4 GB less RAM", cls: "is-pass" },
        { k: "Large batch jobs", v: "2× capacity", note: "Zero disk swap · no crashes", cls: "is-pass" },
        { k: "Your cloud API bill", v: "$0.00", note: "Unplug the Wi-Fi and keep going", cls: "is-pass" }
      ],
      foot: "Every number verified locally on a 24 GB Base M5 and 48 GB M4 Pro (reproducible via make bench-showcase)."
    }
  };

  const dieBtns = document.querySelectorAll("[data-die-mode]");

  function renderDie(modeKey) {
    const d = CHIP_MODES[modeKey];
    if (!d) return;
    dieBtns.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-die-mode") === modeKey ? "true" : "false");
    });
    document.getElementById("die-sub").textContent = d.sub;
    document.getElementById("die-quote").textContent = d.quote;
    document.getElementById("die-foot").textContent = d.foot;

    Object.keys(d.tiles).forEach(function (k) {
      const t = d.tiles[k];
      const el = document.getElementById("tile-" + k);
      if (!el) return;
      el.setAttribute("data-state", t.state);
      el.querySelector(".die-tile-status").textContent = t.status;
      el.querySelector(".die-tile-desc").textContent = t.desc;
    });

    document.getElementById("die-stats").innerHTML = d.stats
      .map(function (s) {
        return (
          "<div>" +
          '<div class="die-stat-k">' + s.k + "</div>" +
          '<div class="die-stat-v mono ' + s.cls + '">' + s.v + "</div>" +
          '<div class="die-stat-note">' + s.note + "</div>" +
          "</div>"
        );
      })
      .join("");
  }

  dieBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      renderDie(btn.getAttribute("data-die-mode"));
    });
  });
  renderDie("full");

  /* ── 3. Interactive "How Fast Does YOUR Mac Finish?" Calculator ───── */
  // Strictly derived from verified README.md / docs/BENCHMARKS.md receipts:
  // Embed: 763.1 docs/s (M5, 9.50x stock -> 80.3 stock); 563.2 docs/s (M4 Pro, 6.19x stock -> 91.0 stock)
  // Hard mixed PDF OCR: 0.22 pp/s (M5, 3.06x stock -> 0.072 stock); 0.18 pp/s (M4 Pro, 4.12x stock -> 0.044 stock)
  // Structured JSON (Gemma-4 E2B): 10.5 valid docs/s (5.18x stock -> 2.03 stock)
  const MACS = {
    m5: {
      label: "24 GB Mac (M5)",
      embedFs: 763.1,
      embedStock: 80.3,
      ocrFs: 0.22,
      ocrStock: 0.072,
      jsonFs: 10.5,
      jsonStock: 2.03
    },
    m4pro: {
      label: "48 GB Mac (M4 Pro)",
      embedFs: 563.2,
      embedStock: 91.0,
      ocrFs: 0.18,
      ocrStock: 0.044,
      jsonFs: 10.5,
      jsonStock: 2.03
    }
  };

  const PRESETS = {
    docs: { embed: 1000000, ocr: 200, json: 5000 },
    legal: { embed: 500000, ocr: 1500, json: 25000 },
    archive: { embed: 250000, ocr: 4000, json: 2500 }
  };

  let curMac = "m5";
  const slEmbed = document.getElementById("slider-embed");
  const slOcr = document.getElementById("slider-ocr");
  const slJson = document.getElementById("slider-json");
  const macBtns = document.querySelectorAll("[data-calc-mac]");
  const presetBtns = document.querySelectorAll("[data-preset]");

  function fmtTime(sec) {
    if (sec <= 0) return "0 s";
    if (sec < 60) return Math.round(sec) + " s";
    const mins = sec / 60;
    if (mins < 60) return mins.toFixed(1) + " min";
    return (mins / 60).toFixed(1) + " hr";
  }

  function updateCalc() {
    const m = MACS[curMac];
    const ne = Number(slEmbed.value);
    const no = Number(slOcr.value);
    const nj = Number(slJson.value);

    const teFs = ne / m.embedFs;
    const toFs = no / m.ocrFs;
    const tjFs = nj / m.jsonFs;
    const totFs = teFs + toFs + tjFs;

    const totStock = ne / m.embedStock + no / m.ocrStock + nj / m.jsonStock;

    document.getElementById("val-embed").textContent = ne.toLocaleString() + " passages";
    document.getElementById("val-ocr").textContent = no.toLocaleString() + " hard PDF pages";
    document.getElementById("val-json").textContent = nj.toLocaleString() + " JSON rows";

    document.getElementById("sub-embed").textContent =
      fmtTime(teFs) + " on Full Silicon (vs " + fmtTime(ne / m.embedStock) + " on stock Mac tools)";
    document.getElementById("sub-ocr").textContent =
      fmtTime(toFs) + " for hard scanned tables (clean digital PDFs finish in seconds at 139–220 pp/s)";
    document.getElementById("sub-json").textContent =
      fmtTime(tjFs) + " with guaranteed-valid JSON schema (vs " + fmtTime(nj / m.jsonStock) + " stock)";

    document.getElementById("calc-fs-total").textContent = fmtTime(totFs);
    document.getElementById("calc-stock-compare").textContent =
      "vs " + fmtTime(totStock) + " on stock local tools";
    document.getElementById("calc-row-embed").textContent = fmtTime(teFs);
    document.getElementById("calc-row-ocr").textContent = fmtTime(toFs);
    document.getElementById("calc-row-json").textContent = fmtTime(tjFs);
  }

  macBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      curMac = btn.getAttribute("data-calc-mac");
      macBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      updateCalc();
    });
  });

  presetBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const p = PRESETS[btn.getAttribute("data-preset")];
      if (!p) return;
      slEmbed.value = p.embed;
      slOcr.value = p.ocr;
      slJson.value = p.json;
      presetBtns.forEach(function (b) {
        b.classList.toggle("is-active", b === btn);
      });
      updateCalc();
    });
  });

  [slEmbed, slOcr, slJson].forEach(function (sl) {
    sl.addEventListener("input", function () {
      presetBtns.forEach(function (b) {
        b.classList.remove("is-active");
      });
      updateCalc();
    });
  });
  updateCalc();

  /* ── 4. Verified Benchmark Receipts (Human-Readable + Technical Subline) ── */
  const RECEIPTS = {
    m5: {
      note: "Tested on a 24 GB Base M5 Mac vs. unpatched stock MLX — exact same models, deterministic accuracy checks.",
      rows: [
        {
          name: "Index a document library (short passages)",
          detail: "BGE-small on NanoBEIR · identical 0.8280 search quality · 2.06 GB RAM",
          fsPct: 100,
          fsText: "763 docs/s",
          stockPct: 11,
          stockText: "80 docs/s",
          mult: "9.5× faster",
          sub: "1M docs in 22 min · -0.78 GB RAM"
        },
        {
          name: "Index long documents & page images (2K tokens)",
          detail: "EmbeddingGemma-2 · 0.9430 nDCG@10 · 3.38 GB RAM",
          fsPct: 100,
          fsText: "178 docs/s",
          stockPct: 26,
          stockText: "46 docs/s",
          mult: "3.9× faster",
          sub: "3.1× faster than length-sorted stock"
        },
        {
          name: "OCR messy scanned PDFs & complex tables",
          detail: "63 mixed olmOCR & US-Gov filings · 7.94 GB RAM · 0 bytes uploaded",
          fsPct: 100,
          fsText: "0.22 pp/s",
          stockPct: 33,
          stockText: "0.07 pp/s",
          mult: "3.1× faster",
          sub: "+7.5 pp higher accuracy · -4.1 GB RAM"
        },
        {
          name: "Search 100,000 documents without using the GPU",
          detail: "Pure CPU hybrid search · 0.0 GB GPU RAM · 99.4%–100% Recall@10",
          fsPct: 100,
          fsText: "8,502 queries/s",
          stockPct: 4,
          stockText: "189 queries/s",
          mult: "45× faster",
          sub: "0.12 ms per query · GPU stays free"
        },
        {
          name: "Run a 35B-parameter MoE model on a 24 GB Mac",
          detail: "Qwen4-35B-A3B · fits in 18.91 GB peak with zero disk swap",
          fsPct: 79,
          fsText: "18.9 GB · clean",
          stockPct: 100,
          stockText: "Swap / OOM cliff",
          stockIsCliff: true,
          mult: "0 MiB swap",
          sub: "Runs cleanly on a base 24 GB Mac"
        }
      ]
    },
    m4pro: {
      note: "Tested on a 48 GB M4 Pro Mac vs. unpatched stock MLX — exact same models, deterministic accuracy checks.",
      rows: [
        {
          name: "Index a document library (short passages)",
          detail: "BGE-small on NanoBEIR · identical 0.8280 search quality · 2.40 GB RAM",
          fsPct: 100,
          fsText: "563 docs/s",
          stockPct: 16,
          stockText: "91 docs/s",
          mult: "6.2× faster",
          sub: "-1.34 GB RAM vs stock MLX"
        },
        {
          name: "OCR messy scanned PDFs & complex tables",
          detail: "63 mixed olmOCR & US-Gov filings · 8.31 GB RAM · weight-matched baseline",
          fsPct: 100,
          fsText: "0.18 pp/s",
          stockPct: 24,
          stockText: "0.04 pp/s",
          mult: "4.1× faster",
          sub: "+4.9 pp higher accuracy · -4.2 GB RAM"
        },
        {
          name: "Run large 32K-context batches without freezing",
          detail: "Gemma-4 & PPLX at 32K context · Qwen3.5 at 16K context",
          fsPct: 100,
          fsText: "128 concurrent",
          stockPct: 50,
          stockText: "64 → Swap cliff",
          stockIsCliff: true,
          mult: "2× capacity",
          sub: "Zero swap where stock hits a wall"
        },
        {
          name: "Finish a full 35B MoE benchmark gauntlet",
          detail: "Qwen4-35B-A3B across 5 hard reasoning, JSON & tool suites · 22–26 GB",
          fsPct: 58,
          fsText: "17 min · 5/5 pass",
          stockPct: 100,
          stockText: "30 min timeout",
          stockIsCliff: true,
          mult: "5/5 pass",
          sub: "Stock timed out before finishing"
        },
        {
          name: "Search 100,000 documents without using the GPU",
          detail: "Pure CPU hybrid search · 0.0 GB GPU RAM · 100% Recall@10 · 305 MB index",
          fsPct: 100,
          fsText: "10,928 queries/s",
          stockPct: 7,
          stockText: "777 queries/s",
          mult: "0.09 ms/q",
          sub: "Plus 18,909 QPS BM25 keyword search"
        }
      ]
    }
  };

  const benchBtns = document.querySelectorAll("[data-bench-chip]");

  function renderReceipts(chipKey) {
    const d = RECEIPTS[chipKey];
    if (!d) return;
    benchBtns.forEach(function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-bench-chip") === chipKey ? "true" : "false");
    });
    document.getElementById("bench-note").textContent = d.note;
    document.getElementById("bench-list").innerHTML = d.rows
      .map(function (r) {
        return (
          '<div class="bench-row">' +
          "<div>" +
          '<div class="bench-name">' + r.name + "</div>" +
          '<div class="bench-detail">' + r.detail + "</div>" +
          "</div>" +
          '<div class="bench-bars">' +
          '<div class="bar-line">' +
          '<span class="bar-tag">Full Silicon</span>' +
          '<div class="bar-track"><div class="bar-fill is-fs" style="width:' + r.fsPct + '%"></div></div>' +
          '<span class="bar-num mono">' + r.fsText + "</span>" +
          "</div>" +
          '<div class="bar-line">' +
          '<span class="bar-tag">Stock MLX</span>' +
          '<div class="bar-track"><div class="bar-fill ' + (r.stockIsCliff ? "is-cliff" : "is-stock") + '" style="width:' + r.stockPct + '%"></div></div>' +
          '<span class="bar-num mono ' + (r.stockIsCliff ? "is-cliff" : "") + '">' + r.stockText + "</span>" +
          "</div>" +
          "</div>" +
          '<div class="bench-delta">' +
          '<div class="bench-mult mono">' + r.mult + "</div>" +
          '<div class="bench-sub">' + r.sub + "</div>" +
          "</div>" +
          "</div>"
        );
      })
      .join("");
  }

  benchBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      renderReceipts(b.getAttribute("data-bench-chip"));
    });
  });
  renderReceipts("m5");

  /* ── 5. Quickstart Snippets (Verified Real Commands) ──────────────── */
  const SNIPPETS = {
    embed: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --python 3.13 --package fast-bge-small --inexact\n" +
        "make -C packages/fast-bge-small native\n" +
        ".venv/bin/bge-small setup-weights\n\n" +
        "# Runs your GPU + 16-core Neural Engine together (~150 MB weights)\n" +
        ".venv/bin/python -c '\n" +
        "from fast_bge_small import FastBgeSmall\n" +
        'engine = FastBgeSmall(default_mode="hetero")\n' +
        'vectors = engine.encode_texts(["Ocean currents carry heat.", "A piano has 88 keys."])\n' +
        "print(vectors.shape)\n" +
        "'",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --python 3.13 --package fast-bge-small --inexact\n' +
        '<span class="code-cmd">make</span> -C packages/fast-bge-small native\n' +
        ".venv/bin/bge-small setup-weights\n\n" +
        '<span class="code-comment"># Runs your GPU + 16-core Neural Engine together (~150 MB weights)</span>\n' +
        ".venv/bin/python -c '\n" +
        "from fast_bge_small import FastBgeSmall\n" +
        'engine = FastBgeSmall(default_mode="hetero")\n' +
        'vectors = engine.encode_texts(["Ocean currents carry heat.", "A piano has 88 keys."])\n' +
        "print(vectors.shape)\n" +
        "'"
    },
    ocr: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --python 3.13 --package fast-ocr --inexact\n\n" +
        "# Turn a PDF or Parquet batch into clean Markdown + tables completely offline\n" +
        ".venv/bin/fast-ocr run packet.pdf --backend auto --format markdown --out out_dir/\n" +
        ".venv/bin/fast-ocr parquet inputs.parquet out_ocr/ --backend auto --shard-rows 64 --json",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --python 3.13 --package fast-ocr --inexact\n\n' +
        '<span class="code-comment"># Turn a PDF or Parquet batch into clean Markdown + tables completely offline</span>\n' +
        ".venv/bin/fast-ocr run packet.pdf --backend auto --format markdown --out out_dir/\n" +
        ".venv/bin/fast-ocr parquet inputs.parquet out_ocr/ --backend auto --shard-rows 64 --json"
    },
    json: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --extra dev --extra extract\n\n" +
        "# Extract guaranteed-valid JSON from a Parquet table with a 35B MoE model\n" +
        ".venv/bin/fast-qwen4 extract-parquet \\\n" +
        "  --input docs.parquet \\\n" +
        "  --output extracted_shards/ \\\n" +
        "  --json-schema schema.json \\\n" +
        "  --batch-size 8 --resume",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --extra dev --extra extract\n\n' +
        '<span class="code-comment"># Extract guaranteed-valid JSON from a Parquet table with a 35B MoE model</span>\n' +
        ".venv/bin/fast-qwen4 extract-parquet \\\n" +
        "  --input docs.parquet \\\n" +
        "  --output extracted_shards/ \\\n" +
        "  --json-schema schema.json \\\n" +
        "  --batch-size 8 --resume"
    },
    cluster: {
      raw:
        "# Zero third-party deps — pure Python 3.12 stdlib\n" +
        "pip install -e packages/fast-worker\n\n" +
        "# On Mac #1 (coordinator)\n" +
        'fast-worker up --bind 0.0.0.0 --port 7842 --token-file "$HOME/.config/fast-worker/token"\n\n' +
        "# On Mac #2 (joins over LAN or Tailscale — no inbound SSH needed)\n" +
        'fast-worker agent --coordinator http://<mac1-ip>:7842 --token-file "$HOME/.config/fast-worker/token"',
      html:
        '<span class="code-comment"># Zero third-party deps — pure Python 3.12 stdlib</span>\n' +
        '<span class="code-cmd">pip install</span> -e packages/fast-worker\n\n' +
        '<span class="code-comment"># On Mac #1 (coordinator)</span>\n' +
        'fast-worker up --bind 0.0.0.0 --port 7842 --token-file "$HOME/.config/fast-worker/token"\n\n' +
        '<span class="code-comment"># On Mac #2 (joins over LAN or Tailscale — no inbound SSH needed)</span>\n' +
        'fast-worker agent --coordinator http://&lt;mac1-ip&gt;:7842 --token-file "$HOME/.config/fast-worker/token"'
    }
  };

  let curTab = "embed";
  const tabBtns = document.querySelectorAll("[data-tab]");
  const codeEl = document.getElementById("terminal-code");
  const copyBtn = document.getElementById("copy-snippet");

  function renderTab(k) {
    const s = SNIPPETS[k];
    if (!s || !codeEl) return;
    curTab = k;
    tabBtns.forEach(function (b) {
      b.setAttribute("aria-selected", b.getAttribute("data-tab") === k ? "true" : "false");
    });
    codeEl.innerHTML = s.html;
  }

  tabBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      renderTab(b.getAttribute("data-tab"));
    });
  });

  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      const txt = SNIPPETS[curTab].raw;
      const done = function () {
        copyBtn.textContent = "Copied";
        setTimeout(function () {
          copyBtn.textContent = "Copy";
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).then(done).catch(done);
      } else {
        done();
      }
    });
  }

  renderTab("embed");
})();
