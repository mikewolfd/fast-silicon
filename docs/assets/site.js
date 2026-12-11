/* Full Silicon — Interactive Proof & Controls (zero external dependencies) */
(function () {
  "use strict";

  /* ── 1. Theme Toggle ──────────────────────────────────────────────── */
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
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      setTheme(next);
    });
  }

  /* ── 2. Interactive Apple Silicon Die Reality Check ───────────────── */
  const DIE_MODES = {
    stock: {
      chipNote: "Single-lane chat runner · half the chip dark",
      verdict:
        "You didn't hit the limit of your Mac. Stock tools fire one engine, leave the 16-core Neural Engine asleep, and pad batches straight into a swap cliff.",
      blocks: {
        gpu: {
          state: "partial",
          badge: "PADDED · B=1–64",
          desc: "Carries every token alone with padded attention and no prefix cache reuse."
        },
        ane: {
          state: "idle",
          badge: "IDLE · 0%",
          desc: "16-core Apple Neural Engine sits completely dark during stock MLX execution."
        },
        cpu: {
          state: "idle",
          badge: "IDLE · 0%",
          desc: "NEON / AMX vector units sit unused while retrieval competes for GPU RAM."
        },
        uma: {
          state: "cliff",
          badge: "SWAP CLIFF",
          desc: "FP16 KV caches spill out of unified memory at B=64 / 32K context."
        }
      },
      metrics: [
        { label: "BGE-small indexing (M5)", val: "80 docs/s", note: "1.0x unpatched stock MLX", cls: "" },
        { label: "63-PDF mixed OCR (M4 Pro)", val: "0.04 pp/s", note: "12.46 GB · 0.775 accuracy", cls: "" },
        { label: "Batch capacity (32K)", val: "SWAP CLIFF", note: "Stalls at B=64 on 48 GB", cls: "is-cliff" },
        { label: "Resulting habit", val: "Rent cloud", note: "Per-token invoices + uploads", cls: "is-cliff" }
      ],
      footnote: "Baseline: unpatched mlx-lm 0.32.2, mlx-vlm 0.8.0, mlx-embeddings 0.1.0 (omlx_patched=False)."
    },
    full: {
      chipNote: "GPU + 16-core ANE + CPU SIMD + UMA Governor active",
      verdict:
        "Every accelerator on the die works concurrently inside an 80% wired-memory ceiling. The Mac already on your desk finishes the batch stack offline.",
      blocks: {
        gpu: {
          state: "active",
          badge: "ACTIVE · PACKED",
          desc: "Longest sequences via zero-spill Metal 4 NAX kernels, QuaRot KV, and PrefixTree."
        },
        ane: {
          state: "active",
          badge: "ACTIVE · 16 CORES",
          desc: "Shortest sequences and Laya critic scoring run concurrently on Core ML rings."
        },
        cpu: {
          state: "active",
          badge: "ACTIVE · 0 GB GPU",
          desc: "10,928 QPS 100K hybrid search & BM25 in C++17 NEON with zero GPU footprint."
        },
        uma: {
          state: "governed",
          badge: "0 MiB SWAP",
          desc: "FourBucketMemoryProbe + 4-bit KV hold B=128 / 32K under 80% wired UMA."
        }
      },
      metrics: [
        { label: "BGE-small indexing (M5)", val: "763.1 docs/s", note: "9.50x stock MLX · 2.06 GB", cls: "is-pass" },
        { label: "63-PDF mixed OCR (M4 Pro)", val: "4.12x faster", note: "-4.15 GB RAM · +4.86 pp", cls: "is-pass" },
        { label: "Batch capacity (32K)", val: "Clean B=128", note: "0 MiB swap · 2x stock", cls: "is-pass" },
        { label: "Cloud API bill", val: "$0.00", note: "0 bytes uploaded · offline", cls: "is-pass" }
      ],
      footnote: "Verified locally on 24 GB Base M5 (Apple10 NAX) and 48 GB M4 Pro (Apple9) via make bench-showcase."
    }
  };

  const dieModeBtns = document.querySelectorAll("[data-die-mode]");

  function renderDie(modeKey) {
    const data = DIE_MODES[modeKey];
    if (!data) return;

    dieModeBtns.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-die-mode") === modeKey ? "true" : "false");
    });

    const chipNote = document.getElementById("die-chip-note");
    const verdict = document.getElementById("die-verdict");
    const footnote = document.getElementById("die-footnote");
    if (chipNote) chipNote.textContent = data.chipNote;
    if (verdict) verdict.textContent = data.verdict;
    if (footnote) footnote.textContent = data.footnote;

    Object.keys(data.blocks).forEach(function (key) {
      const b = data.blocks[key];
      const el = document.getElementById("die-block-" + key);
      if (!el) return;
      el.setAttribute("data-state", b.state);
      const badge = el.querySelector(".die-state");
      const desc = el.querySelector(".die-block-desc");
      if (badge) badge.textContent = b.badge;
      if (desc) desc.textContent = b.desc;
    });

    const metricsEl = document.getElementById("die-metrics");
    if (metricsEl) {
      metricsEl.innerHTML = data.metrics
        .map(function (m) {
          return (
            "<div>" +
            '<div class="die-metric-label">' + m.label + "</div>" +
            '<div class="die-metric-val mono ' + m.cls + '">' + m.val + "</div>" +
            '<div class="die-metric-note">' + m.note + "</div>" +
            "</div>"
          );
        })
        .join("");
    }
  }

  dieModeBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      renderDie(btn.getAttribute("data-die-mode"));
    });
  });

  renderDie("full");

  /* ── 3. Interactive Workload & Runtime Calculator ─────────────────── */
  // Verified rates from README.md / docs/BENCHMARKS.md:
  // BGE-small: 763.1 docs/s (Base M5), 563.2 docs/s (M4 Pro)
  // 63-PDF Mixed OCR (auto): 0.22 pp/s (Base M5), 0.18 pp/s (M4 Pro)
  // Gemma-4 E2B schema-valid JSON extraction: 10.5 valid docs/s @ B=128
  const CALC_MACHINES = {
    m5: { label: "Base M5 (24 GB)", embedDps: 763.1, ocrPps: 0.22, jsonDps: 10.5, peakMem: "2.1–7.9 GB" },
    m4pro: { label: "M4 Pro (48 GB)", embedDps: 563.2, ocrPps: 0.18, jsonDps: 10.5, peakMem: "2.4–8.3 GB" }
  };

  const CALC_PRESETS = {
    rag: { embed: 500000, ocr: 400, json: 10000 },
    legal: { embed: 1000000, ocr: 2500, json: 25000 },
    archive: { embed: 250000, ocr: 5000, json: 5000 }
  };

  let calcMachine = "m5";
  const slEmbed = document.getElementById("slider-embed");
  const slOcr = document.getElementById("slider-ocr");
  const slJson = document.getElementById("slider-json");
  const calcMachineBtns = document.querySelectorAll("[data-calc-machine]");
  const presetBtns = document.querySelectorAll("[data-preset]");

  function formatDuration(seconds) {
    if (seconds <= 0) return "0 s";
    if (seconds < 60) return Math.round(seconds) + " s";
    const mins = seconds / 60;
    if (mins < 60) return mins.toFixed(1) + " min";
    const hrs = mins / 60;
    return hrs.toFixed(1) + " hr";
  }

  function updateCalc() {
    if (!slEmbed || !slOcr || !slJson) return;
    const m = CALC_MACHINES[calcMachine];
    const nEmbed = Number(slEmbed.value);
    const nOcr = Number(slOcr.value);
    const nJson = Number(slJson.value);

    const tEmbed = nEmbed / m.embedDps;
    const tOcr = nOcr / m.ocrPps;
    const tJson = nJson / m.jsonDps;
    const tTotal = tEmbed + tOcr + tJson;

    document.getElementById("val-embed").textContent = nEmbed.toLocaleString() + " passages";
    document.getElementById("val-ocr").textContent = nOcr.toLocaleString() + " PDF pages";
    document.getElementById("val-json").textContent = nJson.toLocaleString() + " JSON rows";

    document.getElementById("sub-embed").textContent =
      "fast-bge-small @ " + m.embedDps + " docs/s on " + m.label + " → " + formatDuration(tEmbed);
    document.getElementById("sub-ocr").textContent =
      "fast-ocr auto @ " + m.ocrPps + " pp/s (mixed hard PDFs) → " + formatDuration(tOcr);
    document.getElementById("sub-json").textContent =
      "fast-gemma4 schema-locked @ " + m.jsonDps + " valid docs/s → " + formatDuration(tJson);

    document.getElementById("calc-time-embed").textContent = formatDuration(tEmbed);
    document.getElementById("calc-time-ocr").textContent = formatDuration(tOcr);
    document.getElementById("calc-time-json").textContent = formatDuration(tJson);
    document.getElementById("calc-time-total").textContent = formatDuration(tTotal);
    document.getElementById("calc-peak-mem").textContent = m.peakMem + " (0 MiB swap)";
  }

  calcMachineBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      calcMachine = btn.getAttribute("data-calc-machine");
      calcMachineBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      updateCalc();
    });
  });

  presetBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const p = CALC_PRESETS[btn.getAttribute("data-preset")];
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
    if (!sl) return;
    sl.addEventListener("input", function () {
      presetBtns.forEach(function (b) {
        b.classList.remove("is-active");
      });
      updateCalc();
    });
  });

  updateCalc();

  /* ── 4. Hardware Benchmark Switcher (Verified Receipts) ───────────── */
  const BENCHMARKS = {
    m5: {
      note: "Base M5 · 24 GB unified memory · Apple10 NAX · macOS 27.2.1 · vs unpatched stock MLX (omlx_patched=False)",
      rows: [
        {
          name: "W1 · BGE-small Real-Corpus Indexing",
          detail: "NanoBEIR · 0.8280 nDCG@10 · 2.06 GB peak · 236.1k tok/s",
          fsPct: 100,
          fsText: "763.1 docs/s",
          stockPct: 11,
          stockText: "80.3 docs/s",
          mult: "9.50x",
          sub: "7.93x vs length-sorted · -0.78 GB"
        },
        {
          name: "W1 · EmbeddingGemma-2 2K Indexing",
          detail: "NanoBEIR · 0.9430 nDCG@10 · 3.38 GB peak · 55.1k tok/s",
          fsPct: 100,
          fsText: "178.1 docs/s",
          stockPct: 26,
          stockText: "46.0 docs/s",
          mult: "3.87x",
          sub: "3.12x vs length-sorted stock"
        },
        {
          name: "W1 · Contextual PPLX 32K Indexing",
          detail: "LongEmbed MaxSim · 1.0000 nDCG@10 · 3.08 GB peak",
          fsPct: 100,
          fsText: "1.05 docs/s",
          stockPct: 45,
          stockText: "0.47 docs/s",
          mult: "2.24x",
          sub: "+0.30 pp over 0.9970 stock"
        },
        {
          name: "W3 · 63-PDF Mixed Hard OCR",
          detail: "42 olmOCR + 21 US-Gov · 0.8119 combined · 7.94 GB auto",
          fsPct: 100,
          fsText: "0.22 pp/s",
          stockPct: 33,
          stockText: "0.07 pp/s",
          mult: "3.06x",
          sub: "-4.09 GB RAM · +7.49 pp accuracy"
        },
        {
          name: "W5 · 100K × 1024D CPU Hybrid Search",
          detail: "0.0 GB GPU RAM · ivfpq4d Q=1 0.9938 R@10 · 0.118 ms/q",
          fsPct: 100,
          fsText: "8,502 QPS",
          stockPct: 4,
          stockText: "189 QPS NumPy",
          mult: "44.95x",
          sub: "1.0000 R@10 @ 4,693 QPS binary+int8"
        },
        {
          name: "Qwen4-35B-A3B MoE on 24 GB Mac",
          detail: "Isolated dev-loop · 18.91 GB peak · 0 MiB swap at B=1",
          fsPct: 79,
          fsText: "18.91 GB · Clean",
          stockPct: 100,
          stockText: "Swap / OOM Cliff",
          stockIsCliff: true,
          mult: "0 MiB",
          sub: "swap on a 24 GB Base M5"
        }
      ]
    },
    m4pro: {
      note: "M4 Pro · 48 GB unified memory · Apple9 · macOS 26.6 · vs unpatched stock MLX (omlx_patched=False)",
      rows: [
        {
          name: "W1 · BGE-small Real-Corpus Indexing",
          detail: "NanoBEIR · 0.8280 nDCG@10 · 2.40 GB peak · 174.3k tok/s",
          fsPct: 100,
          fsText: "563.2 docs/s",
          stockPct: 16,
          stockText: "91.0 docs/s",
          mult: "6.19x",
          sub: "4.71x vs length-sorted · -1.34 GB"
        },
        {
          name: "W3 · 63-PDF Mixed Hard OCR",
          detail: "42 olmOCR + 21 US-Gov · 0.8233 combined · 8.31 GB auto",
          fsPct: 100,
          fsText: "0.18 pp/s",
          stockPct: 24,
          stockText: "0.04 pp/s",
          mult: "4.12x",
          sub: "-4.15 GB RAM · +4.86 pp vs mlx-vlm"
        },
        {
          name: "W4 · Batch & Context Capacity Cliff",
          detail: "fast-gemma4 & fast-pplx @ 32K · fast-qwen3 @ 16K",
          fsPct: 100,
          fsText: "B=128 · 0 MiB swap",
          stockPct: 50,
          stockText: "B=64 SWAP_CLIFF",
          stockIsCliff: true,
          mult: "2.0x",
          sub: "clean batch ceiling without swap"
        },
        {
          name: "Qwen4-35B-A3B MoE (qwen4-hard)",
          detail: "5/5 outcome suites PASS · 21.9–25.6 GB · MTP 1.00 / CoT 1.00",
          fsPct: 58,
          fsText: "1,038 s · 5/5 PASS",
          stockPct: 100,
          stockText: "1,800 s TIMEOUT",
          stockIsCliff: true,
          mult: "5/5 PASS",
          sub: "vs stock public-qwen4 timeout"
        },
        {
          name: "W1 · Contextual PPLX 32K Indexing",
          detail: "LongEmbed MaxSim · 1.0000 nDCG@10 · 4.02 GB peak",
          fsPct: 100,
          fsText: "0.44 docs/s",
          stockPct: 69,
          stockText: "0.31 docs/s",
          mult: "1.44x",
          sub: "1.55x vs sorted · +0.30 pp"
        },
        {
          name: "W5 · 100K × 1024D CPU Hybrid Search",
          detail: "0.0 GB GPU RAM · 1.0000 R@10 @ 0.092 ms/q · 305 MB index",
          fsPct: 100,
          fsText: "10,928 QPS",
          stockPct: 7,
          stockText: "777 QPS NumPy",
          mult: "30.38x",
          sub: "ivfpq4d Q=1 · 18,909 QPS BM25"
        }
      ]
    }
  };

  const benchBtns = document.querySelectorAll("[data-bench-chip]");

  function renderBenchmarks(chipKey) {
    const data = BENCHMARKS[chipKey];
    if (!data) return;

    benchBtns.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-bench-chip") === chipKey ? "true" : "false");
    });

    const noteEl = document.getElementById("bench-meta-note");
    if (noteEl) noteEl.textContent = data.note;

    const listEl = document.getElementById("bench-list");
    if (!listEl) return;

    listEl.innerHTML = data.rows
      .map(function (r) {
        const stockCls = r.stockIsCliff ? "is-cliff" : "is-stock";
        return (
          '<div class="bench-row">' +
          "<div>" +
          '<div class="bench-name">' + r.name + "</div>" +
          '<div class="bench-detail mono">' + r.detail + "</div>" +
          "</div>" +
          '<div class="bench-bars">' +
          '<div class="bar-line">' +
          '<span class="bar-tag">Full Silicon</span>' +
          '<div class="bar-track">' +
          '<div class="bar-fill is-fs" style="width:' + r.fsPct + '%"></div>' +
          "</div>" +
          '<span class="bar-num mono">' + r.fsText + "</span>" +
          "</div>" +
          '<div class="bar-line">' +
          '<span class="bar-tag">Stock MLX</span>' +
          '<div class="bar-track">' +
          '<div class="bar-fill ' + stockCls + '" style="width:' + r.stockPct + '%"></div>' +
          "</div>" +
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

  benchBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      renderBenchmarks(btn.getAttribute("data-bench-chip"));
    });
  });

  renderBenchmarks("m5");

  /* ── 5. Stack Filter Tabs ─────────────────────────────────────────── */
  const filterBtns = document.querySelectorAll("[data-filter]");
  const stackRows = document.querySelectorAll("[data-lane]");

  filterBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const target = btn.getAttribute("data-filter");
      filterBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      stackRows.forEach(function (row) {
        const lanes = (row.getAttribute("data-lane") || "").split(" ");
        const show = target === "all" || lanes.indexOf(target) !== -1;
        row.classList.toggle("is-hidden", !show);
      });
    });
  });

  /* ── 6. Quickstart Terminal Tabs & Copy ───────────────────────────── */
  const SNIPPETS = {
    embed: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --python 3.13 --package fast-bge-small --inexact\n" +
        "make -C packages/fast-bge-small native\n" +
        ".venv/bin/bge-small setup-weights\n\n" +
        "# Encode concurrently on Metal GPU + 16-core ANE\n" +
        ".venv/bin/python -c '\n" +
        "from fast_bge_small import FastBgeSmall\n" +
        "eng = FastBgeSmall(default_mode=\"hetero\")\n" +
        "vecs = eng.encode_texts([\"Ocean currents carry heat.\", \"A piano has 88 keys.\"])\n" +
        "print(vecs.shape)\n" +
        "'",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --python 3.13 --package fast-bge-small --inexact\n' +
        '<span class="code-cmd">make</span> -C packages/fast-bge-small native\n' +
        ".venv/bin/bge-small setup-weights\n\n" +
        '<span class="code-comment"># Encode concurrently on Metal GPU + 16-core ANE</span>\n' +
        ".venv/bin/python -c '\n" +
        "from fast_bge_small import FastBgeSmall\n" +
        'eng = FastBgeSmall(default_mode="hetero")\n' +
        'vecs = eng.encode_texts(["Ocean currents carry heat.", "A piano has 88 keys."])\n' +
        "print(vecs.shape)\n" +
        "'"
    },
    ocr: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --python 3.13 --package fast-ocr --inexact\n\n" +
        "# 3-tier offline PDF -> Markdown + tables (native PDF / Vision ANE / OvisOCR3 VLM)\n" +
        ".venv/bin/fast-ocr run packet.pdf --backend auto --format markdown --out out_dir/\n" +
        ".venv/bin/fast-ocr parquet inputs.parquet out_ocr/ --backend auto --shard-rows 64 --json",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --python 3.13 --package fast-ocr --inexact\n\n' +
        '<span class="code-comment"># 3-tier offline PDF -&gt; Markdown + tables (native PDF / Vision ANE / OvisOCR3 VLM)</span>\n' +
        ".venv/bin/fast-ocr run packet.pdf --backend auto --format markdown --out out_dir/\n" +
        ".venv/bin/fast-ocr parquet inputs.parquet out_ocr/ --backend auto --shard-rows 64 --json"
    },
    llm: {
      raw:
        "git clone https://github.com/mikewolfd/full-silicon\n" +
        "cd full-silicon\n" +
        "uv sync --extra dev --extra extract\n\n" +
        "# Resumable schema-locked Parquet extraction with Qwen4-35B-A3B\n" +
        ".venv/bin/fast-qwen4 extract-parquet \\\n" +
        "  --input docs.parquet \\\n" +
        "  --output extracted_shards/ \\\n" +
        "  --json-schema schema.json \\\n" +
        "  --batch-size 8 --resume",
      html:
        '<span class="code-cmd">git clone</span> https://github.com/mikewolfd/full-silicon\n' +
        '<span class="code-cmd">cd</span> full-silicon\n' +
        '<span class="code-cmd">uv sync</span> --extra dev --extra extract\n\n' +
        '<span class="code-comment"># Resumable schema-locked Parquet extraction with Qwen4-35B-A3B</span>\n' +
        ".venv/bin/fast-qwen4 extract-parquet \\\n" +
        "  --input docs.parquet \\\n" +
        "  --output extracted_shards/ \\\n" +
        "  --json-schema schema.json \\\n" +
        "  --batch-size 8 --resume"
    },
    worker: {
      raw:
        "# Pure Python 3.12 stdlib — zero MLX deps, < 10 ms bare import\n" +
        "pip install -e packages/fast-worker\n\n" +
        "# Single-machine zero-config (auto-starts loopback coordinator)\n" +
        "fast-worker run --profile bench --label \"showcase\" -- make bench-showcase\n" +
        "fast-worker run --profile cpu --pausable -- pytest -q packages/fast-worker/tests\n\n" +
        "# Two-Mac LAN / Tailscale pull worker (zero inbound SSH)\n" +
        "fast-worker up --bind 0.0.0.0 --port 7842 --token-file \"$HOME/.config/fast-worker/token\"\n" +
        "fast-worker agent --coordinator http://<coord-ip>:7842 --token-file \"$HOME/.config/fast-worker/token\"",
      html:
        '<span class="code-comment"># Pure Python 3.12 stdlib — zero MLX deps, &lt; 10 ms bare import</span>\n' +
        '<span class="code-cmd">pip install</span> -e packages/fast-worker\n\n' +
        '<span class="code-comment"># Single-machine zero-config (auto-starts loopback coordinator)</span>\n' +
        'fast-worker run --profile bench --label "showcase" -- make bench-showcase\n' +
        "fast-worker run --profile cpu --pausable -- pytest -q packages/fast-worker/tests\n\n" +
        '<span class="code-comment"># Two-Mac LAN / Tailscale pull worker (zero inbound SSH)</span>\n' +
        'fast-worker up --bind 0.0.0.0 --port 7842 --token-file "$HOME/.config/fast-worker/token"\n' +
        'fast-worker agent --coordinator http://&lt;coord-ip&gt;:7842 --token-file "$HOME/.config/fast-worker/token"'
    }
  };

  let currentSnippet = "embed";
  const tabBtns = document.querySelectorAll("[data-tab]");
  const codeEl = document.getElementById("terminal-code");
  const copyBtn = document.getElementById("copy-snippet");

  function renderSnippet(key) {
    const s = SNIPPETS[key];
    if (!s || !codeEl) return;
    currentSnippet = key;
    tabBtns.forEach(function (btn) {
      btn.setAttribute("aria-selected", btn.getAttribute("data-tab") === key ? "true" : "false");
    });
    codeEl.innerHTML = s.html;
  }

  tabBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      renderSnippet(btn.getAttribute("data-tab"));
    });
  });

  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      const text = SNIPPETS[currentSnippet].raw;
      const done = function () {
        copyBtn.textContent = "Copied";
        setTimeout(function () {
          copyBtn.textContent = "Copy";
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done).catch(function () {
          fallbackCopy(text);
          done();
        });
      } else {
        fallbackCopy(text);
        done();
      }
    });
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_) {}
    document.body.removeChild(ta);
  }

  renderSnippet("embed");
})();
