(() => {
  const D = window.CAUSTIC_DATA;
  if (!D) {
    document.body.innerHTML = "<p style='padding:32px;color:#f87171'>Missing observatory_data.js</p>";
    return;
  }

  const LABELS = {
    id_test: "ID Test (n=1,200)",
    nominal: "Nominal",
    noise_redraw: "Noise Redraw",
    psf_012: 'PSF 0.12"',
    psf_016: 'PSF 0.16"',
    bkg_002: "Bkg 0.02",
    bkg_003: "Bkg 0.03",
    mass_0975: "Mass 0.975×",
    mass_1025: "Mass 1.025×",
    mass_105: "Mass 1.05×",
    mass_095: "Mass 0.95×",
    ring_matched: "Ring-Matched",
  };
  const CLS = D.classes;
  const f3 = (v) => (v == null || Number.isNaN(v) ? "—" : v.toFixed(3));
  const fpct = (v) => (v == null ? "—" : (v * 100).toFixed(1) + "%");
  const getSplit = (c) => (c === "id_test" ? D.id_test : D.conditions_eval[c]);

  function lerpColor(t) {
    // Obsidian-graphite-amber perceptual scale (accessible contrast, zero rainbow clutter)
    const c = Math.max(0, Math.min(1, t));
    const r = Math.round(96 * (1 - c) + 217 * c);
    const g = Math.round(38 * (1 - c) + 155 * c);
    const b = Math.round(34 * (1 - c) + 56 * c);
    return `rgba(${r},${g},${b},0.46)`;
  }

  // Tabs
  const tabs = document.querySelectorAll(".tab");
  const views = document.querySelectorAll(".view");
  function switchTab(name) {
    tabs.forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    views.forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  }
  tabs.forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

  // Populate condition dropdowns
  ["cal-condition", "sel-condition", "pair-condition", "seed-condition"].forEach((id) => {
    const sel = document.getElementById(id);
    const list = id === "cal-condition" ? ["id_test", ...D.conditions] : D.conditions;
    list.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = LABELS[c] || c;
      sel.appendChild(opt);
    });
    if (id === "pair-condition") sel.value = "bkg_002";
    if (id === "sel-condition") sel.value = "psf_016";
    if (id === "cal-condition") sel.value = "psf_016";
    if (id === "seed-condition") sel.value = "psf_016";
  });

  // Header metadata
  document.getElementById("meta-experiment").textContent =
    `${D.experiment.name} · ${D.conditions.length} shifts · ${D.seeds.length} seeds`;
  document.getElementById("meta-disjoint").textContent =
    D.provenance.disjoint_check.all_disjoint ? "0 SHA-256 overlaps verified" : "LEAKAGE DETECTED";

  // 1. Overview / Atlas
  function renderAtlas() {
    const idLac = D.id_test.conformal.ensemble_ts["0.10"].lac.empirical_coverage;
    const bkgWorst = D.conditions_eval.bkg_002.conformal.ensemble_ts["0.10"].lac.worst_class_coverage;
    const idPostEce = D.id_test.ensemble_post_ts.ece;
    const ringUnan = D.unanimous_5seed_errors.mass_095.unanimous_hc80_count;
    document.getElementById("kpi-row").innerHTML = [
      { l: "ID Test LAC @ 90%", v: fpct(idLac), s: "Exchangeable reference (n=1,200)" },
      { l: "Worst-Class LAC (Bkg 0.02)", v: fpct(bkgWorst), s: "Hidden behind 65.3% marginal cov." },
      { l: "Post-TS ID ECE", v: f3(idPostEce), s: `T_ens=${D.temperatures.ensemble_post_ts.toFixed(3)} · backfires OOD` },
      { l: "Unanimous 5-Seed Err ≥0.80", v: `${ringUnan} / 300`, s: "Peak on Mass 0.95× (all 5 seeds agree)" },
    ].map((k) => `<div class="kpi"><div class="label">${k.l}</div><div class="val">${k.v}</div><div class="sub">${k.s}</div></div>`).join("");

    const cols = [
      { h: "Acc", fn: (c) => D.conditions_eval[c].ensemble_ts.accuracy, dir: 1 },
      { h: "AUC", fn: (c) => D.conditions_eval[c].ensemble_ts.macro_auc, dir: 1 },
      { h: "ECE (raw)", fn: (c) => D.conditions_eval[c].ensemble_raw.ece, dir: -1 },
      { h: "ECE (post-TS)", fn: (c) => D.conditions_eval[c].ensemble_post_ts.ece, dir: -1 },
      { h: "NLL (post-TS)", fn: (c) => D.conditions_eval[c].ensemble_post_ts.nll, dir: -1 },
      { h: "LAC@90 Marg.", fn: (c) => D.conditions_eval[c].conformal.ensemble_ts["0.10"].lac.empirical_coverage, dir: 1 },
      { h: "LAC@90 Worst", fn: (c) => D.conditions_eval[c].conformal.ensemble_ts["0.10"].lac.worst_class_coverage, dir: 1 },
      { h: "MSP AUROC", fn: (c) => D.conditions_eval[c].ensemble_ts.selective.msp_uncertainty.failure_auroc, dir: 1 },
      { h: "MI AUROC", fn: (c) => D.conditions_eval[c].ensemble_ts.selective.mutual_information.failure_auroc, dir: 1 },
      { h: "Unan. Err≥0.80", fn: (c) => D.unanimous_5seed_errors[c].unanimous_hc80_count, dir: -1, int: true },
    ];
    const stats = cols.map((col) => {
      const vals = D.conditions.map(col.fn);
      return { min: Math.min(...vals), max: Math.max(...vals) };
    });

    const thead = `<thead><tr><th>Condition</th>${cols.map((c) => `<th>${c.h}</th>`).join("")}</tr></thead>`;
    const tbody = D.conditions.map((cond) => {
      const tds = cols.map((col, j) => {
        const val = col.fn(cond);
        const span = stats[j].max - stats[j].min || 1;
        const norm = col.dir === 1 ? (val - stats[j].min) / span : (stats[j].max - val) / span;
        return `<td class="cell-heat" style="background:${lerpColor(norm)}">${col.int ? val : f3(val)}</td>`;
      }).join("");
      return `<tr data-cond="${cond}"><td>${LABELS[cond]}</td>${tds}</tr>`;
    }).join("");
    const table = document.getElementById("atlas-table");
    table.innerHTML = thead + `<tbody>${tbody}</tbody>`;
    table.querySelectorAll("tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const c = tr.dataset.cond;
        document.getElementById("cal-condition").value = c;
        document.getElementById("sel-condition").value = c;
        document.getElementById("pair-condition").value = c;
        document.getElementById("seed-condition").value = c;
        renderCalibration(); renderSelective(); renderPaired(); renderSeeds();
        switchTab("paired");
      });
    });

    document.getElementById("core-findings").innerHTML = [
      `<strong>ECE illusion under PSF 0.16":</strong> Ensemble ECE appears to improve (<code>0.154 → 0.031</code> raw) while accuracy falls <code>−12.0 pp</code>, NLL rises <code>0.420 → 0.589</code>, and <code>axion</code> LAC coverage drops <code>0.85 → 0.46</code>.`,
      `<strong>Nominal sharpening backfires OOD:</strong> Fitting <code>T_ens=${D.temperatures.ensemble_post_ts.toFixed(3)}</code> cuts ID ECE <code>0.127 → 0.015</code>, but worsens NLL on every major shift (<code>ring_matched: 1.66 → 2.61</code>). Radial TS (<code>T=${D.temperatures.radial.toFixed(3)}</code>) explodes <code>bkg_003</code> NLL to <code>17.89</code>.`,
      `<strong>Marginal conformal coverage masks class collapse:</strong> Under <code>bkg_002</code>, marginal LAC@90 reads <code>65.3%</code> while <code>cdm</code> coverage hits <code>1.0%</code> (1/100). Under <code>mass_105</code>, <code>no_sub</code> hits <code>0.0%</code>.`,
      `<strong>Simpson's paradox in pooled epistemic MI:</strong> On <code>psf_016</code>, pooled <code>MI AUROC = 0.413 [0.347, 0.480]</code> falls below chance because <code>no_sub</code> has high MI (0 errors) while <code>axion</code> has lower MI (64/100 errors). Within-class MI stays higher on errors (<code>cdm: 0.185 vs 0.133</code>; <code>axion: 0.087 vs 0.065</code>). On <code>mass_1025</code>, <code>MI−MSP = +0.042 [−0.004, +0.091]</code> is not statistically significant.`,
    ].map((s) => `<li>${s}</li>`).join("");

    document.getElementById("ref-cutouts").innerHTML = D.ref_cutouts
      .map((r) => `<div class="cutout-card"><img src="${r.img}" alt="${r.condition}" /><span>${LABELS[r.condition]}</span></div>`)
      .join("");
  }

  // Reusable crisp SVG line chart
  function drawLineChart(el, xLabels, series, opts = {}) {
    const W = 580, H = 260, pL = 46, pR = 16, pT = 18, pB = 64;
    const iw = W - pL - pR, ih = H - pT - pB;
    const yMin = opts.yMin ?? 0;
    const yMax = opts.yMax ?? 1;
    const xs = (i) => pL + (xLabels.length === 1 ? iw / 2 : (i * iw) / (xLabels.length - 1));
    const ys = (v) => pT + ih - ((v - yMin) / (yMax - yMin || 1)) * ih;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= 4; g++) {
      const yv = yMin + ((yMax - yMin) * g) / 4;
      const yy = ys(yv);
      svg += `<line x1="${pL}" y1="${yy}" x2="${W - pR}" y2="${yy}" stroke="#1f2430" stroke-width="1"/>`;
      svg += `<text x="${pL - 6}" y="${yy + 3}" text-anchor="end" fill="#8b93a7" font-size="9.5" font-family="monospace">${yv.toFixed(yMax > 3 ? 1 : 2)}</text>`;
    }
    if (opts.refY != null) {
      const ry = ys(opts.refY);
      svg += `<line x1="${pL}" y1="${ry}" x2="${W - pR}" y2="${ry}" stroke="#34d399" stroke-dasharray="4 4" stroke-width="1.2"/>`;
    }
    series.forEach((s) => {
      const pts = s.values.map((v, i) => `${xs(i).toFixed(1)},${ys(v).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 1.9}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} points="${pts}"/>`;
      s.values.forEach((v, i) => {
        svg += `<circle cx="${xs(i).toFixed(1)}" cy="${ys(v).toFixed(1)}" r="2.8" fill="${s.color}"><title>${s.name} · ${xLabels[i]}: ${f3(v)}</title></circle>`;
      });
    });
    xLabels.forEach((lbl, i) => {
      const x = xs(i);
      svg += `<text transform="translate(${x},${H - pB + 10}) rotate(-32)" text-anchor="end" fill="#8b93a7" font-size="8.8">${lbl}</text>`;
    });
    // Legend
    let lx = pL;
    series.forEach((s) => {
      svg += `<line x1="${lx}" y1="10" x2="${lx + 14}" y2="10" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
      svg += `<text x="${lx + 18}" y="13" fill="#eceef2" font-size="9.2">${s.name}</text>`;
      lx += 26 + s.name.length * 5.6;
    });
    svg += "</svg>";
    el.innerHTML = svg;
  }

  // 2. Conformal Validity
  function renderConformal() {
    const method = document.getElementById("cp-method").value;
    const alpha = document.getElementById("cp-alpha").value;
    const model = document.getElementById("cp-model").value;
    const target = 1 - parseFloat(alpha);
    const list = ["id_test", ...D.conditions];
    const lbls = list.map((c) => (c === "id_test" ? "ID Test" : LABELS[c]));

    const marg = list.map((c) => getSplit(c).conformal[model][alpha][method].empirical_coverage);
    const c0 = list.map((c) => getSplit(c).conformal[model][alpha][method].per_class_coverage[0]);
    const c1 = list.map((c) => getSplit(c).conformal[model][alpha][method].per_class_coverage[1]);
    const c2 = list.map((c) => getSplit(c).conformal[model][alpha][method].per_class_coverage[2]);

    drawLineChart(document.getElementById("cp-chart"), lbls, [
      { name: "Marginal", values: marg, color: "#ededef", width: 2.3 },
      { name: CLS[0], values: c0, color: "#b8becb", width: 1.6 },
      { name: CLS[1], values: c1, color: "#d99b38", width: 1.8 },
      { name: CLS[2], values: c2, color: "#c2594b", width: 1.8 },
    ], { yMin: 0, yMax: 1.04, refY: target });

    const rows = list.map((c) => {
      const ev = getSplit(c).conformal[model][alpha][method];
      const gap = ev.coverage_gap;
      const gcol = Math.abs(gap) <= 0.04 ? "#34d399" : gap < -0.1 ? "#f87171" : "#fbbf24";
      return `<tr>
        <td>${LABELS[c]}</td>
        <td>${fpct(ev.empirical_coverage)}</td>
        <td style="color:${gcol}">${(gap * 100 >= 0 ? "+" : "") + (gap * 100).toFixed(1)} pp</td>
        <td>${f3(ev.avg_set_size)}</td>
        <td>${fpct(ev.per_class_coverage[0])}</td>
        <td>${fpct(ev.per_class_coverage[1])}</td>
        <td>${fpct(ev.per_class_coverage[2])}</td>
        <td>${fpct(ev.empty_rate)}</td>
      </tr>`;
    }).join("");
    document.getElementById("cp-table").innerHTML =
      `<thead><tr><th>Condition</th><th>Marginal Cov.</th><th>Gap vs ${(target * 100).toFixed(0)}%</th><th>Avg Set Size</th><th>no_sub</th><th>cdm</th><th>axion</th><th>Empty %</th></tr></thead><tbody>${rows}</tbody>`;
  }

  // 3. Calibration Paradox
  function renderCalibration() {
    const list = ["id_test", ...D.conditions];
    const lbls = list.map((c) => (c === "id_test" ? "ID Test" : LABELS[c]));
    drawLineChart(document.getElementById("cal-ece-chart"), lbls, [
      { name: "Raw", values: list.map((c) => getSplit(c).ensemble_raw.ece), color: "#9095a2" },
      { name: "Member TS", values: list.map((c) => getSplit(c).ensemble_ts.ece), color: "#e5e7eb" },
      { name: "Post-TS", values: list.map((c) => getSplit(c).ensemble_post_ts.ece), color: "#d99b38" },
    ], { yMin: 0, yMax: 0.56 });

    drawLineChart(document.getElementById("cal-nll-chart"), lbls, [
      { name: "Raw", values: list.map((c) => getSplit(c).ensemble_raw.nll), color: "#9095a2" },
      { name: "Member TS", values: list.map((c) => getSplit(c).ensemble_ts.nll), color: "#e5e7eb" },
      { name: "Post-TS", values: list.map((c) => getSplit(c).ensemble_post_ts.nll), color: "#c2594b" },
    ], { yMin: 0, yMax: 2.9 });

    const cond = document.getElementById("cal-condition").value;
    document.getElementById("cal-rel-title").textContent = `Reliability Diagram — ${LABELS[cond]}`;
    const sp = getSplit(cond);
    const W = 440, H = 260, pL = 44, pR = 16, pT = 18, pB = 34;
    const iw = W - pL - pR, ih = H - pT - pB;
    const sx = (v) => pL + ((v - 0.3) / 0.72) * iw;
    const sy = (v) => pT + ih - v * ih;
    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= 4; g++) {
      const y = pT + (ih * g) / 4;
      svg += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="#1f2430"/>`;
      svg += `<text x="${pL - 6}" y="${y + 3}" text-anchor="end" fill="#8b93a7" font-size="9" font-family="monospace">${(1 - g / 4).toFixed(2)}</text>`;
    }
    svg += `<line x1="${sx(0.3)}" y1="${sy(0.3)}" x2="${sx(1.0)}" y2="${sy(1.0)}" stroke="#34d399" stroke-dasharray="4 4" stroke-width="1.2"/>`;
    [["ensemble_ts", "#60a5fa", "Member TS"], ["ensemble_post_ts", "#a78bfa", "Post-TS"]].forEach(([mk, col, name], idx) => {
      const bins = sp[mk].reliability_bins.filter((b) => b.count >= 5);
      const pts = bins.map((b) => `${sx(b.mean_confidence).toFixed(1)},${sy(b.accuracy).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts}"/>`;
      bins.forEach((b) => {
        svg += `<circle cx="${sx(b.mean_confidence).toFixed(1)}" cy="${sy(b.accuracy).toFixed(1)}" r="3.4" fill="${col}"><title>${name}: conf=${f3(b.mean_confidence)} acc=${f3(b.accuracy)} (n=${b.count})</title></circle>`;
      });
      svg += `<text x="${pL + idx * 85}" y="12" fill="${col}" font-size="9.5">● ${name}</text>`;
    });
    [0.4, 0.6, 0.8, 1.0].forEach((xv) => {
      svg += `<text x="${sx(xv).toFixed(1)}" y="${H - pB + 12}" text-anchor="middle" fill="#8b93a7" font-size="8.8" font-family="monospace">${xv.toFixed(1)}</text>`;
    });
    svg += `<text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="#8b93a7" font-size="9.5">Mean Predicted Confidence</text></svg>`;
    document.getElementById("cal-rel-chart").innerHTML = svg;

    const rConds = ["id_test", "nominal", "psf_016", "bkg_002", "bkg_003", "ring_matched"];
    document.getElementById("cal-radial-table").innerHTML =
      `<thead><tr><th>Condition</th><th>Raw ECE</th><th>TS ECE</th><th>Raw NLL</th><th>TS NLL</th><th>TS HC80 Err</th></tr></thead><tbody>` +
      rConds.map((c) => {
        const rr = getSplit(c).radial_raw, rt = getSplit(c).radial_ts;
        return `<tr><td>${LABELS[c]}</td><td>${f3(rr.ece)}</td><td>${f3(rt.ece)}</td><td>${f3(rr.nll)}</td><td style="color:${rt.nll > 5 ? "#f87171" : "inherit"}">${f3(rt.nll)}</td><td>${rt.high_confidence_errors["0.80"].count}</td></tr>`;
      }).join("") + `</tbody>`;
  }

  // 4. Selective Prediction
  function renderSelective() {
    const cond = document.getElementById("sel-condition").value;
    document.getElementById("sel-rc-title").textContent = `Risk–Coverage Curve — ${LABELS[cond]} (ensemble_ts)`;
    const sel = D.conditions_eval[cond].ensemble_ts.selective;
    const W = 520, H = 260, pL = 44, pR = 16, pT = 22, pB = 34;
    const iw = W - pL - pR, ih = H - pT - pB;
    const yMax = Math.max(0.35, ...["msp_uncertainty", "total_entropy", "mutual_information"].map((m) => Math.max(...sel[m].curve_risks)));
    const sx = (c) => pL + c * iw;
    const sy = (r) => pT + ih - (r / yMax) * ih;
    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
    for (let g = 0; g <= 4; g++) {
      const rv = (yMax * g) / 4;
      const y = sy(rv);
      svg += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="#1f2430"/>`;
      svg += `<text x="${pL - 6}" y="${y + 3}" text-anchor="end" fill="#8b93a7" font-size="9" font-family="monospace">${rv.toFixed(2)}</text>`;
    }
    const defs = [
      ["msp_uncertainty", "#e5e7eb", "MSP", ""],
      ["expected_entropy", "#8ba89e", "Exp. H", ""],
      ["mutual_information", "#d99b38", "MI (epist.)", "5 3"],
    ];
    defs.forEach(([m, col, name, dash], i) => {
      const pts = sel[m].curve_coverages.map((cv, j) => `${sx(cv).toFixed(1)},${sy(sel[m].curve_risks[j]).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${col}" stroke-width="2" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts}"/>`;
      svg += `<text x="${pL + i * 140}" y="12" fill="${col}" font-size="9.2">${name} (AURC ${f3(sel[m].aurc)})</text>`;
    });
    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach((xv) => {
      svg += `<text x="${sx(xv).toFixed(1)}" y="${H - pB + 12}" text-anchor="middle" fill="#8b93a7" font-size="8.8" font-family="monospace">${xv.toFixed(1)}</text>`;
    });
    svg += `<text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="#8b93a7" font-size="9.5">Coverage (Fraction Accepted)</text></svg>`;
    document.getElementById("sel-rc-chart").innerHTML = svg;

    document.getElementById("sel-abstain-table").innerHTML =
      `<thead><tr><th>Condition</th><th>Base Acc</th><th>Cov.</th><th>Sel. Acc</th><th>no_sub Rej</th><th>cdm Rej</th><th>axion Rej</th></tr></thead><tbody>` +
      D.conditions.map((c) => {
        const ab = D.conditions_eval[c].ensemble_ts.selective.msp_uncertainty.id_threshold_abstention;
        return `<tr><td>${LABELS[c]}</td><td>${fpct(D.conditions_eval[c].ensemble_ts.accuracy)}</td><td>${fpct(ab.coverage)}</td><td>${fpct(ab.selective_accuracy)}</td><td>${fpct(ab.per_class_rejection_rate[0])}</td><td>${fpct(ab.per_class_rejection_rate[1])}</td><td>${fpct(ab.per_class_rejection_rate[2])}</td></tr>`;
      }).join("") + `</tbody>`;

    const mlist = ["msp_uncertainty", "margin_uncertainty", "total_entropy", "expected_entropy", "mutual_information", "vote_disagreement"];
    document.getElementById("sel-auroc-table").innerHTML =
      `<thead><tr><th>Condition</th><th>MSP</th><th>Margin</th><th>Total H</th><th>Expected H</th><th>Mutual Info</th><th>Vote Dis.</th></tr></thead><tbody>` +
      D.conditions.map((c) => {
        const s = D.conditions_eval[c].ensemble_ts.selective;
        return `<tr><td>${LABELS[c]}</td>${mlist.map((m) => {
          const v = s[m].failure_auroc;
          const bg = v < 0.5 ? "rgba(185,28,28,0.45)" : v >= 0.85 ? "rgba(16,185,129,0.28)" : "transparent";
          return `<td style="background:${bg}">${f3(v)}</td>`;
        }).join("")}</tr>`;
      }).join("") + `</tbody>`;
  }

  // 5. Paired Transitions
  function renderPaired() {
    const cond = document.getElementById("pair-condition").value;
    const pt = D.conditions_eval[cond].ensemble_ts.paired_transition;
    const un = D.unanimous_5seed_errors[cond];
    document.getElementById("pair-summary-title").textContent = `Transition Breakdown — Nominal → ${LABELS[cond]}`;
    document.getElementById("pair-stats").innerHTML = [
      ["Flip Rate", fpct(pt.flip_rate)],
      ["Asymmetry", (pt.asymmetry_index >= 0 ? "+" : "") + pt.asymmetry_index.toFixed(2)],
      ["Induced HC≥0.80", pt.induced_high_conf_errors],
      ["Unan. 5-Seed", un.unanimous_hc80_count],
    ].map(([k, v]) => `<div class="stat-mini"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

    const total = pt.n || 1;
    const segs = [
      ["C→C", pt.correct_to_correct, "#34d399"],
      ["I→C", pt.incorrect_to_correct, "#22d3ee"],
      ["C→I", pt.correct_to_incorrect, "#f87171"],
      ["I→I", pt.incorrect_to_incorrect, "#475569"],
    ];
    let x = 0;
    let bar = `<svg viewBox="0 0 520 56" xmlns="http://www.w3.org/2000/svg">`;
    segs.forEach(([name, cnt, col]) => {
      const w = (cnt / total) * 520;
      if (w > 0) bar += `<rect x="${x.toFixed(1)}" y="8" width="${w.toFixed(1)}" height="24" fill="${col}"/>`;
      if (w > 46) bar += `<text x="${(x + w / 2).toFixed(1)}" y="24" text-anchor="middle" fill="#061016" font-size="10" font-weight="600" font-family="monospace">${name} ${cnt}</text>`;
      x += w;
    });
    bar += `<text x="0" y="50" fill="#8b93a7" font-size="9.5">C→C: ${pt.correct_to_correct} · I→C: ${pt.incorrect_to_correct} · C→I: ${pt.correct_to_incorrect} · I→I: ${pt.incorrect_to_incorrect}</text></svg>`;
    document.getElementById("pair-bar").innerHTML = bar;

    const mat = pt.prediction_transition_matrix;
    document.getElementById("pair-matrix").innerHTML =
      `<table><thead><tr><th>Nom \\ Shf</th>${CLS.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
      mat.map((row, i) => `<tr><th>${CLS[i]}</th>${row.map((v, j) => `<td class="${i === j ? "diag" : ""}">${v}</td>`).join("")}</tr>`).join("") +
      `</tbody></table>`;

    const exs = D.failure_examples[cond] || [];
    document.getElementById("pair-gallery").innerHTML = exs.length
      ? exs.map((e) => `<div class="fail-card">
          <div class="fail-card-head">
            <span>grp ${String(e.group).padStart(3, "0")} · true: ${e.true_class}</span>
            <span style="color:#f87171">pred: ${e.predicted_class} (${(e.ensemble_conf * 100).toFixed(1)}%)</span>
          </div>
          <div class="fail-imgs">
            <div><img src="${e.nom_img}" alt="nominal"/><span>nominal</span></div>
            <div><img src="${e.shf_img}" alt="shifted"/><span>${LABELS[cond]}</span></div>
            <div><img src="${e.diff_img}" alt="diff"/><span>shifted − nom</span></div>
          </div>
        </div>`).join("")
      : `<p class="fine-print">No unanimous 5-seed high-confidence errors (all 5 seeds wrong on the same class with confidence ≥ 0.80) occurred in <code>${LABELS[cond]}</code>.</p>`;
  }

  // 6. Seeds & Provenance
  function renderSeeds() {
    const cond = document.getElementById("seed-condition").value;
    const ce = D.conditions_eval[cond];
    document.getElementById("seed-table").innerHTML =
      `<thead><tr><th>Model</th><th>T (temp_cal)</th><th>Acc</th><th>Macro-AUC</th><th>Raw ECE</th><th>TS ECE</th><th>TS NLL</th><th>LAC@90 Cov</th><th>Flip Rate</th></tr></thead><tbody>` +
      D.seeds.map((s) => {
        const mr = ce.seeds_raw[String(s)], mt = ce.seeds_ts[String(s)];
        const cov = ce.conformal[`cnn_seed${s}_ts`]["0.10"].lac.empirical_coverage;
        return `<tr><td>cnn_seed${s}</td><td>${D.temperatures[`cnn_seed${s}`].toFixed(4)}</td><td>${fpct(mt.accuracy)}</td><td>${f3(mt.macro_auc)}</td><td>${f3(mr.ece)}</td><td>${f3(mt.ece)}</td><td>${f3(mt.nll)}</td><td>${fpct(cov)}</td><td>${fpct(mt.paired_transition.flip_rate)}</td></tr>`;
      }).join("") +
      `<tr><td><strong>ensemble_post_ts</strong></td><td>${D.temperatures.ensemble_post_ts.toFixed(4)}</td><td><strong>${fpct(ce.ensemble_post_ts.accuracy)}</strong></td><td>${f3(ce.ensemble_post_ts.macro_auc)}</td><td>${f3(ce.ensemble_raw.ece)}</td><td>${f3(ce.ensemble_post_ts.ece)}</td><td>${f3(ce.ensemble_post_ts.nll)}</td><td>${fpct(ce.conformal.ensemble_post_ts["0.10"].lac.empirical_coverage)}</td><td>${fpct(ce.ensemble_post_ts.paired_transition.flip_rate)}</td></tr>` +
      `<tr><td>radial_baseline</td><td>${D.temperatures.radial.toFixed(4)}</td><td>${fpct(ce.radial_ts.accuracy)}</td><td>${f3(ce.radial_ts.macro_auc)}</td><td>${f3(ce.radial_raw.ece)}</td><td>${f3(ce.radial_ts.ece)}</td><td>${f3(ce.radial_ts.nll)}</td><td>${fpct(ce.conformal.radial_ts["0.10"].lac.empirical_coverage)}</td><td>${fpct(ce.radial_ts.paired_transition.flip_rate)}</td></tr></tbody>`;

    const prov = D.provenance;
    const items = [
      ["Disjoint Partition Sizes", JSON.stringify(prov.disjoint_check.sizes)],
      ["Max Pairwise Overlap", String(Math.max(...Object.values(prov.disjoint_check.pairwise_overlaps)))],
      ["train_1800 Canonical SHA-256", prov.train_canonical_digest],
      ["benchmark_11cond Manifest SHA-256", prov.benchmark_manifest_sha256],
      ["Extracted Raw Logits SHA-256", prov.logits_sha256],
      ["Max Parity Diff vs Shift360", JSON.stringify(Object.fromEntries(Object.entries(prov.parity_vs_shift360).map(([k, v]) => [k, Number(v.toExponential(2))])))],
    ];
    document.getElementById("provenance-block").innerHTML =
      items.map(([k, v]) => `<div class="prov-item"><div class="pk">${k}</div>${v}</div>`).join("");
  }

  ["cp-method", "cp-alpha", "cp-model"].forEach((id) => document.getElementById(id).addEventListener("change", renderConformal));
  document.getElementById("cal-condition").addEventListener("change", renderCalibration);
  document.getElementById("sel-condition").addEventListener("change", renderSelective);
  document.getElementById("pair-condition").addEventListener("change", renderPaired);
  document.getElementById("seed-condition").addEventListener("change", renderSeeds);

  renderAtlas();
  renderConformal();
  renderCalibration();
  renderSelective();
  renderPaired();
  renderSeeds();
})();
