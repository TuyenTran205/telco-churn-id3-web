let overviewData = null;
let igChartInstance = null;
let benchChartInstance = null;
let lastBatchCsvText = "";
let lastBatchFilename = "telco_churn_predictions.csv";

// =========================================================
// 1. ĐIỀU HƯỚNG TAB
// =========================================================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("is-active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("is-active"));
    btn.classList.add("is-active");
    document.getElementById(`tab-${target}`).classList.add("is-active");
  });
});

// =========================================================
// 2. TẢI DỮ LIỆU TỔNG QUAN & BIỂU ĐỒ (TAB 1)
// =========================================================
async function loadOverview() {
  const res = await fetch("/api/overview?max_depth=4");
  overviewData = await res.json();

  const ds = overviewData.dataset;
  const ev = overviewData.id3_evaluation;
  const topFeat = overviewData.ig_ranking[0];

  document.getElementById("kpi-total").textContent = ds.total_rows.toLocaleString("vi-VN");
  document.getElementById("kpi-churn-dist").textContent =
    `${ds.no_count.toLocaleString("vi-VN")} Ở lại · ${ds.yes_count.toLocaleString("vi-VN")} Rời mạng (${ds.churn_rate_pct}%)`;

  document.getElementById("kpi-acc").textContent = `${ev.accuracy}%`;
  document.getElementById("kpi-split").textContent =
    `Train: ${ds.train_rows.toLocaleString("vi-VN")} · Test: ${ds.test_rows.toLocaleString("vi-VN")}`;

  const yesRep = ev.report.Yes;
  document.getElementById("kpi-f1-yes").textContent = yesRep.f1.toFixed(4);
  document.getElementById("kpi-pr-yes").textContent =
    `Precision ${yesRep.precision.toFixed(4)} · Recall ${yesRep.recall.toFixed(4)}`;

  document.getElementById("kpi-top-feat").textContent = topFeat.feature;
  document.getElementById("kpi-top-ig").textContent = `Information Gain = ${topFeat.ig.toFixed(5)}`;

  renderIgChart(overviewData.ig_ranking.slice(0, 10));
  renderBenchmarkChart("split_70_30");
  renderEvaluationTables(ev.confusion_matrix, ev.report);
}

function renderIgChart(top10) {
  const ctx = document.getElementById("igChart").getContext("2d");
  if (igChartInstance) igChartInstance.destroy();

  const colors = top10.map((_, idx) =>
    idx === 0 ? "#2563A6" : idx < 3 ? "#5AAAD0" : "#9AD2E8"
  );

  igChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: top10.map((d) => d.feature),
      datasets: [
        {
          label: "Information Gain",
          data: top10.map((d) => d.ig),
          backgroundColor: colors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#DFECF3" }, ticks: { color: "#5B6F82" } },
        y: { grid: { display: false }, ticks: { color: "#1E293B", font: { weight: 600 } } },
      },
    },
  });
}

function renderBenchmarkChart(mode) {
  const ctx = document.getElementById("benchChart").getContext("2d");
  if (benchChartInstance) benchChartInstance.destroy();

  const rows = overviewData.benchmark[mode];
  benchChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.model),
      datasets: [
        {
          label: "Accuracy (%)",
          data: rows.map((r) => r.accuracy),
          backgroundColor: "#7FC4E0",
          borderRadius: 6,
        },
        {
          label: "F1-Score lớp Yes (%)",
          data: rows.map((r) => +(r.f1_yes * 100).toFixed(2)),
          backgroundColor: "#2563A6",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, color: "#1E293B" } },
      },
      scales: {
        y: { min: 40, max: 90, grid: { color: "#DFECF3" }, ticks: { color: "#5B6F82" } },
        x: { grid: { display: false }, ticks: { color: "#1E293B", font: { weight: 600 } } },
      },
    },
  });
}

document.querySelectorAll("#bench-switch .pill-opt").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#bench-switch .pill-opt").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    if (overviewData) renderBenchmarkChart(btn.dataset.mode);
  });
});

function renderEvaluationTables(cm, report) {
  const cmBody = document.querySelector("#cm-table tbody");
  cmBody.innerHTML = `
    <tr>
      <td><strong>Thực tế: Ở lại (No)</strong></td>
      <td class="num"><span class="badge badge-safe">${cm.No.No} (TN)</span></td>
      <td class="num">${cm.No.Yes} (FP)</td>
    </tr>
    <tr>
      <td><strong>Thực tế: Rời mạng (Yes)</strong></td>
      <td class="num">${cm.Yes.No} (FN)</td>
      <td class="num"><span class="badge badge-danger">${cm.Yes.Yes} (TP)</span></td>
    </tr>
  `;

  const repBody = document.querySelector("#report-table tbody");
  repBody.innerHTML = ["No", "Yes"]
    .map((lbl) => {
      const r = report[lbl];
      const badge = lbl === "No" ? "badge-safe" : "badge-danger";
      return `
        <tr>
          <td><span class="badge ${badge}">${lbl}</span></td>
          <td class="num">${r.precision.toFixed(4)}</td>
          <td class="num">${r.recall.toFixed(4)}</td>
          <td class="num"><strong>${r.f1.toFixed(4)}</strong></td>
          <td class="num">${r.support.toLocaleString("vi-VN")}</td>
        </tr>
      `;
    })
    .join("");
}

// =========================================================
// 3. DỰ ĐOÁN 1 KHÁCH HÀNG (TAB 2)
// =========================================================
function applyPreset(preset) {
  const form = document.getElementById("predict-form");
  Object.entries(preset).forEach(([k, v]) => {
    const el = form.elements[k];
    if (el) el.value = v;
  });
}

document.getElementById("btn-preset-risk").addEventListener("click", () => {
  applyPreset({
    Contract: "Month-to-month",
    tenure: 2,
    MonthlyCharges: 95.0,
    TotalCharges: 190.0,
    PaymentMethod: "Electronic check",
    PaperlessBilling: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    TechSupport: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
    PhoneService: "Yes",
    MultipleLines: "No",
    gender: "Female",
    SeniorCitizen: "No",
    Partner: "No",
    Dependents: "No",
  });
});

document.getElementById("btn-preset-safe").addEventListener("click", () => {
  applyPreset({
    Contract: "Two year",
    tenure: 60,
    MonthlyCharges: 65.0,
    TotalCharges: 3900.0,
    PaymentMethod: "Bank transfer (automatic)",
    PaperlessBilling: "No",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    TechSupport: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
    PhoneService: "Yes",
    MultipleLines: "Yes",
    gender: "Male",
    SeniorCitizen: "No",
    Partner: "Yes",
    Dependents: "Yes",
  });
});

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btn-submit-predict");
  btn.disabled = true;
  btn.textContent = "Đang phân tích...";

  const formData = new FormData(e.target);
  const payload = Object.fromEntries(formData.entries());

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi phân tích");

    document.getElementById("predict-empty").classList.add("hidden");
    document.getElementById("predict-result").classList.remove("hidden");

    const banner = document.getElementById("result-banner");
    banner.className = "result-banner " + (data.prediction === "Yes" ? "is-yes" : "is-no");
    document.getElementById("result-title").textContent =
      data.prediction === "Yes"
        ? "Cảnh báo: Nguy cơ RỜI MẠNG (Churn = Yes)"
        : "Trạng thái: Khách hàng Ở LẠI (Churn = No)";
    document.getElementById("result-sub").textContent = data.matched_leaf
      ? "Khớp chính xác một nhánh lá trên cây quyết định ID3."
      : "Nhánh chưa xuất hiện trong tập học — trả về nhãn đa số mặc định.";

    const norm = data.normalized_input;
    document.getElementById("result-chips").innerHTML = [
      `tenure → ${norm.tenure}`,
      `MonthlyCharges → ${norm.MonthlyCharges}`,
      `TotalCharges → ${norm.TotalCharges}`,
      `SeniorCitizen → ${norm.SeniorCitizen}`,
    ]
      .map((txt) => `<span class="chip">${txt}</span>`)
      .join("");

    document.getElementById("result-path").innerHTML = data.path
      .map(
        (step, i) => `
        <li class="path-item">
          <span class="path-step">${i + 1}</span>
          <span><strong>${step.feature}</strong> == "${step.value}"</span>
        </li>`
      )
      .join("");

    document.getElementById("result-recs").innerHTML = data.recommendations
      .map((r) => `<li>${r}</li>`)
      .join("");
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Phân tích nguy cơ rời mạng";
  }
});

// =========================================================
// 4. PHÂN TÍCH CSV HÀNG LOẠT & TÙY BIẾN (TAB 3)
// =========================================================
document.querySelectorAll("#csv-mode-switch .pill-opt").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#csv-mode-switch .pill-opt").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    const mode = btn.dataset.csvMode;
    document.getElementById("csv-mode-telco").classList.toggle("hidden", mode !== "telco");
    document.getElementById("csv-mode-custom").classList.toggle("hidden", mode !== "custom");
  });
});

const dropzone = document.getElementById("telco-dropzone");
const telcoInput = document.getElementById("telco-file-input");

dropzone.addEventListener("click", () => telcoInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("is-drag");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-drag");
  if (e.dataTransfer.files.length) uploadTelcoCsv(e.dataTransfer.files[0]);
});
telcoInput.addEventListener("change", () => {
  if (telcoInput.files.length) uploadTelcoCsv(telcoInput.files[0]);
});

async function uploadTelcoCsv(file) {
  const alertBox = document.getElementById("telco-batch-alert");
  const resultBox = document.getElementById("telco-batch-result");
  alertBox.innerHTML = `<div class="alert alert-info">Đang tiền xử lý và chấm điểm <strong>${file.name}</strong>...</div>`;
  resultBox.classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);

  try {
    const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi xử lý CSV");

    alertBox.innerHTML = "";
    resultBox.classList.remove("hidden");
    lastBatchCsvText = data.result_csv;
    lastBatchFilename = `ket_qua_${file.name}`;

    let statsHtml = `
      <span class="badge badge-pastel">Tổng dòng: ${data.total.toLocaleString("vi-VN")}</span>
      <span class="badge badge-danger">Nguy cơ rời mạng (Yes): ${data.predicted_yes.toLocaleString("vi-VN")} (${data.predicted_churn_rate}%)</span>
      <span class="badge badge-safe">Ổn định (No): ${data.predicted_no.toLocaleString("vi-VN")}</span>
    `;
    if (data.evaluation) {
      statsHtml += `<span class="badge badge-pastel">Accuracy đối soát: ${data.evaluation.accuracy}%</span>`;
    }
    document.getElementById("telco-batch-stats").innerHTML = statsHtml;

    const cols = data.preview_columns;
    document.querySelector("#telco-preview-table thead").innerHTML =
      `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    document.querySelector("#telco-preview-table tbody").innerHTML = data.preview_rows
      .map(
        (row) =>
          `<tr>${cols
            .map((c) => {
              const val = row[c];
              if (c === "Predicted_Churn") {
                const cls = val === "Yes" ? "badge-danger" : "badge-safe";
                return `<td><span class="badge ${cls}">${val}</span></td>`;
              }
              return `<td>${val}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
  } catch (err) {
    alertBox.innerHTML = `<div class="alert alert-error">${err.message}</div>`;
  }
}

document.getElementById("btn-download-csv").addEventListener("click", () => {
  if (!lastBatchCsvText) return;
  const blob = new Blob([lastBatchCsvText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = lastBatchFilename;
  a.click();
  URL.revokeObjectURL(url);
});

// Chế độ B: Custom CSV Mini-Weka
document.getElementById("custom-file-input").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    const firstLine = (ev.target.result || "").split(/\r?\n/)[0];
    if (!firstLine) return;
    const cols = firstLine.split(",").map((c) => c.replace(/^"|"$/g, "").trim()).filter(Boolean);
    const select = document.getElementById("custom-target");
    select.innerHTML = cols.map((c) => `<option value="${c}">${c}</option>`).join("");
    if (cols.length) select.value = cols[cols.length - 1];
  };
  reader.readAsText(file.slice(0, 8192));
});

document.getElementById("btn-run-custom").addEventListener("click", async () => {
  const file = document.getElementById("custom-file-input").files[0];
  const target = document.getElementById("custom-target").value;
  const dropCols = document.getElementById("custom-drop").value;
  const maxDepth = document.getElementById("custom-depth").value;
  const alertBox = document.getElementById("custom-alert");
  const resultBox = document.getElementById("custom-result");

  if (!file || !target) {
    alertBox.innerHTML = `<div class="alert alert-error">Vui lòng chọn tệp CSV và cột nhãn mục tiêu.</div>`;
    return;
  }

  alertBox.innerHTML = `<div class="alert alert-info">Đang rời rạc hóa dữ liệu và chạy thuật toán ID3 thuần Python...</div>`;
  resultBox.classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("target_col", target);
  fd.append("drop_cols", dropCols);
  fd.append("max_depth", maxDepth);
  fd.append("test_size", "0.3");

  try {
    const res = await fetch("/api/train-custom", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không thể huấn luyện trên tệp này");

    alertBox.innerHTML = "";
    resultBox.classList.remove("hidden");

    document.getElementById("custom-stats").innerHTML = `
      <span class="badge badge-pastel">Tổng mẫu: ${data.total_rows} (Train ${data.train_rows} / Test ${data.test_rows})</span>
      <span class="badge badge-safe">Accuracy Test: ${data.accuracy}%</span>
      <span class="badge badge-pastel">Số nút lá: ${data.tree_stats.leaf_nodes}</span>
      ${
        data.binned_numeric_cols.length
          ? `<span class="badge badge-pastel">Tự động rời rạc hóa: ${data.binned_numeric_cols.join(", ")}</span>`
          : ""
      }
    `;

    document.getElementById("custom-ig-list").innerHTML = data.ig_ranking
      .map((item, idx) => `<div>${idx + 1}. <strong>${item.feature}</strong>: IG = ${item.ig.toFixed(5)}</div>`)
      .join("");

    document.getElementById("custom-tree-view").innerHTML = renderTreeHtml(data.tree);
  } catch (err) {
    alertBox.innerHTML = `<div class="alert alert-error">${err.message}</div>`;
  }
});

// =========================================================
// 5. KHÁM PHÁ CÂY QUYẾT ĐỊNH ID3 (TAB 4)
// =========================================================
function renderTreeHtml(node, edgeLabel = null) {
  if (typeof node !== "object" || node === null) {
    const badgeCls = node === "Yes" ? "badge-danger" : "badge-safe";
    const prefix = edgeLabel ? `<strong>${edgeLabel}</strong> → ` : "";
    return `<li class="tree-node"><div class="tree-leaf">${prefix}Dự đoán: <span class="badge ${badgeCls}">${node}</span></div></li>`;
  }

  const feature = Object.keys(node)[0];
  const children = node[feature];
  const childHtml = Object.entries(children)
    .map(([val, sub]) => renderTreeHtml(sub, `${feature} == '${val}'`))
    .join("");

  if (edgeLabel === null) {
    return `<ul class="tree-root"><li class="tree-node"><details open><summary class="tree-summary">Nút gốc: ${feature}</summary><ul class="tree-branch">${childHtml}</ul></details></li></ul>`;
  }
  return `<li class="tree-node"><details open><summary class="tree-summary">${edgeLabel} → Chia theo: ${feature}</summary><ul class="tree-branch">${childHtml}</ul></details></li>`;
}

async function loadTree(maxDepth = 4) {
  const res = await fetch(`/api/tree?max_depth=${maxDepth}`);
  const data = await res.json();

  document.getElementById("tree-meta-badges").innerHTML = `
    <span class="badge badge-pastel">max_depth = ${data.max_depth}</span>
    <span class="badge badge-pastel">Nút nhánh: ${data.stats.internal_nodes}</span>
    <span class="badge badge-pastel">Nút lá: ${data.stats.leaf_nodes}</span>
    <span class="badge badge-safe">Accuracy trên tập Test 30%: ${data.accuracy}%</span>
  `;

  document.getElementById("tree-container").innerHTML = renderTreeHtml(data.tree);
  document.getElementById("rules-container").innerHTML = data.rules
    .map((r, i) => {
      const cls = r.prediction === "Yes" ? "badge-danger" : "badge-safe";
      return `<div><strong>Luật ${i + 1}:</strong> IF ${r.conditions.join(" AND ")} → <span class="badge ${cls}">${r.prediction}</span></div>`;
    })
    .join("");
}

document.getElementById("tree-depth-select").addEventListener("change", (e) => {
  loadTree(e.target.value);
});

// Khởi chạy trang
document.addEventListener("DOMContentLoaded", () => {
  loadOverview();
  loadTree(4);
});
