"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const STATUS_LABEL = {
  queued: "대기", preparing: "준비", transcribing: "받아쓰기", diarizing: "화자 구분",
  summarizing: "요약", done: "완료", failed: "실패",
};
const PRIVACY = {
  ollama: "로컬 Ollama 서버로만 보냅니다. 원문이 PC 밖으로 나가지 않습니다(서버 주소가 이 PC 일 때).",
  openai: "받아쓴 원문(AI 직접 분석이면 음성)이 OpenAI 서버로 전송됩니다.",
  gemini: "받아쓴 원문(AI 직접 분석이면 음성)이 Google 서버로 전송됩니다. 무료 티어로 보낸 내용은 Google 제품 개선에 쓰이고 사람이 검토할 수 있습니다.",
  claude: "받아쓴 원문이 Anthropic 서버로 전송됩니다. Claude 는 음성을 직접 받지 않아 항상 Whisper 를 거칩니다.",
  openai_compatible: "입력한 서버 주소로 원문이 전송됩니다.",
};

const DOC_TYPE_OUTLINE = {
  general: "한 줄 요약 → 핵심 내용 → 흐름별 상세(구간마다 주요 수치)",
  lecture: "한 줄 요약 → 핵심 메시지 → 세션·주제별 상세(구간마다 주요 수치) → 질의응답 → 발표자의 결론·제언",
  meeting: "한 줄 요약 → 핵심 내용 → 안건별 논의 → 결정 사항 → 할 일 → 미결·추후 논의",
  interview: "한 줄 요약 → 대화 목적·배경 → 핵심 내용 → 질문-답변 요지 → 대화 흐름 → 합의·약속 → 후속 조치",
};
const SPEED_LABEL = { fast: "빠르게", accurate: "정확하게" };
const DOC_TYPE_KEY = "sorimal.docType";

let settings = null;
let selectedJobId = null;
let pollTimer = null;
let detailView = "summary";

// ---------- 공통 ----------
async function api(path, options = {}) {
  const headers = { "x-sorimal": "1", ...(options.headers || {}) };
  const res = await fetch(path, { ...options, headers });
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) {
    const detail = data && data.detail;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("\n") : detail || `HTTP ${res.status}`;
    throw new Error(message);
  }
  return data;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/** 요약용 간이 마크다운(제목·목록·굵게·문단)만 처리한다. 먼저 이스케이프하므로 HTML 이 실행되지 않는다. */
function renderMarkdown(md) {
  const out = [];
  let list = false;
  const inline = (t) => escapeHtml(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  for (const raw of String(md || "").split("\n")) {
    const line = raw.trimEnd();
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    if (bullet) {
      if (!list) { out.push("<ul>"); list = true; }
      const task = bullet[1].match(/^\[( |x)\]\s+(.*)$/);
      out.push(`<li>${task ? (task[1] === "x" ? "☑ " : "☐ ") + inline(task[2]) : inline(bullet[1])}</li>`);
      continue;
    }
    if (list && /^\s{2,}\S/.test(line)) { // 목록 항목에 이어지는 줄(질의응답의 답 등)
      out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, `<span class="answer">${inline(line.trim())}</span></li>`);
      continue;
    }
    if (list) { out.push("</ul>"); list = false; }
    if (/^>\s?/.test(line)) out.push(`<blockquote>${inline(line.replace(/^>\s?/, ""))}</blockquote>`);
    else if (/^###\s+/.test(line)) out.push(`<h4>${inline(line.replace(/^###\s+/, ""))}</h4>`);
    else if (/^##?\s+/.test(line)) out.push(`<h3>${inline(line.replace(/^##?\s+/, ""))}</h3>`);
    else if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push("</ul>");
  return out.join("");
}

function providerOf(kind) {
  return settings.providers.find((p) => p.kind === kind);
}

// ---------- 탭 ----------
function showTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "jobs") refreshJobs();
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));

// ---------- 새 작업 ----------
function currentSource() { return $("input[name=source]:checked").value; }
function currentMode() { return $("input[name=mode]:checked").value; }

function updateJobForm() {
  if (!settings) return;
  const source = currentSource();
  $$("[data-for]").forEach((el) => { el.hidden = el.dataset.for !== source; });

  const provider = providerOf(settings.provider);
  const direct = $("input[name=mode][value=ai_direct]");
  direct.disabled = !provider.accepts_audio;
  $("#mode-direct-label").classList.toggle("disabled", direct.disabled);
  $("#direct-note").textContent = provider.accepts_audio
    ? `(${provider.label} 로 음성 전송)`
    : `(${provider.label} 은(는) 음성을 받지 못함 — 설정에서 Gemini·OpenAI 선택 시 사용)`;
  if (direct.disabled && direct.checked) $("input[name=mode][value=whisper]").checked = true;

  const whisperPath = source === "youtube" || currentMode() === "whisper";
  const diarize = $("#diarize");
  let note = "";
  if (whisperPath && !settings.diarization_available) {
    diarize.disabled = true;
    note = "화자 구분 기능이 설치되어 있지 않습니다. 설정 → 화자 구분의 안내를 따라 설치하세요.";
  } else if (whisperPath && !settings.hf_token_set) {
    diarize.disabled = true;
    note = "설정 → 화자 구분에서 Hugging Face 토큰을 등록하면 쓸 수 있습니다.";
  } else {
    diarize.disabled = false;
    note = whisperPath ? "pyannote 로 화자를 구분합니다(시간이 더 걸립니다)." : "AI 에 화자를 나눠 받아쓰도록 요청합니다.";
  }
  if (diarize.disabled) diarize.checked = false;
  $("#diarize-note").textContent = note;
  $("#speakers-row").hidden = !diarize.checked;

  $("#doc-type-note").textContent = `목차: ${DOC_TYPE_OUTLINE[$("#doc-type").value]}. 원문에 없는 항목은 빼고 지어내지 않습니다.`;

  const usesWhisper = whisperPath;
  const dev = { auto: settings.cuda_available ? "자동(GPU)" : "자동(CPU)", cpu: "CPU", cuda: "GPU" }[settings.whisper_device];
  const summary = `요약: ${provider.label} ${provider.model || "(모델 미지정)"}`;
  $("#current-config").textContent = usesWhisper
    ? `받아쓰기: Whisper ${settings.whisper_model} · ${dev} · ${SPEED_LABEL[settings.whisper_speed]}  ·  ${summary}`
    : `AI 직접 분석: ${provider.label} ${provider.audio_model || provider.model}  ·  ${summary}`;
}

$$("input[name=source], input[name=mode]").forEach((el) => el.addEventListener("change", updateJobForm));
$("#doc-type").addEventListener("change", () => {
  try { localStorage.setItem(DOC_TYPE_KEY, $("#doc-type").value); } catch { /* 저장하지 못해도 기본값으로 동작 */ }
  updateJobForm();
});
try {
  const saved = localStorage.getItem(DOC_TYPE_KEY);
  if (saved && DOC_TYPE_OUTLINE[saved]) $("#doc-type").value = saved;
} catch { /* 기본값(일반 영상) */ }
$("#diarize").addEventListener("change", updateJobForm);

const drop = $("#drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, () => drop.classList.add("over")));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
$("#file").addEventListener("change", () => {
  const f = $("#file").files[0];
  $("#drop-text").textContent = f ? `${f.name} (${(f.size / 1024 / 1024).toFixed(1)}MB)` : "파일을 끌어다 놓거나 눌러서 고르세요";
});

$("#job-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = $("#form-error");
  err.hidden = true;
  const fd = new FormData();
  const source = currentSource();
  fd.append("source_type", source);
  if (source === "youtube") {
    fd.append("url", $("#url").value.trim());
    fd.append("rights_confirmed", $("#rights").checked ? "true" : "false");
    fd.append("mode", "whisper");
  } else {
    const f = $("#file").files[0];
    if (f) fd.append("file", f);
    fd.append("mode", currentMode());
  }
  fd.append("doc_type", $("#doc-type").value);
  fd.append("terms", $("#terms").value);
  fd.append("diarize", $("#diarize").checked ? "true" : "false");
  const n = $("#num-speakers").value.trim();
  if ($("#diarize").checked && n) fd.append("num_speakers", n);

  const btn = $("#submit");
  btn.disabled = true;
  btn.textContent = source === "audio_file" ? "파일 올리는 중…" : "시작하는 중…";
  try {
    const job = await api("/api/jobs", { method: "POST", body: fd });
    selectedJobId = job.id;
    $("#url").value = "";
    $("#file").value = "";
    $("#terms").value = "";
    $("#terms-msg").textContent = "";
    $("#drop-text").textContent = "파일을 끌어다 놓거나 눌러서 고르세요";
    showTab("jobs");
  } catch (ex) {
    err.textContent = ex.message;
    err.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "시작";
  }
});

$("#terms-from-youtube").addEventListener("click", async () => {
  const msg = $("#terms-msg");
  const btn = $("#terms-from-youtube");
  btn.disabled = true;
  msg.textContent = "영상 정보를 가져오는 중…";
  try {
    const { terms } = await api("/api/youtube/terms", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ url: $("#url").value.trim(), rights_confirmed: $("#rights").checked }),
    });
    const box = $("#terms");
    const have = new Set(box.value.split(/[\n,;]+/).map((t) => t.trim().toLowerCase()).filter(Boolean));
    const added = terms.filter((t) => !have.has(t.toLowerCase()));
    if (added.length) box.value = [box.value.trim(), ...added].filter(Boolean).join("\n");
    // 0건은 실패가 아니라 '찾지 못함'으로 분명히 알린다
    msg.textContent = terms.length ? `${terms.length}개 찾음, 새로 ${added.length}개 더함. 틀린 것은 지우세요.` : "제목·설명에서 고유명사를 찾지 못했습니다(0건). 직접 입력하세요.";
  } catch (ex) {
    msg.textContent = ex.message;
  } finally {
    btn.disabled = false;
  }
});

// ---------- 작업 목록 ----------
async function refreshJobs() {
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch (ex) { console.error(ex); return; }
  const list = $("#job-list");
  list.innerHTML = "";
  $("#no-jobs").hidden = jobs.length > 0;
  for (const job of jobs) {
    const el = document.createElement("button");
    el.type = "button";
    el.className = `job${job.id === selectedJobId ? " selected" : ""}`;
    el.innerHTML = `
      <div class="job-head">
        <span class="job-title">${escapeHtml(job.title || job.source)}</span>
        <span class="status ${job.status}">${STATUS_LABEL[job.status] || job.status}</span>
      </div>
      <div class="job-msg">${escapeHtml(job.status === "failed" ? job.error : job.message)}</div>
      ${job.status === "done" || job.status === "failed" ? "" : `<div class="bar"><i style="width:${Math.round(job.progress * 100)}%"></i></div>`}`;
    el.addEventListener("click", () => { selectedJobId = job.id; detailView = "summary"; refreshJobs(); });
    list.appendChild(el);
  }
  const active = jobs.filter((j) => !["done", "failed"].includes(j.status)).length;
  const badge = $("#active-count");
  badge.hidden = active === 0;
  badge.textContent = active;

  if (selectedJobId && jobs.some((j) => j.id === selectedJobId)) await showDetail(selectedJobId);
  else $("#job-detail").hidden = true;

  clearTimeout(pollTimer);
  if (active > 0) pollTimer = setTimeout(refreshJobs, 1500);
}

async function showDetail(id) {
  const job = await api(`/api/jobs/${id}`);
  const box = $("#job-detail");
  box.hidden = false;
  const done = job.status === "done";
  const st = job.summary_stats;
  const meta = [
    job.source_type === "youtube" ? "유튜브" : "음성 파일",
    job.mode === "ai_direct" ? "AI 직접 분석" : "Whisper",
    job.doc_type_label,
    job.engine,
    job.summary_model ? `요약 ${job.summary_provider} ${job.summary_model}` : null,
    st ? `구간 ${st.sections}개(${st.boundary}) · 호출 ${st.calls}건 · 분량 비율 ${(st.ratio * 100).toFixed(1)}%` : null,
    job.language ? `언어 ${job.language}` : null,
    job.based_on ? "다시 요약한 작업" : null,
  ].filter(Boolean).join(" · ");
  const warnings = job.warnings.length ? `<div class="warn">⚠ ${job.warnings.map(escapeHtml).join("<br>⚠ ")}</div>` : "";
  const notes = job.notes.length ? `<div class="note">${job.notes.map(escapeHtml).join("<br>")}</div>` : "";
  const terms = job.terms.length
    ? `<details class="terms"><summary>용어 힌트 ${job.terms.length}개</summary><p>${job.terms.map(escapeHtml).join(" · ")}</p></details>` : "";
  const finished = done || job.status === "failed";
  const candidates = job.candidates.length ? renderCandidates(job.candidates) : "";
  const error = job.error ? `<div class="error">${escapeHtml(job.error)}${job.transcript ? "\n받아쓴 원문은 아래에서 볼 수 있습니다." : ""}</div>` : "";
  const progress = !done && job.status !== "failed"
    ? `<p class="job-msg">${escapeHtml(job.message)} (${Math.round(job.progress * 100)}%)</p><div class="bar"><i style="width:${Math.round(job.progress * 100)}%"></i></div>` : "";

  if (!job.summary && detailView === "summary") detailView = "transcript";
  const body = detailView === "summary"
    ? `<div class="summary-body">${renderMarkdown(job.summary)}</div>`
    : `<div class="transcript-body">${escapeHtml(job.transcript || "아직 원문이 없습니다.")}</div>`;

  box.innerHTML = `
    <h3>${escapeHtml(job.title || job.source)}</h3>
    <div class="meta">${escapeHtml(meta)}<br>${escapeHtml(job.source)}</div>
    ${progress}${error}${warnings}${notes}${terms}${candidates}
    ${job.transcript ? `
      <div class="detail-tabs">
        <button type="button" data-view="summary" ${job.summary ? "" : "disabled"} class="${detailView === "summary" ? "active" : ""}">요약</button>
        <button type="button" data-view="transcript" class="${detailView === "transcript" ? "active" : ""}">원문</button>
      </div>${body}
      <div class="actions">
        <button type="button" data-copy>${detailView === "summary" ? "요약" : "원문"} 복사</button>
        ${job.summary ? `<a href="/api/jobs/${job.id}/download/summary"><button type="button">요약 내려받기 (.md)</button></a>` : ""}
        <a href="/api/jobs/${job.id}/download/transcript"><button type="button">원문 내려받기 (.txt)</button></a>
        ${job.raw_transcript_available ? `<a href="/api/jobs/${job.id}/download/transcript_raw"><button type="button">교정 전 원문 (.txt)</button></a>` : ""}
        ${finished ? `<button type="button" data-resummarize title="받아쓰기는 다시 하지 않고 지금 교정 사전·요약 설정으로 새 작업을 만듭니다">교정 적용해 다시 요약</button>` : ""}
      </div>
      <p id="detail-msg" class="hint" hidden></p>` : ""}`;
  $$("[data-view]", box).forEach((b) => b.addEventListener("click", () => { detailView = b.dataset.view; showDetail(id); }));
  $$("[data-rule]", box).forEach((b) => b.addEventListener("click", () => addCorrection(b)));
  const again = $("[data-resummarize]", box);
  if (again) again.addEventListener("click", async () => {
    again.disabled = true;
    try {
      const created = await api(`/api/jobs/${job.id}/resummarize`, { method: "POST" });
      selectedJobId = created.id;
      detailView = "summary";
      refreshJobs();
    } catch (ex) {
      const msg = $("#detail-msg", box);
      msg.textContent = ex.message;
      msg.hidden = false;
      again.disabled = false;
    }
  });
  const copy = $("[data-copy]", box);
  if (copy) copy.addEventListener("click", async () => {
    await navigator.clipboard.writeText(detailView === "summary" ? job.summary : job.transcript);
    copy.textContent = "복사했습니다";
  });
}

// 받침이 있으면(ㄹ 받침 제외) '으로', 없으면 '로'
function withRo(word) {
  const code = word.charCodeAt(word.length - 1) - 0xac00;
  const jong = code >= 0 && code < 11172 ? code % 28 : 0;
  return `${word}${jong && jong !== 8 ? "으로" : "로"}`;
}

function renderCandidates(list) {
  const rule = (wrong, right) =>
    `<button type="button" data-rule data-wrong="${escapeHtml(wrong)}" data-right="${escapeHtml(right)}">${escapeHtml(withRo(right))} 통일</button>`;
  const rows = list.map((c) => `
    <tr>
      <td>${escapeHtml(c.wrong)} <small>${c.wrong_count}회</small></td>
      <td>${escapeHtml(c.right)} <small>${c.right_count}회${c.from_hint ? " · 용어 힌트" : ""}</small></td>
      <td class="rule-buttons">${rule(c.wrong, c.right)}${c.from_hint ? "" : rule(c.right, c.wrong)}</td>
    </tr>`).join("");
  return `
    <details class="candidates">
      <summary>교정 후보 ${list.length}건 — 같은 말을 다르게 받아쓴 것으로 보이는 표기</summary>
      <p class="hint">맞는 쪽을 골라 교정 사전에 넣은 뒤 '교정 적용해 다시 요약'을 누르세요. 다른 낱말이면 넘어가면 됩니다(많이 나온 쪽이 틀린 경우도 있습니다).</p>
      <table><thead><tr><th>표기 A</th><th>표기 B</th><th></th></tr></thead><tbody>${rows}</tbody></table>
    </details>`;
}

async function addCorrection(btn) {
  btn.disabled = true;
  try {
    settings = await api("/api/corrections", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ wrong: btn.dataset.wrong, right: btn.dataset.right }),
    });
    $("#corrections").value = settings.corrections_text;
    $("#corrections-count").textContent = `(규칙 ${settings.corrections_count}개)`;
    btn.textContent = `사전에 넣음: ${btn.dataset.wrong} → ${btn.dataset.right}`;
    $$("button[data-rule]", btn.closest("td")).forEach((b) => { b.disabled = true; });
  } catch (ex) {
    btn.disabled = false;
    btn.textContent = ex.message;
  }
}

// ---------- 설정 ----------
function fillSettingsForm() {
  const sel = $("#provider");
  sel.innerHTML = settings.providers.map((p) => `<option value="${p.kind}">${escapeHtml(p.label)}${p.accepts_audio ? " · 음성 직접 분석 가능" : ""}</option>`).join("");
  sel.value = settings.provider;
  renderProviderFields();
  $("#whisper-device").value = settings.whisper_device;
  $("#whisper-preset").value = settings.whisper_preset;
  $("#whisper-language").value = settings.whisper_language;
  $("#cuda-note").textContent = settings.cuda_available ? "이 PC 에서 GPU(CUDA)를 찾았습니다." : "GPU(CUDA)를 찾지 못했습니다. 자동이면 CPU 로 실행합니다.";
  $("#hf-token").value = "";
  $("#hf-token").placeholder = settings.hf_token_set ? `저장됨 ${settings.hf_token_hint} (바꾸려면 새로 입력)` : "hf_...";
  $("#hf-token-clear").checked = false;
  // 끝난 단계는 숨기고 남은 단계만 보인다.
  const hfNote = $("#hf-note");
  $("#diar-install").hidden = settings.diarization_available;
  document.querySelectorAll("[data-diar-token-step]").forEach((li) => { li.hidden = settings.hf_token_set; });
  if (settings.diarization_available && settings.hf_token_set) {
    hfNote.textContent = "✓ 준비됨 — 새 작업에서 화자 구분을 켤 수 있습니다.";
    hfNote.className = "hint status-ok";
  } else {
    const left = [!settings.diarization_available && "기능 설치", !settings.hf_token_set && "모델 동의·토큰 등록"].filter(Boolean);
    hfNote.textContent = `✗ 아직 쓸 수 없습니다. 남은 단계: ${left.join(", ")}`;
    hfNote.className = "hint status-bad";
  }
  $("#summary-language").value = settings.summary_language;
  $("#chunk-chars").value = settings.chunk_chars ?? "";
  $("#chunk-chars").placeholder = `기본값 ${settings.effective_chunk_chars}`;
  $("#chunk-note").textContent = "구간 하나의 최대 길이입니다. 비우면 공급자 기본값(로컬 4,000 / 클라우드 16,000). 실제 구간은 주제가 바뀌는 곳에서 나뉩니다.";
  $("#ollama-num-ctx").value = settings.ollama_num_ctx;
  $("#ollama-think").checked = settings.ollama_think;
  $("#whisper-speed").value = settings.whisper_speed;
  $("#embedding-enabled").checked = settings.embedding_enabled;
  $("#embedding-model").value = settings.embedding_model;
  $("#embedding-cmd").textContent = `ollama pull ${settings.embedding_model}`;
  $("#corrections").value = settings.corrections_text;
  $("#corrections-count").textContent = settings.corrections_count ? `(규칙 ${settings.corrections_count}개)` : "";
  $("#glossary").value = settings.glossary_text;
  $("#glossary-count").textContent = settings.glossary_count ? `(${settings.glossary_count}개)` : "";
  $("#base-glossary-title").textContent = `기본 용어집 ${settings.base_glossary.length}개 (함께 쓰임)`;
  $("#base-glossary").textContent = settings.base_glossary.join(" · ");
  checkEmbedding();
}

// Ollama 는 태그 없는 이름을 ":latest" 로 본다(bge-m3 == bge-m3:latest).
function ollamaTag(name) {
  return name.includes(":") ? name : `${name}:latest`;
}

async function checkEmbedding() {
  const el = $("#embedding-status");
  const install = $("#embedding-install");
  el.className = "hint";
  el.textContent = "설치 상태 확인 중…";
  try {
    const s = await api("/api/embedding/status");
    $("#embedding-cmd").textContent = s.install_command;
    // 설치 명령은 설치되지 않았거나 확인하지 못했을 때만 보인다.
    install.hidden = !s.enabled || s.installed === true;
    if (!s.enabled) { el.textContent = s.message; return; }
    const mark = s.installed === true ? "✓" : s.installed === false ? "✗" : "?";
    el.textContent = `${mark} ${s.message}`;
    el.className = `hint ${s.installed === true ? "status-ok" : s.installed === false ? "status-bad" : "status-unknown"}`;
  } catch (ex) {
    install.hidden = false;
    el.textContent = `? 확인하지 못했습니다: ${ex.message}`;
    el.className = "hint status-unknown";
  }
}
$("#embedding-check").addEventListener("click", async () => {
  try { await saveSettings(true); } catch { return; }
  checkEmbedding();
});
$("#embedding-model").addEventListener("input", () => {
  $("#embedding-cmd").textContent = `ollama pull ${$("#embedding-model").value.trim() || "bge-m3"}`;
  const el = $("#embedding-status");
  el.textContent = "모델 이름이 바뀌었습니다. '설치 확인'을 누르면 저장하고 다시 확인합니다.";
  el.className = "hint status-unknown";
});

async function copyText(text, btn) {
  const label = btn.textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = "복사했습니다";
  } catch {
    btn.textContent = "복사 실패 — 명령을 직접 선택해 복사하세요";
  }
  setTimeout(() => { btn.textContent = label; }, 2000);
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copy-cmd]");
  if (btn) copyText($(`#${btn.dataset.copyCmd}`).textContent, btn);
});

function renderProviderFields() {
  const kind = $("#provider").value;
  const p = providerOf(kind);
  $("#provider-privacy").textContent = PRIVACY[kind] || "";
  const box = $("#provider-template").content.firstElementChild.cloneNode(true);
  box.dataset.kind = kind;
  const input = (k) => $(`[data-k=${k}]`, box);
  input("model").value = p.model;
  input("audio_model").value = p.audio_model;
  input("base_url").value = p.base_url;
  input("api_key").placeholder = p.api_key_set ? `저장됨 ${p.api_key_hint} (바꾸려면 새로 입력)` : "API 키 입력";
  $("[data-show=audio]", box).hidden = !p.accepts_audio;
  $("[data-show=key]", box).hidden = !p.requires_api_key && kind !== "openai_compatible";
  $("[data-show=url]", box).hidden = !p.uses_base_url;
  const isOllama = kind === "ollama";
  $("[data-show=ollama-tip]", box).hidden = !isOllama;
  const pullCmd = () => `ollama pull ${input("model").value.trim() || "gemma4:e2b-it-qat"}`;
  const pick = input("model_pick");
  // installed: null = 아직 모름·확인 실패, 배열 = 이 PC 의 Ollama 에 있는 모델
  let installed = null;
  let installedError = "";
  let checking = false;

  const showPullState = () => {
    if (!isOllama) return;
    input("pull_cmd").textContent = pullCmd();
    const status = input("model_status");
    const name = input("model").value.trim();
    let missing;
    if (checking) {
      missing = false;
      status.textContent = "설치된 모델 확인 중…";
      status.className = "hint";
    } else if (installed === null) {
      missing = true;  // 확인하지 못하면 명령을 보여 준다(설치돼 있어도 다시 받으면 그만이다)
      status.textContent = `? 설치 여부를 확인하지 못했습니다${installedError ? `: ${installedError}` : ""}`;
      status.className = "hint status-unknown";
    } else if (!name) {
      missing = false;
      status.textContent = "";
    } else {
      missing = !installed.includes(ollamaTag(name));
      status.textContent = missing ? `✗ ${name} 은(는) 이 PC 의 Ollama 에 없습니다. 아래 명령으로 받으세요.` : `✓ ${name} 설치됨`;
      status.className = `hint ${missing ? "status-bad" : "status-ok"}`;
    }
    $("[data-show=pull]", box).hidden = !missing;
  };

  // 모델 칸은 선택 상자 하나다. 값의 원본은 숨은 입력칸(data-k=model)이고,
  // 목록에 없는 이름은 "직접 입력…"을 골라 입력칸으로 바꿔 적는다.
  const CUSTOM = "__custom__";
  let known = [];

  const fillPick = () => {
    const current = input("model").value.trim();
    const opt = (value, label) => `<option value="${escapeHtml(value)}">${escapeHtml(label)}</option>`;
    const options = [];
    if (!current) options.push(opt("", "— 모델을 고르세요 —"));
    else if (!known.includes(current)) options.push(opt(current, known.length ? `${current} (불러온 목록에 없음)` : current));
    options.push(...known.map((m) => opt(m, m)), opt(CUSTOM, "직접 입력…"));
    pick.innerHTML = options.join("");
    pick.value = current;
  };

  const setManual = (manual) => {
    pick.hidden = manual;
    input("model").hidden = !manual;
    if (manual) input("model").focus();
    else fillPick();
  };

  const loadModels = async () => {
    const { models } = await api(`/api/llm/${kind}/models`);
    known = models;
    fillPick();
    if (isOllama) { installed = models.map(ollamaTag); installedError = ""; showPullState(); }
    return models;
  };

  input("model").addEventListener("input", showPullState);
  input("model").addEventListener("keydown", (e) => {
    if (e.key === "Escape" || e.key === "Enter") { e.preventDefault(); setManual(false); }
  });
  pick.addEventListener("change", () => {
    if (pick.value === CUSTOM) { setManual(true); return; }
    input("model").value = pick.value;
    showPullState();
  });
  fillPick();
  $("[data-act=copy-pull]", box).addEventListener("click", (ev) => copyText(pullCmd(), ev.currentTarget));

  $("[data-act=models]", box).addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      await saveSettings(true);
      const models = await loadModels();
      setManual(false);
      input("test_result").textContent = models.length
        ? `모델 ${models.length}개를 불러왔습니다. 모델 칸에서 고르세요.`
        : "불러온 모델이 0개입니다. 서버 주소·키를 확인하세요.";
    } catch (ex) {
      input("test_result").textContent = `실패: ${ex.message}`;
    } finally { btn.disabled = false; }
  });
  if (isOllama) {
    // 저장된 설정으로 설치된 모델을 조용히 확인한다. 실패하면 '확인 불가'로 두고 명령을 보여 준다.
    checking = true;
    showPullState();
    loadModels()
      .catch((ex) => { installedError = ex.message; })
      .finally(() => { checking = false; showPullState(); });
  }
  $("[data-act=test]", box).addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    input("test_result").textContent = "확인 중…";
    try {
      await saveSettings(true);
      const { reply } = await api(`/api/llm/${kind}/test`, { method: "POST" });
      input("test_result").textContent = `연결됨 — 응답: ${reply}`;
    } catch (ex) {
      input("test_result").textContent = `실패: ${ex.message}`;
    } finally { btn.disabled = false; }
  });
  const host = $("#provider-fields");
  host.innerHTML = "";
  host.appendChild(box);
}
$("#provider").addEventListener("change", renderProviderFields);

function collectSettings() {
  const kind = $("#provider").value;
  const box = $("#provider-fields .provider-box");
  const val = (k) => $(`[data-k=${k}]`, box);
  const providerPatch = { model: val("model").value, base_url: val("base_url").value, audio_model: val("audio_model").value };
  if (val("clear_key").checked) providerPatch.api_key = "";
  else if (val("api_key").value.trim()) providerPatch.api_key = val("api_key").value.trim();

  const body = {
    provider: kind,
    providers: { [kind]: providerPatch },
    summary_language: $("#summary-language").value,
    whisper_device: $("#whisper-device").value,
    whisper_preset: $("#whisper-preset").value,
    whisper_language: $("#whisper-language").value.trim(),
    chunk_chars: $("#chunk-chars").value.trim() ? Number($("#chunk-chars").value) : 0,
    ollama_num_ctx: Number($("#ollama-num-ctx").value) || settings.ollama_num_ctx,
    ollama_think: $("#ollama-think").checked,
    whisper_speed: $("#whisper-speed").value,
    embedding_enabled: $("#embedding-enabled").checked,
    embedding_model: $("#embedding-model").value.trim(),
    corrections_text: $("#corrections").value,
    glossary_text: $("#glossary").value,
  };
  if ($("#hf-token-clear").checked) body.hf_token = "";
  else if ($("#hf-token").value.trim()) body.hf_token = $("#hf-token").value.trim();
  return body;
}

async function saveSettings(quiet = false) {
  const msg = $("#settings-msg");
  const kind = $("#provider").value;
  try {
    settings = await api("/api/settings", {
      method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(collectSettings()),
    });
    if (!quiet) {
      fillSettingsForm();
      msg.className = "msg";
      msg.textContent = "저장했습니다.";
      msg.hidden = false;
    } else {
      // 입력 중인 다른 칸은 두고 키 표시만 갱신한다
      const box = $("#provider-fields .provider-box");
      const p = providerOf(kind);
      $("[data-k=api_key]", box).value = "";
      $("[data-k=clear_key]", box).checked = false;
      $("[data-k=api_key]", box).placeholder = p.api_key_set ? `저장됨 ${p.api_key_hint} (바꾸려면 새로 입력)` : "API 키 입력";
    }
    updateJobForm();
  } catch (ex) {
    msg.className = "msg bad";
    msg.textContent = ex.message;
    msg.hidden = false;
    throw ex;
  }
}
$("#settings-form").addEventListener("submit", (e) => { e.preventDefault(); saveSettings().catch(() => {}); });

// ---------- 시작 ----------
(async function init() {
  try {
    settings = await api("/api/settings");
    fillSettingsForm();
    updateJobForm();
    refreshJobs();
  } catch (ex) {
    document.body.insertAdjacentHTML("afterbegin", `<div class="error">설정을 불러오지 못했습니다: ${escapeHtml(ex.message)}</div>`);
  }
})();
