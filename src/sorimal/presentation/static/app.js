"use strict";
// 화면 규칙: .claude/skills/sorimal-ui/SKILL.md
// 구성: 공통 → 주소(라우팅) → 왼쪽 작업 목록 → 새 작업 → 작업 화면(처리 과정·결과) → 설정 → 시작

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const STAGE_LABEL = {
  preparing: "준비", transcribing: "받아쓰기", diarizing: "화자 구분", correcting: "표기 바로잡기",
  summarizing: "요약", queued: "대기", done: "완료", failed: "실패",
};
const PRIVACY = {
  ollama: "Ollama(이 PC)면 원문이 PC 밖으로 나가지 않습니다(서버 주소가 이 PC 일 때).",
  openai: "받아쓴 원문(AI 직접 분석이면 음성)이 OpenAI 서버로 전송됩니다.",
  gemini: "받아쓴 원문(AI 직접 분석이면 음성)이 Google 서버로 전송됩니다. 무료 티어로 보낸 내용은 Google 제품 개선에 쓰이고 사람이 검토할 수 있습니다.",
  claude: "받아쓴 원문이 Anthropic 서버로 전송됩니다. Claude 는 음성을 직접 받지 않아 항상 Whisper 를 거칩니다.",
  openai_compatible: "입력한 서버 주소로 원문이 전송됩니다.",
};
const DOC_TYPE_OUTLINE = {
  general: "한 줄 요약 → 핵심 내용 → 흐름별 상세",
  lecture: "한 줄 요약 → 핵심 메시지 → 세션·주제별 상세 → 질의응답 → 결론·제언",
  meeting: "한 줄 요약 → 핵심 내용 → 안건별 논의 → 결정 사항 → 할 일 → 미결",
  interview: "한 줄 요약 → 목적·배경 → 핵심 내용 → 질문-답변 요지 → 합의·후속 조치",
};
const SPEED_LABEL = { fast: "빠르게", accurate: "정확하게" };
const DOC_TYPE_KEY = "sorimal.docType";
const YOUTUBE = /^https?:\/\/(www\.|m\.|music\.)?(youtube\.com|youtu\.be)\//i;
const POLL_MS = 1500;       // 처리 중인 작업이 있을 때
const IDLE_POLL_MS = 10000; // 없을 때(다른 탭·창에서 만든 작업도 보이게)

let settings = null;
let jobs = [];
let currentJobId = null;
let jobView = "sum";        // 결과 보기: sum | raw | log
let rawView = "fixed";      // 원문 보기: fixed | raw
let lastRendered = "";      // 결과 화면을 같은 내용으로 다시 그리지 않으려고 쓴다
// 교정 후보 처리 결과(작업별). 결과 화면을 다시 그려도 고른 것이 풀리지 않게 화면이 아니라 여기에 둔다.
const dismissed = new Set(); // "둘 다 맞음"으로 넘긴 후보: `${작업}|${틀린}|${바른}`
const chosen = new Map();    // 교정 사전에 넣은 후보: `${작업}|${틀린}|${바른}` → {wrong, right}
const candKey = (jobId, wrong, right) => `${jobId}|${wrong}|${right}`;
let pollTimer = null;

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
  // 사실 확인에서 걸린 항목 표시("(⚠ 원문 확인)" 등)는 눈에 띄게 그린다.
  const inline = (t) => escapeHtml(t)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\(⚠ [^)]+\)/g, (m) => `<mark class="check-mark">${m}</mark>`);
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

/** 걸린 시간: 38초, 6분 12초, 1시간 4분 */
function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}초`;
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  if (h) return `${h}시간 ${m}분`;
  return r ? `${m}분 ${r}초` : `${m}분`;
}
/** 원본 길이: 38분, 1시간 12분 */
function fmtMedia(seconds) {
  const m = Math.round(seconds / 60);
  if (m < 1) return `${Math.round(seconds)}초`;
  return m >= 60 ? `${Math.floor(m / 60)}시간${m % 60 ? ` ${m % 60}분` : ""}` : `${m}분`;
}
/** 남은 시간: "약 3분" */
function fmtEta(seconds) {
  if (seconds < 60) return "1분 안";
  const m = Math.round(seconds / 60);
  return m >= 60 ? `약 ${Math.floor(m / 60)}시간 ${m % 60}분` : `약 ${m}분`;
}
function fmtClock(date) {
  return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}
function etaPhrase(job) {
  if (job.eta_seconds === null) return null;
  return job.eta_partial ? `${fmtEta(job.eta_seconds)} 이상 남음` : job.eta_seconds < 60 ? "1분 안에 끝남" : `${fmtEta(job.eta_seconds)} 남음`;
}
const isFinished = (job) => job.status === "done" || job.status === "failed";
const checkCount = (job) => job.candidate_count + job.warnings.length;

// 받침이 있으면(ㄹ 받침 제외) '으로', 없으면 '로'
function withRo(word) {
  const code = word.charCodeAt(word.length - 1) - 0xac00;
  const jong = code >= 0 && code < 11172 ? code % 28 : 0;
  return `${word}${jong && jong !== 8 ? "으로" : "로"}`;
}

function providerOf(kind) {
  return settings.providers.find((p) => p.kind === kind);
}

async function copyText(text, btn) {
  const label = btn.textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = "복사했습니다";
  } catch {
    btn.textContent = "복사 실패 — 직접 선택해 복사하세요";
  }
  setTimeout(() => { btn.textContent = label; }, 2000);
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copy-cmd]");
  if (btn) copyText($(`#${btn.dataset.copyCmd}`).textContent, btn);
});

// ---------- 주소(라우팅): #/new, #/job/<id>, #/settings ----------
function route() {
  const hash = location.hash;
  const job = hash.match(/^#\/job\/([0-9a-f]{32})$/);
  const screen = job ? "job" : hash === "#/settings" ? "settings" : "new";
  $$("[data-screen]").forEach((s) => s.classList.toggle("on", s.dataset.screen === screen));
  $("#nav-settings").setAttribute("aria-current", String(screen === "settings"));
  if (job) {
    if (currentJobId !== job[1]) { currentJobId = job[1]; jobView = "sum"; rawView = "fixed"; lastRendered = ""; }
  } else {
    currentJobId = null;
  }
  renderRail();
  window.scrollTo(0, 0);
  refreshJobs(); // 목록과 지금 작업을 바로 새로 받는다(작업 화면도 이 안에서 그린다)
}
window.addEventListener("hashchange", route);

// ---------- 왼쪽 작업 목록 ----------
async function refreshJobs() {
  clearTimeout(pollTimer);
  try {
    jobs = await api("/api/jobs");
  } catch (ex) {
    console.error(ex);
    pollTimer = setTimeout(refreshJobs, POLL_MS * 2);
    return;
  }
  renderRail();
  if (currentJobId) renderJob();
  pollTimer = setTimeout(refreshJobs, jobs.some((j) => !isFinished(j)) ? POLL_MS : IDLE_POLL_MS);
}

function railMeta(job) {
  if (job.status === "failed") {
    const error = job.error || "";
    return `<span class="j-bad">실패 · ${escapeHtml(error.length > 40 ? `${error.slice(0, 40)}…` : error)}</span>`;
  }
  if (job.status === "done") {
    const n = checkCount(job);
    const length = job.media_seconds ? `<span>${fmtMedia(job.media_seconds)}</span>` : "";
    return `<span class="${n ? "j-warn" : ""}">완료${n ? ` · 확인할 것 ${n}` : ""}</span>${length}`;
  }
  const eta = etaPhrase(job);
  return `<span class="j-run">${STAGE_LABEL[job.status] || job.status} 중${eta ? ` · ${eta}` : ""}</span>`;
}

function renderRail() {
  const list = $("#job-list");
  $("#no-jobs").hidden = jobs.length > 0;
  list.innerHTML = jobs.map((job) => `
    <li><a href="#/job/${job.id}" aria-current="${job.id === currentJobId}">
      <span class="j-title">${escapeHtml(job.title || job.source)}</span>
      <span class="j-meta">${railMeta(job)}</span>
      ${isFinished(job) ? "" : `<span class="thin"><i style="width:${Math.round(job.progress * 100)}%"></i></span>`}
    </a></li>`).join("");
}

// ---------- 새 작업: 넣는 칸 하나(유튜브 주소 또는 음성 파일) ----------
let pickedFile = null;

function intakeState() {
  if (pickedFile) return "file";
  const v = $("#src").value.trim();
  if (!v) return "empty";
  return YOUTUBE.test(v) ? "url" : "bad";
}

/** showBad: 잘못된 입력 안내를 지금 보일지(입력 도중에는 보이지 않고, 붙여 넣기·칸을 떠날 때·시작할 때 보인다) */
function updateIntake(showBad = false) {
  const state = intakeState();
  $("#as-url").hidden = state !== "url";
  $("#as-file").hidden = state !== "file";
  $("#src").hidden = state === "file";
  $("#terms-yt").hidden = state !== "url";
  const bad = state === "bad" && showBad;
  const err = $("#src-err");
  err.hidden = !bad;
  err.textContent = bad ? "유튜브 주소나 음성 파일이 아닙니다. 주소창의 https:// 부터 전체를 붙여 넣거나, mp3·m4a·wav 같은 음성 파일을 넣으세요." : "";
  $("#src").setAttribute("aria-invalid", String(bad));
  if (state === "url") $("#url-text").textContent = $("#src").value.trim();
  if (state === "file") {
    $("#file-name").textContent = pickedFile.name;
    const mb = pickedFile.size / 1024 / 1024;
    $("#file-size").textContent = mb < 1 ? `${Math.max(1, Math.round(pickedFile.size / 1024))}KB` : `${mb.toFixed(1)}MB`;
  }
  // 파일을 넣으면 넣는 칸 대신 파일 정보가 보이므로 시작 버튼은 옵션 아래 줄로 내린다
  (state === "file" ? $(".start-row") : $(".in-row")).append($("#submit"));
  updateJobOptions();
}

function setFile(file) {
  pickedFile = file || null;
  $("#src").value = "";
  updateIntake();
}

function updateJobOptions() {
  if (!settings) return;
  const state = intakeState();
  const provider = providerOf(settings.provider);
  const direct = $("input[name=mode][value=ai_direct]");
  direct.disabled = !provider.accepts_audio;
  $("#mode-direct-label").classList.toggle("disabled", direct.disabled);
  $("#direct-note").textContent = provider.accepts_audio
    ? `(${provider.label} 로 음성 전송)`
    : `(${provider.label} 은(는) 음성을 받지 못함 — 설정에서 Gemini·OpenAI 를 고르면 쓸 수 있음)`;
  if (direct.disabled && direct.checked) $("input[name=mode][value=whisper]").checked = true;

  const whisperPath = state !== "file" || $("input[name=mode]:checked").value === "whisper";
  const diarize = $("#diarize");
  let note;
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
  $("#opt-spk").textContent = diarize.checked ? "화자 구분 켬" : "화자 구분 끔";

  const n = $("#terms").value.split(/[\n,;]+/).map((t) => t.trim()).filter(Boolean).length;
  $("#opt-terms").textContent = n ? `용어 ${n}개` : "용어 넣기";
  $("#doc-type-note").textContent = `목차: ${DOC_TYPE_OUTLINE[$("#doc-type").value]}. 원문에 없는 항목은 빼고 지어내지 않습니다.`;

  const dev = { auto: settings.cuda_available ? "GPU" : "CPU", cpu: "CPU", cuda: "GPU" }[settings.whisper_device];
  const summary = `요약 <b>${escapeHtml(provider.label)} ${escapeHtml(provider.model || "(모델 미지정)")}</b>`;
  $("#current-config").innerHTML = whisperPath
    ? `받아쓰기 <b>${escapeHtml(settings.whisper_model)} · ${dev} · ${SPEED_LABEL[settings.whisper_speed]}</b> · ${summary}`
    : `AI 직접 분석 <b>${escapeHtml(provider.label)} ${escapeHtml(provider.audio_model || provider.model)}</b> · ${summary}`;
}

$("#src").addEventListener("input", () => updateIntake(false));
$("#src").addEventListener("change", () => updateIntake(true));
$("#src").addEventListener("paste", () => setTimeout(() => updateIntake(true)));
$("#src").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.isComposing) e.preventDefault(); });
$("#pick").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", () => setFile($("#file").files[0]));
$("#clear-file").addEventListener("click", () => { $("#file").value = ""; setFile(null); $("#src").focus(); });
$("#rights").addEventListener("change", () => { $("#rights-err").hidden = true; });
$$("input[name=mode]").forEach((el) => el.addEventListener("change", updateJobOptions));
$("#diarize").addEventListener("change", updateJobOptions);
$("#terms").addEventListener("input", updateJobOptions);
$("#doc-type").addEventListener("change", () => {
  try { localStorage.setItem(DOC_TYPE_KEY, $("#doc-type").value); } catch { /* 저장하지 못해도 기본값으로 동작 */ }
  updateJobOptions();
});
try {
  const saved = localStorage.getItem(DOC_TYPE_KEY);
  if (saved && DOC_TYPE_OUTLINE[saved]) $("#doc-type").value = saved;
} catch { /* 기본값(일반 영상) */ }

const intake = $("#job-form");
intake.addEventListener("dragover", (e) => { e.preventDefault(); intake.classList.add("over"); });
intake.addEventListener("dragleave", (e) => { if (!intake.contains(e.relatedTarget)) intake.classList.remove("over"); });
intake.addEventListener("drop", (e) => {
  e.preventDefault();
  intake.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});

$$(".opt-btn").forEach((b) => b.addEventListener("click", () => {
  const open = b.getAttribute("aria-expanded") !== "true";
  $$(".opt-btn").forEach((x) => x.setAttribute("aria-expanded", "false"));
  $$("[data-panel]").forEach((p) => { p.hidden = true; });
  if (open) {
    b.setAttribute("aria-expanded", "true");
    $(`[data-panel=${b.dataset.opt}]`).hidden = false;
  }
}));

intake.addEventListener("submit", async (e) => {
  e.preventDefault();
  const formErr = $("#form-error");
  formErr.hidden = true;
  const state = intakeState();
  if (state === "empty" || state === "bad") {
    updateIntake(true);
    if (state === "empty") {
      $("#src-err").textContent = "유튜브 주소를 붙여 넣거나 음성 파일을 넣으세요.";
      $("#src-err").hidden = false;
    }
    $("#src").focus();
    return;
  }
  if (state === "url" && !$("#rights").checked) {
    $("#rights-err").hidden = false;
    $("#rights").focus();
    return;
  }
  const fd = new FormData();
  if (state === "url") {
    fd.append("source_type", "youtube");
    fd.append("url", $("#src").value.trim());
    fd.append("rights_confirmed", "true");
    fd.append("mode", "whisper");
  } else {
    fd.append("source_type", "audio_file");
    fd.append("file", pickedFile);
    fd.append("mode", $("input[name=mode]:checked").value);
  }
  fd.append("doc_type", $("#doc-type").value);
  fd.append("terms", $("#terms").value);
  fd.append("diarize", $("#diarize").checked ? "true" : "false");
  const n = $("#num-speakers").value.trim();
  if ($("#diarize").checked && n) fd.append("num_speakers", n);

  const btn = $("#submit");
  btn.disabled = true;
  btn.textContent = state === "file" ? "파일 올리는 중…" : "시작하는 중…";
  try {
    const job = await api("/api/jobs", { method: "POST", body: fd });
    $("#src").value = "";
    $("#file").value = "";
    $("#terms").value = "";
    $("#terms-msg").textContent = "";
    $("#rights").checked = false;
    pickedFile = null;
    updateIntake();
    location.hash = `#/job/${job.id}`;
    refreshJobs();
  } catch (ex) {
    formErr.textContent = ex.message;
    formErr.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "받아쓰기 시작";
  }
});

$("#terms-from-youtube").addEventListener("click", async () => {
  const msg = $("#terms-msg");
  const btn = $("#terms-from-youtube");
  if (!$("#rights").checked) {
    $("#rights-err").hidden = false;
    msg.textContent = "이용 범위를 먼저 확인해 주세요.";
    return;
  }
  btn.disabled = true;
  msg.textContent = "영상 정보를 가져오는 중…";
  try {
    const { terms } = await api("/api/youtube/terms", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ url: $("#src").value.trim(), rights_confirmed: true }),
    });
    const box = $("#terms");
    const have = new Set(box.value.split(/[\n,;]+/).map((t) => t.trim().toLowerCase()).filter(Boolean));
    const added = terms.filter((t) => !have.has(t.toLowerCase()));
    if (added.length) box.value = [box.value.trim(), ...added].filter(Boolean).join("\n");
    // 0건은 실패가 아니라 '찾지 못함'으로 분명히 알린다
    msg.textContent = terms.length ? `${terms.length}개 찾음, 새로 ${added.length}개 더함. 틀린 것은 지우세요.` : "제목·설명에서 고유명사를 찾지 못했습니다(0건). 직접 입력하세요.";
    updateJobOptions();
  } catch (ex) {
    msg.textContent = ex.message;
  } finally {
    btn.disabled = false;
  }
});

async function loadSpeedFact() {
  // 이 PC 에서 끝낸 작업 기록이 있을 때만 "1시간 분량 약 N분"을 보인다(지어낸 숫자를 쓰지 않는다)
  try {
    const { seconds } = await api("/api/estimate?media_seconds=3600");
    const li = $("#fact-speed");
    li.hidden = seconds === null;
    if (seconds !== null) li.innerHTML = `<b>1시간 분량</b>이 이 PC 에서 ${fmtEta(seconds)}(지난 작업 기준)`;
  } catch (ex) {
    console.error(ex);
  }
}

// ---------- 작업 화면: 처리 과정(끝나기 전)·결과(끝난 뒤) ----------
function stageTitle(job, status) {
  if (status === "preparing") {
    if (job.based_on) return "원문 준비";
    if (job.from_captions) return "자막 받기";
    if (job.source_type !== "youtube") return "파일 준비";
    // 자막이 있는지는 이 단계 안에서 알게 된다 — 확인 중에는 둘 다 적는다
    return job.status === "preparing" ? "자막 확인·오디오 받기" : "오디오 받기";
  }
  if (status === "transcribing") return job.mode === "ai_direct" ? "AI 받아쓰기" : "받아쓰기";
  return STAGE_LABEL[status] || status;
}

/** 처리 기록(notes)을 단계에 나눠 붙인다. */
function notesFor(job, status) {
  return job.notes.filter((n) => {
    if (n.startsWith("받아쓰기는 다시 하지 않고") || n.startsWith("자막:")) return status === "preparing";
    if (n.startsWith("용어 힌트")) return status === (job.from_captions ? "correcting" : "transcribing");
    return status === "correcting";
  });
}

function stageDescription(job, stage) {
  if (stage.state === "now") return escapeHtml(job.message);
  if (stage.state === "wait") return "";
  switch (stage.status) {
    case "preparing":
      if (job.based_on) return "원래 작업의 교정 전 원문을 가져왔습니다.";
      if (job.from_captions) {
        const kind = job.caption_source === "uploader" ? "올린 사람이 만든 자막" : "유튜브 자동 생성 자막";
        return `음성을 받아쓰지 않고 ${kind}을 원문으로 썼습니다.`;
      }
      return job.source_type === "youtube" ? "유튜브에서 소리만 받았습니다." : "올린 파일을 준비했습니다.";
    case "transcribing": return escapeHtml(job.engine || "");
    case "diarizing": return "화자를 나눴습니다.";
    case "correcting": return notesFor(job, "correcting").length ? "" : "바꾼 표기가 없습니다.";
    case "summarizing": return job.summary_model ? escapeHtml(`${job.summary_provider} ${job.summary_model}`) : "";
    default: return "";
  }
}

function renderTimeline(job, label) {
  const items = job.stages.map((stage) => {
    const notes = notesFor(job, stage.status);
    const warnStage = stage.state === "done" && stage.status === "correcting" && job.candidate_count > 0;
    const cls = warnStage ? "warn" : stage.state;
    let time = "";
    if (stage.state === "now") {
      time = `${fmtDuration(stage.seconds)} 지남`;
    } else if (stage.seconds !== null) {
      time = fmtDuration(stage.seconds);
    }
    const desc = stageDescription(job, stage);
    const miniBar = stage.state === "now" && job.stage_fraction > 0
      ? `<div class="mini-bar" role="progressbar" aria-label="${stageTitle(job, stage.status)} 진행" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(job.stage_fraction * 100)}"><i style="width:${Math.round(job.stage_fraction * 100)}%"></i></div>` : "";
    const error = stage.state === "failed" ? `<p class="stage-err">${escapeHtml(job.error || "")}</p>` : "";
    const detail = notes.length && stage.state !== "wait" ? `<div class="detail"><ul>${notes.map((n) => `<li>${escapeHtml(n.replace(/^자막: /, ""))}</li>`).join("")}</ul></div>` : "";
    return `<li class="${cls}"><span class="mk"></span>
      <h3>${stageTitle(job, stage.status)} <small>${time}</small></h3>
      ${desc ? `<p>${desc}</p>` : ""}${error}${miniBar}${detail}</li>`;
  }).join("");
  return `<ol class="timeline" aria-label="${label}">${items}</ol>${totalLine(job)}`;
}

/** 총 소요시간: 작업을 만든 때부터 끝난 때(진행 중이면 지금)까지. */
function totalLine(job) {
  const end = isFinished(job) ? new Date(job.updated_at) : new Date();
  const seconds = Math.max(0, (end - new Date(job.created_at)) / 1000);
  const tail = isFinished(job) ? "" : " <small>(진행 중)</small>";
  return `<p class="total-time">총 소요시간 <b>${fmtDuration(seconds)}</b>${tail}</p>`;
}

function metaLine(job) {
  const created = new Date(job.created_at);
  const parts = [
    job.source_type === "youtube" ? "유튜브" : "음성 파일",
    job.media_seconds ? fmtMedia(job.media_seconds) : null,
    job.doc_type_label,
    job.mode === "ai_direct" && !job.from_captions ? "AI 직접 분석" : null,
    job.caption_source === "uploader" ? "올린 사람 자막으로 요약" : job.caption_source === "auto" ? "유튜브 자동 생성 자막으로 요약" : null,
    job.based_on ? "다시 요약한 작업" : null,
  ];
  if (isFinished(job)) {
    const total = (new Date(job.updated_at) - created) / 1000;
    parts.push(`${fmtClock(new Date(job.updated_at))} ${job.status === "done" ? "완료" : "멈춤"} (전체 ${fmtDuration(total)})`);
  } else {
    parts.push(`${fmtClock(created)} 시작`);
  }
  return parts.filter(Boolean).map(escapeHtml).join(" · ");
}

async function renderJob() {
  const id = currentJobId;
  const box = $("#job-view");
  let job;
  try {
    job = await api(`/api/jobs/${id}`);
  } catch (ex) {
    if (id !== currentJobId) return;
    box.innerHTML = `<div class="err-box">작업을 불러오지 못했습니다: ${escapeHtml(ex.message)}<br>서버를 다시 켜면 작업 목록은 비워집니다(결과 파일은 데이터 폴더에 남습니다). <a href="#/new">새 작업으로</a></div>`;
    lastRendered = "";
    return;
  }
  if (id !== currentJobId) return; // 기다리는 사이 다른 작업으로 옮겨 갔다
  if (!isFinished(job)) {
    renderRunning(box, job);
    lastRendered = "";
    return;
  }
  // 끝난 작업은 내용이 바뀌었을 때만 다시 그린다(읽던 자리·펼친 칸을 지킨다)
  const key = `${job.id}|${job.updated_at}|${jobView}|${rawView}|${[...dismissed].join(",")}|${[...chosen.keys()].join(",")}`;
  if (key === lastRendered) return;
  lastRendered = key;
  renderResult(box, job);
}

function renderRunning(box, job) {
  const elapsed = (Date.now() - new Date(job.created_at)) / 1000;
  const eta = etaPhrase(job);
  const ends = job.eta_seconds !== null && !job.eta_partial ? `${fmtClock(new Date(Date.now() + job.eta_seconds * 1000))} 쯤 끝남 · ` : "";
  // ends 뒤에 붙는 '총 소요'는 타임라인 아래 줄과 같은 값이다
  const pct = Math.round(job.progress * 100);
  box.innerHTML = `
    <div class="head-row"><div><h1>${escapeHtml(job.title || job.source)}</h1><p class="sub">${metaLine(job)}</p></div></div>
    <div class="panel">
      <div class="eta"><b>${eta || "예상 시간 계산 중"}</b><span>${ends}총 소요 ${fmtDuration(elapsed)}</span></div>
      <div class="bar" role="progressbar" aria-label="전체 진행" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>
      ${renderTimeline(job, "처리 단계")}
    </div>
    <p class="foot-note">창을 닫아도 이 PC 의 서버에서 계속 처리합니다. 예상 시간은 지금 단계의 진행 속도와 이 PC 에서 처리한 이전 작업 속도로 계산합니다${eta ? "" : " — 기록이 쌓이거나 진행이 조금 지나면 보입니다"}.</p>`;
}

function renderNotice(job) {
  const cands = job.candidates.filter((c) => !dismissed.has(candKey(job.id, c.wrong, c.right)));
  const picked = (c) => chosen.get(candKey(job.id, c.wrong, c.right)) || chosen.get(candKey(job.id, c.right, c.wrong));
  const open = cands.filter((c) => !picked(c)).length;
  const total = open + job.warnings.length;
  if (!total && !cands.length) return "";
  const rows = cands.map((c) => {
    const rule = picked(c);
    if (rule) {
      return `<div class="cand done"><span>교정 사전에 넣었습니다: ${escapeHtml(rule.wrong)} → ${escapeHtml(rule.right)}</span>
        <div class="pair"><button type="button" class="btn" data-resummarize>교정 적용해 다시 요약</button></div></div>`;
    }
    const btn = (wrong, right) => `<button type="button" class="btn" data-rule data-wrong="${escapeHtml(wrong)}" data-right="${escapeHtml(right)}">${escapeHtml(withRo(right))} 통일</button>`;
    return `<div class="cand">
      <span>"${escapeHtml(c.wrong)}"(${c.wrong_count}회)와 "${escapeHtml(c.right)}"(${c.right_count}회${c.from_hint ? " · 용어 힌트" : ""})는 같은 말을 다르게 받아쓴 것으로 보입니다.</span>
      <div class="pair">${btn(c.wrong, c.right)}${c.from_hint ? "" : btn(c.right, c.wrong)}<button type="button" class="btn" data-dismiss="${escapeHtml(candKey(job.id, c.wrong, c.right))}">둘 다 맞음</button></div>
    </div>`;
  }).join("");
  const warns = job.warnings.length ? `<ul>${job.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>` : "";
  const hint = open ? `<p class="in-help">맞는 쪽을 고르면 교정 사전에 넣습니다. 다 고른 뒤 "교정 적용해 다시 요약"을 누르세요.</p>` : "";
  const head = total ? `확인할 것 ${total}개` : `고른 교정 ${cands.length}개 — 다시 요약하면 적용됩니다`;
  return `<div class="notice" role="status"><b>${head}</b>${hint}${rows}${warns}</div>`;
}

function renderResult(box, job) {
  const failed = job.status === "failed";
  if (failed && jobView === "sum" && !job.summary) jobView = job.transcript ? "raw" : "log";
  if (!job.summary && jobView === "sum") jobView = "raw";
  if (!job.transcript && jobView === "raw") jobView = "log";
  const dl = (kind, label) => `<a class="btn" href="/api/jobs/${job.id}/download/${kind}">${label}</a>`;
  const downloads = [
    job.summary ? dl("summary", "요약 내려받기") : "",
    job.transcript ? dl("transcript", "원문 내려받기") : "",
  ].join("");
  const error = failed ? `<div class="notice bad" role="alert"><b>처리하지 못했습니다</b>${escapeHtml(job.error || "")}${job.transcript ? "<br>받아쓴 원문은 아래 원문에서 볼 수 있습니다." : ""}</div>` : "";
  const seg = (view, label, enabled) => `<button type="button" data-view="${view}" aria-pressed="${jobView === view}" ${enabled ? "" : "disabled"}>${label}</button>`;
  box.innerHTML = `
    <div class="head-row">
      <div><h1>${escapeHtml(job.title || job.source)}</h1><p class="sub">${metaLine(job)}</p></div>
      <div class="actions">${downloads}</div>
    </div>
    ${error}${renderNotice(job)}
    <div class="seg" role="group" aria-label="보기">${seg("sum", "요약", !!job.summary)}${seg("raw", "원문", !!job.transcript)}${seg("log", "처리 기록", true)}</div>
    ${jobView === "sum" ? renderSummaryPane(job) : jobView === "raw" ? renderRawPane(job) : renderLogPane(job)}
    <p id="detail-msg" class="err" hidden></p>`;
  bindResult(box, job);
}

function renderSummaryPane(job) {
  return `<div class="panel doc">${renderMarkdown(job.summary)}</div>
    <div class="actions" style="margin-top:12px"><button type="button" class="btn" data-copy="summary">요약 복사</button></div>`;
}

function renderRawPane(job) {
  const hasRaw = !!job.raw_transcript;
  const showRaw = hasRaw && rawView === "raw";
  const text = showRaw ? job.raw_transcript : job.transcript;
  const fixedLines = job.transcript.split("\n");
  const rawLines = hasRaw ? job.raw_transcript.split("\n") : null;
  const sameShape = rawLines && rawLines.length === fixedLines.length;
  const body = text.split("\n").filter((l) => l.trim()).length
    ? (showRaw || !sameShape ? text.split("\n").map((l) => l.trim() ? `<p>${escapeHtml(l)}</p>` : "").join("")
      : fixedLines.map((l, i) => l.trim() ? `<p>${markChanges(rawLines[i], l)}</p>` : "").join(""))
    : `<p>원문이 비어 있습니다.</p>`;
  const sw = hasRaw ? `<div class="raw-switch"><span>보기:</span><div class="seg">
      <button type="button" data-raw="fixed" aria-pressed="${!showRaw}">바로잡은 원문</button><button type="button" data-raw="raw" aria-pressed="${showRaw}">교정 전 원문</button>
    </div>${showRaw ? "" : sameShape ? "<span>노란 표시 = 자동으로 바꾼 곳</span>" : ""}</div>` : "";
  const rawDl = hasRaw ? `<a class="btn" href="/api/jobs/${job.id}/download/transcript_raw">교정 전 원문 내려받기</a>` : "";
  return `<div class="panel raw">${sw}${body}</div>
    <div class="actions" style="margin-top:12px"><button type="button" class="btn" data-copy="${showRaw ? "raw" : "transcript"}">원문 복사</button>${rawDl}</div>`;
}

/** 교정 전 줄과 바로잡은 줄을 낱말 단위로 맞대어, 바뀐 낱말에 노란 표시를 한다(제목에 받아쓴 표기). */
function markChanges(before, after) {
  if (before === after) return escapeHtml(after);
  const tok = (t) => t.match(/\S+\s*/g) || [];
  const lead = after.match(/^\s*/)[0];
  const a = tok(before), b = tok(after);
  const same = (x, y) => x.trim() === y.trim();
  let start = 0;
  while (start < a.length && start < b.length && same(a[start], b[start])) start++;
  let endA = a.length, endB = b.length;
  while (endA > start && endB > start && same(a[endA - 1], b[endB - 1])) { endA--; endB--; }
  const midA = a.slice(start, endA), midB = b.slice(start, endB);
  const mark = (added, removed) => {
    if (!added.length) return ""; // 지워지기만 한 낱말은 바로잡은 줄에 표시할 자리가 없다
    const text = added.join(""), body = text.trimEnd();
    return `<mark title="${escapeHtml(`받아쓰기: ${removed.join("").trim()}`)}">${escapeHtml(body)}</mark>${escapeHtml(text.slice(body.length))}`;
  };
  let middle;
  if (midA.length * midB.length > 40000) {
    middle = mark(midB, midA); // 너무 길면 바뀐 구간을 통째로 표시한다
  } else {
    // 가운데만 최장 공통 부분열로 맞춘다
    const n = midA.length, m = midB.length;
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = same(midA[i], midB[j]) ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
    const out = [];
    let i = 0, j = 0, added = [], removed = [];
    const flush = () => { out.push(mark(added, removed)); added = []; removed = []; };
    while (i < n || j < m) {
      if (i < n && j < m && same(midA[i], midB[j])) { flush(); out.push(escapeHtml(midB[j])); i++; j++; }
      else if (j < m && (i >= n || dp[i][j + 1] >= dp[i + 1][j])) { added.push(midB[j]); j++; }
      else { removed.push(midA[i]); i++; }
    }
    flush();
    middle = out.join("");
  }
  return escapeHtml(lead + b.slice(0, start).join("")) + middle + escapeHtml(b.slice(endB).join(""));
}

function renderLogPane(job) {
  const st = job.summary_stats;
  const meta = [
    job.engine ? `받아쓰기: ${job.engine}` : null,
    job.summary_model ? `요약: ${job.summary_provider} ${job.summary_model}` : null,
    st ? `구간 ${st.sections}개(${st.boundary}) · LLM 호출 ${st.calls}건 · 분량 비율 ${(st.ratio * 100).toFixed(1)}%` : null,
    job.language ? `언어: ${job.language}` : null,
    `원본: ${job.source}`,
  ].filter(Boolean).map((t) => `<span>${escapeHtml(t)}</span>`).join("");
  const terms = job.terms.length
    ? `<details class="terms"><summary>받아쓰기에 넣은 용어 힌트 ${job.terms.length}개</summary><p>${job.terms.map(escapeHtml).join(" · ")}</p></details>` : "";
  const again = job.transcript
    ? `<div class="actions" style="margin-top:16px"><button type="button" class="btn" data-resummarize title="받아쓰기는 다시 하지 않고 지금 교정 사전·요약 설정으로 새 작업을 만듭니다">교정 적용해 다시 요약</button></div>` : "";
  return `<div class="panel">${renderTimeline(job, "처리 기록")}<div class="meta-list">${meta}</div>${terms}${again}</div>`;
}

function bindResult(box, job) {
  $$("[data-view]", box).forEach((b) => b.addEventListener("click", () => { jobView = b.dataset.view; renderJob(); }));
  $$("[data-raw]", box).forEach((b) => b.addEventListener("click", () => { rawView = b.dataset.raw; renderJob(); }));
  $$("[data-rule]", box).forEach((b) => b.addEventListener("click", () => addCorrection(b, box)));
  $$("[data-dismiss]", box).forEach((b) => b.addEventListener("click", () => { dismissed.add(b.dataset.dismiss); renderJob(); }));
  $$("[data-copy]", box).forEach((b) => b.addEventListener("click", () => {
    const text = { summary: job.summary, transcript: job.transcript, raw: job.raw_transcript }[b.dataset.copy];
    copyText(text || "", b);
  }));
  $$("[data-resummarize]", box).forEach((again) => again.addEventListener("click", async () => {
    again.disabled = true;
    try {
      const created = await api(`/api/jobs/${job.id}/resummarize`, { method: "POST" });
      location.hash = `#/job/${created.id}`;
      refreshJobs();
    } catch (ex) {
      const msg = $("#detail-msg", box);
      msg.textContent = ex.message;
      msg.hidden = false;
      again.disabled = false;
    }
  }));
}

async function addCorrection(btn, box) {
  const row = btn.closest(".cand");
  $$("button", row).forEach((b) => { b.disabled = true; });
  try {
    settings = await api("/api/corrections", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ wrong: btn.dataset.wrong, right: btn.dataset.right }),
    });
    fillSettingsForm();
    chosen.set(candKey(currentJobId, btn.dataset.wrong, btn.dataset.right), { wrong: btn.dataset.wrong, right: btn.dataset.right });
    renderJob();
  } catch (ex) {
    $$("button", row).forEach((b) => { b.disabled = false; });
    const msg = $("#detail-msg", box);
    msg.textContent = ex.message;
    msg.hidden = false;
  }
}

// ---------- 설정 ----------
let dirty = new Set();

function markDirty(e) {
  const el = e.target;
  const key = el.id || (el.dataset && el.dataset.k);
  if (!key || key === "model_pick") return;
  dirty.add(key);
  showDirty();
}
function showDirty(text) {
  const msg = $("#settings-msg");
  msg.className = "config";
  msg.textContent = text || (dirty.size ? `저장하지 않은 변경 ${dirty.size}개` : "");
}
$("#settings-form").addEventListener("input", markDirty);
$("#settings-form").addEventListener("change", markDirty);

// 오른쪽 목차: 누르면 그 영역으로, 보고 있는 영역을 표시한다
$$(".set-nav [data-target]").forEach((b) => b.addEventListener("click", () => {
  $(`#${b.dataset.target}`).scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  setToc(b.dataset.target);
}));
function setToc(id) {
  $$(".set-nav [data-target]").forEach((b) => b.setAttribute("aria-current", String(b.dataset.target === id)));
}
if ("IntersectionObserver" in window) {
  const seen = new Map();
  const observer = new IntersectionObserver((entries) => {
    entries.forEach((en) => seen.set(en.target.id, en.isIntersecting));
    const first = $$(".set-sec").find((s) => seen.get(s.id));
    if (first) setToc(first.id);
  }, { rootMargin: "0px 0px -60% 0px" });
  $$(".set-sec").forEach((s) => observer.observe(s));
}
setToc("set-llm");

function setDot(id, state, label) {
  const dot = $(`#${id}`);
  dot.hidden = !state;
  dot.className = `dot${state === "warn" ? " warn" : ""}`;
  dot.setAttribute("aria-label", label || "");
}

function updateReadiness() {
  const p = providerOf(settings.provider);
  const llmReady = !!(p.model || "").trim() && (!p.requires_api_key || p.api_key_set);
  setDot("dot-llm", llmReady ? "ok" : "warn", llmReady ? "준비됨" : "모델·키 필요");
  const diarReady = settings.diarization_available && settings.hf_token_set;
  setDot("dot-diar", diarReady ? "ok" : "warn", diarReady ? "준비됨" : "설치 필요");
}

function fillSettingsForm() {
  const sel = $("#provider");
  sel.innerHTML = settings.providers.map((p) => `<option value="${p.kind}">${escapeHtml(p.label)}${p.accepts_audio ? " · 음성 직접 분석 가능" : ""}</option>`).join("");
  sel.value = settings.provider;
  renderProviderFields();
  $("#whisper-device").value = settings.whisper_device;
  $("#whisper-preset").value = settings.whisper_preset;
  const lang = $("#whisper-language");
  if (![...lang.options].some((o) => o.value === settings.whisper_language)) {
    lang.add(new Option(`${settings.whisper_language} (직접 정한 값)`, settings.whisper_language));
  }
  lang.value = settings.whisper_language;
  $("#whisper-speed").value = settings.whisper_speed;
  $("#cuda-note").textContent = settings.cuda_available ? "이 PC 에서 GPU(CUDA)를 찾았습니다." : "GPU(CUDA)를 찾지 못했습니다. 자동이면 CPU 로 실행합니다.";
  $("#hf-token").value = "";
  $("#hf-token").placeholder = settings.hf_token_set ? `저장됨 ${settings.hf_token_hint} (바꾸려면 새로 입력)` : "hf_...";
  $("#hf-token-clear").checked = false;
  // 끝난 단계는 숨기고 남은 단계만 보인다.
  const hfNote = $("#hf-note");
  $("#diar-install").hidden = settings.diarization_available;
  $$("[data-diar-token-step]").forEach((li) => { li.hidden = settings.hf_token_set; });
  if (settings.diarization_available && settings.hf_token_set) {
    hfNote.innerHTML = `<i class="dot" aria-hidden="true"></i>준비됨 — 새 작업에서 화자 구분을 켤 수 있습니다.`;
  } else {
    const left = [!settings.diarization_available && "기능 설치", !settings.hf_token_set && "모델 동의·토큰 등록"].filter(Boolean);
    hfNote.innerHTML = `<i class="dot warn" aria-hidden="true"></i>아직 쓸 수 없습니다. 남은 단계: ${escapeHtml(left.join(", "))}`;
  }
  $("#summary-language").value = settings.summary_language;
  $("#chunk-chars").value = settings.chunk_chars ?? "";
  $("#chunk-chars").placeholder = `기본값 ${settings.effective_chunk_chars}`;
  $("#chunk-note").textContent = "비우면 공급자 기본값(로컬 4,000 / 클라우드 16,000). 실제 구간은 주제가 바뀌는 곳에서 나뉩니다.";
  $("#ollama-num-ctx").value = settings.ollama_num_ctx;
  $("#ollama-think").checked = settings.ollama_think;
  $("#embedding-enabled").checked = settings.embedding_enabled;
  $("#embedding-model").value = settings.embedding_model;
  $("#embedding-cmd").textContent = `ollama pull ${settings.embedding_model}`;
  $("#corrections").value = settings.corrections_text;
  $("#corrections-count").textContent = settings.corrections_count ? `규칙 ${settings.corrections_count}개` : "";
  $("#glossary").value = settings.glossary_text;
  $("#glossary-count").textContent = settings.glossary_count ? `${settings.glossary_count}개` : "";
  $("#base-glossary-title").textContent = `기본 용어집 ${settings.base_glossary.length}개 (함께 쓰임)`;
  $("#base-glossary").textContent = settings.base_glossary.join(" · ");
  dirty = new Set();
  showDirty();
  updateReadiness();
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
    if (!s.enabled) { el.textContent = s.message; setDot("dot-embed", null); return; }
    el.textContent = s.message;
    el.className = `hint ${s.installed === true ? "status-ok" : s.installed === false ? "status-bad" : "status-unknown"}`;
    setDot("dot-embed", s.installed === true ? "ok" : "warn", s.installed === true ? "준비됨" : "설치 필요");
  } catch (ex) {
    install.hidden = false;
    el.textContent = `확인하지 못했습니다: ${ex.message}`;
    el.className = "hint status-unknown";
    setDot("dot-embed", "warn", "확인 불가");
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
      missing = true; // 확인하지 못하면 명령을 보여 준다(설치돼 있어도 다시 받으면 그만이다)
      status.textContent = `설치 여부를 확인하지 못했습니다${installedError ? `: ${installedError}` : ""}`;
      status.className = "hint status-unknown";
    } else if (!name) {
      missing = false;
      status.textContent = "";
    } else {
      missing = !installed.includes(ollamaTag(name));
      status.textContent = missing ? `${name} 은(는) 이 PC 의 Ollama 에 없습니다. 아래 명령으로 받으세요.` : `${name} 설치됨`;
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
    if (e.isComposing) return;
    if (e.key === "Escape" || e.key === "Enter") { e.preventDefault(); setManual(false); }
  });
  pick.addEventListener("change", () => {
    if (pick.value === CUSTOM) { setManual(true); return; }
    input("model").value = pick.value;
    dirty.add("model");
    showDirty();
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
    input("test_result").className = "hint";
    try {
      await saveSettings(true);
      const { reply } = await api(`/api/llm/${kind}/test`, { method: "POST" });
      input("test_result").textContent = `연결됨 — 응답: ${reply}`;
      input("test_result").className = "hint status-ok";
    } catch (ex) {
      input("test_result").textContent = `실패: ${ex.message}`;
      input("test_result").className = "hint status-bad";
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
    whisper_language: $("#whisper-language").value,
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
      showDirty("저장했습니다.");
    } else {
      // 입력 중인 다른 칸은 두고 키 표시만 갱신한다
      const box = $("#provider-fields .provider-box");
      const p = providerOf(kind);
      $("[data-k=api_key]", box).value = "";
      $("[data-k=clear_key]", box).checked = false;
      $("[data-k=api_key]", box).placeholder = p.api_key_set ? `저장됨 ${p.api_key_hint} (바꾸려면 새로 입력)` : "API 키 입력";
      dirty = new Set();
      showDirty();
      updateReadiness();
    }
    updateJobOptions();
  } catch (ex) {
    msg.className = "config bad";
    msg.textContent = ex.message;
    throw ex;
  }
}
$("#settings-form").addEventListener("submit", (e) => { e.preventDefault(); saveSettings().catch(() => {}); });

// ---------- 시작 ----------
(async function init() {
  updateIntake();
  try {
    settings = await api("/api/settings");
    fillSettingsForm();
    updateJobOptions();
  } catch (ex) {
    const box = $("#load-error");
    box.textContent = `설정을 불러오지 못했습니다: ${ex.message}`;
    box.hidden = false;
  }
  route();
  loadSpeedFact();
})();
