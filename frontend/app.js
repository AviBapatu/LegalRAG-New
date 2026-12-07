"use strict";

const STORAGE_KEY = "legalrag.exchanges.v1";
const MAX_HISTORY_TURNS = 12;
const REQUEST_TIMEOUT_MS = 300000;
const EXCERPT_LIMIT = 420;

const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const askBtn = document.getElementById("ask");
const pdfBtn = document.getElementById("pdf");
const newChatBtn = document.getElementById("new-chat");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const conversationEl = document.getElementById("conversation");
const emptyStateEl = document.getElementById("empty-state");
const examplesEl = document.getElementById("examples");

let exchanges = [];
let inFlight = false;
let exporting = false;
let caseContext = "";
let privateSession = false;
let extracting = false;
const attachment = document.getElementById("attachment");
const attachmentLabel = document.getElementById("attachment-label");
const removeAttachment = document.getElementById("remove-attachment");
const retryBtn = document.getElementById("retry");
const copyBtn = document.getElementById("copy");

/* ------------------------------------------------------------------ utils */
function el(tag, cls, value) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (value !== undefined) node.textContent = value == null ? "" : String(value);
  return node;
}
function show(node) { node.classList.remove("hidden"); }
function hide(node) { node.classList.add("hidden"); }

function setStatus(text, busy) {
  statusEl.replaceChildren();
  if (!text) return;
  if (busy) {
    const spinner = el("span", "spinner");
    spinner.setAttribute("aria-hidden", "true");
    statusEl.appendChild(spinner);
  }
  statusEl.appendChild(document.createTextNode(text));
}

function showError(message, canRetry = false) { errorEl.textContent = message; show(errorEl); if (canRetry) show(retryBtn); else hide(retryBtn); }
function clearError() { errorEl.textContent = ""; hide(errorEl); hide(retryBtn); }

/* --------------------------------------------------------- safe markdown */
const INLINE_SOURCE = "\\*\\*[^*]+\\*\\*|\\*[^*]+\\*|`[^`]+`|\\[S\\d+\\]|\\[[^\\]]+\\]\\(https?://[^)\\s]+\\)";

function citationBadge(label) {
  const badge = el("button", "cite-badge", label);
  badge.type = "button";
  badge.dataset.cite = label;
  badge.setAttribute("aria-label", "Jump to source " + label);
  return badge;
}

function appendInline(parent, text) {
  const value = String(text == null ? "" : text);
  const re = new RegExp(INLINE_SOURCE, "g");
  let last = 0;
  let match;
  while ((match = re.exec(value)) !== null) {
    if (match.index > last) {
      parent.appendChild(document.createTextNode(value.slice(last, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parent.appendChild(el("strong", null, token.slice(2, -2)));
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parent.appendChild(el("code", null, token.slice(1, -1)));
    } else if (/^\[S\d+\]$/.test(token)) {
      parent.appendChild(citationBadge(token.slice(1, -1)));
    } else if (token.startsWith("[")) {
      const link = /^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/.exec(token);
      if (link) {
        const anchor = el("a", null, link[1]);
        anchor.href = link[2];
        anchor.target = "_blank";
        anchor.rel = "noopener noreferrer";
        parent.appendChild(anchor);
      } else {
        parent.appendChild(document.createTextNode(token));
      }
    } else {
      parent.appendChild(el("em", null, token.slice(1, -1)));
    }
    last = match.index + token.length;
  }
  if (last < value.length) parent.appendChild(document.createTextNode(value.slice(last)));
}

function renderMarkdown(text) {
  const root = el("div", "md");
  const lines = String(text == null ? "" : text).replace(/\r\n/g, "\n").split("\n");
  let index = 0;
  let paragraph = [];

  const flush = () => {
    if (!paragraph.length) return;
    const p = el("p");
    appendInline(p, paragraph.join(" "));
    root.appendChild(p);
    paragraph = [];
  };

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) { flush(); index += 1; continue; }

    if (line.trim().startsWith("```")) {
      flush();
      index += 1;
      const code = [];
      while (index < lines.length && !lines[index].trim().startsWith("```")) {
        code.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const pre = el("pre");
      pre.appendChild(el("code", null, code.join("\n")));
      root.appendChild(pre);
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flush();
      const level = Math.min(6, heading[1].length + 1);
      root.appendChild(el("h" + level, null, heading[2]));
      index += 1;
      continue;
    }

    if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
      flush();
      root.appendChild(document.createElement("hr"));
      index += 1;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      flush();
      const quote = document.createElement("blockquote");
      const buffer = [];
      while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
        buffer.push(lines[index].replace(/^\s*>\s?/, ""));
        index += 1;
      }
      appendInline(quote, buffer.join(" "));
      root.appendChild(quote);
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      flush();
      const list = document.createElement("ul");
      while (index < lines.length && /^\s*[-*+]\s+/.test(lines[index])) {
        const item = document.createElement("li");
        appendInline(item, lines[index].replace(/^\s*[-*+]\s+/, ""));
        list.appendChild(item);
        index += 1;
      }
      root.appendChild(list);
      continue;
    }

    if (/^\s*\d+[.)]\s+/.test(line)) {
      flush();
      const list = document.createElement("ol");
      while (index < lines.length && /^\s*\d+[.)]\s+/.test(lines[index])) {
        const item = document.createElement("li");
        appendInline(item, lines[index].replace(/^\s*\d+[.)]\s+/, ""));
        list.appendChild(item);
        index += 1;
      }
      root.appendChild(list);
      continue;
    }

    paragraph.push(line.trim());
    index += 1;
  }

  flush();
  return root;
}

/* --------------------------------------------------------------- rendering */
function metadataBits(item) {
  const bits = [];
  if (item.category) bits.push(({constitution: "Constitution", acts: "Act", judgments: "Judgment"})[item.category] || item.category);
  if (item.case_name) bits.push(item.case_name);
  if (item.source_doc) bits.push((item.category === "judgments" || /^\d+$/.test(item.source_doc)) ? "Record " + item.source_doc : item.source_doc.replace(/_/g, " "));
  if (item.section) bits.push((item.category === "constitution" ? "Article " : "Section ") + item.section);
  if (item.heading && item.heading !== item.section) bits.push(item.heading);
  if (item.citation) bits.push(item.citation);
  if (item.court) bits.push(item.court);
  if (item.date) bits.push(item.date);
  return bits;
}

function excerptBlock(textValue) {
  const full = String(textValue == null ? "" : textValue).trim() || "(no text available)";
  const p = el("p", "excerpt");
  if (full.length <= EXCERPT_LIMIT) {
    p.textContent = full;
    return [p];
  }
  const short = full.slice(0, EXCERPT_LIMIT).trimEnd() + "…";
  p.textContent = short;
  const toggle = el("button", "link-btn", "Show more");
  toggle.type = "button";
  toggle.setAttribute("aria-expanded", "false");
  let expanded = false;
  toggle.addEventListener("click", () => {
    expanded = !expanded;
    p.textContent = expanded ? full : short;
    toggle.textContent = expanded ? "Show less" : "Show more";
    toggle.setAttribute("aria-expanded", expanded ? "true" : "false");
  });
  return [p, toggle];
}

function evidenceCard(item, label) {
  const card = el("article", "evidence-card");
  card.dataset.label = label;
  const meta = el("div", "evidence-meta");
  meta.appendChild(el("span", "src-badge", label));
  metadataBits(item).forEach((bit) => meta.appendChild(el("span", "tag", bit)));
  card.appendChild(meta);
  excerptBlock(item.text).forEach((node) => card.appendChild(node));
  return card;
}

function relatedCard(item) {
  const card = el("article", "related-card");
  const bits = metadataBits({...item, category: "judgments"});
  if (!item.case_name) card.appendChild(el("p", "note", "Case name not available in indexed metadata"));
  card.appendChild(el("div", "meta", bits.length ? bits.join("  ·  ") : "Related judgment"));
  excerptBlock(item.text).forEach((node) => card.appendChild(node));
  return card;
}

function renderUserTurn(question) {
  const wrap = el("div", "turn-user");
  wrap.appendChild(el("div", "bubble", question));
  return wrap;
}

function makeSection(title) {
  const section = el("section", "section");
  section.appendChild(el("h3", "section-title", title));
  return section;
}

function suggestionsSection(exchange) {
  const wrap = el("section", "suggestions");
  wrap.appendChild(el("h3", "section-title", "Explore further"));
  const list = el("div", "suggestion-list");
  const subject = (exchange.question.match(/\b(?:article|section)\s+\d+[a-z]?(?:\s+of the (?:Indian Constitution|Constitution|IT Act))?/i) || [])[0];
  const texts = subject ? [
    "What are the key protections under " + subject + "?",
    "Which judgments interpret " + subject + "?",
    "What limitations or exceptions apply to " + subject + "?"
  ] : ["Which legal provisions apply to this issue?", "What do the related judgments establish?", "What additional facts are needed to assess this issue?"];
  texts.filter(t => t.toLowerCase() !== exchange.question.toLowerCase()).forEach(textValue => {
    const button = el("button", "suggestion", textValue);
    button.type = "button";
    button.addEventListener("click", () => {
      if (inFlight || extracting) return;
      questionEl.value = textValue;
      submitForm();
    });
    list.appendChild(button);
  });
  wrap.appendChild(list);
  return wrap;
}

function disclosure(title, count) {
  const section = el("details", "section disclosure");
  section.appendChild(el("summary", null, title + " (" + count + ")"));
  return section;
}

function renderAssistantTurn(exchange, isLast) {
  const response = exchange.response || {};
  const card = el("article", "assistant-card");

  const head = el("div", "assistant-head");
  const who = el("div", "who");
  who.appendChild(el("strong", null, "LegalRAG"));
  const evidence = Array.isArray(response.evidence) ? response.evidence : [];
  who.appendChild(el("span", "muted",
    evidence.length + " passages retrieved"));
  head.appendChild(who);
  card.appendChild(head);

  const degraded = response.generation_status === "retrieval_only";
  const answer = el("section", "section answer-body");
  if (degraded) {
    answer.appendChild(el("p", "outage", "AI unavailable · Search results only"));
    const retry = el("button", "btn btn-ghost", "Retry analysis");
    retry.type = "button";
    retry.addEventListener("click", () => {
      if (inFlight || extracting) return;
      // Remove only the last failed attempt so it is not sent as prior evidence.
      if (isLast && exchanges[exchanges.length - 1] === exchange) {
        exchanges.pop(); saveSession(); renderConversation();
        questionEl.value = exchange.question; submitForm();
      }
    });
    if (isLast) answer.appendChild(retry);
  }
  answer.appendChild(renderMarkdown(response.answer || ""));
  card.appendChild(answer);

  const limitations = Array.isArray(response.limitations) ? response.limitations : [];
  if (limitations.length) {
    const section = disclosure("Important limitations", limitations.length);
    const list = document.createElement("ul");
    limitations.forEach((item) => list.appendChild(el("li", null, item)));
    section.appendChild(list);
    card.appendChild(section);
  }

  const evidenceSection = disclosure(degraded ? "Retrieved passages" : "Source passages", evidence.length);
  evidenceSection.open = degraded;
  if (!evidence.length) {
    evidenceSection.appendChild(el("p", "note", "No supporting passages were retrieved for this question."));
  } else {
    evidence.forEach((item, i) => evidenceSection.appendChild(evidenceCard(item, "S" + (i + 1))));
  }
  card.appendChild(evidenceSection);

  const related = Array.isArray(response.related_cases) ? response.related_cases : [];
  const relatedSection = disclosure("Related judgments", related.length);
  if (!related.length) {
    relatedSection.appendChild(el("p", "muted", "No related cases were found."));
  } else {
    related.forEach((item) => relatedSection.appendChild(relatedCard(item)));
  }
  card.appendChild(relatedSection);

  card.addEventListener("click", (event) => {
    const badge = event.target.closest(".cite-badge");
    if (!badge) return;
    const label = badge.dataset.cite;
    const target = card.querySelector('.evidence-card[data-label="' + label + '"]');
    if (!target) return;
    const panel = target.closest("details");
    if (panel) panel.open = true;
    target.classList.add("highlight");
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    setTimeout(() => target.classList.remove("highlight"), 1600);
  });

  if (isLast && !degraded) card.appendChild(suggestionsSection(exchange));
  return card;
}

function renderConversation() {
  conversationEl.replaceChildren();
  if (!exchanges.length) show(emptyStateEl);
  else hide(emptyStateEl);
  exchanges.forEach((exchange, index) => {
    conversationEl.appendChild(renderUserTurn(exchange.question));
    conversationEl.appendChild(renderAssistantTurn(exchange, index === exchanges.length - 1));
  });
  pdfBtn.disabled = exporting || inFlight || exchanges.length === 0;
  copyBtn.disabled = exchanges.length === 0;
}

/* --------------------------------------------------------------- session */
function saveSession() {
  try { if (privateSession) sessionStorage.removeItem(STORAGE_KEY); else sessionStorage.setItem(STORAGE_KEY, JSON.stringify(exchanges.slice(-12))); } catch (_) { /* storage may be unavailable */ }
}
function loadSession() {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    exchanges = Array.isArray(parsed) ? parsed.filter(x => x && typeof x.question === "string" && x.response && typeof x.response.answer === "string").slice(-12) : [];
  } catch (_) {
    exchanges = [];
  }
}

function buildHistory() {
  const turns = [];
  exchanges.forEach((exchange) => {
    turns.push({ role: "user", content: exchange.question.slice(0, 4000) });
    if (exchange.response && exchange.response.answer && exchange.response.generation_status !== "retrieval_only") {
      turns.push({ role: "assistant", content: exchange.response.answer.slice(0, 4000) });
    }
  });
  return turns.slice(-MAX_HISTORY_TURNS);
}

function submitForm() {
  if (typeof form.requestSubmit === "function") form.requestSubmit();
  else form.dispatchEvent(new Event("submit", { cancelable: true, bubbles: true }));
}

/* ------------------------------------------------------------------- ask */
function friendlyError(status) {
  switch (status) {
    case 422: return "That request was not accepted. Check the question and try again.";
    case 502: return "The server could not complete retrieval for this question. Please retry.";
    case 503: return "Answer generation is temporarily unavailable. Please try again shortly.";
    default: return "The request failed (status " + status + "). Please try again.";
  }
}

async function ask(question) {
  if (inFlight || extracting) return;
  clearError();
  inFlight = true;
  attachment.disabled = true;
  removeAttachment.disabled = true;
  newChatBtn.disabled = true;
  questionEl.readOnly = true;
  document.querySelectorAll(".suggestion, .chip").forEach(b => b.disabled = true);
  askBtn.disabled = true;
  pdfBtn.disabled = true;
  setStatus("Retrieving evidence and generating an answer…", true);

  const history = buildHistory();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({ question: question, conversation_history: history, allow_retrieval_only: true, case_context: caseContext }),
    });

    if (!response.ok) {
      const error = new Error(friendlyError(response.status));
      error.status = response.status;
      throw error;
    }

    const data = await response.json();
    exchanges.push({ question: question, response: data, historyUsed: history });
    saveSession();
    renderConversation();
    questionEl.value = "";
    const lastTurn = conversationEl.lastElementChild;
    if (lastTurn) lastTurn.scrollIntoView({ behavior: "smooth", block: "start" });
    questionEl.focus({preventScroll: true});
  } catch (error) {
    if (error && error.name === "AbortError") {
      showError("The request timed out. The first request may take several minutes to warm up; please try again.", true);
    } else if (error && error.status) {
      showError(error.message, true);
    } else {
      showError("Could not reach the LegalRAG server. Check that it is running and try again.", true);
    }
  } finally {
    clearTimeout(timer);
    inFlight = false;
    attachment.disabled = false;
    removeAttachment.disabled = false;
    newChatBtn.disabled = false;
    questionEl.readOnly = false;
    document.querySelectorAll(".suggestion, .chip").forEach(b => b.disabled = false);
    askBtn.disabled = false;
    pdfBtn.disabled = exporting || inFlight || exchanges.length === 0;
  copyBtn.disabled = exchanges.length === 0;
    setStatus("", false);
  }
}

/* ----------------------------------------------------------- interaction */
form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (inFlight || extracting) return;
  const question = questionEl.value.trim();
  if (!question) {
    showError("Please enter a legal question.");
    questionEl.focus();
    return;
  }
  ask(question);
});

questionEl.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    if (!inFlight) submitForm();
  }
});

examplesEl.addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) return;
  questionEl.value = chip.dataset.q || "";
  questionEl.focus();
  submitForm();
});

newChatBtn.addEventListener("click", () => {
  if (inFlight || extracting || exporting) return;
  exchanges = [];
  caseContext = "";
  privateSession = false;
  attachment.value = "";
  attachmentLabel.textContent = "";
  hide(removeAttachment);
  saveSession();
  renderConversation();
  clearError();
  setStatus("", false);
  questionEl.value = "";
  questionEl.focus();
});

pdfBtn.addEventListener("click", async () => {
  const latest = exchanges[exchanges.length - 1];
  if (!latest || exporting || inFlight) return;
  exporting = true;
  pdfBtn.disabled = true;
  clearError();
  setStatus("Preparing PDF…", false);
  try {
    const response = await fetch("/report/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(latest.response),
    });
    if (!response.ok) throw new Error("PDF export failed (" + response.status + ").");
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "legalrag-answer.pdf";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    showError(error && error.message ? error.message : "PDF export failed.");
  } finally {
    exporting = false;
    pdfBtn.disabled = exporting || inFlight || exchanges.length === 0;
  copyBtn.disabled = exchanges.length === 0;
    setStatus("", false);
  }
});

retryBtn.addEventListener("click", () => { if (!inFlight && !extracting && questionEl.value.trim()) submitForm(); });
copyBtn.addEventListener("click", async () => {
  const latest = exchanges[exchanges.length - 1];
  if (!latest) return;
  try { await navigator.clipboard.writeText(latest.response.answer); setStatus("Answer copied.", false); }
  catch (_) { setStatus("Copy unavailable. Select the answer text manually.", false); }
});
attachment.addEventListener("change", async () => {
  const file = attachment.files[0];
  if (!file || inFlight || extracting) return;
  clearError();
  if (file.size > 4 * 1024 * 1024 || !/\.(pdf|txt)$/i.test(file.name)) {
    showError("Choose a PDF or TXT file under 4 MB."); attachment.value = ""; return;
  }
  if (!window.confirm("Case text will be sent to your configured AI provider when you ask a question. Remove confidential details first. Continue?")) { attachment.value = ""; return; }
  extracting = true;
  askBtn.disabled = true; newChatBtn.disabled = true; attachment.disabled = true; removeAttachment.disabled = true;
  setStatus("Reading case document…", true);
  try {
    const response = await fetch("/case/extract", {method: "POST", headers: {"Content-Type": /\.pdf$/i.test(file.name) ? "application/pdf" : "text/plain"}, body: file});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Could not read file.");
    caseContext = data.text;
    privateSession = true; saveSession();
    attachmentLabel.textContent = file.name + (data.truncated ? " · Extract limited to 12,000 characters / 30 pages" : " · Ready");
    show(removeAttachment);
    if (!questionEl.value.trim()) questionEl.value = "Identify the legal issues, applicable provisions and relevant judgments in this case.";
  } catch (err) { showError(err.message || "Upload failed."); }
  finally { extracting = false; askBtn.disabled = false; newChatBtn.disabled = false; attachment.disabled = false; removeAttachment.disabled = false; setStatus("", false); attachment.value = ""; }
});
removeAttachment.addEventListener("click", () => {
  caseContext = ""; attachment.value = ""; attachmentLabel.textContent = ""; hide(removeAttachment);
});

/* ------------------------------------------------------------------ init */
loadSession();
renderConversation();

/* Report categories this deployment cannot serve (e.g. judgments indexes too
   large to bundle on Vercel). Never silently drops a category. */
async function loadCategoryAvailability() {
  const notice = document.getElementById("category-notice");
  if (!notice) return;
  try {
    const response = await fetch("/health");
    if (!response.ok) return;
    const data = await response.json();
    const missing = (data.unavailable_categories || []).filter(Boolean);
    if (!missing.length) { hide(notice); return; }
    const labels = missing.map((c) => c.charAt(0).toUpperCase() + c.slice(1));
    notice.textContent =
      "This deployment does not include: " + labels.join(", ") +
      ". Answers will not cite those sources. All local datasets and indexes remain intact.";
    show(notice);
  } catch (_) { /* availability is informational */ }
}
loadCategoryAvailability();
