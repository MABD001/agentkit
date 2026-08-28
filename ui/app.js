/* agentkit console.
 *
 * Renders a run's trace as a vertical rail — one node per step, colour-coded by
 * kind — so the agent's reasoning, its tool arguments, what came back and where
 * the budget stands are all visible at once. When a run suspends for approval,
 * the exact arguments are shown before anything executes.
 */

const el = (id) => document.getElementById(id);
const trace = el("trace");
const composer = el("composer");
const questionInput = el("question");
const sendButton = el("send");
const approvalBar = el("approval");

let pendingRunId = null;

const escapeHtml = (text) =>
  String(text).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );

const LABELS = {
  thought: "thought",
  tool_call: "tool call",
  observation: "observation",
  approval_request: "approval required",
  approval_decision: "approval decision",
  answer: "answer",
  error: "error",
  budget: "budget",
};

async function loadStatus() {
  try {
    const status = await (await fetch("/api/status")).json();
    el("s-provider").textContent = status.provider;
    el("s-steps").textContent = status.budgets.max_steps;
    el("s-tokens").textContent = status.budgets.max_tokens.toLocaleString();
    el("s-time").textContent = `${status.budgets.max_seconds}s`;

    // Tools that can cause side effects are marked, because that is the
    // distinction that matters when you are deciding whether to trust a run.
    const gated = new Set(["issue_refund"]);
    el("tools").innerHTML = status.tools
      .map(
        (name) =>
          `<li class="${gated.has(name) ? "gated" : ""}">${escapeHtml(name)}${
            gated.has(name) ? '<span class="tag">approval</span>' : ""
          }</li>`,
      )
      .join("");
  } catch {
    el("tools").innerHTML = '<li class="empty">runtime unreachable</li>';
  }
}

function renderStep(step) {
  const failed = step.ok === false;
  const timing = step.elapsed_ms ? `<span class="ms">${step.elapsed_ms}ms</span>` : "";
  const toolName = step.tool ? `<span class="tool-name">${escapeHtml(step.tool)}</span>` : "";

  let body = "";
  if (step.kind === "tool_call") {
    body = `<pre>${escapeHtml(JSON.stringify(step.arguments ?? {}, null, 2))}</pre>`;
  } else if (step.kind === "approval_request") {
    body = `<div class="step-body">${escapeHtml(step.content)}</div>
            <pre>${escapeHtml(JSON.stringify(step.arguments ?? {}, null, 2))}</pre>`;
  } else if (step.kind === "observation") {
    body = `<pre>${escapeHtml(step.content)}</pre>`;
  } else {
    body = `<div class="step-body">${escapeHtml(step.content)}</div>`;
  }

  return `
    <li class="step ${step.kind} ${failed ? "failed" : ""}">
      <div class="step-head">${LABELS[step.kind] ?? step.kind} ${toolName} ${timing}</div>
      ${body}
    </li>`;
}

function renderRun(result, { replace = false } = {}) {
  document.querySelector(".welcome")?.remove();

  const footer = [
    result.completed
      ? '<span class="good">completed</span>'
      : result.stopped_reason
        ? `<span class="warn">stopped — ${escapeHtml(result.stopped_reason)}</span>`
        : '<span class="warn">awaiting approval</span>',
    `<span>${result.tokens_used} tokens</span>`,
    `<span>${result.elapsed_ms}ms</span>`,
    `<span>${escapeHtml(result.run_id)}</span>`,
  ].join("");

  const html = `
    <article class="run" data-run="${escapeHtml(result.run_id)}">
      <div class="run-question">${escapeHtml(result.question)}</div>
      <ol class="steps">${result.steps.map(renderStep).join("")}</ol>
      <div class="run-footer">${footer}</div>
    </article>`;

  const existing = trace.querySelector(`[data-run="${CSS.escape(result.run_id)}"]`);
  if (replace && existing) {
    existing.outerHTML = html;
  } else {
    trace.insertAdjacentHTML("beforeend", html);
  }
  trace.scrollTop = trace.scrollHeight;
}

function showApproval(result) {
  pendingRunId = result.run_id;
  el("approval-tool").textContent = result.awaiting_approval.tool;
  el("approval-args").textContent = JSON.stringify(result.awaiting_approval.arguments, null, 2);
  approvalBar.hidden = false;
}

function hideApproval() {
  pendingRunId = null;
  approvalBar.hidden = true;
  el("approval-note").value = "";
}

async function ask(question) {
  if (sendButton.disabled) return;
  sendButton.disabled = true;
  questionInput.value = "";
  hideApproval();

  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const result = await response.json();
    renderRun(result);
    if (result.awaiting_approval) showApproval(result);
  } catch (error) {
    trace.insertAdjacentHTML(
      "beforeend",
      `<article class="run"><div class="run-footer"><span class="warn">Request failed: ${escapeHtml(
        error.message,
      )}</span></div></article>`,
    );
  } finally {
    sendButton.disabled = false;
    questionInput.focus();
  }
}

async function decide(approved) {
  if (!pendingRunId) return;
  const runId = pendingRunId;
  const note = el("approval-note").value.trim();
  hideApproval();

  const response = await fetch("/api/approve", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ run_id: runId, approved, note }),
  });
  const result = await response.json();
  // Replace the suspended run in place so the trace reads as one continuous
  // story rather than two disconnected halves.
  renderRun(result, { replace: true });
  if (result.awaiting_approval) showApproval(result);
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (question) ask(question);
});
for (const button of document.querySelectorAll(".suggestion")) {
  button.addEventListener("click", () => ask(button.dataset.q));
}
el("approve").addEventListener("click", () => decide(true));
el("deny").addEventListener("click", () => decide(false));

loadStatus();
