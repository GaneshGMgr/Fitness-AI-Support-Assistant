const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messageList = document.querySelector("#message-list");
const welcome = document.querySelector("#welcome");
const typingIndicator = document.querySelector("#typing-indicator");
const errorNotice = document.querySelector("#error-notice");
const errorMessage = document.querySelector("#error-message");
const retryButton = document.querySelector("#retry-button");

if (typeof window.markdownit !== "function" || !window.DOMPurify) {
  throw new Error("Markdown rendering dependencies failed to load.");
}

const markdownParser = window.markdownit({
  html: false,
  breaks: true,
  linkify: false,
});

let history = [];
let lead = { name: null, phone: null, preferred_branch: null };
let lastFailedMessage = null;
let sending = false;

function renderAssistantMarkdown(text) {
  const html = markdownParser.render(text);
  return window.DOMPurify.sanitize(html, {
    USE_PROFILES: { html: true },
    FORBID_ATTR: ["style"],
    FORBID_TAGS: ["style"],
  });
}

function appendMessage(role, text) {
  const article = document.createElement("article");
  article.className = `message message-${role}`;

  const label = document.createElement("span");
  label.className = "message-label";
  label.textContent = role === "user" ? "YOU" : "PULSE SUPPORT";

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  if (role === "assistant") {
    bubble.classList.add("message-markdown");
    bubble.innerHTML = renderAssistantMarkdown(text);
  } else {
    bubble.textContent = text;
  }

  article.append(label, bubble);
  messageList.append(article);
  article.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function updateLead(nextLead) {
  lead = nextLead;
  document.querySelector("#lead-name").textContent = lead.name || "Not shared yet";
  document.querySelector("#lead-phone").textContent = lead.phone || "Not shared yet";
  document.querySelector("#lead-branch").textContent =
    lead.preferred_branch || "Not selected yet";
}

function setSending(isSending) {
  sending = isSending;
  input.disabled = isSending;
  sendButton.disabled = isSending;
  document.querySelectorAll(".prompt-chip").forEach((button) => {
    button.disabled = isSending;
  });
  typingIndicator.hidden = !isSending;
  if (isSending) {
    errorNotice.hidden = true;
  }
}

function showError(message) {
  errorMessage.textContent = message;
  errorNotice.hidden = false;
  errorNotice.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function sendMessage(message, isRetry = false) {
  const text = message.trim();
  if (!text || sending) return;

  welcome.hidden = true;
  errorNotice.hidden = true;
  lastFailedMessage = null;
  if (!isRetry) appendMessage("user", text);
  setSending(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history, lead }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Please try again in a moment.");
    }

    history = result.history;
    updateLead(result.lead);
    appendMessage("assistant", result.response);
  } catch (error) {
    lastFailedMessage = text;
    showError(error.message || "Check your connection and try again.");
  } finally {
    setSending(false);
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value;
  input.value = "";
  sendMessage(text);
});

document.querySelectorAll(".prompt-chip").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

retryButton.addEventListener("click", () => {
  if (lastFailedMessage) sendMessage(lastFailedMessage, true);
});
