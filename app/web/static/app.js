// Couples companion: browser side. Plain JavaScript, no build step.
// All text from people and the model is set with textContent, never innerHTML.

const $ = (id) => document.getElementById(id);
let me = null;        // {role, names}
let ws = null;
let reconnectDelay = 1000;
let sessionOver = false;

// --- accounts ---

async function api(path, body) {
  const res = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
    credentials: "same-origin",
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function showAuth() {
  $("chat").hidden = true;
  $("auth").hidden = false;
}

document.querySelectorAll(".auth-tabs button").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".auth-tabs button").forEach((x) => x.classList.toggle("active", x === b));
    ["login", "join", "register"].forEach((t) => { $(`form-${t}`).hidden = t !== b.dataset.tab; });
    $("auth-error").textContent = "";
  });
});

for (const kind of ["login", "join", "register"]) {
  $(`form-${kind}`).addEventListener("submit", async (e) => {
    e.preventDefault();
    $("auth-error").textContent = "";
    const body = Object.fromEntries(new FormData(e.target).entries());
    try {
      await api(`/api/${kind}`, body);
      e.target.reset();
      await start();
    } catch (err) {
      $("auth-error").textContent = err.message;
    }
  });
}

// --- the session ---

function nameOf(role) { return me.names[role] || role; }
function otherRole() { return me.role === "partner_a" ? "partner_b" : "partner_a"; }

function addItem(cls, text, who, list = "log") {
  const li = document.createElement("li");
  li.className = cls;
  if (who) {
    const span = document.createElement("span");
    span.className = "who";
    span.textContent = who;
    li.appendChild(span);
  }
  li.appendChild(document.createTextNode(text));
  $(list).appendChild(li);
  li.scrollIntoView({ block: "end" });
}

function render(event) {
  switch (event.type) {
    case "message":
      addItem(event.speaker === me.role ? "me" : "them", event.text, nameOf(event.speaker));
      break;
    case "agent":
      addItem("agent", event.text, "Companion");
      break;
    case "display":
      addItem("display", event.text, event.private ? "Only you can see this" : "Support services");
      break;
    case "notice":
      addItem("notice", event.text);
      break;
  }
}

function renderPrivate(event) {
  const labels = { me: ["me", "You"], coach: ["agent", "Companion (just you)"],
                   display: ["display", "Support services"], notice: ["notice", ""] };
  const [cls, who] = labels[event.from] || ["notice", ""];
  addItem(cls, event.text, who, "private-log");
  if (event.from !== "me" && $("view-private").hidden) $("private-dot").hidden = false;
}

document.querySelectorAll("[data-view]").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("active", x === b));
    $("view-together").hidden = b.dataset.view !== "together";
    $("view-private").hidden = b.dataset.view !== "private";
    if (b.dataset.view === "private") $("private-dot").hidden = true;
  });
});

function buildExerciseButtons(exercises) {
  const box = $("exercise-buttons");
  box.replaceChildren();
  for (const ex of exercises) {
    const b = document.createElement("button");
    b.textContent = ex.label;
    b.addEventListener("click", () => { $("menu").hidden = true; send({ type: "start_exercise", key: ex.key }); });
    box.appendChild(b);
  }
}

function suggestCheckin() {
  const li = document.createElement("li");
  li.className = "suggest";
  const b = document.createElement("button");
  b.textContent = "Start with your weekly check-in";
  b.addEventListener("click", () => { li.remove(); send({ type: "start_exercise", key: "weekly_checkin" }); });
  li.appendChild(b);
  $("log").appendChild(li);
}

// The end of a session: the composers go and a summary card is added at
// the end of the conversation, so everything above it stays readable.
function setEnded(ended) {
  $("chat").classList.toggle("ended", ended);
  $("send").disabled = ended;
  $("private-send").disabled = ended;
}

function showEndedCard(event) {
  const li = document.createElement("li");
  li.className = "ended-card";
  const h = document.createElement("strong");
  h.textContent = event.reason === "safety" ? "This session has ended" : "Session ended";
  li.appendChild(h);
  const p = document.createElement("p");
  p.textContent = event.reason === "safety"
    ? "Take care. The support services shown are there whenever you need them."
    : (event.notes.length ? "Saved. What I'll remember:" : "Nothing new to remember from this one.");
  li.appendChild(p);
  if (event.notes.length) {
    const ul = document.createElement("ul");
    event.notes.forEach((n) => { const item = document.createElement("li"); item.textContent = n; ul.appendChild(item); });
    li.appendChild(ul);
  }
  const b = document.createElement("button");
  b.textContent = "Start a new session";
  b.addEventListener("click", () => { setEnded(false); connect(); });
  li.appendChild(b);
  $("log").appendChild(li);
  li.scrollIntoView({ block: "end" });
}

function onEvent(event) {
  if (event.type === "hello") {
    $("log").replaceChildren();
    const welcome = event.gap
      ? `Welcome back, ${event.names.partner_a} and ${event.names.partner_b}. It's been ${event.gap} since your last session.`
      : `Welcome, ${event.names.partner_a} and ${event.names.partner_b}.`;
    addItem("notice", welcome);
    if (me.offline) addItem("notice", "No API key is set on the server, so the companion can't reply yet.");
    event.log.forEach(render);
    buildExerciseButtons(event.exercises);
    if (!event.log.length) suggestCheckin();
    $("private-log").replaceChildren();
    event.private_log.forEach(renderPrivate);
  } else if (event.type === "presence") {
    const here = event.online.includes(otherRole());
    $("presence").textContent = here ? ` · ${nameOf(otherRole())} is here` : ` · ${nameOf(otherRole())} isn't connected`;
  } else if (event.type === "status") {
    const bits = [];
    if (event.exercise) bits.push(`In the ${event.exercise}.`);
    if (event.busy) bits.push("The companion is thinking...");
    else if (event.expected) bits.push(event.expected === me.role ? "Your turn to answer." : `Waiting on ${nameOf(event.expected)}.`);
    $("status").textContent = bits.join(" ");
    $("btn-stop").hidden = !event.exercise;
    $("exercise-buttons").hidden = !!event.exercise;
    if (event.exercise) document.querySelectorAll("#log li.suggest").forEach((li) => li.remove());
  } else if (event.type === "private") {
    renderPrivate(event);
  } else if (event.type === "private_status") {
    $("private-status").textContent = event.busy ? "The companion is thinking..." : "";
  } else if (event.type === "ending") {
    $("status").textContent = `${nameOf(event.by)} ended the session. Saving what to remember...`;
    setEnded(true);
  } else if (event.type === "ended") {
    sessionOver = true;
    if (ws) ws.close();
    $("status").textContent = "";
    setEnded(true);
    document.querySelector('[data-view="together"]').click();  // the card is in this view
    showEndedCard(event);
  } else {
    render(event);
  }
}

function connect() {
  sessionOver = false;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    reconnectDelay = 1000;
    $("send").disabled = false;
    $("private-send").disabled = false;
  };
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
  ws.onclose = (e) => {
    $("send").disabled = true;
    $("private-send").disabled = true;
    if (e.code === 4401) { showAuth(); return; }
    if (e.code === 4403) {
      $("status").textContent = "This address isn't allowed. Open the app from the address the server gave you.";
      return;
    }
    if (sessionOver) return;
    $("status").textContent = "Reconnecting...";
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 15000);
  };
}

function send(event) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(event));
}

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  send({ type: "say", text });
  $("text").value = "";
});
$("private-composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("private-text").value.trim();
  if (!text) return;
  send({ type: "private", text });
  $("private-text").value = "";
});
for (const [box, form] of [["text", "composer"], ["private-text", "private-composer"]]) {
  $(box).addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $(form).requestSubmit(); }
  });
}

$("menu-btn").addEventListener("click", () => { $("menu").hidden = !$("menu").hidden; });
const menuAction = (id, fn) => $(id).addEventListener("click", () => { $("menu").hidden = true; fn(); });
menuAction("btn-stop", () => send({ type: "stop_exercise" }));
menuAction("btn-support", () => send({ type: "support" }));
menuAction("btn-end", () => {
  if (confirm("End the session for both of you and save what to remember?")) send({ type: "end" });
});
menuAction("btn-logout", async () => {
  sessionOver = true;
  if (ws) ws.close();
  await api("/api/logout", {});
  showAuth();
});
menuAction("btn-memory", async () => {
  const body = $("memory-body");
  body.replaceChildren();
  const docs = await api("/api/memory");
  if (!docs.length) body.textContent = "Nothing stored yet. This fills in as you use the app.";
  for (const d of docs) {
    const btn = document.createElement("button");
    btn.textContent = `${d.title} (updated ${d.updated})`;
    btn.style.display = "block";
    btn.style.margin = "6px 0";
    btn.addEventListener("click", async () => {
      const doc = await api(`/api/memory/${d.id}`);
      const pre = document.createElement("pre");
      pre.textContent = doc.content;
      btn.after(pre);
    }, { once: true });
    body.appendChild(btn);
  }
  $("memory-dialog").showModal();
});
$("memory-close").addEventListener("click", () => $("memory-dialog").close());

async function start() {
  try {
    me = await api("/api/me");
  } catch {
    showAuth();
    return;
  }
  $("auth").hidden = true;
  $("chat").hidden = false;
  $("couple-names").textContent = `${me.names.partner_a} & ${me.names.partner_b}`;
  connect();
}

start();
