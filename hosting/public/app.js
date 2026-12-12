const $ = selector => document.querySelector(selector);
const notice = message => { $("#notice").textContent = message; };

const workspaceViews = ["docs", "endpoints", "api-keys", "linked-providers"];

function showWorkspaceView(scroll = false) {
  const hash = location.hash.slice(1);
  const view = hash === "new-host" ? "endpoints" : workspaceViews.includes(hash) ? hash : "docs";
  for (const id of workspaceViews) {
    $("#" + id).hidden = id !== view;
    for (const link of document.querySelectorAll(".workspace-nav a[href='#" + id + "']")) {
      if (id === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
  }
  if (!scroll) return;
  if (hash === "new-host") $("#new-host").scrollIntoView();
  else window.scrollTo(0, 0);
}

window.addEventListener("hashchange", () => {
  if (!$("#dashboard").hidden) showWorkspaceView(true);
});

$(".workspace-account").addEventListener("click", event => {
  if (event.target.closest("a")) event.currentTarget.open = false;
});

async function api(path, method = "GET", data) {
  const response = await fetch("/api/" + path, {
    method, credentials: "same-origin", headers: { "Content-Type": "application/json" },
    body: data === undefined ? undefined : JSON.stringify(data),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error?.message || "The request failed.");
  return value;
}

async function act(fn) {
  notice("");
  try { await fn(); } catch (error) { notice(error.message); }
}

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (className) element.className = className;
  return element;
}

function button(label, fn) {
  const element = node("button", label, "secondary");
  element.type = "button";
  element.addEventListener("click", () => act(fn));
  return element;
}

function reveal(value) {
  $("#secret-value").value = value;
  $("#secret").showModal();
}

let endpoints = [];
const statusLabel = { online: "Online", connecting: "Connecting", offline: "Offline" };
const shellQuote = value => "'" + String(value).replaceAll("'", "'\"'\"'") + "'";

function copyButton(label, value, status) {
  return button(label, async () => {
    await navigator.clipboard.writeText(value);
    status.textContent = label === "Copy URL" ? "API base URL copied." : "Command copied.";
  });
}

function endpointCard(host) {
  const row = node("article", undefined, "endpoint-card");
  const header = node("div", undefined, "endpoint-header");
  const title = node("div");
  title.append(node("h3", host.slug), node("p", host.model, "endpoint-model"));
  const badge = node("span", statusLabel[host.status], "endpoint-status");
  badge.dataset.state = host.status;
  header.append(title, badge);

  const message = node("p", "", "muted endpoint-message");
  message.setAttribute("role", "status");
  const address = node("div", undefined, "endpoint-url");
  address.append(node("code", host.public_url), copyButton("Copy URL", host.public_url, message));

  const connection = node("details", undefined, "endpoint-instructions");
  const serve = "telos serve --checkpoint '/path/to/checkpoint' --model-name " +
    shellQuote(host.model) + " --tunnel " + shellQuote(host.slug);
  const curl = "curl " + shellQuote(host.public_url + "/models") +
    ' -H "Authorization: Bearer $TELOS_API_KEY"';
  const commands = node("div", undefined, "actions");
  commands.append(copyButton("Copy launch command", serve, message), copyButton("Copy cURL", curl, message));
  const keyLink = node("a", "API keys");
  keyLink.href = "#api-keys";
  const keyHelp = node("p", "Set TELOS_API_KEY in your shell before running cURL. ");
  keyHelp.append(keyLink);
  connection.append(
    node("summary", "Connection instructions"), node("h4", "Launch on your machine"),
    node("pre", serve), node("h4", "List advertised models"), node("pre", curl), keyHelp, commands,
  );

  const playground = node("details", undefined, "endpoint-instructions");
  const form = node("form");
  const promptLabel = node("label", "Prompt");
  const prompt = node("textarea");
  prompt.required = true;
  prompt.maxLength = 2000;
  promptLabel.append(prompt);
  const send = node("button", "Run prompt");
  const answer = node("pre");
  answer.hidden = true;
  answer.setAttribute("role", "status");
  form.append(promptLabel, send, answer);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    send.disabled = true;
    answer.hidden = false;
    answer.textContent = "Waiting for the model…";
    try {
      const result = await api("hosts/" + encodeURIComponent(host.slug) + "/try", "POST", { prompt: prompt.value });
      const completion = result.choices?.[0]?.text;
      answer.textContent = typeof completion === "string" && completion
        ? completion
        : "The model returned an empty completion.";
    } catch (error) {
      answer.textContent = error.message;
    } finally {
      send.disabled = false;
    }
  });
  playground.append(node("summary", "Try a prompt"), form);
  playground.hidden = host.status !== "online";

  const actions = node("div", undefined, "actions");
  const probe = button("Check connection", async () => {
    probe.disabled = true;
    message.textContent = "Checking the model tunnel…";
    try {
      const result = await api("hosts/" + encodeURIComponent(host.slug) + "/connection");
      host.status = result.status;
      badge.dataset.state = result.status;
      badge.textContent = statusLabel[result.status];
      playground.hidden = result.status !== "online";
      updateEndpointSummary();
      message.textContent = result.reachable
        ? (result.status === "online" ? "The model server is reachable." : "Tunnel reachable. Waiting for the next heartbeat.")
        : (result.status === "offline" ? "Endpoint is offline. Run the launch command to connect." : "The model server did not respond.");
    } catch (error) {
      message.textContent = error.message;
    } finally {
      probe.disabled = false;
    }
  });
  const visibility = button(host.shared ? "Make private" : "Share with pool", async () => {
    if (!host.shared && !confirm("Allow other Télos accounts to send requests to this model?")) return;
    visibility.disabled = true;
    try {
      const result = await api("hosts/" + encodeURIComponent(host.slug), "PATCH", { shared: !host.shared });
      host.shared = result.shared;
      visibility.textContent = host.shared ? "Make private" : "Share with pool";
      message.textContent = host.shared ? "Visible in the shared pool." : "Only your account can access this endpoint.";
    } catch (error) {
      message.textContent = error.message;
    } finally {
      visibility.disabled = false;
    }
  });
  actions.append(probe, visibility);
  row.append(header, address, actions, playground, connection, message);
  return row;
}

function updateEndpointSummary() {
  const online = endpoints.filter(host => host.status === "online").length;
  $("#endpoint-summary").textContent = endpoints.length
    ? online + " online · " + endpoints.length + " reserved"
    : "No endpoints reserved";
}

function renderEndpoints() {
  updateEndpointSummary();
  $("#endpoint-tools").hidden = endpoints.length === 0;
  const query = $("#search-hosts").value.trim().toLowerCase();
  const status = $("#filter-hosts").value;
  const visible = endpoints.filter(host =>
    (status === "all" || status === host.status) &&
    (host.slug.toLowerCase().includes(query) || host.model.toLowerCase().includes(query)),
  );
  const list = $("#hosts");
  list.replaceChildren(...visible.map(endpointCard));
  if (visible.length) return;
  const empty = node("div", undefined, "endpoint-empty");
  empty.append(node("h3", endpoints.length ? "No matching endpoints" : "Connect your first model"));
  empty.append(node("p", endpoints.length
    ? "Change the search or status filter."
    : "Reserve an endpoint below to get an API base URL and a launch command."));
  list.append(empty);
}

async function refreshEndpoints() {
  endpoints = await api("hosts");
  renderEndpoints();
}

$("#search-hosts").addEventListener("input", renderEndpoints);
$("#filter-hosts").addEventListener("change", renderEndpoints);
$("#refresh-hosts").addEventListener("click", event => {
  const target = event.currentTarget;
  act(async () => {
    target.disabled = true;
    try { await refreshEndpoints(); }
    finally { target.disabled = false; }
  });
});

async function refresh() {
  const owner = await api("me");
  $("#auth").hidden = true;
  $("#dashboard").hidden = false;
  showWorkspaceView();
  $("#logout").hidden = false;
  $("#email").textContent = owner.email;
  $("#verification").hidden = Boolean(owner.email_verified_at);
  for (const field of document.querySelectorAll("#new-key input, #new-key button, #new-host input, #new-host button")) field.disabled = !owner.email_verified_at;
  const [keys, hosts, identities, providers] = await Promise.all([api("keys"), api("hosts"), api("identities"), api("auth/providers")]);
  $("#identity-list").replaceChildren(...identities.map(identity => node("p", identity.provider === "google" ? "Google linked" : "GitHub linked")));
  for (const provider of ["google", "github"]) $("#link-" + provider).hidden = !providers[provider] || identities.some(identity => identity.provider === provider);
  $("#keys").replaceChildren();
  for (const key of keys) {
    const row = node("div", undefined, "item");
    row.append(node("h3", key.name), node("span", key.prefix + "…", "muted"));
    if (key.revoked_at) row.append(node("p", "Revoked", "muted"));
    else {
      const actions = node("div", undefined, "actions");
      actions.append(
        button("Rotate", async () => {
          if (!confirm("Rotate this key? Its current value will stop authorizing new requests.")) return;
          const result = await api("keys/" + key.id + "/rotate", "POST", {});
          reveal(result.key);
          await refresh();
        }),
        button("Revoke", async () => {
          if (!confirm("Revoke this key? Clients using it will need another key.")) return;
          await api("keys/" + key.id, "DELETE");
          await refresh();
        }),
      );
      row.append(actions);
    }
    $("#keys").append(row);
  }
  if (!keys.length) $("#keys").append(node("p", "Create a key to connect your API clients."));
  endpoints = hosts;
  renderEndpoints();
}

async function authenticate(action) {
  const form = $("#login");
  if (!form.reportValidity()) return;
  const data = Object.fromEntries(new FormData(form));
  const result = await api(action, "POST", data);
  form.reset();
  await refresh();
  if (action === "signup") notice(result.verification_sent ? "Check your inbox to verify your email." : "Account created, but email delivery is unavailable. Try Send verification email shortly.");
}
$("#login").addEventListener("submit", event => { event.preventDefault(); act(() => authenticate("login")); });
$("#signup").addEventListener("click", () => act(() => authenticate("signup")));
$("#logout").addEventListener("click", () => act(async () => {
  await api("logout", "POST", {});
  location.reload();
}));
$("#new-key").addEventListener("submit", event => {
  event.preventDefault();
  act(async () => {
    const result = await api("keys", "POST", Object.fromEntries(new FormData(event.target)));
    event.target.reset();
    reveal(result.key);
    await refresh();
  });
});
$("#new-host").addEventListener("submit", event => {
  event.preventDefault();
  act(async () => {
    await api("hosts", "POST", Object.fromEntries(new FormData(event.target)));
    event.target.reset();
    $("#search-hosts").value = "";
    $("#filter-hosts").value = "all";
    await refreshEndpoints();
    location.hash = "endpoints";
  });
});
$("#copy-secret").addEventListener("click", () => act(async () => {
  await navigator.clipboard.writeText($("#secret-value").value);
  $("#copy-secret").textContent = "Copied";
}));
$("#close-secret").addEventListener("click", () => $("#secret").close());
$("#secret").addEventListener("close", () => {
  $("#secret-value").value = "";
  $("#copy-secret").textContent = "Copy key";
});
$("#resend-verification").addEventListener("click", () => act(async () => {
  await api("verification/request", "POST", {});
  notice("Verification email sent. Check your inbox.");
}));
$("#forgot").addEventListener("click", () => act(async () => {
  const email = $("#login input[name=email]");
  if (!email.reportValidity()) return;
  const result = await api("password/request", "POST", { email: email.value });
  notice(result.message);
}));
// Strip the secret fragment before any follow-up navigation. Never put tokens in query strings.
const emailLink = new URLSearchParams(location.hash.slice(1));
const authErrors = {
  invalid_state: "The sign-in attempt expired or belongs to another browser. Try again.",
  cancelled: "Provider sign-in was cancelled.",
  reauthenticate: "Sign in again before linking this provider.",
  already_linked: "This provider identity is already linked to another account.",
  sign_in_to_link: "An account already uses this email. Sign in with its existing method, then link the provider from your dashboard.",
  provider_failed: "Provider sign-in could not be completed. Try again or use email and password.",
};
if (emailLink.has("auth_error") || emailLink.has("auth_success")) {
  history.replaceState(null, "", location.pathname);
  notice(emailLink.has("auth_error") ? (authErrors[emailLink.get("auth_error")] || authErrors.provider_failed) : "Provider sign-in completed.");
}
for (const provider of ["google", "github"]) {
  for (const [id, intent] of [[provider + "-signin", "login"], ["link-" + provider, "link"]]) {
    $("#" + id).addEventListener("click", () => act(async () => {
      const result = await api("auth/" + provider + "/start", "POST", { intent });
      location.assign(result.url);
    }));
  }
}
api("auth/providers").then(providers => {
  for (const provider of ["google", "github"]) $("#" + provider + "-signin").hidden = !providers[provider];
  $("#social-unavailable").hidden = providers.google || providers.github;
}).catch(() => { $("#social-unavailable").hidden = false; });
const actionToken = emailLink.get("reset") || emailLink.get("verify");
const resetAction = emailLink.has("reset");
if (actionToken) {
  history.replaceState(null, "", location.pathname);
  $("#auth").hidden = true;
  $("#email-action").hidden = false;
  $("#action-title").textContent = resetAction ? "Choose a new password" : "Verify your email";
  $("#reset-password-label").hidden = !resetAction;
  $("#reset-password").required = resetAction;
  $("#confirm-action").textContent = resetAction ? "Reset password" : "Verify email";
  $("#action-form").addEventListener("submit", event => {
    event.preventDefault();
    act(async () => {
      await api(resetAction ? "password/reset" : "verification/confirm", "POST", {
        token: actionToken, ...(resetAction ? { password: $("#reset-password").value } : {}),
      });
      $("#reset-password").value = "";
      $("#email-action").hidden = true;
      if (resetAction) {
        $("#auth").hidden = false;
        notice("Password reset. Sign in with your new password. Your API keys still work.");
      } else {
        await refresh().catch(() => { $("#auth").hidden = false; });
        notice("Email verified. You can now create keys and reserve endpoints.");
      }
    });
  });
} else {
  refresh().catch(() => {
    $("#auth").hidden = false;
    $("#dashboard").hidden = true;
  });
}
