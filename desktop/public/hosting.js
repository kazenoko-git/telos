let hostingGeneration = 0;

function hosting(action, fields = {}) { return invoke("hosting", { action, fields }); }

function hostingStatus(message) { $("hosting-status").textContent = message; }

async function openWebAccount() {
  const tab = currentTab;
  try {
    const result = await hosting("web");
    if (!result.opened && currentTab === tab) hostingStatus("Could not open the account page.");
  } catch (error) { if (currentTab === tab) hostingStatus(String(error)); }
}

function hostField(form, name, label, type = "text", placeholder = "") {
  const row = element("label", label, "hosting-field");
  const input = element("input");
  input.name = name;
  input.type = type;
  input.placeholder = placeholder;
  input.required = true;
  row.append(input);
  form.append(row);
  return input;
}

function hostForm(title, actionLabel, listener) {
  const form = element("form", undefined, "hosting-card host-form");
  form.append(element("h2", title));
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const submit = form.querySelector("button[type='submit']");
    submit.disabled = true;
    hostingStatus("");
    try { await listener(Object.fromEntries(new FormData(form))); }
    catch (error) { if (form.isConnected) hostingStatus(String(error)); }
    finally { submit.disabled = false; }
  });
  return [form, () => {
    const action = element("button", actionLabel, "accent");
    action.type = "submit";
    form.append(action);
  }];
}

function accountSignIn() {
  const [form, finish] = hostForm("Sign in to Télos", "Sign in", async fields => {
    try { await hosting("login", fields); }
    finally { form.elements.password.value = ""; }
    await showHostingView("Accounts");
  });
  const email = hostField(form, "email", "Email", "email");
  email.autocomplete = "username";
  const password = hostField(form, "password", "Password", "password");
  password.autocomplete = "current-password";
  finish();
  form.append(button("Open web account", openWebAccount));
  return form;
}

function revealKey(container, result) {
  const box = element("div", undefined, "hosting-card secret-box");
  const key = element("input");
  key.value = result.key;
  key.readOnly = true;
  key.setAttribute("aria-label", "New API key");
  box.append(element("h2", "Save your new API key"), key,
    button("Copy key", async () => {
      try { await navigator.clipboard.writeText(key.value); hostingStatus("API key copied"); }
      catch { key.select(); hostingStatus("Select and copy the key from the field."); }
    }),
    button("Done", () => { key.value = ""; box.remove(); }));
  container.prepend(box);
}

function showAccount(value) {
  const body = $("hosting-body");
  if (!value.account) { body.replaceChildren(accountSignIn()); return; }
  const account = element("section", undefined, "hosting-card");
  account.append(element("h2", value.account.email),
    element("p", value.account.email_verified_at ? "Email verified" : "Email verification required to create keys and reserve endpoints"),
    button("Sign out", async () => {
      try { await hosting("logout"); await showHostingView("Accounts"); }
      catch (error) { hostingStatus(String(error)); }
    }), button("Open web account", openWebAccount));
  const [create, finish] = hostForm("Create an API key", "Create key", async fields => {
    const tab = currentTab;
    const key = await hosting("key_create", fields);
    await showHostingView("Accounts");
    if (currentTab === tab) revealKey($("hosting-body"), key);
  });
  hostField(create, "name", "Key name");
  finish();
  const keys = element("section", undefined, "hosting-card");
  keys.append(element("h2", "API keys"));
  if (!value.keys?.length) keys.append(element("p", "No API keys yet."));
  for (const key of value.keys || []) {
    const row = element("div", undefined, "host-key");
    const text = element("div");
    text.append(element("strong", key.name), element("small", (key.prefix || "") + (key.revoked_at ? " · Revoked" : "…")));
    row.append(text);
    if (!key.revoked_at) {
      row.append(button("Rotate", async () => {
        const tab = currentTab;
        if (!await invoke("confirm_hosting", { message: "Rotate this API key? Clients using the old value will lose access." })) return;
        try {
          const result = await hosting("key_rotate", { id: key.id });
          await showHostingView("Accounts");
          if (currentTab === tab) revealKey($("hosting-body"), result);
        } catch (error) { hostingStatus(String(error)); }
      }), button("Revoke", async () => {
        if (!await invoke("confirm_hosting", { message: "Revoke this API key? Clients using it will need a replacement." })) return;
        try { await hosting("key_revoke", { id: key.id }); await showHostingView("Accounts"); }
        catch (error) { hostingStatus(String(error)); }
      }));
    }
    keys.append(row);
  }
  body.replaceChildren(account, create, keys);
}

function endpointCard(host) {
  const card = element("article", undefined, "hosting-card");
  const row = element("div", undefined, "host-title");
  const title = element("div");
  title.append(element("h2", host.slug), element("p", host.model));
  const state = host.status || (Number(host.last_seen) > Date.now() / 1000 - 90 ? "online" : "offline");
  row.append(title, element("span", state, `badge ${state === "online" ? "pass" : ""}`));
  card.append(row);
  const url = host.public_url || `https://tls.wingit.tech/${encodeURIComponent(host.slug)}/v1`;
  const address = element("div", undefined, "host-address");
  address.append(element("code", url), button("Copy URL", async () => {
    try { await navigator.clipboard.writeText(url); hostingStatus("API base URL copied"); }
    catch { hostingStatus("Select the API URL to copy it."); }
  }));
  const actions = element("div", undefined, "host-actions");
  actions.append(button("Check connection", async () => {
    try {
      const result = await hosting("connection", { slug: host.slug });
      hostingStatus(result.reachable ? "Model server is reachable." : "Model server did not respond.");
    } catch (error) { hostingStatus(String(error)); }
  }), button(host.shared ? "Make private" : "Share with pool", async () => {
    if (!host.shared && !await invoke("confirm_hosting", { message: "Allow other Télos accounts to send prompts to this endpoint?" })) return;
    try {
      await hosting("visibility", { slug: host.slug, shared: !host.shared });
      await showHostingView("Endpoints");
    } catch (error) { hostingStatus(String(error)); }
  }), button("Serve from this computer", () => openBrowserTab("Serve", { "model-name": host.model, tunnel: host.slug })));
  card.append(address, actions);
  if (state === "online") {
    const details = element("details", undefined, "host-prompt");
    details.append(element("summary", "Try a prompt"));
    const [form, finish] = hostForm("Prompt", "Send", async fields => {
      answer.textContent = "Waiting for the model…";
      try {
        const result = await hosting("prompt", { slug: host.slug, prompt: fields.prompt });
        answer.textContent = result.choices?.[0]?.text || "The model returned an empty response.";
      } catch (error) { answer.textContent = String(error); }
    });
    form.classList.remove("hosting-card");
    const label = element("label", "Text completion");
    const field = element("textarea");
    field.name = "prompt";
    field.required = true;
    field.maxLength = 2000;
    label.append(field);
    form.append(label);
    finish();
    const answer = element("div", "", "generated-answer");
    answer.setAttribute("role", "status");
    details.append(form, answer);
    card.append(details);
  }
  return card;
}

function showEndpoints(value) {
  const [reserve, finish] = hostForm("Reserve an endpoint", "Reserve endpoint", async fields => {
    await hosting("reserve", fields);
    await showHostingView("Endpoints");
  });
  hostField(reserve, "slug", "Endpoint name", "text", "my-model");
  hostField(reserve, "model", "Model ID", "text", "my-model");
  finish();
  $("hosting-body").replaceChildren(reserve, ...value.map(endpointCard));
}

async function showHostingView(view) {
  if (activeView !== view) return;
  const request = ++hostingGeneration;
  const tab = currentTab;
  $("hosting-heading").textContent = view;
  $("hosting-description").textContent = view === "Accounts"
    ? "Manage your Télos session and consumer API keys." : "Reserve, test, and connect to your hosted models.";
  hostingStatus("");
  $("hosting-body").replaceChildren(element("p", "Loading…"));
  $("hosting-refresh").onclick = () => void showHostingView(view);
  try {
    if (view === "Accounts") {
      const data = await hosting("account");
      if (request === hostingGeneration && currentTab === tab) showAccount(data);
    } else {
      const data = await hosting("session");
      if (request !== hostingGeneration || currentTab !== tab) return;
      if (!data.account) {
        $("hosting-body").replaceChildren(element("p", "Sign in to see your endpoints."),
          button("Open Accounts", () => openBrowserTab("Accounts"), "accent"));
        return;
      }
      const endpoints = await hosting("endpoints");
      if (request === hostingGeneration && currentTab === tab) showEndpoints(endpoints);
    }
  } catch (error) {
    if (request !== hostingGeneration || currentTab !== tab) return;
    $("hosting-body").replaceChildren();
    hostingStatus(String(error));
  }
}
