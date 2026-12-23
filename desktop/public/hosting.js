let hostingGeneration = 0;
let hostingSession;
let hostingAuthBusy = false;
let googleSignInPending = false;
let renderedHostingView;
let hostingTabs = new WeakMap();

function hosting(action, fields = {}) { return invoke("hosting", { action, fields }); }

function hostingStatus(message) { $("hosting-status").textContent = message; }

function hostingViewIsCurrent({ tab, view }) {
  return currentTab === tab && activeView === view;
}

function hostingContextIsCurrent(context) {
  return hostingViewIsCurrent(context) && context.session === hostingSession && !hostingAuthBusy;
}

function setHostingSession(session) {
  if (hostingSession === session) return;
  hostingSession = session;
  hostingTabs = new WeakMap();
}

function hostingTabState(tabId) {
  const tab = browserTabs.find(item => item.id === tabId);
  if (!tab) return;
  if (!hostingTabs.has(tab)) hostingTabs.set(tab, { reserve: {}, prompts: new Map() });
  return hostingTabs.get(tab);
}

function scopedHosting(context, action, fields = {}) {
  return hosting(action, { ...fields, session: context.session });
}

async function changeHostingSession(context, action, fields = {}) {
  if (!hostingContextIsCurrent(context)) return;
  hostingAuthBusy = true;
  void showHostingView(context.view);
  let failure;
  try {
    if (action === "login") await hosting(action, fields);
    else await scopedHosting(context, action, fields);
    setHostingSession(undefined);
  } catch (error) {
    failure = String(error);
  } finally {
    hostingAuthBusy = false;
    if (activeView === "Accounts" || activeView === "Endpoints") await showHostingView(activeView);
    if (failure && hostingViewIsCurrent(context)) hostingStatus(failure);
  }
}

function hostingButton(context, label, listener, classes) {
  const control = button(label, async () => {
    if (control.disabled || !hostingContextIsCurrent(context)) return;
    control.disabled = true;
    try { await listener(); }
    catch (error) { if (hostingContextIsCurrent(context)) hostingStatus(String(error)); }
    finally { control.disabled = false; }
  }, classes);
  return control;
}

function openWebAccount(context) {
  return hostingButton(context, "Open web account", async () => {
    const result = await hosting("web");
    if (!result.opened) throw new Error("Could not open the account page.");
  });
}

async function copyHostingText(context, source, value, label) {
  try {
    await navigator.clipboard.writeText(value);
    if (source.isConnected && hostingContextIsCurrent(context)) hostingStatus(label + " copied.");
  } catch {
    if (!source.isConnected || !hostingContextIsCurrent(context)) return;
    if (source instanceof HTMLInputElement) source.select();
    else {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
    hostingStatus("Use your system copy shortcut to copy the selected text.");
  }
}

function hostField(form, name, label, { type = "text", placeholder = "", limit } = {}) {
  const row = element("label", label, "hosting-field");
  const input = element("input");
  input.name = name;
  input.type = type;
  input.placeholder = placeholder;
  input.maxLength = limit;
  input.required = true;
  row.append(input);
  form.append(row);
  return input;
}

function hostForm(title, actionLabel, listener, canSubmit = () => true) {
  const form = element("form", undefined, "hosting-card host-form");
  if (title) form.append(element("h2", title));
  const submit = element("button", actionLabel, "accent");
  submit.type = "submit";
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submit.disabled || !canSubmit()) return;
    submit.disabled = true;
    try { await listener(Object.fromEntries(new FormData(form))); }
    catch (error) { if (canSubmit()) hostingStatus(String(error)); }
    finally { submit.disabled = !canSubmit(); }
  });
  return [form, submit];
}

async function signInWithGoogle(context) {
  if (googleSignInPending) return;
  googleSignInPending = true;
  const dialog = $("google-signin");
  const status = $("google-signin-status");
  const code = $("google-signin-code");
  const open = $("google-signin-open");
  let fields;
  let cancelled = false;
  let approved = false;
  const cancel = () => {
    cancelled = true;
    if (fields) void hosting("google_cancel", fields).catch(() => {});
    dialog.close();
  };
  $("google-signin-cancel").onclick = cancel;
  dialog.oncancel = event => { event.preventDefault(); cancel(); };
  open.disabled = true;
  code.textContent = "";
  status.textContent = "Preparing your sign-in code…";
  dialog.showModal();
  try {
    const attempt = await hosting("google_start");
    fields = { id: attempt.id };
    if (cancelled) return;
    code.textContent = attempt.user_code;
    status.textContent = "Open the browser, sign in with Google, then enter this code on the Télos approval page.";
    open.disabled = false;
    open.onclick = async () => {
      try {
        if (!(await hosting("google_open", fields)).opened) throw new Error("Could not open the browser.");
        status.textContent = "Waiting for approval in your browser…";
      } catch (error) { status.textContent = String(error); }
    };
    const deadline = Date.now() + attempt.expires_in * 1000;
    while (!cancelled && Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, attempt.interval * 1000));
      if (cancelled) return;
      const result = await hosting("google_poll", fields);
      if (result.status === "pending") continue;
      approved = result.status === "approved";
      break;
    }
    if (cancelled && !approved) return;
    if (!approved) throw new Error("Google sign-in expired or was declined. Try again for a new code.");
    dialog.close();
    setHostingSession(undefined);
    if (activeView === "Accounts" || activeView === "Endpoints") await showHostingView(activeView);
  } catch (error) {
    if (!cancelled) {
      dialog.close();
      if (hostingViewIsCurrent(context)) hostingStatus(String(error));
    }
  } finally {
    if (fields && !approved) await hosting("google_cancel", fields).catch(() => {});
    googleSignInPending = false;
  }
}

function accountSignIn(context) {
  const [form, submit] = hostForm("Sign in to Télos", "Sign in", async fields => {
    form.elements.password.value = "";
    await changeHostingSession(context, "login", fields);
  }, () => hostingContextIsCurrent(context));
  const email = hostField(form, "email", "Email", { type: "email", limit: 254 });
  email.autocomplete = "username";
  const password = hostField(form, "password", "Password", { type: "password", limit: 512 });
  password.autocomplete = "current-password";
  form.append(submit, openWebAccount(context));
  const providers = element("div", undefined, "hosting-providers");
  providers.append(hostingButton(context, "Continue with Google", () => signInWithGoogle(context)));
  form.prepend(providers);
  return form;
}

function revealKey(context) {
  const box = element("section", undefined, "hosting-card secret-box");
  const key = element("input");
  key.type = "password";
  key.value = context.state.key;
  key.readOnly = true;
  key.autocomplete = "off";
  key.setAttribute("aria-label", "New API key");
  const toggleReveal = button("Reveal", () => {
    const masked = key.type === "password";
    key.type = masked ? "text" : "password";
    toggleReveal.textContent = masked ? "Hide" : "Reveal";
  });
  box.append(element("h2", "Save your new API key"),
    element("p", "Copy this key before dismissing it. The account service shows it only once."), key,
    toggleReveal,
    hostingButton(context, "Copy key", () => copyHostingText(context, key, key.value, "API key")),
    button("Done", () => {
      context.state.key = undefined;
      key.value = "";
      box.remove();
      hostingStatus("");
    }));
  $("hosting-body").prepend(box);
}

async function changeHostingKey(context, action, fields, confirmation) {
  if (context.state.key) {
    hostingStatus("Save and dismiss the displayed API key first.");
    return;
  }
  if (context.state.keyBusy) return;
  context.state.keyBusy = true;
  hostingStatus("");
  try {
    if (confirmation && !await invoke("confirm_hosting", { message: confirmation })) return;
    if (!hostingContextIsCurrent(context)) return;
    const result = await scopedHosting(context, action, fields);
    if (result.key) context.state.key = result.key;
    if (hostingContextIsCurrent(context)) {
      if (result.key) revealKey(context);
      await showHostingView("Accounts");
    }
  } finally { context.state.keyBusy = false; }
}

function showAccount(value, context) {
  const body = $("hosting-body");
  const account = element("section", undefined, "hosting-card");
  const verified = Boolean(value.account.email_verified_at);
  account.append(element("h2", value.account.email),
    element("p", verified ? "Email verified" : "Verify your email before creating API keys or reserving endpoints."),
    openWebAccount(context),
    hostingButton(context, "Sign out", () => changeHostingSession(context, "logout")));
  const keys = element("section", undefined, "hosting-card");
  keys.append(element("h2", "API keys"));
  if (!value.keys?.length) keys.append(element("p", "No API keys yet."));
  for (const key of value.keys || []) {
    const row = element("div", undefined, "host-key");
    const description = element("div");
    description.append(element("strong", key.name), element("small", (key.prefix || "") + (key.revoked_at ? " · Revoked" : "…")));
    row.append(description);
    if (!key.revoked_at) {
      row.append(hostingButton(context, "Rotate", () =>
        changeHostingKey(context, "key_rotate", { id: key.id }, "Rotate this API key? Clients using the old value will lose access.")),
      hostingButton(context, "Revoke", () =>
        changeHostingKey(context, "key_revoke", { id: key.id }, "Revoke this API key? Clients using it will need a replacement.")));
    }
    keys.append(row);
  }
  body.replaceChildren(account, keys);
  if (verified) {
    const [create, submit] = hostForm("Create an API key", "Create key",
      fields => changeHostingKey(context, "key_create", fields), () => hostingContextIsCurrent(context));
    hostField(create, "name", "Key name", { limit: 80 });
    create.append(submit);
    account.after(create);
  }
  if (context.state.key) revealKey(context);
}

function endpointPrompt(context, host, isOnline) {
  const prompts = context.state.prompts;
  if (!prompts.has(host.slug)) prompts.set(host.slug, { draft: "", answer: "", status: "", open: false, pending: false });
  const state = prompts.get(host.slug);
  const details = element("details", undefined, "host-prompt");
  details.open = state.open;
  details.addEventListener("toggle", () => { if (details.isConnected) state.open = details.open; });
  const canSubmit = () => isOnline() && !state.pending && hostingContextIsCurrent(context);
  const [form, submit] = hostForm(undefined, "Send prompt", async ({ prompt }) => {
    state.pending = true;
    state.status = "Waiting for the model…";
    state.answer = "";
    state.render();
    try {
      const result = await scopedHosting(context, "prompt", { slug: host.slug, prompt });
      const answer = result.choices?.[0]?.text;
      if (typeof answer === "string" && answer.trim()) state.answer = answer;
      else state.status = "The model returned an empty response.";
    } catch (error) { state.status = String(error); }
    finally {
      state.pending = false;
      if (state.answer) state.status = "";
      state.render();
    }
  }, canSubmit);
  form.classList.remove("hosting-card");
  const label = element("label", "Text completion");
  const field = element("textarea");
  field.name = "prompt";
  field.required = true;
  field.maxLength = 2000;
  field.value = state.draft;
  field.addEventListener("input", () => { state.draft = field.value; });
  label.append(field);
  form.append(label, submit);
  const status = element("p");
  status.setAttribute("role", "status");
  const answer = element("div", "", "generated-answer");
  answer.setAttribute("aria-live", "polite");
  const copy = hostingButton(context, "Copy response", () => copyHostingText(context, answer, state.answer, "Response"));
  state.render = () => {
    submit.disabled = !canSubmit();
    status.textContent = state.status || (!isOnline() ? "Connect the model server before sending a prompt." : "");
    status.hidden = !status.textContent;
    answer.textContent = state.answer;
    answer.hidden = copy.hidden = !state.answer;
  };
  details.append(element("summary", "Try a prompt"), form, status, answer, copy);
  state.render();
  return { details, render: state.render };
}

function endpointCard(host, context) {
  const card = element("article", undefined, "hosting-card");
  const row = element("div", undefined, "host-title");
  const title = element("div");
  title.append(element("h2", host.slug), element("p", host.model));
  let state = host.status || (Number(host.last_seen) > Date.now() / 1000 - 90 ? "online" : "offline");
  let shared = Boolean(host.shared);
  const badges = element("div", undefined, "host-badges");
  const visibility = element("span", "", "badge host-visibility");
  const health = element("span", "", "badge");
  badges.append(visibility, health);
  row.append(title, badges);
  const url = host.public_url || `https://tls.wingit.tech/${encodeURIComponent(host.slug)}/v1`;
  const address = element("div", undefined, "host-address");
  const code = element("code", url);
  address.append(code, hostingButton(context, "Copy URL", () => copyHostingText(context, code, url, "API base URL")));
  const actions = element("div", undefined, "host-actions");
  const connection = element("p", "", "host-connection");
  connection.setAttribute("role", "status");
  connection.hidden = true;
  const prompt = endpointPrompt(context, host, () => state === "online");
  const sharing = hostingButton(context, "", async () => {
    if (!shared && !await invoke("confirm_hosting", { message: "Allow other Télos accounts to send prompts to this endpoint?" })) return;
    if (!hostingContextIsCurrent(context)) return;
    const result = await scopedHosting(context, "visibility", { slug: host.slug, shared: !shared });
    shared = result.shared;
    renderEndpoint();
  });
  actions.append(hostingButton(context, "Check connection", async () => {
    const result = await scopedHosting(context, "connection", { slug: host.slug });
    state = result.status || state;
    connection.textContent = result.reachable ? "Model server is reachable." : "Model server did not respond.";
    connection.hidden = false;
    renderEndpoint();
  }), sharing,
  hostingButton(context, "Serve from this computer", () => openBrowserTab("Serve", { "model-name": host.model, tunnel: host.slug })));
  function renderEndpoint() {
    health.textContent = state[0].toUpperCase() + state.slice(1);
    health.classList.toggle("pass", state === "online");
    visibility.textContent = shared ? "Shared with pool" : "Private";
    sharing.textContent = shared ? "Make private" : "Share with pool";
    prompt.render();
  }
  card.append(row, address, actions, connection, prompt.details);
  renderEndpoint();
  return card;
}

function showEndpoints(value, context, account) {
  const sections = [];
  if (account.email_verified_at) {
    const [reserve, submit] = hostForm("Reserve an endpoint", "Reserve endpoint", async fields => {
      if (context.state.reserving) return;
      context.state.reserving = true;
      try {
        await scopedHosting(context, "reserve", fields);
        context.state.reserve = {};
        if (hostingContextIsCurrent(context)) await showHostingView("Endpoints");
      } finally { context.state.reserving = false; }
    }, () => hostingContextIsCurrent(context));
    const slug = hostField(reserve, "slug", "Endpoint name", { placeholder: "my-model", limit: 40 });
    slug.pattern = "[A-Za-z0-9](?:[A-Za-z0-9\\-]{0,38}[A-Za-z0-9])?";
    slug.title = "Use letters, digits, and internal hyphens.";
    const model = hostField(reserve, "model", "Model ID", { placeholder: "my-model", limit: 200 });
    for (const input of [slug, model]) {
      input.value = context.state.reserve[input.name] ?? "";
      input.addEventListener("input", () => { context.state.reserve[input.name] = input.value; });
    }
    reserve.append(submit);
    sections.push(reserve);
  } else {
    const verify = element("section", undefined, "hosting-card host-empty");
    verify.append(element("p", "Verify your email to reserve endpoints."), openWebAccount(context));
    sections.push(verify);
  }
  if (!value.length) {
    const empty = element("section", undefined, "hosting-card host-empty");
    empty.append(element("h2", "No endpoints reserved"), element("p", "Reserve a name and model ID, then start your server from the Serve workspace."));
    sections.push(empty);
  }
  $("hosting-body").replaceChildren(...sections, ...value.map(host => endpointCard(host, context)));
}

async function showHostingView(view) {
  if (activeView !== view) return;
  const request = ++hostingGeneration;
  const target = { tab: currentTab, view };
  const body = $("hosting-body");
  const refresh = $("hosting-refresh");
  const accounts = view === "Accounts";
  renderConnections(accounts);
  const isCurrent = () => request === hostingGeneration && hostingViewIsCurrent(target);
  let preserve = renderedHostingView?.tab === target.tab && renderedHostingView?.view === view && body.hasChildNodes();
  $("hosting-heading").textContent = view;
  $("hosting-description").textContent = accounts
    ? "The services Télos works with, and your Télos account." : "Reserve, test, and connect to your hosted models.";
  hostingStatus("");
  refresh.onclick = () => { if (accounts) connectionStates.clear(); void showHostingView(view); };
  refresh.disabled = hostingAuthBusy;
  if (hostingAuthBusy) {
    renderedHostingView = undefined;
    body.replaceChildren(element("p", "Updating your Télos session…"));
    return;
  }
  if (!preserve) body.replaceChildren(element("p", "Loading…"));
  try {
    const data = await hosting(accounts ? "account" : "session");
    if (!isCurrent()) return;
    const changedSession = data.session !== hostingSession;
    setHostingSession(data.session);
    if (changedSession) {
      preserve = false;
      body.replaceChildren(element("p", "Loading…"));
    }
    const context = { ...target, session: data.session, state: hostingTabState(target.tab) };
    if (!data.account) renderSignedOut(context);
    else if (accounts) showAccount(data, context);
    else {
      const endpoints = await scopedHosting(context, "endpoints");
      if (!isCurrent()) return;
      showEndpoints(endpoints, context, data.account);
    }
    renderedHostingView = target;
  } catch (error) {
    if (!isCurrent()) return;
    if (!preserve) body.replaceChildren();
    hostingStatus(String(error));
  }
}
