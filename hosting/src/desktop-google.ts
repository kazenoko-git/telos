import { Hono } from "hono";
import { HTTPException } from "hono/http-exception";
import { getCookie } from "hono/cookie";
import { account, body, hash, limitAuth, now, sameOrigin, secret, type AppEnv } from "./auth";

const endpoint = "/api/desktop/google";
const lifetime = 600;
const interval = 5;
const hex = /^[a-f0-9]{64}$/;
export const desktopGoogle = new Hono<AppEnv>();
export const desktopGoogleCookie = "__Host-telos_desktop_google";

desktopGoogle.get("/verify", c => c.html(`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Télos Desktop sign-in</title><link rel="stylesheet" href="/hosting-assets/style.css">
<script src="${endpoint}/verify.js" defer></script></head><body class="hosting-console">
<header><strong>Télos</strong></header><main><section id="auth">
<h1>Connect Télos Desktop.</h1>
<p>Approve only a sign-in you started in your own Télos Desktop app.</p>
<button id="google" type="button">Continue with Google</button>
<form id="approve" hidden><p id="identity"></p>
<label>Code shown in Desktop<input name="code" maxlength="9" required autocomplete="off" autocapitalize="characters"></label>
<button type="submit">Approve Desktop sign-in</button></form>
<p id="status" role="status"></p></section></main></body></html>`));

desktopGoogle.get("/verify.js", c => c.text(`
const button = document.getElementById("google");
const form = document.getElementById("approve");
const status = document.getElementById("status");
const base = "${endpoint}";
async function post(path, data) {
  const response = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error?.message || "Could not complete sign-in.");
  return result;
}
button.onclick = async () => {
  button.disabled = true;
  try {
    const result = await post("/api/auth/google/start", {intent:"desktop"});
    location.assign(result.url);
  } catch (error) { status.textContent = error.message; button.disabled = false; }
};
form.onsubmit = async event => {
  event.preventDefault();
  const submit = form.querySelector("button");
  submit.disabled = true;
  try {
    await post(base + "/approve", {user_code:form.elements.code.value.trim().toUpperCase()});
    form.hidden = true;
    status.textContent = "Approved. Return to Télos Desktop.";
  } catch (error) { status.textContent = error.message; submit.disabled = false; }
};
fetch(base + "/identity").then(async response => {
  if (!response.ok) return;
  document.getElementById("identity").textContent = "Approve as " + (await response.json()).email;
  button.hidden = true;
  form.hidden = false;
}).catch(() => {});
`, 200, {"Content-Type":"text/javascript; charset=utf-8"}));

async function browserOwner(c: Parameters<typeof account>[0]) {
  const owner = await account(c);
  const session = getCookie(c, "__Host-telos_session") || "";
  const proof = getCookie(c, desktopGoogleCookie);
  if (!session || proof !== await hash(session) || c.req.header("authorization")) {
    throw new HTTPException(401, { message: "Continue with Google in this browser first." });
  }
  return owner;
}

desktopGoogle.get("/identity", async c => c.json({ email: (await browserOwner(c)).email }));

desktopGoogle.post("/start", async c => {
  sameOrigin(c);
  await limitAuth(c);
  if (!c.env.GOOGLE_CLIENT_ID || !c.env.GOOGLE_CLIENT_SECRET) {
    throw new HTTPException(503, { message: "Google sign-in is unavailable on this server." });
  }
  const { device_hash } = await body(c);
  if (typeof device_hash !== "string" || !hex.test(device_hash)) {
    throw new HTTPException(400, { message: "Invalid Desktop sign-in request." });
  }
  const code = secret("").slice(0, 8).toUpperCase();
  const user_code = code.slice(0, 4) + "-" + code.slice(4);
  await c.env.DB.batch([
    c.env.DB.prepare("DELETE FROM desktop_google_flows WHERE expires_at<=?").bind(now()),
    c.env.DB.prepare("INSERT INTO desktop_google_flows(device_hash,user_code,expires_at) VALUES(?,?,?)")
      .bind(device_hash, user_code, now() + lifetime),
  ]);
  return c.json({ user_code, verification_uri: c.env.ACCOUNT_ORIGIN + endpoint + "/verify", expires_in: lifetime, interval });
});

desktopGoogle.post("/approve", async c => {
  if (c.req.header("origin") !== c.env.ACCOUNT_ORIGIN) {
    throw new HTTPException(403, { message: "Approve sign-in from the Télos website." });
  }
  await limitAuth(c);
  const owner = await browserOwner(c);
  const { user_code } = await body(c);
  if (typeof user_code !== "string" || !/^[A-F0-9]{4}-[A-F0-9]{4}$/.test(user_code)) {
    throw new HTTPException(400, { message: "Enter the code from Télos Desktop." });
  }
  const approved = await c.env.DB.prepare(
    "UPDATE desktop_google_flows SET account_id=?,approved_salt=(SELECT salt FROM accounts WHERE id=?) WHERE user_code=? AND account_id IS NULL AND expires_at>?",
  ).bind(owner.id, owner.id, user_code, now()).run();
  if (!approved.meta.changes) throw new HTTPException(404, { message: "This code has expired or was already used." });
  return c.json({ approved: true });
});

for (const action of ["poll", "cancel"]) {
  desktopGoogle.post("/" + action, async c => {
    sameOrigin(c);
    const { device_code } = await body(c);
    if (typeof device_code !== "string" || !hex.test(device_code)) {
      throw new HTTPException(400, { message: "Invalid Desktop sign-in request." });
    }
    const digest = await hash(device_code);
    if (action === "cancel") {
      await c.env.DB.prepare("DELETE FROM desktop_google_flows WHERE device_hash=?").bind(digest).run();
      return c.json({ status: "cancelled" });
    }
    const current = now();
    const token = secret("tls_session_");
    const [issued] = await c.env.DB.batch([
      c.env.DB.prepare(
        "INSERT INTO sessions(hash,account_id,expires_at,authenticated_at) SELECT ?,f.account_id,?,? FROM desktop_google_flows f JOIN accounts a ON a.id=f.account_id AND a.salt=f.approved_salt WHERE f.device_hash=? AND f.expires_at>?",
      ).bind(await hash(token), current + 30 * 86400, current, digest, current),
      c.env.DB.prepare("DELETE FROM desktop_google_flows WHERE device_hash=? AND account_id IS NOT NULL").bind(digest),
    ]);
    if (issued.meta.changes) return c.json({ status: "approved", token });
    const pending = await c.env.DB.prepare(
      "SELECT 1 FROM desktop_google_flows WHERE device_hash=? AND expires_at>?",
    ).bind(digest, current).first();
    return c.json({ status: pending ? "pending" : "expired" });
  });
}
