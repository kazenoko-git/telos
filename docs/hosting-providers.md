# Hosting identity and email providers

The research site remains at `https://telos.wingit.tech`. Only `/account`, `/api/*`, and `/hosting-assets/*` belong to the account Worker. Model URLs remain `https://tls.wingit.tech/<username>/v1`.

## Registration

Create a Google OAuth client of type **Web application** in [Google Auth Platform](https://console.cloud.google.com/auth/clients). Telos uses the dedicated project `telos-hosting-20261127` so existing WingIt/Sikho consent settings are preserved. Configure the app name as Telos, an External audience, the homepage `https://telos.wingit.tech`, and the actual support/contact details. Configure consent for `openid` and `email` only. Add authorized origin `https://telos.wingit.tech` and exact redirect URI:

```
https://telos.wingit.tech/api/auth/google/callback
```

Use disposable users during testing. Publish the app for production before launch; do not launch with an External app limited to test users. Follow any branding, domain, privacy-policy or verification requirements Google presents. No Drive, Gmail or other Google API access is needed.

Create a [GitHub OAuth app](https://github.com/settings/developers) named Telos with homepage `https://telos.wingit.tech` and callback:

```
https://telos.wingit.tech/api/auth/github/callback
```

Telos requests `user:email`, not repository access. It uses the stable numeric GitHub user ID and the verified primary email returned by GitHub's email API.

Create a [Resend account](https://resend.com), verify sending domain `telos.wingit.tech` with the DNS records Resend supplies, and create a sending-only API key scoped to that domain. Keep `accounts@telos.wingit.tech` as the sender. Preserve existing Cloudflare email DNS records; use Resend's own DKIM selector and bounce subdomain without replacing unrelated records. The Resend test domain is not sufficient for sending signup mail to arbitrary users.

## Credentials and rollout

Keep credentials out of Git, shell arguments, logs and chat. Save them in a local JSON file with owner-only permissions (`0600`) using these property names:

```
GOOGLE_CLIENT_ID
GOOGLE_CLIENT_SECRET
GITHUB_CLIENT_ID
GITHUB_CLIENT_SECRET
RESEND_API_KEY
```

Install them as Worker secrets with Wrangler's `secret bulk` command, passing only the private file path. Set `EMAIL_PROVIDER` to `resend` in `hosting/wrangler.jsonc` only after the Resend sender is verified and the secret installed. The existing deployment keeps `cloudflare` selected until then; there is no automatic provider fallback or billing upgrade. Provider buttons appear only when their client ID and secret are configured.

Apply migration 0004 before deploying the OAuth code. Run `npm run types`, `npm run check`, and `npm test` inside `hosting`. Live provider registration, consent and inbox delivery must be checked separately; fixture tests cannot prove these work.

## Account behavior

Google and GitHub identities are keyed by provider plus stable subject, never by email. Returning provider users receive sessions for the same Telos account, preserving their API keys and endpoint reservations even if their provider email changes.

Matching an existing email never automatically merges accounts. Sign into the existing account, then use **Link Google** or **Link GitHub**. Linking an authoritative verified address that exactly matches the existing account also verifies that address without sending another email. Linking requires authentication in the last 10 minutes, a browser-bound OAuth flow, and a still-valid session when the callback returns. Password reset or logout invalidates a pending link. A provider identity cannot be moved between accounts by this flow.

Google ID tokens are checked against Google's signing keys, issuer, audience, expiry, nonce and authorized party. Gmail and Google Workspace authoritative addresses skip Telos email verification. Other Google addresses still require Telos verification. GitHub requires a verified primary address. Social accounts do not initially have a usable Telos password; they can use the existing email reset flow to establish one.

OAuth state is random, hashed in D1, browser-bound with a Secure HttpOnly SameSite=Lax cookie, expires in 10 minutes and is consumed atomically once. Both providers use PKCE S256. Provider tokens are not persisted or logged. Redirect destinations are fixed; API requests never follow redirects carrying secrets. User-facing errors use fixed messages without exposing provider responses.

Email/password signup, verification and reset keep their existing semantics. Resend replaces only delivery. Its free plan's 100/day and 3,000/month quotas still apply to those emails. Social sign-ins avoid these verification/reset sends when the provider supplies an authoritative verified email; they do not increase Resend's quota.
