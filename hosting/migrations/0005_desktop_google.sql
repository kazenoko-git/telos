ALTER TABLE oauth_flows ADD COLUMN desktop INTEGER NOT NULL DEFAULT 0;

CREATE TABLE desktop_google_flows (
  device_hash TEXT PRIMARY KEY,
  user_code TEXT UNIQUE NOT NULL,
  expires_at INTEGER NOT NULL,
  account_id TEXT REFERENCES accounts(id),
  approved_salt TEXT
);
CREATE INDEX desktop_google_expiry ON desktop_google_flows(expires_at);
