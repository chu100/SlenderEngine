# Security

## Reporting a vulnerability

Please report anything that should not be public until it is fixed **privately**, through GitHub's private
vulnerability reporting: the repository's **Security** tab, **Report a vulnerability**
([direct link](https://github.com/rafid-dev/SlenderEngine/security/advisories/new)). Say what you found, how to reproduce it
(the request, the config keys involved, the commit), and what an attacker gains. We answer there, fix it on
`speed-fork`, and credit you in the advisory unless you ask us not to. A problem that is also in upstream Slender
belongs with [Niko1221/Strata](https://github.com/Niko1221/Strata/security/advisories/new) as well.

Ordinary hardening ideas and findings that are safe to discuss in public are welcome as an
[issue](https://github.com/rafid-dev/SlenderEngine/issues) or as a pull request, which we review like our own code.

Supported: the latest commit on `speed-fork`. Fixes go there, not into older commits.

## What the server exposes

Slender runs a model on your PC and serves it over HTTP (`serve/server.py`). Out of the box it is reachable from
this PC only. The details and every setting are in [docs/DETAILS.md](docs/DETAILS.md) ("From other devices",
"Host names", "Web pages without an API key", "Tools from MCP servers").

- **Where it listens.** `127.0.0.1` by default. `--host 0.0.0.0` (or `"host"` in `slender-<model>.json`) opens it to
  your network, and the server then warns when no API key is set.
- **API key.** `"api_key"` in the run config (or `SLENDER_API_KEY`) is required on `/v1/*` and on every endpoint
  that shows the model's state, requests or answers (`/status`, `/metrics`, `/metrics/prometheus`, `/settings`,
  `/mcp`, `/props`, `/slots`, `/api/requests`, `/config`) and on every `POST`. It is compared in constant time.
  Set one before you open the
  server to your network or put a tunnel in front of it.
- **Host check (DNS rebinding, 0.1.38).** Without an API key the server answers only requests whose `Host` is a name
  it knows (`localhost`, an IP address, the address it listens on and, when it listens beyond this PC, this PC's
  name). Others get 403. `"allowed_hosts"` adds names; with an API key the key decides.
- **Origin check (0.1.38).** Without an API key, a browser `POST` to `/v1/*` from another web site's page (it carries
  an `Origin` header) gets 403 unless that origin is Slender's own page, `localhost`, an allowed host, or listed in
  `"trusted_origins"` / `"cors_origins"`. Changing settings (`/settings`, and `/config`: the few run config keys the
  page's Model settings may change - never the network, key, MCP or program keys), `/load` and `/unload` and the
  MCP tools are accepted only as JSON from Slender's own page (or `"trusted_origins"`), so a page elsewhere cannot
  change settings or run tools.
- **CORS** is off unless `"cors_origins"` lists origins, and then only for `/v1/*`.
- **MCP tools** are opt-in: only the servers you put in the run config, only for requests from Slender's own page
  that ask for them. They run with your user's rights, and the model decides when to call them.
- **The request monitor** (`/api-monitor`, which keeps the last prompts and answers in memory) is off unless
  `"api_monitor": true` is set. Apart from it, the server keeps in its process memory the text and tokens of its
  last few prompts, whatever `"api_monitor"` says, to encode the next turn faster; no endpoint shows them, and they
  are gone when the server stops.

## The web app

The chat page the server serves at `/` (`serve/web2`) adds these. Details, and where its data is kept:
[docs/WEB_APP.md](docs/WEB_APP.md).

- **Content-Security-Policy.** Scripts, pictures, fonts and connections only from the server itself (and `data:`
  pictures), no inline script, no frames, and no other site may frame the page. `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer` and `X-Content-Type-Options: nosniff` are sent too. Answers are escaped before
  Markdown is applied; KaTeX runs with `trust: false`.
- **The web app's tools** (`web_search`, `fetch_url`, `read_document`, `search_document`) are accepted like MCP tools:
  only as JSON from the server's own page or a `"trusted_origins"` origin, and with the key when one is set. Search is
  off until the user switches it on. The first switch-on installs SearXNG (`serve/searxng_setup.py`): a pinned version, its
  source checked by SHA-256 or its Docker image by digest, listening on `127.0.0.1`; only a request from a browser on this
  PC itself (loopback client and Host, no proxy headers such as `X-Forwarded-For` or `Tailscale-User-Login`) can cause an
  install or a removal. `fetch_url` connects only to public internet addresses, checked on the exact
  address it connects to for every redirect (no DNS rebinding), with no proxy from the environment, at most 4 MB and
  15 s. Starting SearXNG runs only the run config's `"searxng_start"`.
- **Attached documents.** `POST /v1/files` keeps the extracted text (never the file) in a folder next to the run
  config, named by the content's hash; a name is reduced to its base name, an id must be 20 hex characters. The
  oldest go after 30 days or past 2 GB (`"files_keep_days"`, `"files_max_mb"`). `POST /v1/files/clear` (own page
  only) deletes them all.
- **Prompt injection.** Text from web pages and documents can try to steer the model, for example into a `fetch_url`
  that carries chat text in its address. Tool calls are shown in the chat; keep Search off when working with private
  documents.
- **Sharing.** `TAILSCALE-SHARE.bat` (`tools/tailscale_share.py`) keeps the server on `127.0.0.1`, puts it behind
  `tailscale serve` (HTTPS, tailnet only), and adds an API key and the host name to the run config. It never uses
  Funnel and never changes another `tailscale serve` mapping. See [docs/TAILSCALE.md](docs/TAILSCALE.md).

## The desktop app and the Terminal

Slender comes in three parts that share one engine: the **desktop app**, the **Terminal** (`slender`) and the **engine** that runs
the model. The section above is about the engine's HTTP server. This is what the other two add.

- **The app's host listens on this PC only.** The app serves its page from a local host process on `127.0.0.1` (port 8791 unless
  changed). A request to its `/api/` endpoints that carries a browser `Origin` from any other site gets 403. The app shell holds a
  random secret (32 characters or more, compared in constant time) that is needed to quit the host or tell it which window is open,
  and the host gives its own helper processes a second random secret. By default the models the app starts are served on this PC only.
- **Sharing is a separate, key-protected listener.** "Share with other devices" (and the Cloudflare tunnel) will not start until an
  API key is set. It opens a different listener that answers only `/v1/models`, `/v1/chat/completions` and `/v1/messages`, never the
  app's page or its host endpoints.
- **App and Terminal talk through an owner channel.** One owner process per installation starts and ends the engine, and a second
  client (the Terminal) attaches to it. On macOS and Linux that is a private Unix socket in a folder only you can open. On Windows it
  is a TCP listener on `127.0.0.1` that answers only requests carrying a 256-bit token kept in an owner-only folder. That is a weaker
  guarantee than a socket other users cannot open: on Windows the token is what protects it, as with any loopback service that has a
  token (`slender_control/owner_transport.py`). The bridge between the app shell and the host (used for the app update) is also loopback and protected by a token.
- **Starting a model and serving never download anything.** Downloads and updates are one explicit step: `slender update`, or "Update
  engine" and "Update Slender" in the app's Settings. Models and saved tuning are never replaced by an update.
- **Updates come from a signed feed.** The release publishes `slender-feed.json` and `slender-feed.json.sig` (Ed25519). An installed
  Slender checks the signature against the public key it carries (`slender_control/update_keys.json`), refuses a feed older than the last
  one it accepted (a replayed old feed) or expired, and checks every engine package against its SHA-256, its signed manifest and the
  card in your PC before it test-starts it and switches to it. Any failure keeps the engine you had. The app installer itself is signed
  with a separate key (Tauri's minisign key) that the app and the Terminal both check. The private keys are kept offline by the owner.
  See [packaging/UPDATES.md](packaging/UPDATES.md).

### How far to trust `curl | sh` and `irm | iex`

The Terminal installs with one line:

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
irm https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

Piping a script into a shell runs whatever the server sends, so it deserves the same care as running any downloaded program.
What the script does is short and written at its top: it fetches the Terminal archive named in the release's `install-manifest.txt`,
checks its SHA-256, unpacks it into your home folder (no administrator rights, nothing outside your home), checks the release's signed feed
with the Terminal it just unpacked and removes it again if that fails, and puts `slender` on your PATH.

Those checks have a limit. The checksum comes from the same release as the archive, and the public key that checks the feed arrives inside
that archive, so for the first install all trust rests on HTTPS and on the `Niko1221/Strata` GitHub release itself. The checks catch a
damaged or half-finished download and a feed that was not signed by the release key; they do not protect you if the release has been replaced
by someone who controls it. Later updates are checked against the key already on your PC, which is a stronger position.

If that is not enough: save the script (`curl -fsSLO https://github.com/Niko1221/Strata/releases/latest/download/install.sh`), read it, and
run it from the file; or install the desktop app or build from source instead and check the code you build.

Slender has not had an outside security audit yet.
What Slender downloads, when it uses the internet, what stays on your PC and how downloads are checked is written up in [docs/SAFETY.md](docs/SAFETY.md).
