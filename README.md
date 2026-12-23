# Rorbu - a local AI workspace

Rorbu is a desktop app for macOS, Windows and Linux that runs open models on your own
machine. It has three workspaces behind one window:

- **Chat** - conversations with the loaded model, file and image attachments, streaming
  replies, a visible reasoning block, per-message speed stats and Markdown export.
- **Code** - one conversation with an agent that works in your project. You type into a
  single field and it decides what the message was: a question gets an answer, a job gets a
  plan and the edits and commands that carry it out. Everything it runs and changes appears
  in its own panel beside the conversation - steps, diffs, terminal output - and every
  command and every diff is shown before it lands. Finished work can be committed without
  leaving the app.
- **Design** - an agent that plans a page, then builds it: a working document you can click
  through plus the React components behind it, with version history and export. A revision is
  shown the page it is revising, so it changes that page rather than inventing a new one.

## Quick start

Ready-made installers for macOS, Windows and Linux are on the
[releases page](https://github.com/aaronpxr/rorbu-local-ai/releases). They are not signed; the
release notes say how to open them.

To build it yourself you need Node.js 24 or newer (see [Requirements](#requirements)). Run it from source:

```bash
npm ci
npm run dev
```

Build installers:

```bash
CSC_IDENTITY_AUTO_DISCOVERY=false npm run dist:mac   # .dmg and .zip, arm64 + x64
npm run dist:win                                     # setup and portable .exe, x64 + arm64
npm run dist:linux                                   # AppImage, .deb and .rpm
```

Keep `CSC_IDENTITY_AUTO_DISCOVERY=false` on the Mac build unless you mean to sign: without
it, electron-builder signs with the first certificate in your keychain, and a personal
*Apple Development* certificate puts your name into the app. The macOS files land in
`~/Builds/Rorbu/<version>/`, the others in `release/<version>/`. On an Apple Silicon Mac
without Rosetta 2, build Windows with `npm run dist:win -- -c.toolsets.nsis=1.2.1`.
Host requirements, signing and releases are under [Building installers](#building-installers).

## Under the hood

A project can also be indexed for search. Point Rorbu at an embedding model and it cuts
the tree into passages, embeds them, and answers questions by meaning rather than by
spelling - "where sessions are validated" finds the code whether or not it says *session*.
The same index is what the code agent's `search_project` reads, which is the difference
between planning against a 400-line tree outline and knowing where things are.

Underneath sits the model manager: hardware detection, a Hugging Face browser with
per-quantisation size and speed estimates, resumable downloads - multi-shard models
included, checked against the checksum Hugging Face publishes, and paused rather than
lost when you quit - llama.cpp runtime management, and an OpenAI-compatible server so
anything else on the machine can use the model Rorbu has loaded. A vision model's
projector (`mmproj-*.gguf`) is downloaded with it and passed to llama-server, which
reads no image without one; whether it is on disk is what marks a model as able to see.

Where the backend supports it, the agents do not ask for a reply shape - they hand over a
JSON schema and llama.cpp compiles it to a grammar, so the sampler cannot produce anything
else. Settings → Inference → Erzwungenes Ausgabeformat turns that off if a model misbehaves
under it.

Every answer is generated on this machine, and Rorbu sends no telemetry. What touches the
network is the model catalogue and its downloads, the runtime installer and, on Windows and
Linux, the spellchecker, which fetches its dictionaries from Google's servers the first time
a language is needed. Offline mode switches all of them off; [PRIVACY.md](PRIVACY.md) lists
every case.

## Requirements

- Node.js 24 or newer and npm, to build. `.nvmrc` names the major CI runs on.
- Disk space for weights, a useful model is 5-20 GB.
- A GPU helps but is not required. Rorbu detects CUDA, Metal, ROCm and Vulkan, and
  falls back to CPU.

## Running it

```bash
npm ci
npm run dev
```

`npm run dev` starts Vite and Electron together with hot reload for the renderer.

On first launch the setup flow detects your hardware, installs a llama.cpp runtime for
the backend it recommends, and suggests models that actually fit. You can skip all of
it and import a `.gguf` file you already have.

## Building installers

```bash
npm run dist:mac      # .dmg and .zip, arm64 + x64
npm run dist:win      # NSIS installer and a portable .exe, each for x64 and arm64
npm run dist:linux    # AppImage, .deb and .rpm
npm run dist:all      # all three, from a machine that can cross-build
```

Output lands in `release/<version>/`, except for `dist:mac`, which writes to
`~/Builds/Rorbu/<version>/`. macOS will not codesign inside an iCloud-synced folder: a
build under `~/Desktop` or `~/Documents` fails with `resource fork, Finder information, or
similar detritus not allowed` on files that demonstrably carry no resource fork, no Finder
info and no ACL. The same bytes sign fine anywhere else. Override either with
`electron-builder -c.directories.output=<path>`.

Every artefact names its architecture, and the Windows targets name themselves apart:
`Rorbu-<version>-<arch>-setup.exe` is the installer, `Rorbu-<version>-<arch>-portable.exe`
runs without one.

A few host requirements apply: macOS targets need a Mac, and the `.rpm` target needs
`rpmbuild`, so build it on Linux - `dmg`, `nsis`, `AppImage` and `deb` all build from a
Mac. On Apple Silicon the default NSIS runs only under Rosetta 2; without it,
`npm run dist:win -- -c.toolsets.nsis=1.2.1` uses a newer NSIS that runs natively.

`npm run build` produces the bundles without packaging, `npm start` runs them, and
`npm run pack` produces an unpacked app directory for a quick check. `npm run smoke` then
starts that packaged app, checks its Electron fuses and what the asar holds, the same
check CI runs on every platform.

### Releases

A tag `v<version>` runs `.github/workflows/release.yml`: it checks that the tag matches
`package.json` and that `CHANGELOG.md` has a section for it, builds macOS, Windows and
Linux on their own runners, signs whatever it has the secrets for, verifies the signatures,
starts each packaged app once (`npm run smoke`), and leaves a **draft** release with the
artefacts, a CycloneDX SBOM of the whole dependency tree and `SHA256SUMS`. Publishing the
draft is a decision someone makes by hand. On a public repository it also attaches build
provenance; GitHub offers that on private ones only with Enterprise Cloud.

A platform without its secrets is built unsigned, with a warning in the run. The releases
so far are: whoever installs one has to get past Gatekeeper or SmartScreen by hand, and
the release notes say how.

**macOS.** Distributing outside the Mac App Store needs a **Developer ID Application**
certificate specifically: *Apple Development* is for your own registered machines, and
*Apple Distribution* is for App Store submission; neither gets past Gatekeeper on someone
else's Mac, and neither can be notarised. Without notarisation, macOS 15 opens the app only
by way of System Settings → Privacy & Security, and Squirrel.Mac will not update an
unsigned app. Notarise with an **App Store Connect API key** (Users and Access →
Integrations → Team Keys, role *Developer*) rather than an Apple ID and app-specific
password: it is not tied to a person and survives a password change. The workflow wants:

| Secret | What |
| --- | --- |
| `MAC_CERT_P12_BASE64` | the Developer ID Application certificate with its key, exported as .p12, base64 |
| `MAC_CERT_PASSWORD` | the .p12 password |
| `APPLE_API_KEY_P8` | the contents of `AuthKey_<id>.p8` |
| `APPLE_API_KEY_ID`, `APPLE_API_ISSUER` | the key ID and the issuer ID shown beside it |

Locally, electron-builder signs with whatever identity it finds in your keychain, and it
takes the first one, so a build can come out signed and still be useless to everyone but
you. `security find-identity -v -p codesigning` shows what you have. With the right one in
place, set `APPLE_API_KEY` (the path to the `.p8`), `APPLE_API_KEY_ID` and
`APPLE_API_ISSUER`, and electron-builder notarises after signing. Without one, pass
`CSC_IDENTITY_AUTO_DISCOVERY=false` so the build does not quietly sign with the wrong
certificate.

The hardened runtime is on, and the entitlements are down to `allow-jit`, which V8 needs.
Nothing native ships inside the app, so library validation stays on; the packaged-app
smoke test fails if a native module ever lands beside the asar.

**Windows.** Exportable code-signing certificates (`.pfx` files) have not been issued since
2023; keys live on a hardware token or in a cloud HSM. The cheapest route is **Azure
Artifact Signing** (formerly Trusted Signing), which electron-builder 26 drives through
`win.azureSignOptions`. Check first that it is offered to individual developers in your
country; otherwise use a certificate from a cloud-HSM provider. Unsigned, the installer
draws a SmartScreen warning. The workflow wants the secrets `AZURE_TENANT_ID`,
`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` (an app registration with the *Artifact Signing
Certificate Profile Signer* role) and the repository variables `AZURE_SIGNING_ENDPOINT`,
`AZURE_SIGNING_ACCOUNT`, `AZURE_CERT_PROFILE` and `WIN_PUBLISHER_NAME` (exactly as in the
certificate - electron-updater checks it on every update, so it must never change).

**Linux.** `.deb` and `.rpm` install an AppArmor profile and keep Chromium's sandbox on
Ubuntu 24.04 and later; prefer them. The AppImage is built with the newer AppImage
toolset, whose launcher adds `--no-sandbox` only on a system that cannot give it user
namespaces.

Building locally and running it yourself needs none of this.

**Publishing updates.** A `.dmg` or an NSIS installer cannot hear about a new version on
its own, so an install stays where it is until someone looks. That matters here more than
usual: the runtime installer depends on how llama.cpp names its release assets, and a
rename upstream is the difference between a fix and a permanently broken Install button on
someone else's machine. The feed is still off (`publish: null`) because the
builds are not signed: Squirrel.Mac refuses to update an unsigned app, and on Windows
nothing would vouch for what the updater installs. Once they are, set in
`electron-builder.yml`:

```yaml
publish:
  provider: github
  owner: aaronpxr
  repo: rorbu
  releaseType: draft
```

electron-builder then also writes the `latest*.yml` manifests the updater reads; add them
to the files the release workflow uploads.
Rorbu checks once, quietly, a few seconds after launch, and on demand from Help → Nach
Updates suchen; nothing downloads without being asked. Without a `publish:` block the
updater does nothing at all rather than failing in the background.

## Tests

```bash
npm test       # lint, typecheck (scripts/ included), then the self-test suite
npm run e2e    # boots the real app against a fake model server and drives it over IPC
npm run pack && npm run smoke   # packs the app for this platform and starts the package
```

On Linux the end-to-end run needs a display: `xvfb-run --auto-servernum npm run e2e`. As
root (a container) it passes `--no-sandbox` to Electron by itself.

`npm test` covers the GGUF header reader, the memory fit estimator, the diff engine and
its partial-hunk replay, the agent's command and path guards - including the allow-list
bypasses, the secrets-path rules and the recursive-delete shapes people actually type -
the streaming client (including split tool calls and `<think>` tags that arrive split
across deltas), the design-reply parser, llama.cpp's release-asset naming, and the guards
this README makes claims about: the local server's Host-header and bearer checks, the zip
extractor's symlink and traversal refusals, the design export's path bound, the settings
merge, the context-window arithmetic, the shared external-link rule, and how a repository's
GGUF files are grouped into downloadable quantisations and paired with a vision projector.
It also drives the real downloader against a local server through a quit and a resume,
checks that one passage too long for the embedding model no longer ends an index build,
runs the agent loop against a scripted engine to hold its message order, stops real
process trees on timeout and cancel, and commits into a scratch git repository.
`npm run e2e` starts Electron for
real, discovers a local OpenAI-compatible endpoint, loads it as a model, sends a chat
through to disk, stops one mid-stream, exercises the built-in server, and runs the code
agent, the commit panel, the project index and the design agent's structured replies, a
good part of the IPC surface, though not all of it (about 30 of its 95 methods). Set
`RORBU_E2E_RUNTIME=1` to have it download and verify a real llama.cpp build too.

CI runs all of this on macOS, Windows and Linux, including Windows and Linux on ARM, and
then packs the app and starts the package (`npm run smoke`): the Electron fuses, what the
asar holds, and that the packaged main process comes up.

`npm run lint` is the same ESLint config CI runs, with `react-hooks` switched on - in an
app whose own agent writes React, a missing effect dependency is the failure mode that is
hardest to catch by reading.

The runtime installer depends on how llama.cpp names its release assets, which changes
from time to time. The self-test pins the matching logic against a fixed listing; that
cannot see upstream rename anything. The nightly workflow can: it runs the installer's own
release lookup against llama.cpp's live releases for every platform/backend pair, installs
a real runtime on macOS, Windows and Linux, and opens an issue when either fails, so a
rename shows up there rather than as a broken Install button.

Two details of that installer are worth knowing. Upstream publishes several CUDA
toolkits per build, and Rorbu takes the oldest one on offer - a newer toolkit against an
older driver fails at load with an error nobody can act on. And on Windows the CUDA
binaries do not contain the CUDA runtime libraries they link against; those ship as a
separate `cudart-` archive, so an install fetches both. Every archive is checked against
the checksum GitHub published for it before anything is unpacked, and zip entries are
screened for symlinks and for paths that climb out of the target folder.

## Small machines

Rorbu sizes its advice to the machine it is on. On 8 GB of unified memory the budget is
about 5.8 GB, so the Models tab leads with 3B-4B builds and marks anything larger
honestly, as "Tight - 7 layers run on the CPU" or "Won't fit - needs 11 GB". The design
agent also switches to a simpler output contract below roughly 8B, because small models
cannot reliably hold a whole HTML document inside a JSON string; it asks for fenced
blocks instead, and the parser accepts either.

## How inference works

Rorbu drives [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` as a
child process and talks to it over the OpenAI-compatible API. Settings → Compute
installs the right build for your backend, or you can point Rorbu at a `llama-server`
binary you already have; the runtime you pick there is the one that runs. An install
takes the newest release that actually has your backend - upstream uploads builds one at
a time - and an update is unpacked beside the old runtime and swapped in, so a loaded
model never has its files rewritten underneath it. A model switch waits for an answer
in progress rather than cutting it off.

Short structured calls - the agent's triage and replanning, a design plan, a chat title -
ask reasoning models not to think first, where the backend has a way to say so; a reply
cut off mid-thought is read as thinking, not as an answer. The context meter is the
usage each response reports.

If you already run **Ollama** or **LM Studio**, Rorbu finds them on their default
ports and offers their models in the model picker, useful before your first download
finishes.

## The local server

Settings → Local server exposes the loaded model at `http://127.0.0.1:1234`:

```bash
curl http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"hello"}]}'
```

`/v1/models`, `/v1/chat/completions` (streaming and not, with tool calls) and `/health`
are implemented. An optional bearer token and CORS are in the same panel.

## Companion app (preview)

A phone app can pair with Rorbu and use it remotely: chats that are answered by the
model on the desktop, uploads, model switching, and approving the code agent's
commands. The desktop side is the companion API in `src/main/companion/`; its contract
(routes, events, errors) is `packages/core/src/shared/companion.ts`, shared with the mobile app.

How it is kept safe:

- **Off by default.** Nothing listens until you turn it on (`companion.enabled`,
  port `47321` unless you pick another).
- **Local network only.** Connections are accepted from private, link-local and
  CGNAT/Tailscale addresses (`100.64.0.0/10`) and from this machine. Any other peer is
  cut off before the TLS handshake.
- **TLS with a pinned certificate.** Rorbu makes a self-signed EC P-256 certificate
  once (key stored with mode 0600 in the app-data folder). The pairing QR code carries
  its SHA-256 fingerprint; the phone talks only to that certificate, so there is no CA
  to trust and nobody in between can read along.
- **One token per device, revocable.** The QR code holds a one-time code that is valid
  for five minutes. The phone trades it for a 256-bit device token; the desktop keeps
  only its SHA-256 hash. Removing a device in the settings ends its access and its
  event stream at once. Failed pairing attempts and bad tokens are throttled per
  address, with a growing wait, and every device has a request rate limit.
- **Discovery** is mDNS (`_rorbu._tcp`), and only while the companion is on. The TXT
  record holds the first 16 hex characters of the fingerprint and the API version,
  nothing secret.

Answers are generated on the desktop and appear in the desktop window as well; a phone
that loses Wi-Fi resumes its event stream with `Last-Event-ID` and misses nothing.

**Away from home:** the companion API is deliberately not reachable from the internet.
Use a VPN that puts the phone on your network instead, such as
[Tailscale](https://tailscale.com) or WireGuard - Tailscale addresses are accepted
and offered in the QR code.

## What the code agent may do

Agent permissions are explicit and default to asking:

| Action | Default |
| --- | --- |
| Read files | allowed, inside the open project |
| Search the project index | allowed, when one has been built |
| Write files | staged as a diff you accept or reject |
| Run commands | you approve each one, unless it is on your allow list. A command that would run changes you have not accepted yet always asks |
| Network access for commands | off, enforced by the system sandbox on macOS |
| Leave the project directory | off |

A built-in deny list blocks the machine-wreckers - recursive deletes of `/`, `/*`, `~` and
`$HOME` (`rm`, `find -delete`, and on Windows `rd /s`, `del /s` and `Remove-Item -Recurse`
on a drive root or the user profile), raw disk writes, `format`, `diskpart`, fork bombs,
a download piped into a shell or interpreter or saved and run straight after, and force
pushes in `-f`, `-fu`, `--force` and `+refspec` form (`--force-with-lease` and
`--force-if-includes` stay allowed) - regardless of settings. Commands are read as the
shell reads them: quotes and escapes are taken off, `sudo`, `env` and friends are looked
past, and commands hidden inside `sh -c`, `cmd /c`, `find -exec` or `xargs` are checked
too. Your own deny list matches whole words, so `sudo` blocks `sudo …` but not
`grep sudoers`.

The allow list starts out with commands that only look: `git status`, `git diff`, `ls`, `rg`
and `grep`. What runs the project's own code, such as `npm test`, is yours to add. An entry
clears only the one command it names, by that name and not by a path. Anything chained behind it,
a redirect, or a flag that makes it run another program or write a file - `rg --pre`,
`git diff --output`, `find -exec` - asks first.

Two rules cut across the table. A command that reaches into a secrets path asks first,
whatever the allow list says and even under "run commands: always" - `grep` and `rg` are
on the default allow list, and without this they read `~/.ssh/id_rsa` with no prompt at all.
That covers the ways in that name no file: a glob the shell could expand to one (`.e*`,
`*.pem`), and a search that reads the whole tree (`grep -r`, `rg`, `find -exec`) when the
tree holds a `.env` or a key - the prompt says which. And with "stay inside the project"
on, a command that names a path outside it asks too, not just the file tools: every
argument is resolved, so `src/../../etc` counts as outside, and so does anything behind a
symlink that points out of the project.

Network access off means something on macOS: commands run under the system sandbox with
every outbound connection refused except to localhost, so a test suite can still talk to
the server it started. Windows and Linux have no sandbox an app can rely on, so there the
proxies point at a dead port and npm, yarn, pip, uv, cargo and go are told to stay offline -
a tool that ignores both can still connect, and the run log says so.

A command runs as its own process group with no stdin. When it times out or you cancel,
the whole group is stopped, not just the shell - a dev server started by `npm run dev`
used to keep its port long after the agent was told the command was over - and whatever
it left running in the background ends with it.

The agent reads each message before it decides what to do with it. "Where are sessions
validated?" is answered with the read-only tools and nothing else - it can grep, read and
search the index, and it cannot write a file or run a command on a turn that was only ever
going to be an answer. "Add rate limiting" gets a plan. The plan is as long as the work is:
a one-line change is one step, not the three that the old planner's floor guaranteed.

When a step ends on a command that failed, the agent rewrites what is left of the plan
around the failure instead of building on it - the repair first, then whatever of the
original plan still stands. Twice per message; a third time is a loop, not a reaction.

Two things keep runs from dying on the environment rather than the task:

- **Toolchain preflight.** Before planning, the agent checks which of the commands your
  project implies actually exist - `lake` for a lakefile, `cargo` for a Cargo.toml,
  `python3 -m pytest` for a Python tree - and tells the planner what is missing so it
  plans around it instead of failing on step one.
- **A real PATH.** An app launched from Finder inherits launchd's environment, which on
  macOS means no Homebrew, no `~/.local/bin`, no pyenv or elan. Rorbu asks your login
  shell for its PATH at startup so spawned commands see what a terminal sees.

If the runtime rejects a model's native tool-call format - small models and community
requants both trip llama.cpp's generated tool parser - the agent switches that model to
a plain-JSON tool protocol and carries on rather than ending the run. In that mode the reply
*is* the call, so it goes out with a schema pinning the envelope; the planner does the same
for its step list, where a reply that will not parse costs the run its whole shape. The
protocol lives in the system prompt, so a later session with the same model is told it too.

A session is one conversation for as long as you keep typing, so it is kept inside the
context window: old tool output goes first, then the file bodies old writes carried, then
whole turns, oldest first, never one half of a tool call. A message typed while the agent
works is handed to it between exchanges, and one typed too late for the turn gets a turn
of its own. Several changes to one file are one diff to review.

Backends disagree about how to ask for this. llama.cpp and hosted endpoints take OpenAI's
`response_format`; Ollama has its own `format` field; older builds take neither. Rorbu sends
the right dialect for the provider it is talking to, and a backend that refuses is remembered
for the session and retried without - one failed request, not one per call.

## Where things live

| What | Where |
| --- | --- |
| Models and runtimes | `~/.rorbu/models`, `~/.rorbu/runtimes` |
| Search indexes, run history | the OS app-data folder for Rorbu |
| Chats, designs, settings | the OS app-data folder for Rorbu |
| Unfinished downloads | `downloads.json` beside them, so a resume survives a restart |
| Companion certificate and paired devices | `companion/` in the app-data folder |

Both model paths are changeable in Settings → Storage.

## Layout

```
packages/core/   the shared core: plain TypeScript that the desktop and the phone app
                 both compile, with no Node, Electron or React Native imports (ESLint
                 holds it to that); see packages/core/README.md
  src/shared/    types, IPC channels, the companion contract, formatting and the
                 external-link rule (imported everywhere as @shared/*)
  src/…          OpenAI client and context arithmetic, fit estimation, the curated
                 catalogue and shard rules, chunking, the diff engine, design-reply
                 parsing (imported as @core/*)
  src/ports.ts   what the core needs from a platform: storage, file system,
                 inference, HTTP, platform services
src/
  main/          Electron main process
    engine/      llama.cpp runtime + process management, model lifecycle
                 zipGuard.ts is dependency-free so it can be tested
    catalog/     Hugging Face browsing and resumable downloads
    rag/         project search: embedding and the vector index
    models/      GGUF header reader, installed-model registry
    agent/       code agent: planner, tools, permissions, run history
                 and the git front end behind the commit panel
    design/      design agent and its version history
    server/      the OpenAI-compatible local server; hostGuard.ts holds its checks
    companion/   the companion API for the phone app (contract in @shared/companion)
    chat/        conversations, attachments, streaming
    ports.ts     the desktop's implementations of the core's ports
    updater.ts   update checks, inert without a publish target
  preload/       the contextBridge API
  renderer/      React UI
apps/mobile/     the phone app (Expo), with its own package.json, README and tests
scripts/         self-test, end-to-end hook, packaged-app smoke test, live asset check,
                 licence notices
.github/         CI (every platform), nightly checks, the release workflow, Dependabot
```

## More

- [CHANGELOG.md](CHANGELOG.md) - what changed, per version
- [PRIVACY.md](PRIVACY.md) - what Rorbu keeps, and the few things that reach the network
- [SECURITY.md](SECURITY.md) - how to report a vulnerability
- [CONTRIBUTING.md](CONTRIBUTING.md) - setting up, testing and what a change should come with
- `THIRD_PARTY_NOTICES.txt` in the app's resources folder - the licences of everything
  Rorbu ships
