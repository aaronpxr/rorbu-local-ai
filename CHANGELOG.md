# Changelog

What changed for people who use Rorbu, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). The release workflow refuses a tag whose
version has no section here, and uses the section as the release notes.

## [0.9.7] – 2026-12-24

This is a security update. Please install it if you use the code agent or open
projects and files that other people made.

### Security

- The code agent asks before it runs a command that would execute changes you have not
  accepted yet, also when the command is on your allow list.
- The allow list starts out with commands that only look at files. If you never changed the
  list, `npm test`, `npm run` and `npx tsc` are gone from it; *Always allow* puts them back.
- The copy of your project that the agent tries things out in can no longer reach back into the
  project through linked folders, neither when it writes nor when it is cleaned up.
- Opening a project no longer starts programs named in that project's own git settings.
- HTML in a model's answer is shown as text, and the window never leaves Rorbu's own page.
- The local server follows a change of address, port or key right away. It stops if the new
  settings would open it to the network without a key.
- The tools that build the installers are up to date and have no known vulnerabilities.

### Fixed

- A runtime that crashes while a model loads is reported right away. Rorbu used to wait
  for up to ten minutes, and nothing else could load in that time.
- *Try again* on a failed download works and carries on where it stopped.
- Qwen3 Coder 30B can be downloaded again; the list pointed to a repository that is gone.
- Qwen2.5 Coder 3B is listed with its real licence, which allows research use only.
- Settings say correctly that crash reports stay on your machine and are never sent.

### Installing

The builds are **not signed**, so macOS and Windows warn before the first start:

- **macOS:** `arm64.dmg` for Apple Silicon, `x64.dmg` for Intel. Drag Rorbu to
  Applications and open it once; macOS refuses. Then choose *Open Anyway* under System
  Settings → Privacy & Security.
- **Windows:** `x64-setup.exe` for most PCs, `arm64-setup.exe` for Windows on ARM;
  `portable.exe` runs without installing. If SmartScreen steps in, choose *More info* →
  *Run anyway*.
- **Linux:** prefer the `.deb` or `.rpm`; the `.AppImage` runs without installing.

`SHA256SUMS` lists the checksum of every file, and
`gh attestation verify <file> --repo aaronpxr/rorbu-local-ai` shows that this repository's release
workflow built it. Rorbu does not update itself yet; new versions appear on the releases
page. Models and the llama.cpp runtime are not included: the setup downloads what you pick.

## [0.9.6] – 2026-12-16

### Fixed

- Intel Macs can install a llama.cpp runtime again. llama.cpp stopped building for them on
  2026-12-11, and Rorbu found nothing to install. It now takes the last build made for Intel
  Macs, b13171. They stay on that build, so models that need a newer llama.cpp will not run
  there. Nothing changes on other machines.

### Installing

The builds are **not signed**, so macOS and Windows warn before the first start:

- **macOS:** `arm64.dmg` for Apple Silicon, `x64.dmg` for Intel. Drag Rorbu to
  Applications and open it once; macOS refuses. Then choose *Open Anyway* under System
  Settings → Privacy & Security.
- **Windows:** `x64-setup.exe` for most PCs, `arm64-setup.exe` for Windows on ARM;
  `portable.exe` runs without installing. If SmartScreen steps in, choose *More info* →
  *Run anyway*.
- **Linux:** prefer the `.deb` or `.rpm`; the `.AppImage` runs without installing.

`SHA256SUMS` lists the checksum of every file, and
`gh attestation verify <file> --repo aaronpxr/rorbu-local-ai` shows that this repository's release
workflow built it. Rorbu does not update itself yet; new versions appear on the releases
page. Models and the llama.cpp runtime are not included: the setup downloads what you pick.

## [0.9.5] – 2026-12-15

### Fixed

- The status bar no longer says "CPU only" while the model runs on the GPU. Current
  llama.cpp builds keep the line Rorbu looked for out of their log; without it, Rorbu now
  asks the runtime which GPUs it sees. The model itself was never slower.

### Installing

The builds are **not signed**, so macOS and Windows warn before the first start:

- **macOS:** `arm64.dmg` for Apple Silicon, `x64.dmg` for Intel. Drag Rorbu to
  Applications and open it once; macOS refuses. Then choose *Open Anyway* under System
  Settings → Privacy & Security.
- **Windows:** `x64-setup.exe` for most PCs, `arm64-setup.exe` for Windows on ARM;
  `portable.exe` runs without installing. If SmartScreen steps in, choose *More info* →
  *Run anyway*.
- **Linux:** prefer the `.deb` or `.rpm`; the `.AppImage` runs without installing.

`SHA256SUMS` lists the checksum of every file, and
`gh attestation verify <file> --repo aaronpxr/rorbu` shows that this repository's release
workflow built it. Rorbu does not update itself yet; new versions appear on the releases
page. Models and the llama.cpp runtime are not included: the setup downloads what you pick.

## [0.9.4] – 2026-12-15

Models start again with a current llama.cpp runtime. Anyone on 0.9.3 should update: install
this version over the old one; chats, settings, models and runtimes stay.

### Fixed

- No model started with a current llama.cpp build; the error was `error while handling
  argument "--flash-attn": expected value for argument`. llama.cpp now calls itself
  `1.1.1-dev (build 13327)` instead of `13327`, and Rorbu took that for build 1.
- Turning off "Memory-map the weights" or turning on "Lock weights in RAM" no longer keeps
  a model from starting: llama.cpp replaced both switches with `--load-mode`.

### For contributors

- The nightly job now also checks that the runtime it installs accepts the arguments Rorbu
  starts it with.

### Installing

The builds are **not signed**, so macOS and Windows warn before the first start:

- **macOS:** `arm64.dmg` for Apple Silicon, `x64.dmg` for Intel. Drag Rorbu to
  Applications and open it once; macOS refuses. Then choose *Open Anyway* under System
  Settings → Privacy & Security.
- **Windows:** `x64-setup.exe` for most PCs, `arm64-setup.exe` for Windows on ARM;
  `portable.exe` runs without installing. If SmartScreen steps in, choose *More info* →
  *Run anyway*.
- **Linux:** prefer the `.deb` or `.rpm`; the `.AppImage` runs without installing.

`SHA256SUMS` lists the checksum of every file, and
`gh attestation verify <file> --repo aaronpxr/rorbu` shows that this repository's release
workflow built it. Rorbu does not update itself yet; new versions appear on the releases
page. Models and the llama.cpp runtime are not included: the setup downloads what you pick.

## [0.9.3] – 2026-12-15

The first public release. It came out of a review of the whole code base in October 2026;
the IDs in brackets name the findings of that review, and "no longer" compares with the
builds before it, which were never published.

### Installing

The builds are **not signed**, so macOS and Windows warn before the first start:

- **macOS:** `arm64.dmg` for Apple Silicon, `x64.dmg` for Intel. Drag Rorbu to
  Applications and open it once; macOS refuses. Then choose *Open Anyway* under System
  Settings → Privacy & Security.
- **Windows:** `x64-setup.exe` for most PCs, `arm64-setup.exe` for Windows on ARM;
  `portable.exe` runs without installing. If SmartScreen steps in, choose *More info* →
  *Run anyway*.
- **Linux:** prefer the `.deb` or `.rpm`; the `.AppImage` runs without installing.

`SHA256SUMS` lists the checksum of every file, and
`gh attestation verify <file> --repo aaronpxr/rorbu` shows that this repository's release
workflow built it. Rorbu does not update itself yet; new versions appear on the releases
page. Models and the llama.cpp runtime are not included: the setup downloads what you pick.

### Security

- The code agent's allow list no longer lets a listed program run anything it is told
  to: `rg --pre`, `rg --hostname-bin`, `git diff --output` and friends ask first (A4).
- Commands are read the way the shell reads them — quotes, escapes, `sudo`/`env`, and
  commands inside `sh -c`, `cmd /c`, `find -exec` and `xargs` — before any rule applies.
  Recursive deletes, disk wipes and download-then-run are blocked on Windows too, and
  the deny list matches whole words (A5, A6, H2–H4, M2).
- More credential files count as secrets: `.git-credentials`, shell histories, `.kube`,
  Docker config, `*.tfvars` and others (M1).
- The packaged app can no longer be run as plain Node, take `NODE_OPTIONS` or `--inspect`,
  load code from outside its signed archive, or accept a remote debugger (R2).
- Dependencies brought up to date, Electron 44.12.2 among them (R1).
- macOS: the app asks the system for nothing beyond what Electron needs; the entitlements
  that let other processes inject libraries are gone (L15).
- A link inside a project that points out of it no longer opens what is behind it in the
  file preview; the project views resolve links the way the code agent already did (L3).
- The design preview's own network block also leads a page that opens with unusual comments
  such as `<!-->`. Until now only the app window's policy stopped such a page. Many
  comments in a row no longer freeze the app.

### Fixed

- Skipping the setup no longer starts a multi-gigabyte download (U1).
- The allow list, deny list and stop strings can be typed into again (U2); dialogs no
  longer steal focus while you type (U3); Esc stops a reply only in the chat (U5).
- Number fields keep only whole numbers in range (M7).
- A second reply in the same chat replaces the first cleanly, and a stopped reply no
  longer leaves two user messages in a row (C1, C2).
- A full disk no longer freezes the app or keeps it from quitting, and downloads stop
  with an error instead of hanging (P1, P2).
- Opening Rorbu again after closing its window brings a window back (P6).
- PDFs are read up to 50 MB and 300 pages (M4).
- A tool error no longer ends the agent's run; the model sees it and corrects course (A1).
- A project index built twice in quick succession, with nothing changed in between, no
  longer reads as missing afterwards. Where file times are coarse, the second build looked
  just like the first, so Rorbu kept the first, whose files the second had already deleted.

### Changed

- The app is 45–75 MB smaller, depending on the platform: the PDF reader's rendering parts and
  native canvas library are no longer shipped; text extraction is unchanged (R9).
- New application ID `io.github.aaronpxr.rorbu` (R18).
- Windows: one installer and one portable exe per architecture, with names that say which
  is which; portable builds for ARM too. The desktop shortcut is created on install only,
  not again on every update (R7, P18).
- Linux: the AppImage keeps Chromium's sandbox wherever the system allows it (7.3).

### For contributors

- CI tests on macOS, Windows and Linux, including Windows and Linux on ARM, and starts
  the packaged app on each (R3). Node 24 (R6). A nightly job checks llama.cpp's live
  release assets and installs a real runtime on every platform (R5).
- Tags `v*` build, sign (when the secrets are there) and draft a release (R4).
