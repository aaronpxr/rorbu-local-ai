# Privacy

Rorbu runs language models on your own computer. Your conversations, your code and your
designs are processed there and stored there. Rorbu has no account, no server of its
own, no analytics and no telemetry: there is no code in it that reports anything about
you or your use of it to anyone.

This page lists everything Rorbu stores and every way it reaches the network, so you can
check that claim instead of trusting it. It describes the desktop app as of version 0.9.7.

## What Rorbu stores, and where

Everything stays on your computer.

| What | Where |
| --- | --- |
| Chats, attachments, designs, settings, agent run history, project search indexes | the operating system's app-data folder for Rorbu (macOS `~/Library/Application Support/Rorbu`, Windows `%APPDATA%\Rorbu`, Linux `~/.config/Rorbu`) |
| Downloaded models and llama.cpp runtimes | `~/.rorbu/models` and `~/.rorbu/runtimes`, changeable in Settings → Storage |
| A Hugging Face access token, if you enter one | in the settings file above, in plain text |
| Log files: what Rorbu and llama-server print while they run — errors, model loads, timings | the operating system's logs folder for Rorbu (macOS `~/Library/Logs/Rorbu`, Windows `%APPDATA%\Rorbu\logs`, Linux `~/.config/Rorbu/logs`), opened by Help → Open Logs Folder. Each log is cut at 5 MB and the three before it are kept |
| Crash reports, if Rorbu crashes: a snapshot of the crashed process's memory, which can hold whatever it had open | the `Crashpad` folder in the app-data folder above. They are never uploaded |
| For the companion app, once you turn it on: this computer's certificate and its private key, and for each paired phone its name, platform, when it was paired and last seen, the address it last connected from, and a hash of its key | the `companion` folder in the app-data folder above |

Uninstalling Rorbu does not delete these folders; remove them yourself if you want
everything gone. Models are often tens of gigabytes.

## When Rorbu uses the network

| What | Talks to | When | Offline mode |
| --- | --- | --- | --- |
| Model catalogue and search | `huggingface.co` | when you browse or search models | off |
| Model downloads | `huggingface.co` and its file storage | when you download a model | off |
| Runtime installer | `api.github.com`, `github.com` (llama.cpp releases) | when you install or update a runtime | off |
| Spellchecker dictionaries | Google's servers | Windows and Linux, the first time a language is needed | off — see below |
| Update check | `github.com` | not at all in this version: no update feed is configured | — |

Requests to Hugging Face carry your access token only if you entered one. Nothing in any
of these requests contains your chats, files or prompts.

**Spellchecker.** Electron, the framework Rorbu is built on, downloads spellchecking
dictionaries on Windows and Linux. That request does not carry any of your text. With
offline mode on, Rorbu switches the spellchecker off there, so nothing is fetched. macOS
uses the system's own spellchecker, so Rorbu fetches no dictionaries there.

## What stays on your machine but listens or connects locally

- **Other local model servers.** On start, Rorbu checks whether Ollama, LM Studio or a
  llama.cpp server is running on this computer (`127.0.0.1`, ports 11434, 1234, 8080), so
  their models show up in the model picker. Nothing leaves the machine.
- **The local server** (Settings → Local server) is off by default. When on, it serves
  the loaded model on `127.0.0.1` to other programs on your computer. With its host set to
  `0.0.0.0` it is reachable from your local network, over plain HTTP; set an API key if you
  do that.
- **llama-server**, the inference engine, runs as a separate process bound to this
  computer only.
- **The companion app** (Settings → Companion app) is off by default. When on, Rorbu
  listens on port 47321 for the Rorbu app on your phone and answers only addresses on
  your local network or Tailscale; any other connection is cut off before it is set up.
  Everything between phone and computer is encrypted, and a phone gets in only with a
  pairing code shown on this computer. While it is on, Rorbu also announces itself on
  the local network (mDNS/Bonjour) as "Rorbu (*your computer's name*)", which any device
  on that network can see. The [README](README.md#companion-app-preview) has the details.

## The code agent

The code agent runs commands in projects you open, and those commands are yours: a
`npm install` or `git push` it runs reaches the network like any other. With "network
access for commands" off (the default), commands on macOS run in a system sandbox that
refuses outbound connections except to this computer; on Windows and Linux Rorbu points
proxies at a dead port and tells common package managers to stay offline, which a
program that ignores both can still bypass. Everything it runs is shown to you first.

## Links

Links in chats and in the app open in your web browser, never inside Rorbu.

## Questions

Open an issue at <https://github.com/aaronpxr/rorbu-local-ai/issues>, or, for anything you would
rather not post publicly, see [SECURITY.md](SECURITY.md).
