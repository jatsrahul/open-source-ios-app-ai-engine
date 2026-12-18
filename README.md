# AI Engine (Open Source App Store)

One on-device AI for every app in the [Open Source App Store](https://jatsrahul.github.io/open-source-app-store/)
(Gym, Fuel and the rest), installed once per iPhone and shared by all of them. No server, no account,
no API key: messages and data never leave the phone.

This repository holds three things:

| Folder | What it is |
|---|---|
| `plugin/` | `@oss/ai`, the Capacitor 8 iOS plugin every store app embeds (`OssAI` in JS). |
| `app/` | **AI Engine**, the small app that installs, updates and switches the shared model. |
| `training/` + `.github/workflows/train-model.yml` | How the Standard model is made: data from the apps' tool lists, LoRA fine-tune on CPU, GGUF, evaluation, release. |
| `models/models.json` | The list of models AI Engine offers (read from this repo's `main` branch). |

## How it works

**Which AI answers** (in this order, see `AI_CONTRACT.md` §1 of the store):

1. **Apple Intelligence** (iOS 26+, switched on, model ready): 0 MB, nothing to download.
2. **The Standard model**: FunctionGemma 270M fine-tuned for the store apps, about 250 MB (Q4_K_M GGUF),
   run in-process with [llama.cpp](https://github.com/ggml-org/llama.cpp). Works offline on any iPhone.
3. **None**: the app's AI screens show "Get AI Engine".

In AI Engine the user can pick *Automatic*, *Apple Intelligence only* or *Downloaded model only*.
A larger opt-in model (Gemma 4 E2B, ~2.6 GB, Apache-2.0) is listed as "coming later".

**One copy per phone.** The model lives in one shared folder:

1. the App Group `group.io.github.jatsrahul.oss.ai`, if the signing kept it; otherwise
2. inside LiveContainer, `<LiveContainer>/Data/AppGroup/group.io.github.jatsrahul.oss.ai` (LiveContainer
   guest apps can read each other's data); otherwise
3. the app's own Application Support (works, but not shared: `status().shared` is `false`).

```
oss-ai/models/<file>.gguf     the model(s)
oss-ai/models/installed.json  what AI Engine downloaded (id, name, sha256, size)
oss-ai/active.json            the model every app uses
oss-ai/prefs.json             { "mode": "auto" | "apple" | "gguf", "autoUpdate": true|false }
```

Only AI Engine writes there (its Info.plist has `OSSAIManager = true`; the plugin refuses
download/activate/remove/setPrefs anywhere else). Apps only read.

**The protocol.** Every app builds its system text with the shared `oss-ai-core.js`
(`buildSystemPrompt`: today's date, the app's tools, remembered foods, the current screen) and the
model answers with one JSON object: `{"reply":"…","actions":[{"name":"…","args":{…}}]}`. The app
validates every action, shows a confirm card (Apply / Edit / Cancel) and keeps an Undo. The model
never changes anything by itself.

**Safe updates.** When `models.json` recommends a new model, AI Engine shows "We are moving to …":
download → SHA-256 check → self-test on 3 phrases (must be valid JSON) → switch → delete the old
file. Any failure keeps the old model. With *Update AI automatically on Wi-Fi* on, this happens by
itself when AI Engine is opened on Wi-Fi. Model ids are never reused: a new model gets a new id.

## The plugin (`plugin/`)

`OssAI` methods (AI_CONTRACT §3): `status`, `generate`, `ocr` (Apple Vision, any iPhone),
`openEngine`, and for AI Engine only `listInstalled`, `download` (+ `downloadProgress` events),
`cancelDownload`, `activate`, `remove`, `getPrefs`, `setPrefs`, `deviceInfo`.
Two optional `generate` arguments exist for AI Engine's self-test only: `modelId` (run an installed
model that is not active yet) and `engine` (`apple` | `gguf`). Other apps can't use them.

Swift sources (`plugin/ios/Sources/OssAIPlugin/`):

| File | Job |
|---|---|
| `OssAIPlugin.swift` | Capacitor bridge (`CAPPlugin, CAPBridgedPlugin`), engine choice. |
| `AppleEngine.swift` | Foundation Models: availability → `appleState`, `LanguageModelSession.respond`. |
| `LlamaEngine.swift` | llama.cpp: load, context (2048), Gemma turn format, greedy/low-temperature sampling, stop at end-of-turn or when the JSON object closes; off the main thread; unloads in the background. |
| `SharedStore.swift` | Shared folder resolution and the JSON files. |
| `ModelDownloader.swift` | URLSession download with progress, SHA-256 (CryptoKit), atomic move, cancel. |
| `DeviceInfo.swift`, `TextReader.swift` | RAM / disk / iOS / model id; Vision OCR. |

**Using it in an app** (Gym, Fuel): copy `plugin/` to `oss/ai-plugin/`, add
`"@oss/ai": "file:../oss/ai-plugin"` (path from the app's package.json), and in `oss/build-ipa.sh`
run `bash oss/ai-plugin/scripts/fetch-llama.sh` before `npx cap sync ios`.

- **iOS 16.4 or later.** The official llama.cpp xcframework is built for iOS 16.4 and binds an
  Accelerate symbol that only exists from 16.4 (`cblas_sgemm$NEWLAPACK$ILP64`), so an app that
  embeds it cannot launch on older iOS. The podspec says 16.4; set `platform :ios, '16.4'` in the
  Podfile and `IPHONEOS_DEPLOYMENT_TARGET = 16.4`.
- FoundationModels is weak-linked, so the same build runs on iOS 16.4 – 18 (no Apple Intelligence there).
- llama.cpp is pinned: `plugin/scripts/fetch-llama.sh` downloads `llama-b13435-xcframework.zip` from
  the llama.cpp release and checks its SHA-256. `LlamaEngine.swift` follows that tag's C API
  (`llama_batch_ext` + `llama_process`). Change the tag only together with the Swift and the checks.

## The AI Engine app (`app/`)

Vite + vanilla JS, Capacitor 8, CocoaPods. Bundle `io.github.jatsrahul.oss.aiengine`, display name
"AI Engine", URL scheme `ossaiengine://` (apps open it with `OssAI.openEngine()`).
Screens: **Status** (which AI the apps use and why, Apple Intelligence explained in plain words,
sharing, device), **Models** (Standard / Large with size, RAM and licence; install, use, remove;
progress; free-space check; migration card), **Settings** (mode, auto-update on Wi-Fi, how it works).
`app/src/engine.js` holds the logic (catalog, self-test, install/migrate), `app/src/lib/oss-ai-core.js`
is an unchanged copy of the store's shared core.

```bash
cd app && npm ci && npm test && npx vite build     # web build + unit tests (Linux or macOS)
bash oss/build-ipa.sh                              # unsigned .ipa, macOS + Xcode only
```

`oss/build-ipa.sh` and `oss/app.json` follow the store hub's contract: the hub's *Build and publish
app* workflow runs the script on macOS and gets `IPA`, `VERSION` and `SLUG` from `$GITHUB_ENV`.

## Training the Standard model

Run **Actions → Train model → Run workflow** (manual only; nothing runs on push). Inputs: `model_id`
(default `functiongemma-oss-v1`; must be new), messages per app (4000), training minutes (85).
It runs on the free `ubuntu-latest` runner, CPU only, with no tokens or secrets:

1. **Data** (`training/gen_data.py`): downloads `oss/tools.json` from the public Fuel and Gym repos and
   generates a few thousand messages per app — English and light Hinglish, relative dates
   (today / yesterday / last Monday / from tomorrow) resolved against a random "today", numbers in
   words and digits, typos, several actions in one message, questions that need no action, Fuel's
   remembered-foods line and Gym's screen line. The system text is exactly `buildSystemPrompt()`
   (ported in `training/oss_prompt.py`; `tests/test_prompt_parity.py` compares it with the JS byte
   for byte). 10% is held out for evaluation as single messages, exactly as the phone asks. The
   training messages are grouped six to a "session" under one system text (same day, memory and
   screen), so the ~600-token system text is read once per six answers: about 3x more training per
   CPU minute. The first message of every session is the phone's exact single-turn layout.
2. **Fine-tune** (`training/train.py`): LoRA (r 16) on `unsloth/functiongemma-270m-it` (ungated mirror),
   Gemma turn format, loss on the answers only, up to 2 passes, time-boxed (it measures its speed and
   plans the learning-rate schedule to end inside the budget), then merged.
3. **GGUF**: `convert_hf_to_gguf.py` (f16) and `llama-quantize` Q4_K_M, both from llama.cpp `b13435`
   (same tag as the phone), built with cmake on the runner.
4. **Smoke test and evaluation** (`training/eval.py`): the quantised file answers 3 messages, then up to
   300 held-out examples with `llama-simple` (greedy). It must reach **≥ 97% valid JSON** and
   **≥ 85% exactly right actions** (names + arguments), or the run fails and nothing is published.
   If it fails, run the workflow again with more training minutes (up to about 250: the job is
   allowed 300 minutes in all). See the calibration numbers in `CHECKS.md`.
5. **Publish**: release `model-<id>` in this repo with the `.gguf` and the evaluation report, then
   `models/models.json` gets the URL, size and SHA-256 and becomes `recommended` (committed with the
   run's own token). AI Engine offers the update from then on.

Local runs: `python3 training/gen_data.py --tools Fuel=training/fixtures/fuel.tools.json --tools Gym=training/fixtures/gym.tools.json --out data`
and `python3 -m unittest discover -s training/tests`.

## Privacy

AI Engine and the plugin make two kinds of network requests, both to GitHub: `models.json` and the
model file. Nothing about the user, their messages or their data is sent anywhere. The model runs on
the phone and keeps no memory between messages.

## Licences

The code in this repository is MIT (see `LICENSE`). The Standard model is a fine-tune of Google's
FunctionGemma and is distributed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
llama.cpp is MIT. The optional Large tier (Gemma 4 E2B) is Apache-2.0.

Checks run before publishing this code are listed in `CHECKS.md`.
