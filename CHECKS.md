# Checks

Everything Linux can check was run **before publishing, never on GitHub Actions**: on the personal
Cloudflare code runner (fresh Debian 12 container per run, 1/2 vCPU, 4 GiB RAM, Python 3.12,
Node 22). Each check is a script in `checks/`; the runner got this repository as a tarball and ran
`bash checks/<name>.sh`. Results below are from the final runs on 18 Dec 2026, after the last code
change to each area.

| # | Check | Script | Result |
|---|---|---|---|
| 1 | ShellCheck 0.10.0 on every shell script; actionlint 1.7.12 (with ShellCheck on each `run:` block) on the workflow | `checks/lint.sh` | **pass** |
| 2 | Python: prompt parity with the JS core, data generator, session encoding, scoring, models.json update; full-size data run | `checks/py.sh` | **pass** (11/11 tests) |
| 3 | Swift: pinned xcframework download + checksum, llama.h symbol lookup, `swiftc -parse`, `swiftc -typecheck` | `checks/swift.sh` | **pass** |
| 4 | JS: `npm ci`, vitest, vite build, `cap sync ios`, plugin wiring | `checks/js.sh` | **pass** (18/18 tests) |
| 5 | Training smoke: real base model, LoRA steps, merge, `convert_hf_to_gguf.py` f16 | `checks/train-smoke.sh` | **pass** |
| 6 | GGUF smoke: f16 → `llama-quantize` Q4_K_M, `eval.py` smoke + evaluation plumbing | `checks/gguf-smoke.sh` | **pass** |

Not checkable on Linux (needs macOS + Xcode, i.e. the hub's build): `pod install`, compiling the
Swift against the real iOS SDK (Capacitor, UIKit, FoundationModels, Vision, CryptoKit), linking the
xcframework, and the `.ipa`. See "What is not proven" at the end.

## 1. Lint

```
shellcheck 0.10.0 / actionlint 1.7.12
  ok  plugin/scripts/fetch-llama.sh
  ok  oss/build-ipa.sh
  ok  checks/gguf-smoke.sh, checks/js.sh, checks/lint.sh, checks/py.sh, checks/swift.sh, checks/train-smoke.sh
  ok  .github/workflows/train-model.yml
```
Earlier runs found and fixed: an `A && B || C` in the workflow (SC2015), a `for $(grep …)` loop
(SC2013), and a comment ShellCheck read as a directive.

## 2. Python (no torch)

- `tests/test_prompt_parity.py`: `oss_prompt.build_system_prompt` vs the JS `buildSystemPrompt` (run with
  node on `app/src/lib/oss-ai-core.js`) on 5 cases: the real Fuel and Gym tool lists, memory and screen
  lines, a leap day, and edge cases (numeric/boolean enums, `30.0` printed as `30`, missing
  description, truthy `required` values, unicode). **Byte-identical.** Also the port of
  `parseAnswer`/`extractJson`/`validateAction` on the core's own test cases.
- `tests/test_pipeline.py`: every generated answer validates against its app's tools and its system
  text equals `build_system_prompt(...)` exactly; 10% eval split per app; variety (no-action,
  multi-action, Hinglish, Fuel memory line, Gym screen line, every tool appears); relative dates
  resolve correctly (3000 random draws: yesterday/kal = −1, day before yesterday = −2, "last Monday"
  is a Monday 1–7 days back, "from tomorrow"/"kal se" = +1, nothing in the future for past days);
  scoring; models.json update.
- `tests/test_pipeline.py` also checks `train.encode`: turn 1 of a session is byte-for-byte the phone's
  layout, only the answers (+ `<end_of_turn>`) carry loss, and a session that is too long loses whole
  later turns, never half a turn; and that `eval.py --limit` takes the same share from every app.
- Full run on the fixture tool lists (copies of Fuel's and Gym's current `oss/tools.json`), defaults:
  4000 messages per app = 3600 for training in 600 sessions of 6 + 400 held out (single-turn, never
  identical to a training message on the same day). Every tool is generated; most common first
  actions: Fuel log_food 880, log_tracker 558, no action 346, start_tracker 251, edit_entry 218 …;
  Gym log_set 1110, no action 387, start_workout 318, add_exercise_to_workout 312, edit_set 280 ….
- The generator also refuses to write an example whose answer has a date that no words in the
  message gave (`check_dates`); this caught and fixed real template bugs.

## 3. Swift (Swift 6.2.3 for Linux)

- `plugin/scripts/fetch-llama.sh` downloaded `llama-b13435-xcframework.zip`, SHA-256
  `40214ecb637b019a29fb546d20417989f5a239b3fdfdb4c670238024acffdcd0` verified.
- All 38 llama.cpp names the Swift uses exist in that framework's `llama.h` (`llama_model_load_from_file`,
  `llama_init_from_model`, `llama_batch_ext_*`, `llama_process`, `LLAMA_PROCESS_TYPE_DECODE`,
  `llama_tokenize`, `llama_token_to_piece`, `llama_chat_apply_template`, `llama_vocab_is_eog`,
  `llama_memory_clear`, `llama_sampler_*`, …).
- `swiftc -parse`: all 7 plugin files and the app's `AppDelegate.swift`, `SceneDelegate.swift`: ok.
- `swiftc -typecheck` of `LlamaEngine.swift`, `SharedStore.swift`, `AppleEngine.swift`,
  `ModelDownloader.swift`, `DeviceInfo.swift`, `TextReader.swift` **against the real `llama.h`** (module
  map over the xcframework headers): **ok, no warnings**. So every llama.cpp call, struct field
  (`n_ctx`, `n_batch`, `n_ubatch`, `n_threads`, `no_perf`, `n_gpu_layers`) and pointer type is right
  for tag b13435.
- `swiftc -typecheck` of `OssAIPlugin.swift` together with the files above and
  `checks/CapacitorUIKitStubs.swift` (Capacitor 8.7.1 / UIKit signatures written from Capacitor's
  sources; `@objc` and `#selector` stripped because Linux has no Objective-C runtime): **ok**.
- Found and fixed on the way: Darwin-only `containerURL(forSecurityApplicationGroupIdentifier:)` and
  `waitsForConnectivity` now sit behind `#if canImport(Darwin)` (they still run on iOS).

## 4. JS (Node 22)

- `npm ci` from `app/package-lock.json` (Capacitor 8.7.1, @capacitor/app 8.1.2, @capacitor/network
  8.0.1, Vite 8.4.4, Vitest 5.1.2; `@oss/ai` linked from `../plugin`).
- Vitest: 18/18 — `src/engine.test.js` (catalog rules, migration plan incl. "a chosen Large tier is
  not pushed back", space/RAM checks, auto-update only on Wi-Fi, self-test pass/fail incl. stray
  objects, migrate order download → 3 tests on the new model → activate → delete old, old model kept on
  a failed test or download, plugin web fallback, models.json shape) and the shared core's own
  `oss-ai-core.test.js` on the copied core.
- `vite build`: ok (index 28.5 kB, 11 kB gzip).
- `npx cap sync ios` (pod install skipped off macOS): Podfile has `pod 'OssAi', :path => '../../../plugin'`;
  `packageClassList` = `AppPlugin, CAPNetworkPlugin, OssAIPlugin`; Info.plist has the `ossaiengine`
  URL scheme and `OSSAIManager`. The patched Podfile (iOS 16.4, post_install) survives `cap sync`.
- UI rendered in headless Chrome with a mocked plugin (status with a model, status with no AI,
  models with a pending migration, settings) and reviewed; wording fixes made.

## 5. Training smoke (real model, CPU)

```
torch 2.11.0+cpu | transformers 4.57.6 | peft 0.22.0        (llama.cpp b13435 convert requirements + training/requirements.txt)
gen_data: 20 messages per app from the fixture tool lists (sessions of 6)
LoRA r16 on unsloth/functiongemma-270m-it: 3,796,992 trainable / 271,895,168
1 step on one 6-message session (--threads 1 --grad-ckpt on this 4 GB box): loss 1.89, peak 2.65 GB; merge + save ok
convert_hf_to_gguf.py --outtype f16: "Model successfully exported", 542,847,392 bytes
GGUF: arch gemma3 | 236 tensors | bos 2 | eos 106 (<end_of_turn>) | chat template present
whole run: 246 s
```
An earlier version without `--grad-ckpt`'s chunked output-layer loss was killed for memory on this
4 GB box; the chunking (64 answer positions at a time, recomputed in backward) fixed it.

## 6. GGUF smoke

```
cmake targets in b13435: set(TARGET llama-simple), set(TARGET llama-quantize)   (what the workflow builds)
convert base model -> f16; llama-quantize Q4_K_M (release's prebuilt ubuntu-x64 binary, same tag):
  model size 511.46 MiB -> quant size 235.16 MiB; file 253,132,256 bytes   (the "~250 MB" Standard model)
eval.py --smoke and eval.py on 3 examples, through a llama-simple-compatible wrapper around the
prebuilt llama-completion (this runner has no C compiler): both run, parse, score and write the
report; the untrained base model fails them (0% valid answers), as it should.
```

## Calibration (informal, not a gate)

To see whether the default 85-minute budget is enough, the real pipeline (fixture tool lists,
`train.py` defaults) was run on this sandbox's own 2-core CPU, not on GitHub, and the merged fp32
model was scored greedily with Hugging Face `generate` on 80 held-out Fuel messages (Fuel is the
harder app: several foods per message, the memory line). The quantised GGUF was not scored here.

| Run | Messages trained | Time (2 cores) | Valid answers | Actions exactly right |
|---|---|---|---|---|
| single-turn examples (before the session packing and a data fix) | 804 | 52 min | 98.8% | 32.5% |
| sessions of 6 (what is committed) | 2,184 | 47.5 min | 97.5% | 48.8% |

Remaining misses were mostly a missing or extra optional argument (`variant`, `days`, a date for an
explicit "today"), the second action of a two-action message, and a few wrong tools. A 4-vCPU GitHub
runner should train roughly 3-4 times more messages in 85 minutes (about one pass over the 7,200),
which by this trend is still **likely below the 85% exact-actions gate**: the first run may stop at
"EVAL FAILED" and publish nothing. Running with `train_minutes` of about 200 (the job is allowed 300
minutes) gives two passes and is the better first run. Packing six messages per session made
training about 3.3x faster per message (1.25 s vs 4.1 s on this CPU).

## What is not proven here

- **Nothing was compiled for iOS.** The Swift type-checks above cover the llama.cpp layer and the
  bridge logic, but `AppleEngine`'s FoundationModels block, `TextReader`'s Vision block,
  `FileHash`'s CryptoKit block and the real Capacitor/UIKit APIs were only *parsed* on Linux (the
  bridge was type-checked against hand-written stubs). The first real compile is the hub's macOS build.
- **CocoaPods + the vendored xcframework** (`pod install`, embedding `llama.framework`, weak-linking
  FoundationModels) has not run.
- **The workflow has never run** (by design). Its Python stack, data generator, LoRA training, merge
  and f16 conversion are proven above; its cmake build of `llama-simple`/`llama-quantize` and the full
  85-minute training/evaluation are not.
- **Whether the trained model reaches the publish thresholds** (≥97% valid JSON, ≥85% exact actions)
  is unknown until the workflow runs; if it does not, the run fails and publishes nothing.
