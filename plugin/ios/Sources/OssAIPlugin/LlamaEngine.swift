import Foundation
import llama

/// Runs a GGUF model in-process with llama.cpp (the official iOS xcframework; the tag is pinned
/// in plugin/scripts/fetch-llama.sh and this file follows that tag's C API).
///
/// Everything happens on one serial queue, off the main thread. The model and its context stay
/// loaded between calls and are reloaded only when the model file changes (another file activated,
/// or the same name replaced). `unload()` frees all of it, e.g. when the app goes to the background.
///
/// This file uses only Foundation and llama.h so it can be type-checked on Linux against the
/// framework's headers (see CHECKS.md).
final class LlamaEngine {
    static let shared = LlamaEngine()

    enum Failure: LocalizedError {
        case load(String)
        case context
        case tokenize
        case tooLong(Int)
        case decode(Int32)

        var errorDescription: String? {
            switch self {
            case .load(let file): return "Could not load the AI model (\(file)). Reinstall it in AI Engine."
            case .context: return "Not enough memory to run the AI model right now."
            case .tokenize: return "Could not read the message."
            case .tooLong(let n): return "The message is too long for the AI model (\(n) tokens)."
            case .decode(let rc): return "The AI model stopped unexpectedly (code \(rc))."
            }
        }
    }

    /// Prompt layout. `.gemma` is the exact text the Standard model was fine-tuned on
    /// (AI_CONTRACT §5); `.modelTemplate` asks llama.cpp for the model's own chat template and
    /// falls back to `.gemma` if llama.cpp does not know it.
    enum PromptFormat { case gemma, modelTemplate }

    private let queue = DispatchQueue(label: "io.github.jatsrahul.oss.ai.llama", qos: .userInitiated)
    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private var loadedKey: String?
    private var ctxSize: UInt32 = 0
    private var backendReady = false

    /// Context size used for normal messages; grown (up to `maxContext`) for an unusually long prompt.
    private let baseContext: UInt32 = 2048
    private let maxContext: UInt32 = 8192
    private let batchSize: UInt32 = 512

    private init() {}

    // MARK: - Public API (thread-safe, results delivered on the engine queue)

    func generate(modelURL: URL, system: String, prompt: String, format: PromptFormat,
                  maxTokens: Int, temperature: Float,
                  completion: @escaping (Result<String, Error>) -> Void) {
        queue.async {
            do {
                let text = try self.run(modelURL: modelURL, system: system, prompt: prompt, format: format,
                                        maxTokens: max(1, min(maxTokens, 1024)), temperature: temperature)
                completion(.success(text))
            } catch {
                completion(.failure(error))
            }
        }
    }

    /// Frees the model and context. Queued behind any running generation.
    func unload() {
        queue.async { self.freeAll() }
    }

    // MARK: - Loading

    /// Identity of a model file: path + size + modification date, so a replaced file reloads.
    private func fileKey(_ url: URL) -> String? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path) else { return nil }
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? -1
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return "\(url.path)|\(size)|\(mtime)"
    }

    private func ensureLoaded(_ url: URL, minContext: UInt32) throws {
        guard let key = fileKey(url) else { throw Failure.load(url.lastPathComponent) }
        if key != loadedKey {
            freeAll()
            if !backendReady {
                llama_backend_init()
                backendReady = true
            }
            var mparams = llama_model_default_params()
            // The Standard model (~250 MB) is fast enough on the CPU and avoids Metal set-up time;
            // bigger models (opt-in Large tier) go to the GPU.
            let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
            let bytes = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            mparams.n_gpu_layers = bytes > 1_000_000_000 ? 99 : 0
            guard let m = llama_model_load_from_file(url.path, mparams) else {
                throw Failure.load(url.lastPathComponent)
            }
            model = m
            loadedKey = key
        }
        if ctx == nil || ctxSize < minContext {
            if let c = ctx { llama_free(c); ctx = nil }
            var size = baseContext
            while size < minContext && size < maxContext { size *= 2 }
            var cparams = llama_context_default_params()
            cparams.n_ctx = size
            cparams.n_batch = batchSize
            cparams.n_ubatch = batchSize
            let threads = Int32(max(2, min(4, ProcessInfo.processInfo.activeProcessorCount - 2)))
            cparams.n_threads = threads
            cparams.n_threads_batch = threads
            cparams.no_perf = true
            guard let c = llama_init_from_model(model, cparams) else { throw Failure.context }
            ctx = c
            ctxSize = size
        }
    }

    private func freeAll() {
        if let c = ctx { llama_free(c) }
        if let m = model { llama_model_free(m) }
        ctx = nil
        model = nil
        loadedKey = nil
        ctxSize = 0
    }

    // MARK: - Prompt

    /// Gemma turn format, identical to the training data (AI_CONTRACT §5). BOS is added by the tokenizer.
    static func gemmaPrompt(system: String, prompt: String) -> String {
        return "<start_of_turn>user\n\(system)\n\n\(prompt)<end_of_turn>\n<start_of_turn>model\n"
    }

    private func formatPrompt(system: String, prompt: String, format: PromptFormat) -> String {
        if format == .modelTemplate, let tmpl = llama_model_chat_template(model, nil) {
            let roles: [String] = ["system", "user"]
            let contents: [String] = [system, prompt]
            // Keep C strings alive for the duration of the call.
            let cRoles = roles.map { strdup($0) }
            let cContents = contents.map { strdup($0) }
            defer {
                cRoles.forEach { free($0) }
                cContents.forEach { free($0) }
            }
            var messages = (0..<2).map { llama_chat_message(role: cRoles[$0], content: cContents[$0]) }
            var buf = [CChar](repeating: 0, count: (system.utf8.count + prompt.utf8.count) * 2 + 512)
            var n = llama_chat_apply_template(tmpl, &messages, messages.count, true, &buf, Int32(buf.count))
            if n > Int32(buf.count) {
                buf = [CChar](repeating: 0, count: Int(n) + 1)
                n = llama_chat_apply_template(tmpl, &messages, messages.count, true, &buf, Int32(buf.count))
            }
            if n > 0 {
                let bytes = buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }
                return String(decoding: bytes, as: UTF8.self)
            }
        }
        return LlamaEngine.gemmaPrompt(system: system, prompt: prompt)
    }

    private func tokenize(_ text: String, vocab: OpaquePointer?) throws -> [llama_token] {
        let len = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(len) + 16)
        // add_special: BOS as the model wants it; parse_special: <start_of_turn> etc. are real tokens.
        var n = llama_tokenize(vocab, text, len, &tokens, Int32(tokens.count), true, true)
        if n < 0 && n != Int32.min {
            tokens = [llama_token](repeating: 0, count: Int(-n))
            n = llama_tokenize(vocab, text, len, &tokens, Int32(tokens.count), true, true)
        }
        guard n > 0 else { throw Failure.tokenize }
        return Array(tokens.prefix(Int(n)))
    }

    private func piece(_ token: llama_token, vocab: OpaquePointer?) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var n = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, false)
        if n < 0 {
            buf = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, false)
        }
        guard n > 0 else { return [] }
        return buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }
    }

    // MARK: - Generation

    private func run(modelURL: URL, system: String, prompt: String, format: PromptFormat,
                     maxTokens: Int, temperature: Float) throws -> String {
        try ensureLoaded(modelURL, minContext: baseContext)
        let text = formatPrompt(system: system, prompt: prompt, format: format)
        var tokens = try tokenize(text, vocab: llama_model_get_vocab(model))
        let needed = UInt32(tokens.count + maxTokens)
        if needed > ctxSize {
            guard needed <= maxContext else { throw Failure.tooLong(tokens.count) }
            try ensureLoaded(modelURL, minContext: needed)
        }
        guard let ctx = ctx, let model = model else { throw Failure.context }
        let vocab = llama_model_get_vocab(model)

        // Every call starts from an empty memory: messages are independent.
        llama_memory_clear(llama_get_memory(ctx), true)

        guard let batch = llama_batch_ext_init(ctx) else { throw Failure.context }
        defer { llama_batch_ext_free(batch) }

        let sampler = makeSampler(temperature: temperature)
        defer { llama_sampler_free(sampler) }

        // Prompt, in chunks of at most n_batch tokens; logits only for the very last token.
        var pos: llama_pos = 0
        var start = 0
        while start < tokens.count {
            let end = min(start + Int(batchSize), tokens.count)
            llama_batch_ext_clear(batch)
            for i in start..<end {
                let idx = llama_batch_ext_add_token(batch, 0, tokens[i])
                if idx < 0 { throw Failure.decode(idx) }
                var p = pos + llama_pos(i - start)
                _ = llama_batch_ext_set_pos(batch, idx, &p)
                if i == tokens.count - 1 { _ = llama_batch_ext_set_output_logits(batch, idx, true) }
            }
            let rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            if rc != 0 { throw Failure.decode(rc) }
            pos += llama_pos(end - start)
            start = end
        }

        // Answer, one token at a time. Stops at end-of-turn, at maxTokens, or as soon as the first
        // JSON object is complete (the protocol answer is exactly one object, AI_CONTRACT §4).
        var out: [UInt8] = []
        var json = JsonCloser()
        tokens.removeAll(keepingCapacity: false)
        for _ in 0..<maxTokens {
            let token = llama_sampler_sample(sampler, ctx, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            let bytes = piece(token, vocab: vocab)
            out.append(contentsOf: bytes)
            if json.feed(bytes) { break }
            llama_batch_ext_clear(batch)
            let idx = llama_batch_ext_add_token(batch, 0, token)
            if idx < 0 { throw Failure.decode(idx) }
            var p = pos
            _ = llama_batch_ext_set_pos(batch, idx, &p)
            _ = llama_batch_ext_set_output_logits(batch, idx, true)
            let rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)
            if rc != 0 { throw Failure.decode(rc) }
            pos += 1
        }
        return String(decoding: out, as: UTF8.self)
            .replacingOccurrences(of: "<end_of_turn>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func makeSampler(temperature: Float) -> UnsafeMutablePointer<llama_sampler> {
        let chain = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        if temperature <= 0.05 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(40))
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95, 1))
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature))
            llama_sampler_chain_add(chain, llama_sampler_init_dist(UInt32(LLAMA_DEFAULT_SEED)))
        }
        return chain
    }
}

/// Tracks braces outside JSON strings; `feed` returns true once the first top-level object closes.
/// Works on raw bytes: UTF-8 continuation bytes never equal the ASCII characters it looks at.
struct JsonCloser {
    private var depth = 0
    private var started = false
    private var inString = false
    private var escaped = false

    mutating func feed(_ bytes: [UInt8]) -> Bool {
        for b in bytes {
            if inString {
                if escaped { escaped = false } else if b == 0x5C { escaped = true } else if b == 0x22 { inString = false }
                continue
            }
            switch b {
            case 0x22: if started { inString = true }
            case 0x7B: depth += 1; started = true
            case 0x7D:
                if started {
                    depth -= 1
                    if depth == 0 { return true }
                }
            default: break
            }
        }
        return false
    }
}
