import Foundation
import UIKit
import Capacitor

/// Capacitor bridge for `OssAI` (AI_CONTRACT §3). One model per iPhone, shared by every store app.
///
/// Engines, in order: Apple Intelligence → the active GGUF model → none (AI_CONTRACT §1).
/// Model management methods (download, activate, remove, setPrefs, ...) only work in the AI Engine
/// app, which marks itself with `OSSAIManager` = true in its Info.plist; other apps only read.
///
/// Note for maintainers: Capacitor's CLI finds plugin classes by the first objc-name attribute in
/// each Swift file, so only this file may use one.
@objc(OssAIPlugin)
public class OssAIPlugin: CAPPlugin, CAPBridgedPlugin {
    public let identifier = "OssAIPlugin"
    public let jsName = "OssAI"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "status", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "generate", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "ocr", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "openEngine", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "listInstalled", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "download", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "cancelDownload", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "activate", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "remove", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "getPrefs", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "setPrefs", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "deviceInfo", returnType: CAPPluginReturnPromise)
    ]

    private static let engineURL = URL(string: "ossaiengine://")!
    private static let storePage = URL(string: "https://jatsrahul.github.io/open-source-app-store/")!
    private let downloader = ModelDownloader()

    /// True only inside the AI Engine app.
    private static var isManager: Bool {
        return (Bundle.main.object(forInfoDictionaryKey: "OSSAIManager") as? Bool) == true
    }

    override public func load() {
        let nc = NotificationCenter.default
        // Free the model's memory when the app leaves the screen or iOS asks for memory.
        nc.addObserver(self, selector: #selector(releaseModel), name: UIApplication.didEnterBackgroundNotification, object: nil)
        nc.addObserver(self, selector: #selector(releaseModel), name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
    }

    @objc private func releaseModel() {
        LlamaEngine.shared.unload()
    }

    // MARK: - Engine choice

    private struct Choice {
        let engine: String          // apple | gguf | none
        let reason: String
        let model: SharedStore.ActiveModel?
        let modelURL: URL?
    }

    private static func choose(mode: String, appleState: String) -> Choice {
        let gguf = SharedStore.activeModelFile()
        let appleOK = appleState == "available"
        let ggufName = gguf.map { $0.0.name ?? $0.0.id } ?? ""
        let noModel = "No AI model is installed. Open AI Engine to turn AI on."
        switch mode {
        case "apple":
            if appleOK { return Choice(engine: "apple", reason: "Using Apple Intelligence (set in AI Engine).", model: nil, modelURL: nil) }
            return Choice(engine: "none", reason: AppleEngine.explain(appleState), model: nil, modelURL: nil)
        case "gguf":
            if let g = gguf { return Choice(engine: "gguf", reason: "Using the \(ggufName) model (set in AI Engine).", model: g.0, modelURL: g.1) }
            return Choice(engine: "none", reason: noModel, model: nil, modelURL: nil)
        default:
            if appleOK { return Choice(engine: "apple", reason: AppleEngine.explain(appleState), model: nil, modelURL: nil) }
            if let g = gguf {
                return Choice(engine: "gguf", reason: "\(AppleEngine.explain(appleState)) Using the \(ggufName) model on this iPhone.",
                              model: g.0, modelURL: g.1)
            }
            return Choice(engine: "none", reason: "\(AppleEngine.explain(appleState)) \(noModel)", model: nil, modelURL: nil)
        }
    }

    /// Prompt layout for a GGUF model: our fine-tuned FunctionGemma models were trained on the plain
    /// Gemma turn format (AI_CONTRACT §5); anything else uses the model's own chat template.
    private static func format(for id: String) -> LlamaEngine.PromptFormat {
        return id.hasPrefix("functiongemma") ? .gemma : .modelTemplate
    }

    // MARK: - Everyone

    @objc func status(_ call: CAPPluginCall) {
        let appleState = AppleEngine.state()
        let choice = Self.choose(mode: SharedStore.prefs().mode, appleState: appleState)
        let loc = SharedStore.location
        var reason = choice.reason
        if choice.engine == "none" && !loc.shared && !Self.isManager {
            reason += " AI models are shared between apps only when they run inside LiveContainer."
        }
        var out: [String: Any] = [
            "available": choice.engine != "none",
            "engine": choice.engine,
            "appleState": appleState,
            "reason": reason,
            "shared": loc.shared,
            "sharedDir": loc.dir.path
        ]
        if choice.engine == "apple" {
            out["modelId"] = "apple-intelligence"
            out["modelName"] = "Apple Intelligence"
        } else if let m = choice.model {
            out["modelId"] = m.id
            out["modelName"] = m.name ?? m.id
        }
        call.resolve(out)
    }

    @objc func generate(_ call: CAPPluginCall) {
        guard let prompt = call.getString("prompt"), !prompt.isEmpty else {
            call.reject("prompt is required", "BAD_INPUT")
            return
        }
        let system = call.getString("system") ?? ""
        let maxTokens = call.getInt("maxTokens") ?? 256
        let temperature = call.getDouble("temperature") ?? 0.2
        let started = Date()
        let elapsed = { Int(Date().timeIntervalSince(started) * 1000) }

        // AI Engine's self-test can run one installed model that is not active yet (`modelId`), or
        // force an engine (`engine`). Other apps always get the user's choice.
        var engine: String
        var modelURL: URL?
        var modelId = ""
        if Self.isManager, let id = call.getString("modelId") {
            guard let m = SharedStore.installed().first(where: { $0.id == id }) else {
                call.reject("Model \(id) is not installed.", "NOT_INSTALLED")
                return
            }
            engine = "gguf"
            modelURL = SharedStore.modelsDir.appendingPathComponent(m.file)
            modelId = m.id
        } else {
            let mode = Self.isManager ? (call.getString("engine") ?? SharedStore.prefs().mode) : SharedStore.prefs().mode
            let choice = Self.choose(mode: mode, appleState: AppleEngine.state())
            engine = choice.engine
            modelURL = choice.modelURL
            modelId = choice.model?.id ?? ""
            if engine == "none" {
                call.reject(choice.reason, "UNAVAILABLE")
                return
            }
        }

        if engine == "apple" {
            Task {
                do {
                    let text = try await AppleEngine.generate(system: system, prompt: prompt,
                                                              maxTokens: maxTokens, temperature: temperature)
                    call.resolve(["text": text, "engine": "apple", "ms": elapsed()])
                } catch {
                    call.reject(error.localizedDescription, "GENERATE_FAILED")
                }
            }
            return
        }
        guard let url = modelURL else {
            call.reject("No AI model is installed.", "UNAVAILABLE")
            return
        }
        LlamaEngine.shared.generate(modelURL: url, system: system, prompt: prompt, format: Self.format(for: modelId),
                                    maxTokens: maxTokens, temperature: Float(temperature)) { result in
            switch result {
            case .success(let text): call.resolve(["text": text, "engine": "gguf", "ms": elapsed()])
            case .failure(let error): call.reject(error.localizedDescription, "GENERATE_FAILED")
            }
        }
    }

    @objc func ocr(_ call: CAPPluginCall) {
        guard let b64 = call.getString("base64"), !b64.isEmpty else {
            call.reject("base64 is required", "BAD_INPUT")
            return
        }
        TextReader.read(base64: b64) { result in
            switch result {
            case .success(let text): call.resolve(["text": text])
            case .failure(let error): call.reject(error.localizedDescription, "OCR_FAILED")
            }
        }
    }

    @objc func openEngine(_ call: CAPPluginCall) {
        DispatchQueue.main.async {
            UIApplication.shared.open(Self.engineURL, options: [:]) { opened in
                if opened {
                    call.resolve()
                } else {
                    UIApplication.shared.open(Self.storePage, options: [:]) { _ in call.resolve() }
                }
            }
        }
    }

    @objc func getPrefs(_ call: CAPPluginCall) {
        let p = SharedStore.prefs()
        call.resolve(["mode": p.mode, "autoUpdate": p.autoUpdate ?? false])
    }

    @objc func deviceInfo(_ call: CAPPluginCall) {
        call.resolve([
            "ramGB": DeviceInfo.ramGB,
            "freeDiskGB": DeviceInfo.freeDiskGB,
            "iosVersion": DeviceInfo.osVersion,
            "model": DeviceInfo.modelIdentifier
        ])
    }

    @objc func listInstalled(_ call: CAPPluginCall) {
        let activeId = SharedStore.active()?.id
        let models: [[String: Any]] = SharedStore.installed().map { m in
            [
                "id": m.id,
                "file": m.file,
                "name": m.name ?? m.id,
                "sha256": m.sha256,
                "sizeBytes": m.sizeBytes,
                "active": m.id == activeId
            ]
        }
        call.resolve(["models": models])
    }

    // MARK: - AI Engine only

    private func requireManager(_ call: CAPPluginCall) -> Bool {
        if Self.isManager { return true }
        call.reject("Only the AI Engine app manages AI models.", "NOT_ENGINE")
        return false
    }

    @objc func download(_ call: CAPPluginCall) {
        guard requireManager(call) else { return }
        guard let id = call.getString("id"), !id.isEmpty,
              let file = call.getString("file"), SharedStore.isPlainFileName(file), file.hasSuffix(".gguf"),
              let urlString = call.getString("url"), let url = URL(string: urlString), url.scheme == "https",
              let sha = call.getString("sha256"), sha.count == 64,
              sha.allSatisfy({ $0.isHexDigit }) else {
            call.reject("This model is not ready to download yet (missing file, https url or sha256).", "BAD_INPUT")
            return
        }
        let size = Int64(call.getDouble("sizeBytes") ?? 0)
        let job = ModelDownloader.Job(id: id, file: file, name: call.getString("name"), url: url, sha256: sha, sizeBytes: size)
        downloader.start(job, progress: { [weak self] received, total in
            self?.notifyListeners("downloadProgress", data: ["id": id, "received": received, "total": total])
        }, done: { result in
            switch result {
            case .success: call.resolve(["ok": true])
            case .failure(let error):
                let code = (error as? ModelDownloader.Failure).map { f -> String in
                    if case .cancelled = f { return "CANCELLED" }
                    return "DOWNLOAD_FAILED"
                } ?? "DOWNLOAD_FAILED"
                call.reject(error.localizedDescription, code)
            }
        })
    }

    @objc func cancelDownload(_ call: CAPPluginCall) {
        guard requireManager(call) else { return }
        downloader.cancel()
        call.resolve()
    }

    @objc func activate(_ call: CAPPluginCall) {
        guard requireManager(call) else { return }
        guard let id = call.getString("id"),
              let m = SharedStore.installed().first(where: { $0.id == id }) else {
            call.reject("That model is not installed.", "NOT_INSTALLED")
            return
        }
        do {
            let active = SharedStore.ActiveModel(id: m.id, file: m.file, sha256: m.sha256, engine: "gguf",
                                                 installedAt: SharedStore.nowISO(), name: m.name)
            try SharedStore.write(active, SharedStore.activeURL)
            call.resolve()
        } catch {
            call.reject("Could not switch models: \(error.localizedDescription)", "IO")
        }
    }

    @objc func remove(_ call: CAPPluginCall) {
        guard requireManager(call) else { return }
        guard let id = call.getString("id") else {
            call.reject("id is required", "BAD_INPUT")
            return
        }
        let all = SharedStore.installed()
        guard let m = all.first(where: { $0.id == id }) else {
            call.resolve()
            return
        }
        do {
            if SharedStore.active()?.id == id {
                try? FileManager.default.removeItem(at: SharedStore.activeURL)
            }
            LlamaEngine.shared.unload()
            try? FileManager.default.removeItem(at: SharedStore.modelsDir.appendingPathComponent(m.file))
            try SharedStore.saveInstalled(all.filter { $0.id != id })
            call.resolve()
        } catch {
            call.reject("Could not remove the model: \(error.localizedDescription)", "IO")
        }
    }

    @objc func setPrefs(_ call: CAPPluginCall) {
        guard requireManager(call) else { return }
        var p = SharedStore.prefs()
        if let mode = call.getString("mode") {
            guard ["auto", "apple", "gguf"].contains(mode) else {
                call.reject("mode must be auto, apple or gguf", "BAD_INPUT")
                return
            }
            p.mode = mode
        }
        if let auto = call.getBool("autoUpdate") { p.autoUpdate = auto }
        do {
            try SharedStore.write(p, SharedStore.prefsURL)
            call.resolve()
        } catch {
            call.reject("Could not save the setting: \(error.localizedDescription)", "IO")
        }
    }
}
