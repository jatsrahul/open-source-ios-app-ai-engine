import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Apple Intelligence (Foundation Models, iOS 26+). Nothing to download. Text in, text out:
/// the JSON answer is parsed in JS by oss-ai-core.js, the same as for the GGUF engine.
/// FoundationModels is weak-linked (see OssAi.podspec), so older iOS versions still launch.
enum AppleEngine {
    /// One of AI_CONTRACT §3 `appleState` values.
    static func state() -> String {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *) {
            let availability = SystemLanguageModel.default.availability
            if case .available = availability { return "available" }
            if case .unavailable(let reason) = availability {
                switch reason {
                case .deviceNotEligible: return "deviceNotEligible"
                case .appleIntelligenceNotEnabled: return "appleIntelligenceNotEnabled"
                case .modelNotReady: return "modelNotReady"
                @unknown default: return "modelNotReady"
                }
            }
            return "modelNotReady"
        }
        #endif
        return "unsupportedOS"
    }

    /// Plain-language explanation of a state, shown by apps and AI Engine.
    static func explain(_ state: String) -> String {
        switch state {
        case "available": return "Apple Intelligence is on and ready."
        case "deviceNotEligible": return "This iPhone can't run Apple Intelligence. The Standard model works instead."
        case "appleIntelligenceNotEnabled": return "Apple Intelligence is switched off. Turn it on in Settings > Apple Intelligence & Siri."
        case "modelNotReady": return "Apple Intelligence is still getting ready (downloading). Keep the iPhone on Wi-Fi and charging."
        default: return "Apple Intelligence needs iOS 26 or later."
        }
    }

    enum Failure: LocalizedError {
        case unavailable(String)
        var errorDescription: String? {
            if case .unavailable(let s) = self { return AppleEngine.explain(s) }
            return nil
        }
    }

    static func generate(system: String, prompt: String, maxTokens: Int, temperature: Double) async throws -> String {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *) {
            let current = state()
            guard current == "available" else { throw Failure.unavailable(current) }
            // A fresh session per message: messages are independent, like the GGUF engine.
            let session = LanguageModelSession(instructions: system)
            let options = GenerationOptions(temperature: temperature, maximumResponseTokens: maxTokens)
            let response = try await session.respond(to: prompt, options: options)
            return response.content
        }
        #endif
        throw Failure.unavailable("unsupportedOS")
    }
}
