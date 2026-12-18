import Foundation
#if canImport(Vision) && canImport(ImageIO)
import Vision
import ImageIO
#endif

/// On-device OCR with Apple Vision (works on every iPhone, no model needed), e.g. for scanning
/// a nutrition label. Accepts plain base64 or a data URL.
enum TextReader {
    enum Failure: LocalizedError {
        case badImage, unsupported
        var errorDescription: String? {
            switch self {
            case .badImage: return "Could not read that image."
            case .unsupported: return "Text recognition is not available on this device."
            }
        }
    }

    static func read(base64: String, completion done: @escaping (Result<String, Error>) -> Void) {
        // Vision may report a failure both by throwing and through the request's handler: answer once.
        let lock = NSLock()
        var answered = false
        let completion: (Result<String, Error>) -> Void = { result in
            lock.lock()
            let first = !answered
            answered = true
            lock.unlock()
            if first { done(result) }
        }
        #if canImport(Vision) && canImport(ImageIO)
        var b64 = base64
        if let r = b64.range(of: "base64,") { b64 = String(b64[r.upperBound...]) }
        guard let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            completion(.failure(Failure.badImage))
            return
        }
        // Photos from the camera carry their rotation in EXIF; Vision needs it to read upright text.
        var orientation = CGImagePropertyOrientation.up
        if let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let raw = props[kCGImagePropertyOrientation] as? UInt32,
           let o = CGImagePropertyOrientation(rawValue: raw) {
            orientation = o
        }
        let request = VNRecognizeTextRequest { req, error in
            if let error = error {
                completion(.failure(error))
                return
            }
            let lines = (req.results as? [VNRecognizedTextObservation] ?? [])
                .compactMap { $0.topCandidates(1).first?.string }
            completion(.success(lines.joined(separator: "\n")))
        }
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: image, orientation: orientation, options: [:])
            do {
                try handler.perform([request])
            } catch {
                completion(.failure(error))
            }
        }
        #else
        completion(.failure(Failure.unsupported))
        #endif
    }
}
