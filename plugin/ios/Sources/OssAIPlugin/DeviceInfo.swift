import Foundation
#if canImport(CryptoKit)
import CryptoKit
#endif

/// RAM, free disk, iOS version and model identifier (e.g. "iPhone15,2").
enum DeviceInfo {
    static var ramGB: Double {
        return round1(Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824)
    }

    static var osVersion: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }

    static var modelIdentifier: String {
        var u = utsname()
        uname(&u)
        return withUnsafeBytes(of: &u.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }

    /// Space iOS will make available for a download the user asked for (may purge caches).
    static func freeDiskBytes() -> Int64? {
        #if canImport(Darwin)
        let url = URL(fileURLWithPath: NSHomeDirectory())
        if let v = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let n = v.volumeAvailableCapacityForImportantUsage {
            return n
        }
        #endif
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory()),
           let n = attrs[.systemFreeSize] as? NSNumber {
            return n.int64Value
        }
        return nil
    }

    static var freeDiskGB: Double {
        return round1(Double(freeDiskBytes() ?? 0) / 1_073_741_824)
    }

    private static func round1(_ x: Double) -> Double { (x * 10).rounded() / 10 }
}

/// Streaming SHA-256 of a file (models are hundreds of MB, so never read whole into memory).
enum FileHash {
    static func sha256Hex(_ url: URL) throws -> String {
        #if canImport(CryptoKit)
        var hasher = SHA256()
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        while true {
            let chunk: Data = autoreleasepool { handle.readData(ofLength: 4 << 20) }
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        #else
        throw NSError(domain: "OssAI", code: 1, userInfo: [NSLocalizedDescriptionKey: "SHA-256 needs CryptoKit"])
        #endif
    }
}
