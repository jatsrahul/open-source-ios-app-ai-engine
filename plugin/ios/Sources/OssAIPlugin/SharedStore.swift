import Foundation

/// The one folder per iPhone that holds the AI model, shared by every store app (AI_CONTRACT §2).
///
///     <shared>/oss-ai/
///         models/<file>.gguf
///         models/installed.json   what AI Engine downloaded (id, name, sha256, size)
///         active.json             the model apps use
///         prefs.json              { "mode": "auto" | "apple" | "gguf", "autoUpdate": bool }
///
/// Only AI Engine writes here (it has `OSSAIManager` = true in its Info.plist); other apps read.
enum SharedStore {
    static let groupId = "group.io.github.jatsrahul.oss.ai"

    struct Location {
        let dir: URL
        let shared: Bool
    }

    /// Resolved once per launch, in the contract's order.
    static let location: Location = resolve()

    static func resolve() -> Location {
        let fm = FileManager.default
        // 1. A real App Group, when the app was signed with that entitlement.
        #if canImport(Darwin)
        if let group = fm.containerURL(forSecurityApplicationGroupIdentifier: groupId) {
            let dir = group.appendingPathComponent("oss-ai", isDirectory: true)
            if usable(dir) { return Location(dir: dir, shared: true) }
        }
        #endif
        // 2. LiveContainer guest app: its data lives under <root>/Data/Application/<uuid>, and guest
        //    apps are not sandboxed from each other, so <root>/Data/AppGroup/<group> is shared.
        //    The last occurrence is used: LiveContainer itself sits in a normal app container.
        let home = NSHomeDirectory()
        if let r = home.range(of: "/Data/Application/", options: .backwards) {
            let root = String(home[..<r.lowerBound])
            let dir = URL(fileURLWithPath: root, isDirectory: true)
                .appendingPathComponent("Data/AppGroup/\(groupId)/oss-ai", isDirectory: true)
            // A normal sandboxed app also matches the pattern, but cannot create this folder.
            if usable(dir) { return Location(dir: dir, shared: true) }
        }
        // 3. The app's own Application Support (works, but not shared with other apps).
        let base = (try? fm.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                appropriateFor: nil, create: true))
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let dir = base.appendingPathComponent("oss-ai", isDirectory: true)
        _ = usable(dir)
        return Location(dir: dir, shared: false)
    }

    /// True when `dir` exists (or could be created) as a directory.
    private static func usable(_ dir: URL) -> Bool {
        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        var isDir: ObjCBool = false
        return fm.fileExists(atPath: dir.path, isDirectory: &isDir) && isDir.boolValue
    }

    static var modelsDir: URL { location.dir.appendingPathComponent("models", isDirectory: true) }
    static var activeURL: URL { location.dir.appendingPathComponent("active.json") }
    static var prefsURL: URL { location.dir.appendingPathComponent("prefs.json") }
    static var installedURL: URL { modelsDir.appendingPathComponent("installed.json") }

    // MARK: - Files

    struct ActiveModel: Codable {
        var id: String
        var file: String
        var sha256: String
        var engine: String
        var installedAt: String
        var name: String?
    }

    struct Prefs: Codable {
        var mode: String
        var autoUpdate: Bool?
    }

    struct InstalledModel: Codable {
        var id: String
        var file: String
        var name: String?
        var sha256: String
        var sizeBytes: Int64
        var installedAt: String
    }

    private struct InstalledList: Codable {
        var models: [InstalledModel]
    }

    static func read<T: Decodable>(_ type: T.Type, _ url: URL) -> T? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }

    /// Atomic write (temp file + rename), so a reader never sees half a file.
    static func write<T: Encodable>(_ value: T, _ url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try enc.encode(value).write(to: url, options: .atomic)
    }

    static func active() -> ActiveModel? { read(ActiveModel.self, activeURL) }

    static func prefs() -> Prefs {
        let p = read(Prefs.self, prefsURL) ?? Prefs(mode: "auto", autoUpdate: nil)
        return ["auto", "apple", "gguf"].contains(p.mode) ? p : Prefs(mode: "auto", autoUpdate: p.autoUpdate)
    }

    static func installed() -> [InstalledModel] {
        var list = read(InstalledList.self, installedURL)?.models ?? []
        let fm = FileManager.default
        list = list.filter { fm.fileExists(atPath: modelsDir.appendingPathComponent($0.file).path) }
        // Files copied in by hand (or from an older version) still show up, named after the file.
        let known = Set(list.map { $0.file })
        let files = (try? fm.contentsOfDirectory(atPath: modelsDir.path)) ?? []
        for f in files where f.hasSuffix(".gguf") && !f.hasPrefix(".") && !known.contains(f) {  // ".download-*" = unfinished
            let attrs = try? fm.attributesOfItem(atPath: modelsDir.appendingPathComponent(f).path)
            let size = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            let id = f.components(separatedBy: ".").first ?? f
            list.append(InstalledModel(id: id, file: f, name: nil, sha256: "", sizeBytes: size, installedAt: ""))
        }
        return list
    }

    static func saveInstalled(_ models: [InstalledModel]) throws {
        try write(InstalledList(models: models), installedURL)
    }

    /// The GGUF file apps should run, if one is active and present on disk.
    static func activeModelFile() -> (ActiveModel, URL)? {
        guard let a = active(), a.engine == "gguf", isPlainFileName(a.file) else { return nil }
        let url = modelsDir.appendingPathComponent(a.file)
        return FileManager.default.fileExists(atPath: url.path) ? (a, url) : nil
    }

    /// File names from models.json / active.json must not be paths.
    static func isPlainFileName(_ name: String) -> Bool {
        return !name.isEmpty && !name.contains("/") && !name.contains("\\") && name != "." && name != ".."
            && !name.hasPrefix(".")
    }

    static func nowISO() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }

    /// Big model files are re-downloadable, so keep them out of iCloud/iTunes backups.
    static func excludeFromBackup(_ url: URL) {
        #if canImport(Darwin)
        var u = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? u.setResourceValues(values)
        #endif
    }
}
