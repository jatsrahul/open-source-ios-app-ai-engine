import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Downloads one model file into the shared models/ folder:
/// URLSession download → SHA-256 check → atomic move into place → installed.json updated.
/// A failed or cancelled download leaves nothing behind and never touches the active model.
final class ModelDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {  // state guarded by `lock` + one serial delegate queue
    struct Job {
        let id: String
        let file: String
        let name: String?
        let url: URL
        let sha256: String
        let sizeBytes: Int64
    }

    typealias Progress = (_ received: Int64, _ total: Int64) -> Void
    typealias Done = (Result<SharedStore.InstalledModel, Error>) -> Void

    enum Failure: LocalizedError {
        case busy, http(Int), checksum, cancelled, noSpace(Int64), io(String)
        var errorDescription: String? {
            switch self {
            case .busy: return "Another download is already running."
            case .http(let code): return "The download failed (HTTP \(code)). Try again later."
            case .checksum: return "The downloaded file did not match its checksum, so it was deleted."
            case .cancelled: return "Download cancelled."
            case .noSpace(let need): return "Not enough free space. Free up about \(need / 1_000_000) MB and try again."
            case .io(let s): return "Could not save the model: \(s)"
            }
        }
    }

    private let lock = NSLock()
    private var session: URLSession?
    private var task: URLSessionDownloadTask?
    private var job: Job?
    private var onProgress: Progress?
    private var onDone: Done?
    private var staged: URL?
    private var stageError: Error?
    private var lastReport = Date.distantPast

    var isBusy: Bool {
        lock.lock(); defer { lock.unlock() }
        return task != nil
    }

    func start(_ job: Job, progress: @escaping Progress, done: @escaping Done) {
        lock.lock()
        if task != nil {
            lock.unlock()
            done(.failure(Failure.busy))
            return
        }
        // The file is staged in models/ and then renamed, so it needs its own size once, plus slack.
        let need = job.sizeBytes + 200_000_000
        if let free = DeviceInfo.freeDiskBytes(), job.sizeBytes > 0, free < need {
            lock.unlock()
            done(.failure(Failure.noSpace(need)))
            return
        }
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 6 * 3600
        #if canImport(Darwin)
        config.waitsForConnectivity = true   // wait out a short drop instead of failing (not settable on Linux)
        #endif
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        let s = URLSession(configuration: config, delegate: self, delegateQueue: queue)
        let t = s.downloadTask(with: job.url)
        self.session = s
        self.task = t
        self.job = job
        self.onProgress = progress
        self.onDone = done
        self.staged = nil
        self.stageError = nil
        self.lastReport = .distantPast
        lock.unlock()
        t.resume()
    }

    func cancel() {
        lock.lock()
        let t = task
        lock.unlock()
        t?.cancel()
    }

    // MARK: - URLSessionDownloadDelegate (called on the session's serial queue)

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        let now = Date()
        guard now.timeIntervalSince(lastReport) >= 0.25 || totalBytesWritten == totalBytesExpectedToWrite else { return }
        lastReport = now
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : (job?.sizeBytes ?? 0)
        onProgress?(totalBytesWritten, total)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // The system deletes `location` when this returns, so move it now.
        guard let job = job else { return }
        if let http = downloadTask.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            stageError = Failure.http(http.statusCode)
            return
        }
        let fm = FileManager.default
        let stage = SharedStore.modelsDir.appendingPathComponent(".download-\(job.file)")
        do {
            try fm.createDirectory(at: SharedStore.modelsDir, withIntermediateDirectories: true)
            try? fm.removeItem(at: stage)
            try fm.moveItem(at: location, to: stage)
            staged = stage
        } catch {
            stageError = Failure.io(error.localizedDescription)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let result: Result<SharedStore.InstalledModel, Error>
        if let error = error {
            let ns = error as NSError
            result = .failure(ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled ? Failure.cancelled : error)
        } else if let e = stageError {
            result = .failure(e)
        } else if let job = job, let stage = staged {
            result = Result { try self.install(job, from: stage) }
        } else {
            result = .failure(Failure.io("no file"))
        }
        if let stage = staged { try? FileManager.default.removeItem(at: stage) }

        lock.lock()
        let done = onDone
        self.session?.finishTasksAndInvalidate()   // breaks the session → delegate retain cycle
        self.session = nil
        self.task = nil
        self.job = nil
        self.onDone = nil
        self.onProgress = nil
        self.staged = nil
        lock.unlock()
        done?(result)
    }

    /// Verify, then put the file in place with a rename (atomic on the same volume).
    private func install(_ job: Job, from stage: URL) throws -> SharedStore.InstalledModel {
        let digest = try FileHash.sha256Hex(stage)
        guard digest.lowercased() == job.sha256.lowercased() else { throw Failure.checksum }
        let fm = FileManager.default
        let final = SharedStore.modelsDir.appendingPathComponent(job.file)
        do {
            if fm.fileExists(atPath: final.path) {
                _ = try fm.replaceItemAt(final, withItemAt: stage)
            } else {
                try fm.moveItem(at: stage, to: final)
            }
        } catch {
            throw Failure.io(error.localizedDescription)
        }
        SharedStore.excludeFromBackup(final)
        let attrs = try? fm.attributesOfItem(atPath: final.path)
        let size = (attrs?[.size] as? NSNumber)?.int64Value ?? job.sizeBytes
        let entry = SharedStore.InstalledModel(id: job.id, file: job.file, name: job.name, sha256: digest.lowercased(),
                                               sizeBytes: size, installedAt: SharedStore.nowISO())
        var list = SharedStore.installed().filter { $0.id != job.id && $0.file != job.file }
        list.append(entry)
        try SharedStore.saveInstalled(list)
        return entry
    }
}
