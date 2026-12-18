// Linux-only stand-ins for the parts of Capacitor 8 and UIKit that OssAIPlugin.swift uses, written
// from Capacitor 8.7.1's headers (CAPPlugin.h, CAPPluginCall.swift, JSTypes.swift, CAPBridgedPlugin.h,
// CAPPluginMethod.h). Used only to type-check the bridge's own code; never shipped.
import Foundation

public let CAPPluginReturnPromise: String = "promise"
public let CAPPluginReturnNone: String = "none"
public typealias PluginCallResultData = [String: Any]

public class CAPPluginMethod {
    public init(name: String, returnType: String) {}
}

public protocol CAPBridgedPlugin {
    var identifier: String { get }
    var jsName: String { get }
    var pluginMethods: [CAPPluginMethod] { get }
}

public class CAPPluginCall {
    func getString(_ key: String) -> String? { nil }
    func getInt(_ key: String) -> Int? { nil }
    func getDouble(_ key: String) -> Double? { nil }
    func getBool(_ key: String) -> Bool? { nil }
    func resolve() {}
    func resolve(_ data: PluginCallResultData = [:]) {}
    func reject(_ message: String, _ code: String? = nil, _ error: Error? = nil, _ data: PluginCallResultData? = nil) {}
}

open class CAPPlugin: NSObject {
    open func load() {}
    public func notifyListeners(_ eventName: String, data: [String: Any]?) {}
}

final class UIApplication {
    static let shared = UIApplication()
    struct OpenExternalURLOptionsKey: Hashable { let rawValue: String }
    static let didEnterBackgroundNotification = Notification.Name("UIApplicationDidEnterBackgroundNotification")
    static let didReceiveMemoryWarningNotification = Notification.Name("UIApplicationDidReceiveMemoryWarningNotification")
    func open(_ url: URL, options: [OpenExternalURLOptionsKey: Any] = [:], completionHandler: ((Bool) -> Void)? = nil) {}
}

extension NotificationCenter {
    // Stand-in for the Objective-C selector form (no ObjC runtime on Linux).
    func addObserver(_ observer: Any, selector: String, name: Notification.Name?, object: Any?) {}
}
