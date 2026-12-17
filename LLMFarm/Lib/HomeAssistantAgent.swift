import Foundation
import HomeKit
import llmfarm_core
#if os(iOS)
import UIKit
import AVFoundation
#endif

// MARK: - Доверие локальным HTTPS / Self-Signed сертификатам (LAN + Tailscale)

private final class LocalHTTPSDelegate: NSObject, URLSessionDelegate {
    private func isPrivateOrLocalHost(_ host: String) -> Bool {
        let lower = host.lowercased()
        if lower == "localhost" || lower.hasSuffix(".local") || lower.hasSuffix(".ts.net") {
            return true
        }
        let parts = lower.split(separator: ".").compactMap { Int($0) }
        guard parts.count == 4 else { return false }
        let (a, b) = (parts[0], parts[1])
        if a == 10 { return true }
        if a == 192 && b == 168 { return true }
        if a == 172 && (16...31).contains(b) { return true }
        if a == 100 && (64...127).contains(b) { return true } // Tailscale CGNAT
        return false
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           let trust = challenge.protectionSpace.serverTrust,
           isPrivateOrLocalHost(challenge.protectionSpace.host) {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.performDefaultHandling, nil)
        }
    }
}

// MARK: - Общие модели данных умного дома

public struct SmartDevice: Codable, Identifiable {
    public let id: String          // "ha:...", "wifi:...", "hk:..."
    public let name: String        // "Люстра", "Торшер", "Чайник"
    public let room: String        // "Кухня", "Спальня", "Зал"
    public let domain: String      // "light", "switch", "climate", "cover", "fan", "scene"
    public var state: String       // "on", "off", "22.5°C", "ready"

    public init(id: String, name: String, room: String, domain: String, state: String = "unknown") {
        self.id = id
        self.name = name
        self.room = room
        self.domain = domain
        self.state = state
    }
}

public struct SmartHomeCommand: Codable {
    public let action: String      // "turn_on", "turn_off", "toggle", "set_brightness", "set_temperature", "chat_only"
    public let entity_id: String   // ID устройства из списка или "none"
    public let value: String       // Параметр (например, "50" или "23") или "none"
    public let reply: String       // Естественный ответ пользователю на русском языке
}

public protocol SmartHomeBackend {
    var backendPrefix: String { get }
    func fetchDevices() async throws -> [SmartDevice]
    func execute(command: SmartHomeCommand) async throws -> Bool
}

// ============================================================================
// ПУНКТ 1. Home Assistant REST API Backend (с определением реальных комнат)
// ============================================================================

public final class HomeAssistantRESTBackend: SmartHomeBackend {
    public let backendPrefix = "ha:"
    private let baseURL: URL
    private let longLivedToken: String
    private let session: URLSession
    private let delegate = LocalHTTPSDelegate()

    public init(baseURL: URL, longLivedToken: String, timeout: TimeInterval = 8.0) {
        self.baseURL = baseURL
        self.longLivedToken = longLivedToken
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = timeout
        self.session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
    }

    /// Запрашивает привязку сущностей к комнатам (Areas) через Jinja2-шаблон HA /api/template
    private func fetchEntityAreasMap() async -> [String: String] {
        let url = baseURL.appendingPathComponent("api/template")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("Bearer \(longLivedToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let templateStr = """
        {% set ns = namespace(items=[]) %}
        {% for s in states %}
          {% set a = area_name(s.entity_id) %}
          {% if a %}
            {% set ns.items = ns.items + ['"' ~ s.entity_id ~ '":"' ~ a | replace('"', '') ~ '"'] %}
          {% endif %}
        {% endfor %}
        { {{ ns.items | join(',') }} }
        """
        guard let body = try? JSONSerialization.data(withJSONObject: ["template": templateStr]) else {
            return [:]
        }
        req.httpBody = body

        guard let (data, resp) = try? await session.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let map = try? JSONSerialization.jsonObject(with: data) as? [String: String] else {
            return [:]
        }
        return map
    }

    public func fetchDevices() async throws -> [SmartDevice] {
        async let areasTask = fetchEntityAreasMap()

        let url = baseURL.appendingPathComponent("api/states")
        var req = URLRequest(url: url)
        req.setValue("Bearer \(longLivedToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let (data, _) = try await session.data(for: req)
        let areaMap = await areasTask

        guard let rawArray = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            return []
        }

        let supportedDomains: Set<String> = ["light", "switch", "climate", "cover", "fan", "script", "scene"]
        var devices: [SmartDevice] = []

        for item in rawArray {
            guard let rawEntityId = item["entity_id"] as? String,
                  let state = item["state"] as? String,
                  let attrs = item["attributes"] as? [String: Any] else { continue }

            let domain = rawEntityId.components(separatedBy: ".").first ?? ""
            guard supportedDomains.contains(domain) else { continue }

            let friendlyName = (attrs["friendly_name"] as? String) ?? rawEntityId
            let area = areaMap[rawEntityId] ?? (attrs["area_name"] as? String) ?? "Дом"
            devices.append(SmartDevice(
                id: backendPrefix + rawEntityId,
                name: friendlyName,
                room: area,
                domain: domain,
                state: state
            ))
        }
        return devices
    }

    public func execute(command: SmartHomeCommand) async throws -> Bool {
        guard command.entity_id.hasPrefix(backendPrefix) else { return false }
        let rawEntityId = String(command.entity_id.dropFirst(backendPrefix.count))

        let domain = rawEntityId.components(separatedBy: ".").first ?? "homeassistant"
        let service: String
        var payload: [String: Any] = ["entity_id": rawEntityId]

        switch command.action {
        case "turn_on":
            service = "turn_on"
        case "turn_off":
            service = "turn_off"
        case "toggle":
            service = "toggle"
        case "set_brightness":
            service = "turn_on"
            if let pct = Int(command.value) {
                payload["brightness_pct"] = max(0, min(100, pct))
            }
        case "set_temperature":
            service = "set_temperature"
            if let temp = Double(command.value) {
                payload["temperature"] = temp
            }
        default:
            return false
        }

        let url = baseURL.appendingPathComponent("api/services/\(domain)/\(service)")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("Bearer \(longLivedToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (_, response) = try await session.data(for: req)
        return (response as? HTTPURLResponse)?.statusCode == 200
    }
}

// ============================================================================
// ПУНКТ 2. Прямое управление Wi-Fi устройствами без сервера (HTTP LAN + Shortcuts)
// ============================================================================

public struct CustomWiFiDeviceConfig: Codable, Identifiable {
    public let id: String
    public var name: String
    public var room: String
    public var domain: String

    public var turnOnURL: String?
    public var turnOffURL: String?
    public var toggleURL: String?
    public var statusURL: String?
    public var brightnessURLTemplate: String?

    public var shortcutOnName: String?
    public var shortcutOffName: String?

    public var lastKnownIsOn: Bool?

    public init(
        id: String = UUID().uuidString,
        name: String,
        room: String,
        domain: String = "switch",
        turnOnURL: String? = nil,
        turnOffURL: String? = nil,
        toggleURL: String? = nil,
        statusURL: String? = nil,
        brightnessURLTemplate: String? = nil,
        shortcutOnName: String? = nil,
        shortcutOffName: String? = nil,
        lastKnownIsOn: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.room = room
        self.domain = domain
        self.turnOnURL = turnOnURL
        self.turnOffURL = turnOffURL
        self.toggleURL = toggleURL
        self.statusURL = statusURL
        self.brightnessURLTemplate = brightnessURLTemplate
        self.shortcutOnName = shortcutOnName
        self.shortcutOffName = shortcutOffName
        self.lastKnownIsOn = lastKnownIsOn
    }
}

public final class DirectWiFiAndShortcutsBackend: SmartHomeBackend {
    public let backendPrefix = "wifi:"
    private let storageKey = "com.llmfarm.custom_wifi_devices_v1"
    private let session: URLSession
    private var configs: [CustomWiFiDeviceConfig] = []

    public init(initialDevices: [CustomWiFiDeviceConfig] = []) {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 3.0
        self.session = URLSession(configuration: cfg)

        if let saved = Self.loadFromStorage(key: storageKey), !saved.isEmpty {
            self.configs = saved
        } else {
            self.configs = initialDevices
        }
    }

    public func saveDevices(_ devices: [CustomWiFiDeviceConfig]) {
        self.configs = devices
        if let data = try? JSONEncoder().encode(devices) {
            UserDefaults.standard.set(data, forKey: storageKey)
        }
    }

    public func addOrUpdateDevice(_ device: CustomWiFiDeviceConfig) {
        if let idx = configs.firstIndex(where: { $0.id == device.id }) {
            configs[idx] = device
        } else {
            configs.append(device)
        }
        saveDevices(configs)
    }

    private static func loadFromStorage(key: String) -> [CustomWiFiDeviceConfig]? {
        guard let data = UserDefaults.standard.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode([CustomWiFiDeviceConfig].self, from: data)
    }

    /// Опрашивает реальный статус Tasmota / Shelly по `statusURL`
    private func probeLiveState(for cfg: CustomWiFiDeviceConfig) async -> Bool? {
        guard let raw = cfg.statusURL?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty,
              let url = URL(string: raw),
              let (data, resp) = try? await session.data(from: url),
              let http = resp as? HTTPURLResponse,
              (200...299).contains(http.statusCode),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let power = json["POWER"] as? String {
            return power.uppercased() == "ON"
        }
        if let ison = json["ison"] as? Bool {
            return ison
        }
        if let output = json["output"] as? Bool {
            return output
        }
        return nil
    }

    public func fetchDevices() async throws -> [SmartDevice] {
        var result: [SmartDevice] = []
        var updatedConfigs = configs
        var didChange = false

        for idx in updatedConfigs.indices {
            var cfg = updatedConfigs[idx]
            if let live = await probeLiveState(for: cfg) {
                if cfg.lastKnownIsOn != live {
                    cfg.lastKnownIsOn = live
                    updatedConfigs[idx] = cfg
                    didChange = true
                }
            }
            let stateStr: String
            if let isOn = cfg.lastKnownIsOn {
                stateStr = isOn ? "on" : "off"
            } else {
                stateStr = "ready"
            }
            result.append(SmartDevice(
                id: backendPrefix + cfg.id,
                name: cfg.name,
                room: cfg.room,
                domain: cfg.domain,
                state: stateStr
            ))
        }

        if didChange {
            saveDevices(updatedConfigs)
        }
        return result
    }

    public func execute(command: SmartHomeCommand) async throws -> Bool {
        guard command.entity_id.hasPrefix(backendPrefix) else { return false }
        let rawId = String(command.entity_id.dropFirst(backendPrefix.count))
        guard let idx = configs.firstIndex(where: { $0.id == rawId }) else { return false }
        let device = configs[idx]

        var targetURLString: String? = nil
        var nextKnownState: Bool? = device.lastKnownIsOn

        switch command.action {
        case "turn_on":
            targetURLString = device.turnOnURL
            nextKnownState = true
        case "turn_off":
            targetURLString = device.turnOffURL
            nextKnownState = false
        case "toggle":
            targetURLString = device.toggleURL ?? device.turnOnURL
            nextKnownState = !(device.lastKnownIsOn ?? false)
        case "set_brightness":
            if let tpl = device.brightnessURLTemplate, let pct = Int(command.value) {
                let clamped = max(0, min(100, pct))
                targetURLString = tpl.replacingOccurrences(of: "{value}", with: "\(clamped)")
                nextKnownState = clamped > 0
            }
        default:
            break
        }

        if let urlStr = targetURLString, !urlStr.isEmpty, let url = URL(string: urlStr) {
            let (_, response) = try await session.data(from: url)
            let ok: Bool
            if let httpResp = response as? HTTPURLResponse {
                ok = (200...299).contains(httpResp.statusCode)
            } else {
                ok = true
            }
            if ok {
                configs[idx].lastKnownIsOn = nextKnownState
                saveDevices(configs)
            }
            return ok
        }

        let shortcutName: String?
        switch command.action {
        case "turn_on", "toggle":
            shortcutName = device.shortcutOnName
        case "turn_off":
            shortcutName = device.shortcutOffName
        default:
            shortcutName = nil
        }

        if let name = shortcutName, !name.isEmpty {
            let ok = await runAppleShortcut(named: name)
            if ok {
                configs[idx].lastKnownIsOn = nextKnownState
                saveDevices(configs)
            }
            return ok
        }

        return false
    }

    @MainActor
    private func runAppleShortcut(named name: String) -> Bool {
        #if os(iOS)
        // Сохраняем озвучку ассистента активной с приглушением фоновых звуков
        let audioSession = AVAudioSession.sharedInstance()
        try? audioSession.setCategory(.playback, options: [.duckOthers, .mixWithOthers])
        try? audioSession.setActive(true)

        guard let encoded = name.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "shortcuts://run-shortcut?name=\(encoded)") else {
            return false
        }
        guard UIApplication.shared.canOpenURL(url) else { return false }
        UIApplication.shared.open(url, options: [:], completionHandler: nil)
        return true
        #else
        return false
        #endif
    }
}

// ============================================================================
// ПУНКТ 3. Нативный Apple HomeKit + Гибридный диспетчер
// ============================================================================

public final class AppleHomeKitBackend: NSObject, SmartHomeBackend, HMHomeManagerDelegate {
    public let backendPrefix = "hk:"
    private let homeManager = HMHomeManager()
    private var isReady = false
    private var readyContinuations: [CheckedContinuation<Void, Never>] = []
    private var serviceMap: [String: HMService] = [:]

    public override init() {
        super.init()
        homeManager.delegate = self
    }

    public func homeManagerDidUpdateHomes(_ manager: HMHomeManager) {
        isReady = true
        let continuations = readyContinuations
        readyContinuations.removeAll()
        for cont in continuations { cont.resume() }
    }

    private func waitUntilReady() async {
        if isReady || !homeManager.homes.isEmpty {
            isReady = true
            return
        }
        await withCheckedContinuation { continuation in
            if isReady || !homeManager.homes.isEmpty {
                isReady = true
                continuation.resume()
            } else {
                readyContinuations.append(continuation)
            }
        }
    }

    public func fetchDevices() async throws -> [SmartDevice] {
        await waitUntilReady()
        var devices: [SmartDevice] = []
        var updatedMap: [String: HMService] = [:]
        let targetHomes = homeManager.primaryHome.map { [$0] } ?? homeManager.homes

        for home in targetHomes {
            for accessory in home.accessories {
                let roomName = accessory.room?.name ?? "Дом"
                for service in accessory.services {
                    guard let domain = mapServiceToDomain(service.serviceType) else { continue }
                    let fullId = backendPrefix + service.uniqueIdentifier.uuidString
                    updatedMap[fullId] = service
                    let displayName = service.name.isEmpty ? accessory.name : service.name
                    devices.append(SmartDevice(id: fullId, name: displayName, room: roomName, domain: domain, state: "ready"))
                }
            }
        }
        self.serviceMap = updatedMap
        return devices
    }

    public func execute(command: SmartHomeCommand) async throws -> Bool {
        guard command.entity_id.hasPrefix(backendPrefix) else { return false }
        if serviceMap.isEmpty { _ = try await fetchDevices() }
        guard let service = serviceMap[command.entity_id] else { return false }

        switch command.action {
        case "turn_on":
            return try await writeCharacteristic(service: service, type: HMCharacteristicTypePowerState, value: true)
        case "turn_off":
            return try await writeCharacteristic(service: service, type: HMCharacteristicTypePowerState, value: false)
        case "set_brightness":
            if let level = Int(command.value) {
                let clamped = max(0, min(100, level))
                _ = try? await writeCharacteristic(service: service, type: HMCharacteristicTypePowerState, value: clamped > 0)
                return try await writeCharacteristic(service: service, type: HMCharacteristicTypeBrightness, value: clamped)
            }
            return false
        case "set_temperature":
            if let temp = Double(command.value) {
                return try await writeCharacteristic(service: service, type: HMCharacteristicTypeTargetTemperature, value: temp)
            }
            return false
        default:
            return false
        }
    }

    private func mapServiceToDomain(_ serviceType: String) -> String? {
        switch serviceType {
        case HMServiceTypeLightbulb: return "light"
        case HMServiceTypeSwitch, HMServiceTypeOutlet: return "switch"
        case HMServiceTypeThermostat, HMServiceTypeHeaterCooler: return "climate"
        case HMServiceTypeWindowCovering: return "cover"
        case HMServiceTypeFan, HMServiceTypeVentilationFan: return "fan"
        default: return nil
        }
    }

    private func writeCharacteristic(service: HMService, type: String, value: Any) async throws -> Bool {
        guard let characteristic = service.characteristics.first(where: { $0.characteristicType == type }) else {
            return false
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            characteristic.writeValue(value) { error in
                if let error = error { continuation.resume(throwing: error) }
                else { continuation.resume() }
            }
        }
        return true
    }
}

public final class CompositeSmartHomeBackend: SmartHomeBackend {
    public let backendPrefix = "composite:"
    private let backends: [SmartHomeBackend]

    public init(backends: [SmartHomeBackend]) {
        self.backends = backends
    }

    public func fetchDevices() async throws -> [SmartDevice] {
        var allDevices: [SmartDevice] = []
        for backend in backends {
            if let list = try? await backend.fetchDevices() {
                allDevices.append(contentsOf: list)
            }
        }
        return allDevices
    }

    public func execute(command: SmartHomeCommand) async throws -> Bool {
        guard command.action != "chat_only", command.entity_id != "none" else {
            return true
        }
        for backend in backends where command.entity_id.hasPrefix(backend.backendPrefix) {
            return try await backend.execute(command: command)
        }
        return false
    }
}

// MARK: - Главный агент умного дома поверх локального LLaMa

public final class HomeAssistantAgent {
    internal let aiEngine: AI
    private let backend: SmartHomeBackend
    private(set) var cachedDevices: [SmartDevice] = []

    public init(aiEngine: AI, backend: SmartHomeBackend) {
        self.aiEngine = aiEngine
        self.backend = backend
    }

    public func syncDevices() async {
        if let list = try? await backend.fetchDevices() {
            self.cachedDevices = list
        }
    }

    private func buildDynamicGBNFGrammar() -> String {
        let escapedIds = cachedDevices.map { dev -> String in
            let safeId = dev.id
                .replacingOccurrences(of: "\\", with: "")
                .replacingOccurrences(of: "\"", with: "")
                .replacingOccurrences(of: "\n", with: "")
                .replacingOccurrences(of: "\r", with: "")
            return "\"\\\"" + safeId + "\\\"\""
        }
        let entityRule = (["\"\\\"none\\\"\""] + escapedIds).joined(separator: " | ")

        return """
        root   ::= "{" ws "\\"action\\":" ws action "," ws "\\"entity_id\\":" ws entity "," ws "\\"value\\":" ws string "," ws "\\"reply\\":" ws string ws "}"
        action ::= "\\"turn_on\\"" | "\\"turn_off\\"" | "\\"toggle\\"" | "\\"set_brightness\\"" | "\\"set_temperature\\"" | "\\"chat_only\\""
        entity ::= \(entityRule)
        string ::= "\\"" ([^"\\\\\\x7F\\x00-\\x1F] | "\\\\" ["\\\\bfnrt])* "\\""
        ws     ::= [ \\t\\n\\r]*
        """
    }

    private func buildSystemPrompt() -> String {
        let devicesList = cachedDevices.map {
            "- \($0.id) | Устройство: \($0.name) | Комната: \($0.room) | Тип: \($0.domain) | Состояние: \($0.state)"
        }.joined(separator: "\n")

        return """
        Ты — локальный голосовой ассистент умного дома на iPhone.
        Твоя задача — распознать команду пользователя и вернуть строгий JSON.

        Доступные устройства в доме:
        \(devicesList.isEmpty ? "(список устройств пуст, используй chat_only)" : devicesList)

        Правила:
        1. Выбери точный entity_id из списка (ориентируйся на название и комнату) и действие (turn_on, turn_off, toggle, set_brightness, set_temperature).
        2. Для set_brightness передай число от 0 до 100 в поле value. Для set_temperature — число градусов (например, "22"). Для остальных действий — "none".
        3. Если это обычный вопрос без управления домом — поставь action = "chat_only", entity_id = "none", value = "none", а в reply напиши полезный ответ.
        4. Поле reply пиши кратко, естественно и по-русски.
        """
    }

    private static func extractJSONObject(from raw: String) -> String {
        guard let start = raw.firstIndex(of: "{"),
              let end = raw.lastIndex(of: "}"),
              start <= end else {
            return raw
        }
        return String(raw[start...end])
    }

    public func handleUserRequest(_ userText: String, completion: @escaping (SmartHomeCommand, Bool) -> Void) {
        guard let llamaModel = aiEngine.model else {
            let fallback = SmartHomeCommand(action: "chat_only", entity_id: "none", value: "none", reply: "Модель не загружена.")
            completion(fallback, false)
            return
        }

        Task {
            if self.cachedDevices.isEmpty {
                await self.syncDevices()
            }

            let sysPrompt = self.buildSystemPrompt()
            let grammar = self.buildDynamicGBNFGrammar()

            self.aiEngine.performWhenIdle { [weak self] in
                guard let self = self else { return }

                llamaModel.generateStructuredJSON(
                    prompt: userText,
                    systemPrompt: sysPrompt,
                    gbnfGrammar: grammar,
                    maxTokens: 192,
                    shouldExit: { [weak self] in
                        self?.aiEngine.flagExit ?? true
                    },
                    onComplete: { jsonString in
                        let cleanJSON = Self.extractJSONObject(from: jsonString)
                        guard let data = cleanJSON.data(using: .utf8),
                              let cmd = try? JSONDecoder().decode(SmartHomeCommand.self, from: data) else {
                            let errCmd = SmartHomeCommand(
                                action: "chat_only",
                                entity_id: "none",
                                value: "none",
                                reply: "Не удалось разобрать команду."
                            )
                            DispatchQueue.main.async { completion(errCmd, false) }
                            return
                        }

                        Task {
                            let success = (try? await self.backend.execute(command: cmd)) ?? false
                            if success && cmd.action != "chat_only" {
                                await self.syncDevices()
                            }
                            await MainActor.run {
                                completion(cmd, success)
                            }
                        }
                    }
                )
            }
        }
    }
}

// ============================================================================
// ПУНКТ 4. Изолированный энергосберегающий микро-движок для HA
// ============================================================================

@MainActor
public final class DedicatedSmartHomeEngine: ObservableObject {
    public static let shared = DedicatedSmartHomeEngine()

    @Published public private(set) var isModelLoaded: Bool = false
    @Published public private(set) var isProcessing: Bool = false
    @Published public private(set) var activeModelFileName: String = ""

    private var dedicatedAI: AI? = nil
    private var dedicatedAgent: HomeAssistantAgent? = nil
    private var loadedModelPath: String = ""
    private var loadedBackendSig: String = ""
    private var idleUnloadTask: Task<Void, Never>? = nil

    private init() {}

    public static func availableCompactModels() -> [(fileName: String, fullPath: String, sizeMB: Int)] {
        var found: [(String, String, Int)] = []
        let fm = FileManager.default

        if let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first {
            let modelsDir = docs.appendingPathComponent("models")
            if let files = try? fm.contentsOfDirectory(atPath: modelsDir.path) {
                for f in files where f.lowercased().hasSuffix(".gguf") && !f.lowercased().contains("mmproj") {
                    let path = modelsDir.appendingPathComponent(f).path
                    let size = (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0
                    found.append((f, path, Int(size / 1_048_576)))
                }
            }
        }

        if let bundlePath = Bundle.main.path(
            forResource: "Pythia410m-V0-Instruct.Q6_K_split.gguf-00001-of-00004",
            ofType: "gguf"
        if let bundlePath = get_path_by_short_name("[DEMO].gguf", dest: "models") {
            let size = (try? fm.attributesOfItem(atPath: bundlePath)[.size] as? Int64) ?? 0
            found.append(("Qwen2.5-0.5B (Встроенная)", bundlePath, Int(size / 1_048_576)))
        }

        return found.sorted { $0.2 < $1.2 }
    }

    public func unloadDedicatedModel() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        dedicatedAI?.stop()
        dedicatedAI?.model?.unload()
        dedicatedAI = nil
        dedicatedAgent = nil
        loadedModelPath = ""
        loadedBackendSig = ""
        isModelLoaded = false
        activeModelFileName = ""
    }

    private func scheduleAutoUnload(afterSeconds seconds: Int) {
        idleUnloadTask?.cancel()
        guard seconds >= 0 else { return }
        let safeDelay = max(seconds, 5)
        idleUnloadTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(safeDelay) * 1_000_000_000)
            guard !Task.isCancelled else { return }
            self?.unloadDedicatedModel()
        }
    }

    public func executeVoiceOrTextCommand(
        _ query: String,
        modelPath: String,
        backend: CompositeSmartHomeBackend,
        backendSignature: String,
        autoUnloadSeconds: Int
    ) async -> (command: SmartHomeCommand, executed: Bool) {
        idleUnloadTask?.cancel()
        isProcessing = true
        defer {
            isProcessing = false
            scheduleAutoUnload(afterSeconds: autoUnloadSeconds)
        }

        if dedicatedAI == nil || loadedModelPath != modelPath || loadedBackendSig != backendSignature {
            unloadDedicatedModel()

            var params = ModelContextParams()
            params.context = 2048
            params.n_batch = 256
            params.n_ubatch = 256
            params.use_metal = true
            params.n_gpu_layers = 99
            params.kv_cache_type = "Q8_0"
            params.use_mtp = false

            let ai = AI(_modelPath: modelPath, _chatName: "smart_home_micro")
            ai.initModel("llama", contextParams: params)
            ai.model?.sampleParams.temp = 0.1

            do {
                try await Task.detached(priority: .userInitiated) {
                    try ai.loadModel_sync()
                }.value
            } catch {
                return (
                    SmartHomeCommand(action: "chat_only", entity_id: "none", value: "none", reply: "Не удалось загрузить микро-модель HA."),
                    false
                )
            }

            let agent = HomeAssistantAgent(aiEngine: ai, backend: backend)
            await agent.syncDevices()

            self.dedicatedAI = ai
            self.dedicatedAgent = agent
            self.loadedModelPath = modelPath
            self.loadedBackendSig = backendSignature
            self.isModelLoaded = true
            self.activeModelFileName = URL(fileURLWithPath: modelPath).lastPathComponent
        }

        guard let agent = dedicatedAgent else {
            return (SmartHomeCommand(action: "chat_only", entity_id: "none", value: "none", reply: "Агент не инициализирован."), false)
        }

        agent.aiEngine.model?.rewindContext(toPos: 0)

        return await withCheckedContinuation { continuation in
            agent.handleUserRequest(query) { cmd, ok in
                continuation.resume(returning: (cmd, ok))
            }
        }
    }
}
