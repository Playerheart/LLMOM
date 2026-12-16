import Foundation
import HomeKit
#if os(iOS)
import UIKit
#endif

// MARK: - Общие модели данных умного дома

public struct SmartDevice: Codable, Identifiable {
    public let id: String          // Уникальный ID с префиксом бэкенда: "ha:...", "wifi:...", "shortcut:...", "hk:..."
    public let name: String        // Человекочитаемое имя: "Люстра", "Торшер", "Чайник"
    public let room: String        // Комната: "Кухня", "Спальня", "Зал"
    public let domain: String      // Тип: "light", "switch", "climate", "cover", "fan", "scene"
    public var state: String       // Текущее состояние: "on", "off", "22.5°C", "ready"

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
    public let value: String       // Параметр (например, "50" для яркости, "23" для термостата или "none")
    public let reply: String       // Естественный ответ пользователю на русском языке
}

public protocol SmartHomeBackend {
    var backendPrefix: String { get }
    func fetchDevices() async throws -> [SmartDevice]
    func execute(command: SmartHomeCommand) async throws -> Bool
}

// ============================================================================
// ПУНКТ 1. Home Assistant REST API Backend (для Wi-Fi устройств через сервер HA)
// ============================================================================

public final class HomeAssistantRESTBackend: SmartHomeBackend {
    public let backendPrefix = "ha:"
    private let baseURL: URL
    private let longLivedToken: String
    private let session: URLSession

    public init(baseURL: URL, longLivedToken: String) {
        self.baseURL = baseURL
        self.longLivedToken = longLivedToken
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 8.0
        self.session = URLSession(configuration: config)
    }

    public func fetchDevices() async throws -> [SmartDevice] {
        let url = baseURL.appendingPathComponent("api/states")
        var req = URLRequest(url: url)
        req.setValue("Bearer \(longLivedToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let (data, _) = try await session.data(for: req)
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
            let area = (attrs["area_name"] as? String) ?? "Дом"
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

/// Описание пользовательского Wi-Fi устройства (Shelly, Tasmota, WLED или сценарий Apple Shortcuts для Tuya / Mi Home)
public struct CustomWiFiDeviceConfig: Codable, Identifiable {
    public let id: String               // Например: "shelly_kitchen"
    public var name: String             // "Подсветка кухни"
    public var room: String             // "Кухня"
    public var domain: String           // "light" | "switch" | "scene"

    // Вариант А: Прямой локальный HTTP-запрос в Wi-Fi сети (Shelly, Tasmota, WLED, ESPHome)
    public var turnOnURL: String?       // Например: "http://192.168.1.45/relay/0?turn=on"
    public var turnOffURL: String?      // Например: "http://192.168.1.45/relay/0?turn=off"
    public var toggleURL: String?       // Например: "http://192.168.1.45/relay/0?turn=toggle"
    public var brightnessURLTemplate: String? // Например: "http://192.168.1.45/light/0?brightness={value}"

    // Вариант Б: Имена быстрых команд Apple Shortcuts (для Tuya / Smart Life, Mi Home, Яндекс)
    public var shortcutOnName: String?  // Например: "Включить розетку в зале"
    public var shortcutOffName: String? // Например: "Выключить розетку в зале"

    public init(
        id: String = UUID().uuidString,
        name: String,
        room: String,
        domain: String = "switch",
        turnOnURL: String? = nil,
        turnOffURL: String? = nil,
        toggleURL: String? = nil,
        brightnessURLTemplate: String? = nil,
        shortcutOnName: String? = nil,
        shortcutOffName: String? = nil
    ) {
        self.id = id
        self.name = name
        self.room = room
        self.domain = domain
        self.turnOnURL = turnOnURL
        self.turnOffURL = turnOffURL
        self.toggleURL = toggleURL
        self.brightnessURLTemplate = brightnessURLTemplate
        self.shortcutOnName = shortcutOnName
        self.shortcutOffName = shortcutOffName
    }
}

public final class DirectWiFiAndShortcutsBackend: SmartHomeBackend {
    public let backendPrefix = "wifi:"
    private let storageKey = "com.llmfarm.custom_wifi_devices_v1"
    private let session: URLSession
    private var configs: [CustomWiFiDeviceConfig] = []

    public init(initialDevices: [CustomWiFiDeviceConfig] = []) {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 4.0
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

    public func fetchDevices() async throws -> [SmartDevice] {
        return configs.map { cfg in
            SmartDevice(
                id: backendPrefix + cfg.id,
                name: cfg.name,
                room: cfg.room,
                domain: cfg.domain,
                state: "ready"
            )
        }
    }

    public func execute(command: SmartHomeCommand) async throws -> Bool {
        guard command.entity_id.hasPrefix(backendPrefix) else { return false }
        let rawId = String(command.entity_id.dropFirst(backendPrefix.count))
        guard let device = configs.first(where: { $0.id == rawId }) else { return false }

        // 1. Проверяем, настроен ли прямой локальный Wi-Fi HTTP URL
        var targetURLString: String? = nil
        switch command.action {
        case "turn_on":
            targetURLString = device.turnOnURL
        case "turn_off":
            targetURLString = device.turnOffURL
        case "toggle":
            targetURLString = device.toggleURL ?? device.turnOnURL
        case "set_brightness":
            if let tpl = device.brightnessURLTemplate, let pct = Int(command.value) {
                let clamped = max(0, min(100, pct))
                targetURLString = tpl.replacingOccurrences(of: "{value}", with: "\(clamped)")
            }
        default:
            break
        }

        if let urlStr = targetURLString, !urlStr.isEmpty, let url = URL(string: urlStr) {
            let (_, response) = try await session.data(from: url)
            if let httpResp = response as? HTTPURLResponse {
                return (200...299).contains(httpResp.statusCode)
            }
            return true
        }

        // 2. Fallback на Apple Shortcuts (для Tuya / Smart Life / Mi Home / Яндекс)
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
            return await runAppleShortcut(named: name)
        }

        return false
    }

    @MainActor
    private func runAppleShortcut(named name: String) -> Bool {
        #if os(iOS)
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
// ПУНКТ 3. Нативный Apple HomeKit + Гибридный диспетчер (объединяет всё вместе)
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

/// Единый гибридный диспетчер: объединяет устройства из Home Assistant, прямого Wi-Fi / Shortcuts и Apple HomeKit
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
    private let aiEngine: AI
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
        let escapedIds = cachedDevices
            .map { "\"\\\"" + $0.id.replacingOccurrences(of: "\"", with: "") + "\\\"\"" }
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
                        guard let data = jsonString.data(using: .utf8),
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
