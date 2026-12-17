import Foundation
import Network
import Combine
#if os(iOS)
import UIKit
#endif
#if canImport(MatterSupport)
import MatterSupport
#endif

// MARK: - Модели событий и обнаруженных устройств

public struct LocalWebhookEvent: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: Date
    public let path: String
    public let method: String
    public let payload: String

    public init(timestamp: Date = Date(), path: String, method: String, payload: String) {
        self.timestamp = timestamp
        self.path = path
        self.method = method
        self.payload = payload
    }
}

public struct DiscoveredLANDevice: Identifiable, Equatable, Sendable {
    public enum DeviceBrand: String, CaseIterable, Identifiable, Sendable {
        case shelly = "shelly"
        case yeelight = "yeelight"
        case wled = "wled"
        case hue = "hue"

        public var id: String { rawValue }

        public var bonjourService: String {
            switch self {
            case .shelly: return "_shelly._tcp."
            case .yeelight: return "_yeelight._tcp."
            case .wled: return "_wled._tcp."
            case .hue: return "_hue._tcp."
            }
        }
    }

    public let id: String
    public let brand: DeviceBrand
    public let name: String
    public let host: String?
    public let port: UInt16?
    public let txtRecord: [String: String]

    public init(
        id: String,
        brand: DeviceBrand,
        name: String,
        host: String?,
        port: UInt16?,
        txtRecord: [String: String] = [:]
    ) {
        self.id = id
        self.brand = brand
        self.name = name
        self.host = host
        self.port = port
        self.txtRecord = txtRecord
    }
}

// MARK: - 1. Встроенный локальный HTTP-приёмник событий и OpenAI-совместимый LLM-сервер

/// Встроенный локальный HTTP-приёмник событий и OpenAI-совместимый LLM-сервер (`/v1/chat/completions`, `/v1/models`).
/// Работает на указанном порту (по умолчанию 8080) только пока приложение активно.
@MainActor
public final class LocalBrokerServer: ObservableObject {
    public static let shared = LocalBrokerServer()

    @Published public private(set) var isRunning: Bool = false
    @Published public private(set) var lastError: String?
    @Published public private(set) var recentEvents: [LocalWebhookEvent] = []
    @Published public private(set) var serverAddress: String = ""
    @Published public private(set) var activePort: UInt16 = 8080

    /// Колбэк для мгновенной реакции (например, обновления плитки в `SmartHomeDashboardView`).
    public var onEventReceived: ((LocalWebhookEvent) -> Void)?

    /// Колбэк для обработки `POST /v1/chat/completions`.
    /// Передаёт (userPrompt, systemPrompt, modelName) и возвращает сгенерированный текст ответа.
    public var onChatCompletion: ((_ prompt: String, _ systemPrompt: String?, _ model: String?) async -> String)?

    /// Имя текущей активной модели для `GET /v1/models`.
    public var activeModelIdProvider: (() -> String)?

    private var listener: NWListener?
    private let queue = DispatchQueue(label: "com.llmfarm.localbroker", qos: .utility)
    private let maxStoredEvents = 50

    private init() {}

    /// Запускает HTTP-сервер на заданном TCP-порту.
    public func start(port: UInt16 = 8080) {
        guard !isRunning else { return }
        lastError = nil
        activePort = port

        do {
            guard let nwPort = NWEndpoint.Port(rawValue: port) else {
                lastError = "Некорректный порт: \(port)"
                return
            }

            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true

            let newListener = try NWListener(using: params, on: nwPort)

            newListener.stateUpdateHandler = { [weak self] state in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    switch state {
                    case .ready:
                        self.isRunning = true
                        let ip = Self.getLocalWiFiIPAddress() ?? "127.0.0.1"
                        self.serverAddress = "http://\(ip):\(port)"
                        #if os(iOS)
                        UIApplication.shared.isIdleTimerDisabled = true
                        #endif
                    case .failed(let error):
                        self.isRunning = false
                        self.serverAddress = ""
                        self.lastError = "NWListener failed: \(error.localizedDescription)"
                        #if os(iOS)
                        UIApplication.shared.isIdleTimerDisabled = false
                        #endif
                    case .cancelled:
                        self.isRunning = false
                        self.serverAddress = ""
                        #if os(iOS)
                        UIApplication.shared.isIdleTimerDisabled = false
                        #endif
                    default:
                        break
                    }
                }
            }

            newListener.newConnectionHandler = { [weak self] connection in
                Task { @MainActor [weak self] in
                    self?.handleConnection(connection)
                }
            }

            self.listener = newListener
            newListener.start(queue: queue)
        } catch {
            self.lastError = "Ошибка запуска сервера: \(error.localizedDescription)"
            self.isRunning = false
        }
    }

    /// Останавливает сервер и освобождает порт.
    public func stop() {
        listener?.cancel()
        listener = nil
        isRunning = false
        serverAddress = ""
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = false
        #endif
    }

    /// Возвращает IPv4-адрес устройства в локальной сети Wi-Fi (`en0`).
    public static func getLocalWiFiIPAddress() -> String? {
        var address: String?
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let firstAddr = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }

        for ptr in sequence(first: firstAddr, next: { $0.pointee.ifa_next }) {
            let flags = Int32(ptr.pointee.ifa_flags)
            let addr = ptr.pointee.ifa_addr.pointee
            if (flags & (IFF_UP | IFF_RUNNING | IFF_LOOPBACK)) == (IFF_UP | IFF_RUNNING),
               addr.sa_family == UInt8(AF_INET) {
                let name = String(cString: ptr.pointee.ifa_name)
                if name == "en0" {
                    var hostname = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                    getnameinfo(
                        ptr.pointee.ifa_addr,
                        socklen_t(addr.sa_len),
                        &hostname,
                        socklen_t(hostname.count),
                        nil,
                        0,
                        NI_NUMERICHOST
                    )
                    address = String(cString: hostname)
                    break
                }
            }
        }
        return address
    }

    private func sendHTTPResponse(connection: NWConnection, statusLine: String, jsonBody: String) {
        let response = """
        \(statusLine)\r
        Content-Type: application/json\r
        Content-Length: \(jsonBody.utf8.count)\r
        Connection: close\r
        \r
        \(jsonBody)
        """

        if let responseData = response.data(using: .utf8) {
            connection.send(content: responseData, completion: .contentProcessed { _ in
                connection.cancel()
            })
        } else {
            connection.cancel()
        }
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)

        // Читаем HTTP-запрос целиком до 256 КБ (хватает и для webhook'ов, и для OpenAI-запросов)
        connection.receive(minimumIncompleteLength: 1, maximumLength: 262_144) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }

            if let data, !data.isEmpty, let rawRequest = String(data: data, encoding: .utf8) {
                let parsed = self.parseHTTPRequest(rawRequest)

                if parsed.path == "/health" {
                    self.sendHTTPResponse(
                        connection: connection,
                        statusLine: "HTTP/1.1 200 OK",
                        jsonBody: #"{"status":"ok","app":"LLMFarm"}"#
                    )
                    return
                }

                if parsed.method == "GET" && parsed.path == "/v1/models" {
                    Task { @MainActor [weak self] in
                        let modelId = self?.activeModelIdProvider?() ?? "llmfarm-local"
                        let payload: [String: Any] = [
                            "object": "list",
                            "data": [
                                [
                                    "id": modelId,
                                    "object": "model",
                                    "owned_by": "llmfarm-ios"
                                ]
                            ]
                        ]
                        let jsonData = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
                        let jsonString = String(data: jsonData, encoding: .utf8) ?? #"{"object":"list","data":[]}"#
                        self?.sendHTTPResponse(
                            connection: connection,
                            statusLine: "HTTP/1.1 200 OK",
                            jsonBody: jsonString
                        )
                    }
                    return
                }

                if parsed.method == "POST" && parsed.path == "/v1/chat/completions" {
                    self.handleChatCompletionRequest(body: parsed.body, connection: connection)
                    return
                }

                // Все остальные маршруты обрабатываются как webhook'и умного дома
                let event = LocalWebhookEvent(
                    timestamp: Date(),
                    path: parsed.path,
                    method: parsed.method,
                    payload: parsed.body
                )
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.recentEvents.insert(event, at: 0)
                    if self.recentEvents.count > self.maxStoredEvents {
                        self.recentEvents.removeLast()
                    }
                    self.onEventReceived?(event)
                }

                self.sendHTTPResponse(
                    connection: connection,
                    statusLine: "HTTP/1.1 200 OK",
                    jsonBody: #"{"received":true}"#
                )
                return
            }

            if isComplete || error != nil {
                connection.cancel()
            }
        }
    }

    private func handleChatCompletionRequest(body: String, connection: NWConnection) {
        guard let bodyData = body.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
              let messages = json["messages"] as? [[String: Any]] else {
            sendHTTPResponse(
                connection: connection,
                statusLine: "HTTP/1.1 400 Bad Request",
                jsonBody: #"{"error":{"message":"Invalid JSON or missing messages array"}}"#
            )
            return
        }

        let requestedModel = json["model"] as? String
        var systemPrompt: String? = nil
        var userPrompt = ""

        for msg in messages {
            let role = (msg["role"] as? String) ?? ""
            let content = (msg["content"] as? String) ?? ""
            if role == "system" {
                systemPrompt = content
            } else if role == "user" {
                userPrompt = content
            }
        }

        Task { @MainActor [weak self] in
            guard let self else {
                connection.cancel()
                return
            }

            guard let handler = self.onChatCompletion else {
                self.sendHTTPResponse(
                    connection: connection,
                    statusLine: "HTTP/1.1 503 Service Unavailable",
                    jsonBody: #"{"error":{"message":"No LLM handler attached to LocalBrokerServer"}}"#
                )
                return
            }

            let reply = await handler(userPrompt, systemPrompt, requestedModel)
            let modelName = requestedModel ?? self.activeModelIdProvider?() ?? "llmfarm-local"
            let responseObj: [String: Any] = [
                "id": "chatcmpl-\(UUID().uuidString.prefix(8))",
                "object": "chat.completion",
                "created": Int(Date().timeIntervalSince1970),
                "model": modelName,
                "choices": [
                    [
                        "index": 0,
                        "message": [
                            "role": "assistant",
                            "content": reply
                        ],
                        "finish_reason": "stop"
                    ]
                ]
            ]

            let data = (try? JSONSerialization.data(withJSONObject: responseObj)) ?? Data()
            let jsonStr = String(data: data, encoding: .utf8) ?? "{}"
            self.sendHTTPResponse(
                connection: connection,
                statusLine: "HTTP/1.1 200 OK",
                jsonBody: jsonStr
            )
        }
    }

    private func parseHTTPRequest(_ raw: String) -> (method: String, path: String, body: String) {
        let parts = raw.components(separatedBy: "\r\n\r\n")
        let headerSection = parts.first ?? ""
        let body = parts.count > 1 ? parts.dropFirst().joined(separator: "\r\n\r\n") : ""

        let firstLine = headerSection.components(separatedBy: "\r\n").first ?? ""
        let tokens = firstLine.components(separatedBy: " ")
        let method = tokens.indices.contains(0) ? tokens[0] : "GET"
        let path = tokens.indices.contains(1) ? tokens[1] : "/"

        return (method, path, body.trimmingCharacters(in: .whitespacesAndNewlines))
    }
}

// MARK: - 2. Автопоиск Shelly, Yeelight, WLED и Philips Hue по mDNS

/// Лёгкий Bonjour/mDNS сканер на базе `NWBrowser` для прямых локальных протоколов.
@MainActor
public final class DirectDeviceDiscovery: ObservableObject {
    public static let shared = DirectDeviceDiscovery()

    @Published public private(set) var devices: [DiscoveredLANDevice] = []
    @Published public private(set) var isScanning: Bool = false

    private var browsers: [DiscoveredLANDevice.DeviceBrand: NWBrowser] = [:]
    private let queue = DispatchQueue(label: "com.llmfarm.mdnsdiscovery", qos: .userInitiated)

    private init() {}

    /// Запускает поиск устройств по всем поддерживаемым брендам.
    public func startScanning(brands: [DiscoveredLANDevice.DeviceBrand] = DiscoveredLANDevice.DeviceBrand.allCases) {
        stopScanning()
        devices.removeAll()
        isScanning = true

        for brand in brands {
            let descriptor = NWBrowser.Descriptor.bonjourWithTXTRecord(type: brand.bonjourService, domain: "local.")
            let params = NWParameters()
            params.includePeerToPeer = true

            let browser = NWBrowser(for: descriptor, using: params)
            browser.browseResultsChangedHandler = { [weak self] results, _ in
                Task { @MainActor [weak self] in
                    self?.processResults(results, for: brand)
                }
            }

            browser.start(queue: queue)
            browsers[brand] = browser
        }
    }

    /// Останавливает все активные mDNS-браузеры.
    public func stopScanning() {
        browsers.values.forEach { $0.cancel() }
        browsers.removeAll()
        isScanning = false
    }

    private func processResults(_ results: Set<NWBrowser.Result>, for brand: DiscoveredLANDevice.DeviceBrand) {
        for result in results {
            guard case let .service(name, _, _, _) = result.endpoint else { continue }

            var txtDict: [String: String] = [:]
            if case let .bonjour(record) = result.metadata {
                txtDict = record.dictionary
            }

            let deviceId = "\(brand.rawValue):\(name)"
            let placeholder = DiscoveredLANDevice(
                id: deviceId,
                brand: brand,
                name: name,
                host: nil,
                port: nil,
                txtRecord: txtDict
            )

            Task { @MainActor [weak self] in
                guard let self else { return }
                if !self.devices.contains(where: { $0.id == deviceId }) {
                    self.devices.append(placeholder)
                }
            }

            // Резолвим IP/хост и порт через кратковременное соединение
            resolveEndpoint(result.endpoint, deviceId: deviceId, brand: brand, name: name, txt: txtDict)
        }
    }

    private func resolveEndpoint(
        _ endpoint: NWEndpoint,
        deviceId: String,
        brand: DiscoveredLANDevice.DeviceBrand,
        name: String,
        txt: [String: String]
    ) {
        let connection = NWConnection(to: endpoint, using: .tcp)
        connection.stateUpdateHandler = { [weak self] state in
            guard let self else {
                connection.cancel()
                return
            }
            if case .ready = state, let remote = connection.currentPath?.remoteEndpoint {
                if case let .hostPort(host, port) = remote {
                    let hostString = "\(host)".components(separatedBy: "%").first ?? "\(host)"
                    let resolved = DiscoveredLANDevice(
                        id: deviceId,
                        brand: brand,
                        name: name,
                        host: hostString,
                        port: port.rawValue,
                        txtRecord: txt
                    )
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        if let idx = self.devices.firstIndex(where: { $0.id == deviceId }) {
                            self.devices[idx] = resolved
                        } else {
                            self.devices.append(resolved)
                        }
                    }
                }
                connection.cancel()
            } else if case .failed = state {
                connection.cancel()
            }
        }
        connection.start(queue: queue)
    }
}

// MARK: - 3. Обёртка для Apple MatterSupport (добавление устройств по QR-коду)

/// Ошибки при работе с MatterSupport.
public enum MatterSetupError: LocalizedError {
    case unsupportedOS
    case frameworkUnavailable
    case failed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedOS:
            return "MatterSupport требует iOS 16.1 или выше."
        case .frameworkUnavailable:
            return "Фреймворк MatterSupport недоступен в текущей сборке."
        case .failed(let message):
            return "Ошибка Matter: \(message)"
        }
    }
}

/// Обёртка для вызова системного окна сопряжения Matter-устройств.
/// Требует entitlement `com.apple.developer.matter.allow-setup-payload` в `App.entitlements`.
@MainActor
public final class MatterSetupBridge {
    public static let shared = MatterSetupBridge()
    private init() {}

    /// Открывает системный экран добавления Matter-аксессуара в локальную экосистему.
    /// - Parameters:
    ///   - ecosystemName: Имя экосистемы, отображаемое пользователю в системном диалоге iOS.
    ///   - deviceName: Необязательное предзаполненное имя устройства.
    public func commissionDevice(
        ecosystemName: String = "LLMFarm Home",
        deviceName: String? = nil
    ) async throws {
        #if canImport(MatterSupport)
        guard #available(iOS 16.1, *) else {
            throw MatterSetupError.unsupportedOS
        }
        do {
            let topology = MatterAddDeviceRequest.Topology(
                ecosystemName: ecosystemName,
                homes: []
            )
            let request = MatterAddDeviceRequest(
                topology: topology,
                setupPayload: nil
            )
            _ = deviceName // Можно передать через кастомное расширение MatterAddDeviceExtension
            try await request.perform()
        } catch {
            throw MatterSetupError.failed(error.localizedDescription)
        }
        #else
        throw MatterSetupError.frameworkUnavailable
        #endif
    }
}
