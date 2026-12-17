import Foundation
import llmfarm_core

// MARK: - Общий протокол инференса (локальный LLaMa + удалённый llama-server)

public enum InferenceBackendKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case local = "local"
    case remote = "remote"
    case auto = "auto" // Если сервер доступен — использовать его, иначе локально

    public var id: String { rawValue }
}

public protocol InferenceEngineProtocol: AnyObject {
    var engineKind: InferenceBackendKind { get }
    var displayName: String { get }
    var isReady: Bool { get }

    var contextParams: ModelContextParams { get set }
    var sampleParams: ModelSampleParams { get set }

    func generate(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int32?,
        shouldExit: @escaping () -> Bool,
        onToken: @escaping (String, Double) -> Void,
        onComplete: @escaping (String) -> Void
    )

    func generateStructuredJSON(
        prompt: String,
        systemPrompt: String?,
        gbnfGrammar: String,
        maxTokens: Int32,
        shouldExit: @escaping () -> Bool,
        onComplete: @escaping (String) -> Void
    )

    func rewindContext(toPos targetPos: Int32)
    func unload()
}

// MARK: - Конформанс локального движка LLaMa (без изменения его логики)

extension LLaMa: InferenceEngineProtocol {
    public var engineKind: InferenceBackendKind { .local }

    public var displayName: String {
        URL(fileURLWithPath: modelPath).lastPathComponent
    }

    public var isReady: Bool {
        model != nil && context != nil
    }
}

// MARK: - Конфигурация удалённого llama-server (LAN / Tailscale / service mode)

public struct RemoteLlamaServerConfig: Codable, Equatable, Sendable {
    public var baseURLString: String
    public var apiKey: String
    public var modelName: String          // Для llama-server service mode / мультимодельного роутера
    public var requestTimeout: TimeInterval
    public var allowInsecureLocalHTTPS: Bool
    public var autoFallbackToLocal: Bool

    public init(
        baseURLString: String = "http://192.168.1.100:8080",
        apiKey: String = "",
        modelName: String = "",
        requestTimeout: TimeInterval = 30.0,
        allowInsecureLocalHTTPS: Bool = true,
        autoFallbackToLocal: Bool = true
    ) {
        self.baseURLString = baseURLString
        self.apiKey = apiKey
        self.modelName = modelName
        self.requestTimeout = requestTimeout
        self.allowInsecureLocalHTTPS = allowInsecureLocalHTTPS
        self.autoFallbackToLocal = autoFallbackToLocal
    }

    public var normalizedBaseURL: URL? {
        var trimmed = baseURLString.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        guard !trimmed.isEmpty else { return nil }
        return URL(string: trimmed)
    }

    private static let storageKey = "com.llmfarm.remote_llama_server_config_v1"

    public static func load() -> RemoteLlamaServerConfig {
        guard let data = UserDefaults.standard.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(RemoteLlamaServerConfig.self, from: data) else {
            return RemoteLlamaServerConfig()
        }
        return decoded
    }

    public func save() {
        if let data = try? JSONEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.storageKey)
        }
    }
}

// MARK: - Делегат доверия локальным HTTPS / Tailscale сертификатам

private final class RemoteLocalHTTPSDelegate: NSObject, URLSessionDelegate {
    private let allowInsecureLocal: Bool

    init(allowInsecureLocal: Bool) {
        self.allowInsecureLocal = allowInsecureLocal
    }

    private func isPrivateHost(_ host: String) -> Bool {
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
        if a == 100 && (64...127).contains(b) { return true } // Tailscale
        return false
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        if allowInsecureLocal,
           challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           let trust = challenge.protectionSpace.serverTrust,
           isPrivateHost(challenge.protectionSpace.host) {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.performDefaultHandling, nil)
        }
    }
}

// MARK: - Удалённый движок поверх llama-server (HTTP SSE / OpenAI-совместимый API)

public final class RemoteLlamaServerEngine: InferenceEngineProtocol {
    public let engineKind: InferenceBackendKind = .remote
    public var contextParams: ModelContextParams
    public var sampleParams: ModelSampleParams
    public var config: RemoteLlamaServerConfig {
        didSet { rebuildSession() }
    }

    private var session: URLSession!
    private var delegate: RemoteLocalHTTPSDelegate!
    private var conversationHistory: [[String: String]] = []
    private let historyLock = NSLock()
    private var activeTask: Task<Void, Never>? = nil

    public var isReady: Bool {
        config.normalizedBaseURL != nil
    }

    public var displayName: String {
        if !config.modelName.isEmpty {
            return config.modelName
        }
        return config.normalizedBaseURL?.host ?? "Remote llama-server"
    }

    public init(
        config: RemoteLlamaServerConfig = .load(),
        contextParams: ModelContextParams = ModelContextParams(),
        sampleParams: ModelSampleParams = ModelSampleParams()
    ) {
        self.config = config
        self.contextParams = contextParams
        self.sampleParams = sampleParams
        rebuildSession()
    }

    private func rebuildSession() {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = max(2.0, config.requestTimeout)
        cfg.timeoutIntervalForResource = max(5.0, config.requestTimeout * 2.0)
        self.delegate = RemoteLocalHTTPSDelegate(allowInsecureLocal: config.allowInsecureLocalHTTPS)
        self.session = URLSession(configuration: cfg, delegate: self.delegate, delegateQueue: nil)
    }

    private func applyAuth(to request: inout URLRequest) {
        let key = config.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
    }

    private func appendHistoryTurn(user: String, assistant: String) {
        historyLock.lock()
        conversationHistory.append(["role": "user", "content": user])
        conversationHistory.append(["role": "assistant", "content": assistant])
        historyLock.unlock()
    }

    /// Проверяет доступность сервера (`GET /health`) и возвращает задержку в миллисекундах.
    public func pingHealth(timeout: TimeInterval = 2.0) async -> (isReachable: Bool, latencyMs: Int?) {
        guard let base = config.normalizedBaseURL else { return (false, nil) }
        let url = base.appendingPathComponent("health")
        var req = URLRequest(url: url)
        req.timeoutInterval = min(config.requestTimeout, timeout)
        applyAuth(to: &req)

        let start = DispatchTime.now()
        guard let (_, resp) = try? await session.data(for: req),
              let http = resp as? HTTPURLResponse,
              (200...299).contains(http.statusCode) else {
            return (false, nil)
        }
        let elapsedNs = DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds
        let ms = Int(Double(elapsedNs) / 1_000_000.0)
        return (true, max(1, ms))
    }

    /// Проверяет доступность сервера (`GET /health`).
    public func checkHealth() async -> Bool {
        await pingHealth(timeout: min(config.requestTimeout, 4.0)).isReachable
    }

    /// Короткий тест скорости для инженерной панели: возвращает TTFT (мс) и tokens/sec.
    public func runQuickBenchmark() async -> (ttftMs: Int, tokensPerSec: Double, ok: Bool) {
        let testStart = DispatchTime.now()
        var firstTokenNs: UInt64? = nil
        var tokenCount = 0

        let result: String = await withCheckedContinuation { continuation in
            self.generate(
                prompt: "Скажи одним коротким предложением: тест пройден.",
                systemPrompt: "Отвечай максимально кратко.",
                maxTokens: 32,
                shouldExit: { false },
                onToken: { _, _ in
                    if firstTokenNs == nil {
                        firstTokenNs = DispatchTime.now().uptimeNanoseconds
                    }
                    tokenCount += 1
                },
                onComplete: { text in
                    continuation.resume(returning: text)
                }
            )
        }

        let endNs = DispatchTime.now().uptimeNanoseconds
        guard !result.isEmpty, tokenCount > 0 else {
            return (0, 0, false)
        }
        let ttftNs = (firstTokenNs ?? endNs) - testStart.uptimeNanoseconds
        let totalSec = max(Double(endNs - (firstTokenNs ?? testStart.uptimeNanoseconds)) / 1_000_000_000.0, 0.001)
        let tps = Double(tokenCount) / totalSec
        return (Int(Double(ttftNs) / 1_000_000.0), tps, true)
    }

    /// Загружает список доступных моделей для `llama-server service mode` (`GET /v1/models`).
    public func fetchAvailableModels() async -> [String] {
        guard let base = config.normalizedBaseURL else { return [] }
        let url = base.appendingPathComponent("v1/models")
        var req = URLRequest(url: url)
        req.timeoutInterval = min(config.requestTimeout, 6.0)
        applyAuth(to: &req)

        guard let (data, resp) = try? await session.data(for: req),
              let http = resp as? HTTPURLResponse,
              (200...299).contains(http.statusCode),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = root["data"] as? [[String: Any]] else {
            return []
        }
        return list.compactMap { $0["id"] as? String }.sorted()
    }

    public func rewindContext(toPos targetPos: Int32) {
        historyLock.lock()
        defer { historyLock.unlock() }
        if targetPos <= 0 {
            conversationHistory.removeAll()
        } else {
            let keepCount = max(0, min(Int(targetPos), conversationHistory.count))
            conversationHistory = Array(conversationHistory.prefix(keepCount))
        }
    }

    public func unload() {
        activeTask?.cancel()
        activeTask = nil
        rewindContext(toPos: 0)
    }

    public func generateStructuredJSON(
        prompt: String,
        systemPrompt: String?,
        gbnfGrammar: String,
        maxTokens: Int32 = 256,
        shouldExit: @escaping () -> Bool,
        onComplete: @escaping (String) -> Void
    ) {
        let prevGrammar = contextParams.grammar_str
        let prevTemp = sampleParams.temp
        contextParams.grammar_str = gbnfGrammar
        sampleParams.temp = min(prevTemp, 0.15)
        defer {
            contextParams.grammar_str = prevGrammar
            sampleParams.temp = prevTemp
        }

        generate(
            prompt: prompt,
            systemPrompt: systemPrompt,
            maxTokens: maxTokens,
            shouldExit: shouldExit,
            onToken: { _, _ in },
            onComplete: onComplete
        )
    }

    public func generate(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int32?,
        shouldExit: @escaping () -> Bool,
        onToken: @escaping (String, Double) -> Void,
        onComplete: @escaping (String) -> Void
    ) {
        activeTask?.cancel()

        guard let base = config.normalizedBaseURL else {
            onComplete("")
            return
        }

        let endpoint = base.appendingPathComponent("v1/chat/completions")
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        applyAuth(to: &req)

        historyLock.lock()
        var messages: [[String: String]] = []
        if let sys = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines), !sys.isEmpty {
            messages.append(["role": "system", "content": sys])
        }
        messages.append(contentsOf: conversationHistory)
        messages.append(["role": "user", "content": prompt])
        historyLock.unlock()

        var body: [String: Any] = [
            "messages": messages,
            "stream": true,
            "temperature": sampleParams.temp,
            "top_p": sampleParams.top_p,
            "top_k": sampleParams.top_k,
            "repeat_penalty": sampleParams.repeat_penalty
        ]
        if let maxTok = maxTokens, maxTok > 0 {
            body["max_tokens"] = maxTok
        } else if contextParams.n_predict > 0 {
            body["max_tokens"] = contextParams.n_predict
        }
        if !config.modelName.isEmpty {
            body["model"] = config.modelName
        }
        if let grammar = contextParams.grammar_str, !grammar.isEmpty {
            body["grammar"] = grammar
        }

        guard let payload = try? JSONSerialization.data(withJSONObject: body) else {
            onComplete("")
            return
        }
        req.httpBody = payload

        activeTask = Task { [weak self] in
            guard let self else { return }
            var fullResponse = ""
            var lastStep = DispatchTime.now()

            do {
                let (bytes, response) = try await self.session.bytes(for: req)
                if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                    onComplete("")
                    return
                }

                for try await line in bytes.lines {
                    if Task.isCancelled || shouldExit() { break }
                    guard line.hasPrefix("data:") else { continue }
                    let rawJSON = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                    if rawJSON == "[DONE]" { break }

                    guard let data = rawJSON.data(using: .utf8),
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                          let choices = obj["choices"] as? [[String: Any]],
                          let delta = choices.first?["delta"] as? [String: Any],
                          let content = delta["content"] as? String,
                          !content.isEmpty else {
                        continue
                    }

                    let now = DispatchTime.now()
                    let dt = Double(now.uptimeNanoseconds - lastStep.uptimeNanoseconds) / 1_000_000_000.0
                    lastStep = now
                    fullResponse += content
                    onToken(content, dt)
                }

                if !fullResponse.isEmpty {
                    self.appendHistoryTurn(user: prompt, assistant: fullResponse)
                }
            } catch {
                // Ошибки сети/отмены возвращают накопленный текст (или пустую строку для автофоллбэка)
            }

            onComplete(fullResponse)
        }
    }
}
