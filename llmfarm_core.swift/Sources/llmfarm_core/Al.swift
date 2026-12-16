import Foundation
#if os(iOS)
import UIKit
#endif

public enum ExceptionCather {
    public static func catchException(_ block: () throws -> Void) throws {
        try block()
    }
}

public typealias ExceptionCatcher = ExceptionCather

public final class AI {
    public var model: LLaMa? = nil
    public var modelPath: String
    public var chatName: String

    private let stateLock = NSLock()
    private var _flagExit: Bool = false
    private var activeGenerationToken: UUID? = nil
    private var isAppInBackground: Bool = false
    private var lifecycleObservers: [NSObjectProtocol] = []

    public var flagExit: Bool {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _flagExit
        }
        set {
            stateLock.lock()
            _flagExit = newValue
            if newValue {
                activeGenerationToken = nil
            }
            stateLock.unlock()
        }
    }

    public var isGenerating: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return activeGenerationToken != nil && !_flagExit
    }

    private let inferenceQueue = DispatchQueue(
        label: "com.llmfarm.core.inference",
        qos: .userInitiated
    )

    public init(_modelPath: String, _chatName: String) {
        self.modelPath = _modelPath
        self.chatName = _chatName
        registerLifecycleObservers()
    }

    deinit {
        for observer in lifecycleObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        lifecycleObservers.removeAll()
    }

    /// На iOS предотвращает аварийное завершение процесса системой (background Metal GPU execution),
    /// мгновенно прерывая активный шаг llama_decode при сворачивании приложения.
    private func registerLifecycleObservers() {
        #if os(iOS)
        let bgObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didEnterBackgroundNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self = self else { return }
            self.stateLock.lock()
            self.isAppInBackground = true
            self._flagExit = true
            self.activeGenerationToken = nil
            self.stateLock.unlock()
        }

        let fgObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self = self else { return }
            self.stateLock.lock()
            self.isAppInBackground = false
            self.stateLock.unlock()
        }

        lifecycleObservers = [bgObserver, fgObserver]
        #endif
    }

    public func initModel(_ inference: String, contextParams: ModelContextParams) {
        let llamaInstance = LLaMa(modelPath: self.modelPath, contextParams: contextParams)
        self.model = llamaInstance
    }

    public func loadModel() {
        guard let mdl = self.model else { return }
        self.flagExit = true
        inferenceQueue.async {
            autoreleasepool {
                mdl.loadModel()
            }
        }
    }

    public func loadModel_sync() throws {
        guard let mdl = self.model else { return }
        self.flagExit = true
        try autoreleasepool {
            try mdl.loadModelSync()
        }
    }

    public func stop() {
        self.flagExit = true
    }

    /// Выполняет операцию на очереди инференса строго после завершения текущего шага генерации.
    public func performWhenIdle(_ work: @escaping () -> Void) {
        inferenceQueue.async {
            autoreleasepool {
                work()
            }
        }
    }

    public func conversation(
        _ message: String,
        _ tokenCallback: @escaping (String, Double) -> Void,
        _ infoCallback: ((String) -> Void)? = nil,
        _ completionCallback: @escaping (String) -> Void,
        system_prompt: String? = nil,
        img_path: String? = nil,
        max_tokens: Int32? = nil
    ) {
        guard let mdl = self.model else {
            completionCallback("")
            return
        }

        // Уникальный токен генерации гарантирует, что отменённый предыдущий поток
        // не возобновит работу при сбросе flagExit для нового запроса.
        let generationToken = UUID()
        stateLock.lock()
        if self.isAppInBackground {
            stateLock.unlock()
            completionCallback("")
            return
        }
        self.activeGenerationToken = generationToken
        self._flagExit = false
        stateLock.unlock()

        inferenceQueue.async { [weak self] in
            autoreleasepool {
                guard let self = self else {
                    completionCallback("")
                    return
                }

                let isCancelled: () -> Bool = { [weak self] in
                    guard let self = self else { return true }
                    self.stateLock.lock()
                    defer { self.stateLock.unlock() }
                    return self._flagExit
                        || self.isAppInBackground
                        || self.activeGenerationToken != generationToken
                }

                if isCancelled() {
                    completionCallback("")
                    return
                }

                infoCallback?("mode=\(mdl.speculativeModeDescription), nPast=\(mdl.nPast)")

                mdl.generate(
                    prompt: message,
                    systemPrompt: system_prompt,
                    maxTokens: max_tokens,
                    shouldExit: isCancelled,
                    onToken: { tokenStr, dt in
                        guard !isCancelled() else { return }
                        tokenCallback(tokenStr, dt)
                    },
                    onComplete: { fullText in
                        self.stateLock.lock()
                        if self.activeGenerationToken == generationToken {
                            self.activeGenerationToken = nil
                        }
                        self.stateLock.unlock()
                        completionCallback(fullText)
                    }
                )
            }
        }
    }
}
