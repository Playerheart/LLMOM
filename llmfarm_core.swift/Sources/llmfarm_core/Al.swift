import Foundation

public enum ExceptionCather {
    public static func catchException(_ block: () throws -> Void) throws {
        try block()
    }
}

public final class AI {
    public var model: LLaMa? = nil
    public var modelPath: String
    public var chatName: String

    private let exitLock = NSLock()
    private var _flagExit: Bool = false

    public var flagExit: Bool {
        get {
            exitLock.lock()
            defer { exitLock.unlock() }
            return _flagExit
        }
        set {
            exitLock.lock()
            _flagExit = newValue
            exitLock.unlock()
        }
    }

    private let inferenceQueue = DispatchQueue(
        label: "com.llmfarm.core.inference",
        qos: .userInitiated
    )

    public init(_modelPath: String, _chatName: String) {
        self.modelPath = _modelPath
        self.chatName = _chatName
    }

    public func initModel(_ inference: String, contextParams: ModelContextParams) {
        let llamaInstance = LLaMa(modelPath: self.modelPath, contextParams: contextParams)
        self.model = llamaInstance
    }

    public func loadModel() {
        guard let mdl = self.model else { return }
        inferenceQueue.async {
            mdl.loadModel()
        }
    }

    public func loadModel_sync() throws {
        guard let mdl = self.model else { return }
        try mdl.loadModelSync()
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

        self.flagExit = false
        inferenceQueue.async { [weak self] in
            guard let self = self else { return }
            mdl.generate(
                prompt: message,
                systemPrompt: system_prompt,
                maxTokens: max_tokens,
                shouldExit: { [weak self] in
                    self?.flagExit ?? true
                },
                onToken: { tokenStr, dt in
                    tokenCallback(tokenStr, dt)
                },
                onComplete: { fullText in
                    completionCallback(fullText)
                }
            )
        }
    }
}
