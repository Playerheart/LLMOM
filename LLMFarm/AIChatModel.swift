//
//  AIChatModel.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import SimilaritySearchKit
import llmfarm_core

@MainActor
final class AIChatModel: ObservableObject {

    enum State {
        case none
        case loading
        case ragIndexLoading
        case ragSearch
        case webSearch
        case completed
    }

    @Published var state: State = .none
    @Published var messages: [Message] = []
    @Published var predicting: Bool = false
    @Published var AI_typing: Int = 0
    @Published var statusText: String = ""

    @Published var chat_name: String = "New Chat"
    @Published var model_name: String = ""
    @Published var model_url: String = ""
    @Published var chat_config: [String: Any] = [:]

    @Published var ragEnabled: Bool = false
    @Published var webSearchEnabled: Bool = false
    @Published var ragIndexLoaded: Bool = false
    @Published var isIndexingRAG: Bool = false
    @Published var ragFiles: [URL] = []

    @Published var numberOfTokens: Int = 0
    @Published var total_sec: Double = 0.0
    @Published var start_predicting_time: DispatchTime = DispatchTime.now()
    @Published var first_predicted_token_time: DispatchTime = DispatchTime.now()
    @Published var tok_sec: Double = 0.0

    public var chat: AI?
    public var model_loading: Bool = false
    public var is_mmodal: Bool = false
    public var model_context: Int32 = 4096
    public var model_n_batch: Int32 = 512

    private var currentTask: Task<Void, Never>?
    private var needsHistoryReplay: Bool = false
    private var ragChunkSize: Int = 256
    private var ragChunkOverlap: Int = 100
    private var ragMaxAnswers: Int = 3
    private var ragEmbeddingModel: EmbeddingModelType = .minilmMultiQA
    private var ragSimilarityMetric: SimilarityMetricType = .dotproduct
    private var ragTextSplitter: TextSplitterType = .recursive

    private static let defaultAssistantSystemPrompt = """
    Ты точный и внятный ИИ-ассистент. Отвечай строго на языке пользователя и сразу по сути вопроса, без вступительной воды и лишних повторов. Опирайся на контекст диалога, прикреплённые документы и результаты поиска, не выдумывая несуществующие факты.
    """

    init() {}

    // MARK: - Бюджет контекстного окна под размер model_context

    private struct ContextBudget {
        let webMaxResults: Int
        let webCharsPerSource: Int
        let ragMaxChunks: Int
        let ragCharsPerChunk: Int
        let dialogueHistoryChars: Int
    }

    private func computeContextBudget() -> ContextBudget {
        let ctx = Int(model_context)
        if ctx <= 2048 {
            return ContextBudget(
                webMaxResults: 3,
                webCharsPerSource: 520,
                ragMaxChunks: 2,
                ragCharsPerChunk: 450,
                dialogueHistoryChars: 900
            )
        } else if ctx <= 4096 {
            return ContextBudget(
                webMaxResults: 4,
                webCharsPerSource: 850,
                ragMaxChunks: min(ragMaxAnswers, 3),
                ragCharsPerChunk: 650,
                dialogueHistoryChars: 1600
            )
        } else {
            return ContextBudget(
                webMaxResults: 4,
                webCharsPerSource: 1200,
                ragMaxChunks: max(ragMaxAnswers, 4),
                ragCharsPerChunk: 900,
                dialogueHistoryChars: 2400
            )
        }
    }

    // MARK: - Пути к данным чата и RAG

    var chatDocumentsDirectory: URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let dir = docs.appendingPathComponent("chats/\(chat_name)")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    var ragDirectoryURL: URL? {
        guard let chatDir = chatDocumentsDirectory else { return nil }
        let ragDir = chatDir.appendingPathComponent("rag")
        try? FileManager.default.createDirectory(at: ragDir, withIntermediateDirectories: true)
        return ragDir
    }

    var ragDocsDirectoryURL: URL? {
        guard let ragDir = ragDirectoryURL else { return nil }
        let docsDir = ragDir.appendingPathComponent("docs")
        try? FileManager.default.createDirectory(at: docsDir, withIntermediateDirectories: true)
        return docsDir
    }

    // MARK: - Управление файлами RAG

    func refreshRAGFiles() {
        guard let docsDir = ragDocsDirectoryURL else {
            ragFiles = []
            return
        }
        let items = (try? FileManager.default.contentsOfDirectory(
            at: docsDir,
            includingPropertiesForKeys: [.fileSizeKey, .creationDateKey],
            options: [.skipsHiddenFiles]
        )) ?? []

        ragFiles = items
            .filter { !$0.hasDirectoryPath }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }

    func addRAGFile(from sourceURL: URL) {
        let currentChat = chat_name
        isIndexingRAG = true
        statusText = NSLocalizedString("rag.banner.indexing", comment: "")

        Task {
            let relDir = "chats/\(currentChat)/rag/docs"
            guard let copiedURL = copyDocumentForRAG(from: sourceURL, toRelativeDir: relDir),
                  let ragDir = ragDirectoryURL else {
                await MainActor.run {
                    self.isIndexingRAG = false
                    self.statusText = ""
                }
                return
            }

            await addFileToIndex(
                fileURL: copiedURL,
                ragURL: ragDir,
                currentModel: ragEmbeddingModel,
                comparisonAlgorithm: ragSimilarityMetric,
                chunkMethod: ragTextSplitter,
                customChunkSize: ragChunkSize,
                customChunkOverlap: ragChunkOverlap
            )

            await MainActor.run {
                self.ragIndexLoaded = true
                self.ragEnabled = true
                self.isIndexingRAG = false
                self.statusText = ""
                self.refreshRAGFiles()
            }
        }
    }

    func removeRAGFile(fileName: String) {
        guard let docsDir = ragDocsDirectoryURL,
              let ragDir = ragDirectoryURL else { return }

        let targetFile = docsDir.appendingPathComponent(fileName)
        try? FileManager.default.removeItem(at: targetFile)
        refreshRAGFiles()

        Task {
            _ = await removeFileFromIndex(fileName: fileName, ragURL: ragDir, onlyCheck: false)
            await MainActor.run {
                self.refreshRAGFiles()
                if self.ragFiles.isEmpty {
                    self.ragIndexLoaded = false
                }
            }
        }
    }

    // MARK: - Загрузка конфигурации и модели

    func prepareChat(name: String, config: [String: Any]) {
        self.chat_name = name
        self.chat_config = config
        self.model_name = config["model"] as? String ?? ""

        if let chunk = config["rag_chunk_size"] as? Int { self.ragChunkSize = chunk }
        if let overlap = config["rag_chunk_overlap"] as? Int { self.ragChunkOverlap = overlap }
        if let top = config["rag_max_answers"] as? Int { self.ragMaxAnswers = top }

        refreshRAGFiles()
        load_chat_history()
    }

    func load_model() async -> Bool {
        if chat != nil && state == .completed {
            return true
        }
        guard !model_loading else { return false }

        model_loading = true
        state = .loading
        statusText = NSLocalizedString("chat.status.loadingModel", comment: "")

        let path = resolveModelPath()
        guard !path.isEmpty else {
            model_loading = false
            state = .none
            statusText = ""
            return false
        }

        let aiInstance = AI(_modelPath: path, _chatName: chat_name)
        var params = ModelAndContextParams.default
        if let ctx = chat_config["context"] as? Int32 {
            params.context = ctx
            self.model_context = ctx
        }
        if let batch = chat_config["n_batch"] as? Int32 {
            params.n_batch = batch
            self.model_n_batch = batch
        }
        if let threads = chat_config["threads"] as? Int32 {
            params.n_threads = threads
        }
        if let metal = chat_config["use_metal"] as? Bool {
            params.use_metal = metal
        }
        if let flash = chat_config["flash_attn"] as? Bool {
            params.flash_attn = flash
        }

        let modelInference = chat_config["model_inference"] as? String ?? "llama"
        do {
            try aiInstance.loadModel(ModelInference(rawValue: modelInference) ?? .LLama_cpp, contextParams: params)
            self.chat = aiInstance
            self.model_loading = false
            self.state = .completed
            self.statusText = ""
            self.needsHistoryReplay = !self.messages.isEmpty
            return true
        } catch {
            self.model_loading = false
            self.state = .none
            self.statusText = error.localizedDescription
            return false
        }
    }

    // MARK: - Отправка сообщения, перегенерация и батчинг стриминга

    func regenerateLastResponse() {
        guard !predicting else { return }
        if let last = messages.last, last.sender == .system {
            messages.removeLast()
        }
        guard let lastUser = messages.last,
              (lastUser.sender == .user || lastUser.sender == .user_rag) else {
            return
        }
        let query = lastUser.text
        let attachment = lastUser.attachment
        let attachmentType = lastUser.attachment_type
        messages.removeLast()
        send(message: query, attachment: attachment, attachmentType: attachmentType)
    }

    func send(message text: String, attachment: String? = nil, attachmentType: String? = nil) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        stop_predict()

        let userMsg = Message(
            sender: .user,
            state: .typed,
            text: trimmed,
            tok_sec: 0,
            attachment: attachment,
            attachment_type: attachmentType
        )
        messages.append(userMsg)
        ChatMemoryManager.shared.recordTurn(chatId: chat_name, userMessage: trimmed)

        let assistantPlaceholder = Message(
            sender: .system,
            state: .predicting,
            text: "",
            tok_sec: 0
        )
        messages.append(assistantPlaceholder)
        let assistantIndex = messages.count - 1

        predicting = true
        AI_typing += 1
        numberOfTokens = 0
        total_sec = 0.0
        tok_sec = 0.0

        currentTask = Task {
            let loaded = await load_model()
            guard loaded, let ai = self.chat else {
                await MainActor.run {
                    if assistantIndex < self.messages.count {
                        self.messages[assistantIndex].state = .error
                        self.messages[assistantIndex].text = "Failed to load model."
                    }
                    self.predicting = false
                    self.AI_typing = 0
                    self.statusText = ""
                }
                return
            }

            let budget = self.computeContextBudget()
            let historySnapshot = self.messages
            let chatID = self.chat_name
            let doWeb = self.webSearchEnabled
            let doRag = self.ragEnabled
            let ragDir = self.ragDirectoryURL

            if doWeb || doRag {
                await MainActor.run {
                    self.state = doWeb ? .webSearch : .ragSearch
                    self.statusText = NSLocalizedString(
                        doWeb ? "chat.webSearch.active" : "chat.status.ragSearch",
                        comment: ""
                    )
                }
            }

            // Параллельный сбор контекста из интернета и локальных документов (RAG)
            async let webTask: WebSearchResponse? = {
                guard doWeb else { return nil }
                return await WebSearchService.shared.search(
                    query: trimmed,
                    conversationHistory: historySnapshot,
                    chatId: chatID,
                    maxResults: budget.webMaxResults,
                    maxCharsPerSource: budget.webCharsPerSource
                )
            }()

            async let ragTask: String? = {
                guard doRag, let dir = ragDir else { return nil }
                return await self.retrieveRAGBlock(
                    query: trimmed,
                    history: historySnapshot,
                    chatId: chatID,
                    ragDir: dir,
                    budget: budget
                )
            }()

            let (webResponse, ragBlock) = await (webTask, ragTask)

            var supplementalBlocks: [String] = []
            var sourcesFooter = ""

            // Сохраняем контекст диалога при перезапуске/переключении чата или при активном внешнем поиске
            let shouldInjectDialogueContext = self.needsHistoryReplay || doWeb || doRag
            if shouldInjectDialogueContext {
                let dialogueBlock = ChatMemoryManager.shared.buildDialogueContextForPrompt(
                    messages: historySnapshot,
                    chatId: chatID,
                    maxTurns: self.needsHistoryReplay ? 6 : 3,
                    maxTotalChars: budget.dialogueHistoryChars,
                    includeTurnHistory: self.needsHistoryReplay || historySnapshot.count > 2
                )
                if !dialogueBlock.isEmpty {
                    supplementalBlocks.append(dialogueBlock)
                }
            }

            if let web = webResponse {
                supplementalBlocks.append(web.formattedPromptContext)
                if !web.results.isEmpty {
                    let links = web.results.map { item -> String in
                        let safeTitle = item.title
                            .replacingOccurrences(of: "[", with: "(")
                            .replacingOccurrences(of: "]", with: ")")
                        return "[\(safeTitle) — \(item.domain)](\(item.url))"
                    }
                    sourcesFooter = "

*🔎 «\(web.resolvedQuery)» • Источники: \(links.joined(separator: " · "))*"
                }
            }

            if let rag = ragBlock, !rag.isEmpty {
                supplementalBlocks.append(rag)
            }

            await MainActor.run {
                self.needsHistoryReplay = false
                self.state = .completed
                self.statusText = NSLocalizedString("chat.status.thinking", comment: "")
                self.start_predicting_time = DispatchTime.now()
            }

            let finalPrompt = self.assemblePrompt(
                userQuery: trimmed,
                supplementalContext: supplementalBlocks.joined(separator: "

")
            )

            var accumulated = ""
            var tokenCount = 0
            var lastFlushTime: UInt64 = DispatchTime.now().uptimeNanoseconds
            let flushIntervalNs: UInt64 = 45_000_000 // 45 мс батчинг для плавного UI

            do {
                try await ai.conversation(finalPrompt) { token in
                    if Task.isCancelled { return }
                    tokenCount += 1
                    accumulated += token

                    let now = DispatchTime.now().uptimeNanoseconds
                    if tokenCount == 1 || (now - lastFlushTime >= flushIntervalNs) {
                        lastFlushTime = now
                        let visibleText = self.sanitizeStreamingOutput(accumulated)
                        let countSnapshot = tokenCount
                        Task { @MainActor in
                            if countSnapshot == 1 {
                                self.first_predicted_token_time = DispatchTime.now()
                                self.statusText = ""
                            }
                            if assistantIndex < self.messages.count {
                                self.messages[assistantIndex].text = visibleText
                            }
                            self.numberOfTokens = countSnapshot
                        }
                    }
                }
            } catch {
                if !Task.isCancelled {
                    accumulated += "
[Error: \(error.localizedDescription)]"
                }
            }

            let endTime = DispatchTime.now()
            let elapsed = Double(endTime.uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds) / 1_000_000_000.0
            let speed = elapsed > 0 ? Double(tokenCount) / elapsed : 0.0
            let cleanedAnswer = self.sanitizeFinalOutput(accumulated)

            await MainActor.run {
                self.total_sec = elapsed
                self.tok_sec = speed
                if assistantIndex < self.messages.count {
                    self.messages[assistantIndex].text = cleanedAnswer + sourcesFooter
                    self.messages[assistantIndex].state = .predicted(totalSecond: elapsed)
                    self.messages[assistantIndex].tok_sec = speed
                    self.messages[assistantIndex].tokens_count = tokenCount
                }
                ChatMemoryManager.shared.recordTurn(
                    chatId: self.chat_name,
                    userMessage: trimmed,
                    assistantMessage: cleanedAnswer
                )
                self.predicting = false
                self.AI_typing = 0
                self.statusText = ""
                self.save_chat_history()
            }
        }
    }

    func stop_predict() {
        currentTask?.cancel()
        currentTask = nil
        chat?.flagExit = true
        predicting = false
        AI_typing = 0
        statusText = ""
        if let lastIdx = messages.indices.last, messages[lastIdx].state == .predicting {
            messages[lastIdx].state = .typed
        }
    }

    // MARK: - RAG поиск с резолвингом контекста

    private func retrieveRAGBlock(
        query: String,
        history: [Message],
        chatId: String,
        ragDir: URL,
        budget: ContextBudget
    ) async -> String? {
        if !ragIndexLoaded {
            updateIndexComponents(
                currentModel: ragEmbeddingModel,
                comparisonAlgorithm: ragSimilarityMetric,
                chunkMethod: ragTextSplitter
            )
            await loadExistingIndex(url: ragDir, name: "RAG_index")
            await MainActor.run { self.ragIndexLoaded = true }
        }

        let resolvedRAGQuery = ChatMemoryManager.shared.buildContextualSearchQuery(
            for: query,
            messages: history,
            chatId: chatId
        )

        guard let hits = await searchIndexWithQuery(query: resolvedRAGQuery, top: budget.ragMaxChunks),
              !hits.isEmpty else {
            return nil
        }

        var ragLines = [
            "[DOCUMENT RAG CONTEXT]",
            "Answer the user's question directly using ONLY the document excerpts below. Do not invent facts."
        ]
        for (idx, hit) in hits.enumerated() {
            let sourceName = hit.metadata["source"] ?? "document"
            let excerpt = String(hit.text.prefix(budget.ragCharsPerChunk))
            ragLines.append("(\(idx + 1)) [\(sourceName)]: \(excerpt)")
        }
        return ragLines.joined(separator: "
")
    }

    // MARK: - Очистка стриминга и финального вывода от <think> и стоп-артефактов

    private func sanitizeStreamingOutput(_ raw: String) -> String {
        var text = raw
        text = text.replacingOccurrences(
            of: #"<think>[\s\S]*?</think>"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        if let openThink = text.range(of: "<think>", options: .caseInsensitive) {
            let beforeThink = String(text[..<openThink.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            return beforeThink.isEmpty ? "…" : beforeThink
        }
        return ChatMemoryManager.shared.stripArtifacts(from: text)
    }

    private func sanitizeFinalOutput(_ raw: String) -> String {
        var text = ChatMemoryManager.shared.stripArtifacts(from: raw)

        // Отрезаем случайную генерацию следующей реплики пользователя при отсутствии reverse_prompt
        let turnLeakMarkers = ["
User:", "
USER:", "
Human:", "
Пользователь:"]
        for marker in turnLeakMarkers {
            if let range = text.range(of: marker) {
                text = String(text[..<range.lowerBound])
            }
        }

        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Сборка промпта

    private func assemblePrompt(userQuery: String, supplementalContext: String) -> String {
        let configuredSystem = (chat_config["system_prompt"] as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let effectiveSystem = configuredSystem.isEmpty
            ? Self.defaultAssistantSystemPrompt
            : configuredSystem

        let template = (chat_config["prompt_format"] as? String ?? "{{prompt}}")
        var userPayload = userQuery
        if !supplementalContext.isEmpty {
            userPayload = """
            \(supplementalContext)

            USER QUESTION (answer directly and concisely to the point):
            \(userQuery)
            """
        }

        if template.contains("{{system_prompt}}") {
            return template
                .replacingOccurrences(of: "{{system_prompt}}", with: effectiveSystem)
                .replacingOccurrences(of: "{{prompt}}", with: userPayload)
        } else {
            let combined = "\(effectiveSystem)

\(userPayload)"
            return template.replacingOccurrences(of: "{{prompt}}", with: combined)
        }
    }

    // MARK: - История и пути модели

    private func resolveModelPath() -> String {
        if !model_url.isEmpty && FileManager.default.fileExists(atPath: model_url) {
            return model_url
        }
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return ""
        }
        let candidate = docs.appendingPathComponent("models/\(model_name)").path
        return FileManager.default.fileExists(atPath: candidate) ? candidate : ""
    }

    private struct StoredMessage: Codable {
        let sender: String
        let text: String
        let tok_sec: Double
    }

    func save_chat_history() {
        guard let dir = chatDocumentsDirectory else { return }
        let fileURL = dir.appendingPathComponent("history.json")
        let payload = messages.map { msg -> StoredMessage in
            let role: String
            switch msg.sender {
            case .user: role = "user"
            case .user_rag: role = "user_rag"
            case .system: role = "system"
            }
            return StoredMessage(sender: role, text: msg.text, tok_sec: msg.tok_sec)
        }
        if let encoded = try? JSONEncoder().encode(payload) {
            try? encoded.write(to: fileURL, options: .atomic)
        }
    }

    func load_chat_history() {
        guard let dir = chatDocumentsDirectory else { return }
        let fileURL = dir.appendingPathComponent("history.json")
        if let data = try? Data(contentsOf: fileURL),
           let decoded = try? JSONDecoder().decode([StoredMessage].self, from: data) {
            self.messages = decoded.map { item in
                let sender: Message.Sender
                switch item.sender {
                case "user": sender = .user
                case "user_rag": sender = .user_rag
                default: sender = .system
                }
                return Message(sender: sender, state: .typed, text: item.text, tok_sec: item.tok_sec)
            }
            self.needsHistoryReplay = !self.messages.isEmpty
            ChatMemoryManager.shared.hydrateFromHistory(chatId: self.chat_name, messages: self.messages)
        } else {
            self.messages = []
            self.needsHistoryReplay = false
        }
    }
}
