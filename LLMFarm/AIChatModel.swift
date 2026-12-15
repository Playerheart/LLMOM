//
//  AIChatModel.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import NaturalLanguage
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA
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

    private struct CachedPrefixPayload {
        let signature: String
        let systemPrompt: String
        let passportBlock: String
    }

    public var chat: AI?
    public var modelURL: String = ""
    public var numberOfTokens = 0
    public var total_sec = 0.0
    public var action_button_icon = "paperplane"
    public var model_loading = false
    public var model_name = ""
    public var chat_name = ""
    public var start_predicting_time = DispatchTime.now()
    public var tok_sec: Double = 0.0
    public var ragIndexLoaded: Bool = false

    private var state_dump_path: String = ""
    private var title_backup = ""
    private let messages_lock = NSLock()
    private let state_lock = NSLock()

    private var activeGenerationID: UUID? = nil

    private var _abortRequestedForCurrentGeneration: Bool = false
    private var abortRequestedForCurrentGeneration: Bool {
        get {
            state_lock.lock()
            defer { state_lock.unlock() }
            return _abortRequestedForCurrentGeneration
        }
        set {
            state_lock.lock()
            _abortRequestedForCurrentGeneration = newValue
            state_lock.unlock()
        }
    }

    private var _loopGuardTriggeredForCurrentGeneration: Bool = false
    private var loopGuardTriggeredForCurrentGeneration: Bool {
        get {
            state_lock.lock()
            defer { state_lock.unlock() }
            return _loopGuardTriggeredForCurrentGeneration
        }
        set {
            state_lock.lock()
            _loopGuardTriggeredForCurrentGeneration = newValue
            state_lock.unlock()
        }
    }

    private var lastTerminationWasLoopOrAbort: Bool = false

    // Интеллектуальный маршрутизатор категорий и состояний
    private let promptRouter = PromptRouter()
    private var activeRouteResult: PromptRouteResult? = nil
    private var baseSampleParams: ModelSampleParams? = nil
    private var activeThinkingState: Bool? = nil
    private var activeSystemRoleSignature: String = ""

    // Семантическая карта диалога и документов
    private let semanticMap = SemanticContextMapManager()
    private var activeTurnUserQuery: String = ""
    private var rawUserInputForRetry: String = ""
    private var emptyGenerationRetryCount: Int = 0
    private var isRetryWithoutColdHistory: Bool = false

    // Кэш стабильного префикса (системный промпт + паспорт активных RAG-документов)
    private var cachedPrefix: CachedPrefixPayload? = nil
    private var lastTurnSnippetSignatures: Set<String> = []
    private var turnsSinceLastHeavyContext: Int = 0
    private var previousTurnTopicLemmas: Set<String> = []
    private var lastUserQueryNormalized: String = ""
    private var nPastBeforeLastTurn: Int32 = 0

    // Состояние Agentic Web Search
    private var agenticProbeActive: Bool = false
    private var agenticProbeBuffer: String = ""
    private var pendingAgenticSearchQuery: String? = nil

    public var ragUrl: URL
    private var ragTop: Int = 3
    private var chunkSize: Int = 900
    private var chunkOverlap: Int = 160
    private var currentModel: EmbeddingModelType = .minilmMultiQA
    private var comparisonAlgorithm: SimilarityMetricType = .dotproduct
    private var chunkMethod: TextSplitterType = .recursive

    @Published var isThinking: Bool = false
    private var answerStarted: Bool = false
    private var thinkBuffer: String = ""
    private var currentStreamedAnswer: String = ""
    private var didResetDiagnosticsAfterThink: Bool = false

    private var lastUIUpdateTime: UInt64 = 0
    private let uiUpdateIntervalNs: UInt64 = 75_000_000

    @Published var predicting = false
    @Published var AI_typing = 0
    @Published var state: State = .none
    @Published var messages: [Message] = []
    @Published var load_progress: Float = 0.0
    @Published var Title: String = ""
    @Published var is_mmodal: Bool = false
    @Published var cur_t_name: String = ""
    @Published var cur_eval_token_num: Int = 0
    @Published var query_tokens_count: Int = 0
    @Published var ragDocuments: [RAGDocumentRecord] = []

    private static let defaultAssistantSystemPrompt =
        "Ты умный, точный и лаконичный ИИ-ассистент. Отвечай строго на русском языке чётко и по делу, оформляя ответ в аккуратный Markdown. Опирайся только на проверенные факты и не выдумывай данные."

    private static let agenticWebSearchSystemInstruction =
        "\n[ПРАВИЛО ВЕБ-ПОИСКА: Если для точного ответа тебе не хватает актуальных событий, свежих курсов/цен или точных дат — не выдумывай, а выведи в самом начале строго одну команду: [SEARCH: точный запрос]. Если твоих знаний достаточно — отвечай сразу по существу без команды.]"

    public init() {
        LocalizationBundle.activate()
        LLaMa.warmUpBackendInBackground()
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
    }

    public func ResetRAGUrl() {
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
        semanticMap.bindStorageDirectory(ragUrl)
    }

    public func invalidatePrefixCache() {
        cachedPrefix = nil
        activeSystemRoleSignature = ""
        lastTurnSnippetSignatures.removeAll()
        turnsSinceLastHeavyContext = 0
        previousTurnTopicLemmas.removeAll()
        promptRouter.resetState()
        activeRouteResult = nil
    }

    private func resolveThinkingModeSetting() -> String {
        if let info = getChatInfo(self.chat_name) {
            if let mode = info["thinking_mode"] as? String {
                return mode.lowercased()
            }
            if let enabled = info["enable_thinking"] as? Bool {
                return enabled ? "always_on" : "auto"
            }
        }
        return "auto"
    }

    private func applyGenerationOverrides(_ overrides: GenerationOverrides) {
        guard let chatModel = self.chat?.model else { return }
        if baseSampleParams == nil {
            baseSampleParams = chatModel.sampleParams
        }
        var updated = baseSampleParams ?? chatModel.sampleParams
        updated.temp = overrides.temperature
        updated.top_p = overrides.topP
        updated.repeat_penalty = overrides.repeatPenalty
        chatModel.sampleParams = updated
        chatModel.contextParams.n_predict = overrides.maxTokens

        let preset = ModelPresetDetector.detect(from: self.model_name, filePath: self.modelURL)
        guard preset.supportsThinking else {
            self.activeThinkingState = false
            return
        }

        let mode = resolveThinkingModeSetting()
        let resolvedThinking: Bool
        switch mode {
        case "always_on":
            resolvedThinking = true
        case "always_off":
            resolvedThinking = false
        default:
            resolvedThinking = overrides.requiresThinking
        }

        if self.activeThinkingState != resolvedThinking {
            self.activeThinkingState = resolvedThinking
            if preset.familyName == "DeepSeek R1" {
                chatModel.contextParams.prompt_format = resolvedThinking
                    ? "<|User|>{{prompt}}<|Assistant|>"
                    : "<|User|>{{prompt}}<|Assistant|><think>\n</think>\n"
            } else {
                chatModel.contextParams.prompt_format = ModelPresetDetector.qwen3PromptFormat(enableThinking: resolvedThinking)
            }
            chatModel.contextParams.auto_chat_template = false

            if chatModel.nPast > 0 {
                chatModel.rewindContext(toPos: 0)
                chatModel.nPast = 0
                self.cachedPrefix = nil
                self.activeSystemRoleSignature = ""
                self.lastUserQueryNormalized = ""
                self.nPastBeforeLastTurn = 0
            }
        }
    }

    private func restoreBaseSampleParamsIfNeeded() {
        if let base = baseSampleParams, let chatModel = self.chat?.model {
            chatModel.sampleParams = base
        }
    }

    private func lastAssistantMessageText() -> String {
        messages_lock.lock()
        defer { messages_lock.unlock() }
        for msg in messages.reversed() {
            if msg.sender == .system {
                let clean = sanitizeAssistantResponse(msg.text)
                if !clean.isEmpty {
                    return clean
                }
            }
        }
        return ""
    }

    private func lastUserMessageBeforeCurrent() -> String {
        messages_lock.lock()
        defer { messages_lock.unlock() }
        var skippedCurrent = false
        for msg in messages.reversed() {
            if msg.sender == .user {
                let clean = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty {
                    if !skippedCurrent {
                        skippedCurrent = true
                        continue
                    }
                    return clean
                }
            }
        }
        return ""
    }

    public func createNewChatSession(
        titlePrefix: String = "RAG",
        icon: String = "doc.text.magnifyingglass"
    ) -> Dictionary<String, String>? {
        self.stop_predict()

        let baseConfig: Dictionary<String, AnyObject> = getChatInfo(self.chat_name)
            ?? getChatInfo("demo")
            ?? [:]

        let formatter = DateFormatter()
        formatter.dateFormat = "dd.MM HH:mm"
        let timeStamp = formatter.string(from: Date())
        let newTitle = "\(titlePrefix) • \(timeStamp)"

        let newChatFileName = "\(titlePrefix.lowercased())_\(UUID().uuidString.prefix(6))"
        var newConfig = baseConfig
        newConfig["title"] = newTitle as AnyObject
        newConfig["icon"] = icon as AnyObject

        let modelName = (newConfig["model"] as? String) ?? self.model_name
        if !modelName.isEmpty {
            newConfig["model"] = modelName as AnyObject
        }

        if let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let chatJsonURL = docsDir.appendingPathComponent("\(newChatFileName).json")
            if let data = try? JSONSerialization.data(withJSONObject: newConfig, options: [.prettyPrinted]) {
                try? data.write(to: chatJsonURL, options: .atomic)
            }
            let chatFolderURL = docsDir.appendingPathComponent("documents").appendingPathComponent(newChatFileName)
            try? FileManager.default.createDirectory(at: chatFolderURL, withIntermediateDirectories: true)
        }

        save_chat_history([], newChatFileName + ".json")

        let selection: Dictionary<String, String> = [
            "chat": newChatFileName,
            "title": newTitle,
            "icon": icon,
            "model": modelName,
            "mmodal": self.is_mmodal ? "1" : "0"
        ]

        let keepLoadedModel = (!self.predicting && self.activeGenerationID == nil && self.chat?.model != nil && self.chat?.model?.context != nil && self.model_name == modelName)
        let existingChat = keepLoadedModel ? self.chat : nil

        self.chat_name = newChatFileName
        self.Title = newTitle
        self.replaceMessagesSafe([])
        self.invalidatePrefixCache()
        self.semanticMap.reset()
        self.state_dump_path = get_state_path_by_chat_name(newChatFileName) ?? ""
        self.ragIndexLoaded = false
        self.emptyGenerationRetryCount = 0
        self.isRetryWithoutColdHistory = false
        self.rawUserInputForRetry = ""
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false
        self.loopGuardTriggeredForCurrentGeneration = false
        self.activeThinkingState = nil

        if let existingChat, let existingModel = existingChat.model {
            existingChat.chatName = newChatFileName
            existingModel.rewindContext(toPos: 0)
            existingModel.nPast = 0
            self.chat = existingChat
        } else {
            self.chat = nil
            self.baseSampleParams = nil
        }

        self.ResetRAGUrl()
        self.AI_typing += 1
        return selection
    }

    public func refreshRAGDocumentsState() async {
        let previousSignature = ragDocuments.map { "\($0.fileName):\($0.isSelected):\($0.charCount)" }.joined(separator: "|")
        ResetRAGUrl()
        guard !self.chat_name.isEmpty else {
            self.ragDocuments = []
            invalidatePrefixCache()
            return
        }
        let docsRelDir = GetRagDirRelPath(chat_name: self.chat_name) + "/docs"
        let records = await syncRAGManifestWithDocs(
            docsRelDir: docsRelDir,
            ragURL: self.ragUrl,
            semanticMap: self.semanticMap
        )
        self.ragDocuments = records

        let nextSignature = records.map { "\($0.fileName):\($0.isSelected):\($0.charCount)" }.joined(separator: "|")
        if previousSignature != nextSignature {
            cachedPrefix = nil
            lastTurnSnippetSignatures.removeAll()
        }
    }

    public func toggleRAGDocumentSelection(fileName: String, isSelected: Bool) {
        ResetRAGUrl()
        let updated = setRAGDocumentSelected(fileName: fileName, isSelected: isSelected, ragURL: self.ragUrl)
        self.ragDocuments = updated
        cachedPrefix = nil
        lastTurnSnippetSignatures.removeAll()
    }

    public func LoadRAGIndex(ragURL: URL) async {
        updateIndexComponents(
            currentModel: self.currentModel,
            comparisonAlgorithm: self.comparisonAlgorithm,
            chunkMethod: self.chunkMethod
        )
        let docsRelDir = GetRagDirRelPath(chat_name: self.chat_name) + "/docs"
        self.ragDocuments = await syncRAGManifestWithDocs(
            docsRelDir: docsRelDir,
            ragURL: ragURL,
            semanticMap: self.semanticMap
        )
        await ensureDocumentsIndexed(ragURL: ragURL, chunkSize: self.chunkSize, chunkOverlap: self.chunkOverlap)
        self.ragIndexLoaded = true
        cachedPrefix = nil
    }

    private func appendMessageSafe(_ message: Message) {
        messages_lock.lock()
        self.messages.append(message)
        messages_lock.unlock()
    }

    private func replaceMessagesSafe(_ newMessages: [Message]) {
        messages_lock.lock()
        self.messages = newMessages
        messages_lock.unlock()
    }

    private func model_load_progress_callback(_ progress: Float) -> Bool {
        DispatchQueue.main.async {
            self.load_progress = progress
        }
        return true
    }

    private func eval_callback(_ t: Int) -> Bool {
        if self.abortRequestedForCurrentGeneration || self.chat?.flagExit == true {
            return true
        }
        if t == 0 {
            DispatchQueue.main.async {
                self.cur_eval_token_num += 1
            }
        }
        return false
    }

    private func after_model_load(
        _ load_result: String,
        in_text: String,
        attachment: String? = nil,
        attachment_type: String? = nil,
        useRag: Bool = false,
        useWebSearch: Bool = false
    ) {
        self.model_loading = false
        guard load_result == "[Done]", let chatModel = self.chat?.model, chatModel.context != nil else {
            self.finish_load(append_err_msg: true, msg_text: "Load Model Error: \(load_result)")
            return
        }

        self.baseSampleParams = chatModel.sampleParams
        self.finish_load()
        var system_prompt: String? = nil
        if chatModel.nPast == 0 {
            let customPrompt = chatModel.contextParams.system_prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil
                : chatModel.contextParams.system_prompt
            let route = promptRouter.route(
                query: in_text,
                previousUserQuery: lastUserMessageBeforeCurrent(),
                previousAssistantAnswer: lastAssistantMessageText(),
                supplementalContext: "",
                customSystemPrompt: customPrompt,
                useRag: useRag,
                consumePendingStates: false
            )
            system_prompt = route.systemPrompt + "\n"
        }
        chatModel.parse_skip_tokens()
        Task {
            await self.Send(
                message: in_text,
                append_user_message: false,
                system_prompt: system_prompt,
                attachment: attachment,
                attachment_type: attachment_type,
                useRag: useRag,
                useWebSearch: useWebSearch
            )
        }
    }

    public func hard_reload_chat() {
        self.stop_predict()
        self.remove_dump_state()
        self.invalidatePrefixCache()
        self.semanticMap.reset()
        self.chat?.model?.contextParams.save_load_state = false
        self.chat = nil
        self.baseSampleParams = nil
        self.activeThinkingState = nil
    }

    public func remove_dump_state() {
        if !self.state_dump_path.isEmpty && FileManager.default.fileExists(atPath: self.state_dump_path) {
            try? FileManager.default.removeItem(atPath: self.state_dump_path)
        }
    }

    public func reload_chat(_ chat_selection: Dictionary<String, String>) {
        self.stop_predict()
        let nextChatName = chat_selection["chat"] ?? "Not selected"
        if self.chat?.chatName != nextChatName {
            self.chat = nil
            self.baseSampleParams = nil
            self.activeThinkingState = nil
            self.invalidatePrefixCache()
            self.semanticMap.reset()
        }
        self.chat_name = nextChatName
        self.Title = chat_selection["title"] ?? ""
        self.is_mmodal = chat_selection["mmodal"] == "1"
        self.emptyGenerationRetryCount = 0
        self.isRetryWithoutColdHistory = false
        self.rawUserInputForRetry = ""
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false
        self.loopGuardTriggeredForCurrentGeneration = false
        self.promptRouter.resetState()
        self.activeRouteResult = nil
        if let chatFile = chat_selection["chat"] {
            replaceMessagesSafe(load_chat_history(chatFile + ".json") ?? [])
        } else {
            replaceMessagesSafe([])
        }
        for msg in self.messages where msg.sender == .user {
            self.promptRouter.seedTopicFromHistory(userQuery: msg.text)
        }
        ChatMemoryManager.shared.syncFromMessagesIfNeeded(chatName: self.chat_name, messages: self.messages)
        self.rebuildSemanticMapFromHistory()
        self.state_dump_path = get_state_path_by_chat_name(chat_name) ?? ""
        ResetRAGUrl()
        self.ragIndexLoaded = false
        self.AI_typing = -Int.random(in: 0..<100000)
        Task {
            await self.refreshRAGDocumentsState()
        }
    }

    private func rebuildSemanticMapFromHistory() {
        var lastUser = ""
        for msg in self.messages.suffix(12) {
            if msg.sender == .user {
                lastUser = msg.text
            } else if msg.sender == .system && !msg.text.isEmpty {
                let clean = sanitizeAssistantResponse(msg.text)
                if !clean.isEmpty {
                    self.semanticMap.indexAssistantResponse(userQuery: lastUser, assistantResponse: clean)
                }
            }
        }
    }

    private func sanitizeChatConfig(_ chat_config: inout Dictionary<String, AnyObject>) {
        #if os(iOS)
        chat_config["mlock"] = false as AnyObject
        #endif

        let fmt = (chat_config["prompt_format"] as? String) ?? ""
        let trimmedFmt = fmt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedFmt.isEmpty && trimmedFmt != "{{prompt}}" {
            chat_config["auto_chat_template"] = false as AnyObject
        }
    }

    private func applyMinP(
        _ chat_config: Dictionary<String, AnyObject>,
        sampleParams: inout ModelSampleParams
    ) {
        if let minPVal = chat_config["min_p"] as? Double {
            sampleParams.min_p = Float(minPVal)
        } else if let minPFloat = chat_config["min_p"] as? Float {
            sampleParams.min_p = minPFloat
        }
    }

    private func applyRecommendedModelPresetsIfNeeded(
        _ chat_config: inout Dictionary<String, AnyObject>,
        modelFileName: String,
        modelFilePath: String
    ) {
        let savedThinking = chat_config["enable_thinking"] as? Bool
        let detected = ModelPresetDetector.detect(
            from: modelFileName,
            filePath: modelFilePath,
            enableThinking: savedThinking
        )

        if chat_config["use_mtp"] == nil {
            chat_config["use_mtp"] = detected.supportsDraftMTP as AnyObject
        }
        if chat_config["draft_n_max"] == nil {
            chat_config["draft_n_max"] = detected.draftNMax as AnyObject
        }
        if chat_config["draft_p_min"] == nil {
            chat_config["draft_p_min"] = detected.draftPMin as AnyObject
        }

        let isReasoningOrMTP = ModelPresetDetector.isSTEMReasoningModel(fileName: modelFileName) || detected.supportsDraftMTP
        if isReasoningOrMTP {
            if chat_config["temp"] == nil {
                chat_config["temp"] = detected.temp as AnyObject
            }
            if chat_config["min_p"] == nil {
                chat_config["min_p"] = detected.minP as AnyObject
            }
            if chat_config["enable_thinking"] == nil {
                chat_config["enable_thinking"] = detected.autoEnableThinking as AnyObject
                if detected.supportsThinking {
                    chat_config["prompt_format"] = ModelPresetDetector.qwen3PromptFormat(enableThinking: detected.autoEnableThinking) as AnyObject
                    chat_config["auto_chat_template"] = false as AnyObject
                }
            } else if let explicitThinking = chat_config["enable_thinking"] as? Bool, detected.supportsThinking {
                let currentFmt = (chat_config["prompt_format"] as? String) ?? ""
                if currentFmt.contains("<|im_start|>assistant") || currentFmt.isEmpty || currentFmt == "{{prompt}}" {
                    chat_config["prompt_format"] = ModelPresetDetector.qwen3PromptFormat(enableThinking: explicitThinking) as AnyObject
                    chat_config["auto_chat_template"] = false as AnyObject
                }
            }
        }
    }

    public func update_chat_params() {
        guard var chat_config = getChatInfo(self.chat?.chatName ?? "") else { return }
        if let modelName = chat_config["model"] as? String,
           let mUrl = get_path_by_short_name(modelName) {
            applyRecommendedModelPresetsIfNeeded(&chat_config, modelFileName: modelName, modelFilePath: mUrl)
        }
        sanitizeChatConfig(&chat_config)
        var sampleParams = get_model_sample_param_by_config(chat_config)
        let contextParams = get_model_context_param_by_config(chat_config)
        applyMinP(chat_config, sampleParams: &sampleParams)
        self.chat?.model?.contextParams = contextParams
        self.chat?.model?.sampleParams = sampleParams
        self.baseSampleParams = sampleParams
        self.activeThinkingState = nil
        self.cachedPrefix = nil
        self.activeSystemRoleSignature = ""
    }

    public func load_model_by_chat_name_prepare(
        _ chat_name: String,
        in_text: String,
        attachment: String? = nil,
        attachment_type: String? = nil
    ) -> Bool? {
        guard var chat_config = getChatInfo(chat_name),
              chat_config["model_inference"] != nil,
              let model = chat_config["model"] as? String else {
            return nil
        }

        self.chat = nil
        self.baseSampleParams = nil
        self.activeThinkingState = nil
        self.activeSystemRoleSignature = ""
        self.cachedPrefix = nil
        self.lastTurnSnippetSignatures.removeAll()
        self.turnsSinceLastHeavyContext = 0
        self.previousTurnTopicLemmas.removeAll()
        self.model_name = model

        guard let m_url = get_path_by_short_name(self.model_name) else {
            return nil
        }
        self.modelURL = m_url

        let modelSizeBytes = fileSize(fromPath: m_url) ?? 0
        let kvType = (chat_config["kv_cache_type"] as? String ?? "Q8_0").uppercased()
        let overheadMB: UInt64 = kvType == "F16" ? 512 : (kvType == "Q4_0" ? 192 : 256)
        if modelSizeBytes > 0 && !MemoryMonitor.canSafelyLoadModel(fileSizeBytes: modelSizeBytes, contextOverheadBytes: overheadMB * 1024 * 1024) {
            let availMB = MemoryMonitor.availableMemoryMB()
            let needMB = Int(modelSizeBytes / (1024 * 1024))
            self.finish_load(
                append_err_msg: true,
                msg_text: "Недостаточно оперативной памяти iOS: доступно \(availMB) МБ, модель требует ~\(needMB) МБ."
            )
            return nil
        }

        applyRecommendedModelPresetsIfNeeded(&chat_config, modelFileName: model, modelFilePath: m_url)
        sanitizeChatConfig(&chat_config)

        var model_sample_param = get_model_sample_param_by_config(chat_config)
        var model_context_param = get_model_context_param_by_config(chat_config)
        applyMinP(chat_config, sampleParams: &model_sample_param)

        if let grammar = chat_config["grammar"] as? String, grammar != "<None>", !grammar.isEmpty {
            model_context_param.grammar_path = get_grammar_path_by_name(grammar)
        }

        self.chunkSize = max(chat_config["chunk_size"] as? Int ?? self.chunkSize, 900)
        self.chunkOverlap = max(chat_config["chunk_overlap"] as? Int ?? self.chunkOverlap, 160)
        self.ragTop = min(max(chat_config["rag_top"] as? Int ?? self.ragTop, 2), 4)
        self.currentModel = getCurrentModelFromStr(chat_config["current_model"] as? String ?? "")
        self.comparisonAlgorithm = getComparisonAlgorithmFromStr(chat_config["comparison_algorithm"] as? String ?? "")
        self.chunkMethod = getChunkMethodFromStr(chat_config["chunk_method"] as? String ?? "")

        self.chat = AI(_modelPath: modelURL, _chatName: chat_name)
        guard let chat = self.chat else { return nil }
        chat.initModel(model_context_param.model_inference, contextParams: model_context_param)
        guard let chatModel = chat.model else { return nil }
        chatModel.sampleParams = model_sample_param
        chatModel.contextParams = model_context_param
        self.baseSampleParams = model_sample_param

        return true
    }

    public func load_model_by_chat_name(
        _ chat_name: String,
        in_text: String,
        attachment: String? = nil,
        attachment_type: String? = nil,
        useRag: Bool = false,
        useWebSearch: Bool = false
    ) -> Bool? {
        self.model_loading = true

        if self.chat?.model?.contextParams.save_load_state == true {
            self.chat?.model?.contextParams.state_dump_path = get_state_path_by_chat_name(chat_name) ?? ""
        }

        self.chat?.model?.modelLoadProgressCallback = { progress in
            self.model_load_progress_callback(progress)
        }
        self.chat?.model?.modelLoadCompleteCallback = { load_result in
            self.chat?.model?.evalCallback = self.eval_callback
            self.after_model_load(
                load_result,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type,
                useRag: useRag,
                useWebSearch: useWebSearch
            )
        }
        self.chat?.loadModel()

        return true
    }

    private func update_last_message(_ message: inout Message, force: Bool = false) {
        let now = DispatchTime.now().uptimeNanoseconds
        if !force && (now - lastUIUpdateTime) < uiUpdateIntervalNs {
            return
        }
        lastUIUpdateTime = now
        messages_lock.lock()
        if !messages.isEmpty {
            messages[messages.endIndex - 1] = message
        }
        messages_lock.unlock()
        self.AI_typing += 1
    }

    public func save_chat_history_and_state() {
        save_chat_history(self.messages, self.chat_name + ".json")
        self.chat?.model?.save_state()
    }

    private func resetThinkingState() {
        self.isThinking = false
        self.answerStarted = false
        self.thinkBuffer = ""
        self.currentStreamedAnswer = ""
        self.didResetDiagnosticsAfterThink = false
        self.agenticProbeActive = false
        self.agenticProbeBuffer = ""
        self.pendingAgenticSearchQuery = nil
    }

    private func handleTruncatedThinkingFallbackIfNeeded(
        generationID: UUID,
        rawText: String,
        sourcesFooter: String
    ) -> Bool {
        guard !self.abortRequestedForCurrentGeneration,
              let chatObj = self.chat,
              let chatModel = chatObj.model else {
            return false
        }

        let trimmedRaw = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasOpenThinkWithoutClose = trimmedRaw.contains("<think>") && !trimmedRaw.contains("</think>")
        let visibleAfterSanitize = self.sanitizeAssistantResponse(trimmedRaw)
        guard hasOpenThinkWithoutClose && visibleAfterSanitize.isEmpty && !trimmedRaw.isEmpty else {
            return false
        }

        let thoughtContent = trimmedRaw
            .replacingOccurrences(of: "<think>", with: "")
            .replacingOccurrences(of: "</think>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let condensedThoughts = String(thoughtContent.suffix(900))

        self.activeThinkingState = false
        let preset = ModelPresetDetector.detect(from: self.model_name, filePath: self.modelURL)
        if preset.supportsThinking {
            chatModel.contextParams.prompt_format = preset.familyName == "DeepSeek R1"
                ? "<|User|>{{prompt}}<|Assistant|><think>\n</think>\n"
                : ModelPresetDetector.qwen3PromptFormat(enableThinking: false)
            chatModel.contextParams.auto_chat_template = false
        }
        chatModel.rewindContext(toPos: 0)
        chatModel.nPast = 0
        chatModel.contextParams.n_predict = 650
        self.resetThinkingState()

        let recoveryPrompt = """
        Задача пользователя: \(self.activeTurnUserQuery)
        Ключевые выкладки из черновика расчёта:
        \(condensedThoughts)

        Сразу сформулируй чёткий, полный и готовый итоговый ответ для пользователя на русском языке без внутренних рассуждений.
        """

        let streamLock = NSLock()
        var bufferedFallback = ""
        var completedFallback = ""

        chatObj.conversation(
            recoveryPrompt,
            { [weak self] str, time in
                guard let self = self else { return }
                let shouldBreakLoop = InferenceDiagnosticsManager.shared.recordToken(str)
                streamLock.lock()
                bufferedFallback += str
                streamLock.unlock()

                if shouldBreakLoop {
                    self.loopGuardTriggeredForCurrentGeneration = true
                    chatObj.flagExit = true
                }

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID, !self.abortRequestedForCurrentGeneration else {
                        return
                    }
                    if shouldBreakLoop {
                        self.stop_predict()
                        return
                    }
                    self.messages_lock.lock()
                    guard var msgCopy = self.messages.last else {
                        self.messages_lock.unlock()
                        return
                    }
                    self.messages_lock.unlock()
                    _ = self.process_predicted_str(str, time, &msgCopy, generationID: generationID)
                }
            },
            nil,
            { [weak self] finalStr in
                guard let self = self else { return }
                streamLock.lock()
                completedFallback = finalStr
                let fallbackText = completedFallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? bufferedFallback
                    : completedFallback
                streamLock.unlock()

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID else { return }
                    self.finalizeGeneration(
                        generationID: generationID,
                        completionText: fallbackText,
                        sourcesFooter: sourcesFooter,
                        reason: "Completed (ThinkingFallback)",
                        isError: false,
                        allowRetryOnEmpty: false,
                        allowThinkingFallback: false
                    )
                }
            },
            system_prompt: self.activeRouteResult?.systemPrompt,
            img_path: nil,
            max_tokens: 650
        )

        return true
    }

    private func finalizeGeneration(
        generationID: UUID,
        completionText: String = "",
        sourcesFooter: String = "",
        reason: String = "Completed",
        isError: Bool = false,
        allowRetryOnEmpty: Bool = true,
        allowThinkingFallback: Bool = true
    ) {
        guard self.activeGenerationID == generationID else { return }

        if !isError && allowThinkingFallback && !self.abortRequestedForCurrentGeneration && !self.loopGuardTriggeredForCurrentGeneration {
            if self.handleTruncatedThinkingFallbackIfNeeded(
                generationID: generationID,
                rawText: completionText,
                sourcesFooter: sourcesFooter
            ) {
                return
            }
        }

        self.activeGenerationID = nil
        let wasUserAborted = self.abortRequestedForCurrentGeneration
        let wasLoopGuard = self.loopGuardTriggeredForCurrentGeneration
        self.abortRequestedForCurrentGeneration = false
        self.loopGuardTriggeredForCurrentGeneration = false
        self.restoreBaseSampleParamsIfNeeded()

        if wasUserAborted || wasLoopGuard || reason.contains("LoopGuard") {
            self.lastTerminationWasLoopOrAbort = true
        }

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds) / 1_000_000_000
        self.total_sec = max(elapsed, 0.001)
        let generatedCount = self.numberOfTokens
        let speed = Double(generatedCount) / self.total_sec

        let currentRoute = self.activeRouteResult
        var finalizedMessage: Message?
        var isEmptyOutput = false

        messages_lock.lock()
        if !messages.isEmpty {
            let idx = messages.endIndex - 1
            let streamedBase = self.currentStreamedAnswer.isEmpty ? messages[idx].text : self.currentStreamedAnswer
            let rawBase = completionText.count >= streamedBase.count
                ? completionText
                : streamedBase
            var cleanedText = self.sanitizeAssistantResponse(rawBase)

            if cleanedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && generatedCount == 0 && !isError && !wasUserAborted {
                isEmptyOutput = true
                messages.removeLast()
            } else {
                if !isError && !wasUserAborted && !wasLoopGuard && currentRoute?.offersDetailedBreakdown == true {
                    let lowerClean = cleanedText.lowercased()
                    if !lowerClean.contains("подробн") && !lowerClean.contains("пошагов") {
                        cleanedText += "\n\nСделать подробный пошаговый разбор?"
                    }
                }

                if !cleanedText.isEmpty && !sourcesFooter.isEmpty {
                    cleanedText += sourcesFooter
                }
                messages[idx].text = cleanedText
                messages[idx].tokens_count = generatedCount
                messages[idx].tok_sec = speed
                if isError {
                    messages[idx].state = .error
                } else {
                    messages[idx].state = .predicted(totalSecond: self.total_sec)
                }
                finalizedMessage = messages[idx]
            }
        }
        messages_lock.unlock()

        self.predicting = false
        self.tok_sec = speed
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        self.AI_typing += 1
        self.resetThinkingState()

        if isEmptyOutput {
            let finalReason = "EmptyOutput_0Tokens"
            InferenceDiagnosticsManager.shared.finishSession(
                reason: finalReason,
                durationSec: self.total_sec
            )
            if allowRetryOnEmpty && self.emptyGenerationRetryCount < 1 {
                self.emptyGenerationRetryCount += 1
                self.isRetryWithoutColdHistory = true
                let retryQuery = self.rawUserInputForRetry.isEmpty ? self.activeTurnUserQuery : self.rawUserInputForRetry
                let shouldUseRagRetry = !self.ragDocuments.filter({ $0.isSelected }).isEmpty && currentRoute?.category != .greetingCasual
                if let existingModel = self.chat?.model {
                    existingModel.rewindContext(toPos: 0)
                    existingModel.nPast = 0
                    self.promptRouter.resetState()
                    self.cachedPrefix = nil
                    self.activeSystemRoleSignature = ""
                    self.lastUserQueryNormalized = ""
                    self.nPastBeforeLastTurn = 0
                    self.lastTerminationWasLoopOrAbort = true
                }
                if !retryQuery.isEmpty {
                    Task {
                        try? await Task.sleep(nanoseconds: 120_000_000)
                        await self.Send(
                            message: retryQuery,
                            append_user_message: false,
                            system_prompt: nil,
                            useRag: shouldUseRagRetry,
                            useWebSearch: false
                        )
                    }
                    return
                }
            }
            self.isRetryWithoutColdHistory = false
            self.state = .completed
            return
        }

        self.emptyGenerationRetryCount = 0
        self.isRetryWithoutColdHistory = false
        self.state = isError ? .none : .completed

        if let last_message = finalizedMessage {
            let cleanFinal = last_message.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanFinal.isEmpty {
                ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: cleanFinal)
                if currentRoute?.category != .greetingCasual && currentRoute?.category != .detailedBreakdownYes {
                    self.semanticMap.indexAssistantResponse(userQuery: self.activeTurnUserQuery, assistantResponse: cleanFinal)
                }

                if !isError && !wasUserAborted && !wasLoopGuard && currentRoute?.offersDetailedBreakdown == true {
                    let sourceQ = currentRoute?.effectiveQuery ?? self.activeTurnUserQuery
                    self.promptRouter.recordCalculationOffer(sourceQuery: sourceQ, answerText: cleanFinal)
                } else if !isError && !wasUserAborted {
                    self.promptRouter.clearBreakdownOffer()
                }
            }
            VoiceAssistantManager.shared.appendStreamingText(last_message.text, messageID: last_message.id, isFinal: true)
        }

        let resolvedReason: String
        if wasLoopGuard {
            resolvedReason = "LoopGuard: Stopped"
        } else if wasUserAborted {
            resolvedReason = "Stopped (user)"
        } else {
            resolvedReason = reason
        }

        InferenceDiagnosticsManager.shared.finishSession(
            reason: resolvedReason,
            durationSec: self.total_sec
        )
        self.save_chat_history_and_state()

        if isError {
            self.chat = nil
            self.baseSampleParams = nil
            self.activeThinkingState = nil
            self.invalidatePrefixCache()
        }
    }

    public func stop_predict(is_error: Bool = false) {
        self.abortRequestedForCurrentGeneration = true
        self.chat?.flagExit = true
        VoiceAssistantManager.shared.stopSpeaking()

        if let genID = self.activeGenerationID {
            let reasonStr = is_error
                ? "Error / Aborted"
                : (self.loopGuardTriggeredForCurrentGeneration ? "LoopGuard: Stopped" : "Stopped (stop_word or user)")
            self.finalizeGeneration(
                generationID: genID,
                reason: reasonStr,
                isError: is_error,
                allowRetryOnEmpty: false,
                allowThinkingFallback: false
            )
            return
        }

        self.restoreBaseSampleParamsIfNeeded()
        self.predicting = false
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        self.AI_typing = 0
        self.resetThinkingState()
        if is_error {
            self.chat = nil
            self.baseSampleParams = nil
            self.activeThinkingState = nil
            self.invalidatePrefixCache()
        }
    }

    public func check_stop_words(_ token: String, _ message_text: inout String) -> Bool {
        for stop_word in self.chat?.model?.contextParams.reverse_prompt ?? [] {
            if token == stop_word || message_text.hasSuffix(stop_word) {
                if !stop_word.isEmpty && message_text.count >= stop_word.count {
                    message_text.removeLast(stop_word.count)
                }
                return false
            }
        }
        return true
    }

    private func handleAgenticProbeToken(_ piece: String, message: inout Message) -> Bool {
        guard self.agenticProbeActive else { return false }

        self.agenticProbeBuffer += piece
        let trimmed = self.agenticProbeBuffer.trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed.contains("<think>") && !trimmed.contains("</think>") {
            return true
        }

        let afterThink: String
        if let closeRange = trimmed.range(of: "</think>") {
            afterThink = String(trimmed[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            afterThink = trimmed
        }

        if afterThink.isEmpty {
            return true
        }

        let upper = afterThink.uppercased()
        if upper.hasPrefix("[SEARCH:") {
            if let endBracket = afterThink.firstIndex(of: "]") {
                let startIdx = afterThink.index(afterThink.startIndex, offsetBy: 8)
                let extractedQuery = String(afterThink[startIdx..<endBracket]).trimmingCharacters(in: .whitespacesAndNewlines)
                self.agenticProbeActive = false
                self.agenticProbeBuffer = ""
                if !extractedQuery.isEmpty {
                    self.pendingAgenticSearchQuery = extractedQuery
                    self.chat?.flagExit = true
                }
            }
            return true
        }

        let targetPrefix = "[SEARCH:"
        if upper.count < targetPrefix.count && targetPrefix.hasPrefix(upper) {
            return true
        }

        let flushed = self.agenticProbeBuffer
        self.agenticProbeActive = false
        self.agenticProbeBuffer = ""
        self.currentStreamedAnswer += flushed
        message.state = .predicting
        message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
        update_last_message(&message, force: true)
        VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
        return true
    }

    public func process_predicted_str(_ str: String, _ time: Double, _ message: inout Message, generationID: UUID) -> Bool {
        guard self.activeGenerationID == generationID, !self.abortRequestedForCurrentGeneration else {
            return false
        }

        var candidateText = self.currentStreamedAnswer + str
        let check = check_stop_words(str, &candidateText)
        if !check {
            self.currentStreamedAnswer = candidateText
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: true)
            self.stop_predict()
            return false
        }
        if self.chat?.flagExit == true || self.chat_name != self.chat?.chatName {
            return false
        }

        self.numberOfTokens += 1

        if self.agenticProbeActive {
            return handleAgenticProbeToken(str, message: &message)
        }

        if self.answerStarted {
            self.currentStreamedAnswer += str

            if let closeRange = self.currentStreamedAnswer.range(of: "</think>") {
                let afterClose = String(self.currentStreamedAnswer[closeRange.upperBound...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                self.currentStreamedAnswer = afterClose
                self.isThinking = false
                if !self.didResetDiagnosticsAfterThink {
                    self.didResetDiagnosticsAfterThink = true
                    InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
                }
                message.state = .predicting
                message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
                update_last_message(&message, force: true)
                VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
                return true
            }

            if self.currentStreamedAnswer.contains("<think>") {
                self.currentStreamedAnswer = self.currentStreamedAnswer.replacingOccurrences(of: "<think>", with: "")
            }

            message.state = .predicting
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message)
            VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
            return true
        }

        self.thinkBuffer += str

        if let range = self.thinkBuffer.range(of: "</think>") {
            self.answerStarted = true
            self.isThinking = false
            if !self.didResetDiagnosticsAfterThink {
                self.didResetDiagnosticsAfterThink = true
                InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
            }
            let after = String(self.thinkBuffer[range.upperBound...])
            self.thinkBuffer = ""
            self.currentStreamedAnswer = after.trimmingCharacters(in: .whitespacesAndNewlines)
            message.state = .predicting
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: true)
            VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
            return true
        }

        if self.thinkBuffer.contains("<think>") {
            if !self.isThinking {
                self.isThinking = true
            }
            message.state = .predicting
            message.text = ""
            return true
        }

        let trimmedBuf = self.thinkBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        let couldBeThink = trimmedBuf.hasPrefix("<") && "<think>".hasPrefix(trimmedBuf)

        if !couldBeThink {
            self.answerStarted = true
            let flushed = self.thinkBuffer
            self.thinkBuffer = ""
            self.currentStreamedAnswer += flushed
            message.state = .predicting
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: true)
            VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
            return true
        }

        return true
    }

    private func normalizeLatexDelimiters(_ text: String, isFinal: Bool) -> String {
        var normalized = text
            .replacingOccurrences(of: "\\[", with: "\n$$\n")
            .replacingOccurrences(of: "\\]", with: "\n$$\n")
            .replacingOccurrences(of: "\\(", with: "$")
            .replacingOccurrences(of: "\\)", with: "$")

        if let backtickMathRegex = try? NSRegularExpression(pattern: #"`(\${1,2}[^`\n]+\${1,2})`"#) {
            let range = NSRange(normalized.startIndex..., in: normalized)
            normalized = backtickMathRegex.stringByReplacingMatches(in: normalized, range: range, withTemplate: "$1")
        }

        let blockCount = normalized.components(separatedBy: "$$").count - 1
        if blockCount % 2 != 0 {
            normalized += "\n$$"
        }

        let withoutBlocks = normalized.replacingOccurrences(of: "$$", with: "")
        let inlineDollarCount = withoutBlocks.filter { $0 == "$" }.count
        if inlineDollarCount % 2 != 0 {
            if isFinal {
                if let lastDollar = normalized.lastIndex(of: "$") {
                    normalized.remove(at: lastDollar)
                }
            } else {
                normalized += "$"
            }
        }

        return normalized
    }

    private func formatStreamingMarkdown(_ raw: String) -> String {
        var text = normalizeLatexDelimiters(raw, isFinal: false)

        let fenceCount = text.components(separatedBy: "```").count - 1
        if fenceCount % 2 != 0 {
            text += "\n```"
            return text
        }

        let singleTicks = text.filter { $0 == "`" }.count - (fenceCount * 3)
        if singleTicks % 2 != 0 {
            text += "`"
        }

        let boldMarkers = text.components(separatedBy: "**").count - 1
        if boldMarkers % 2 != 0 {
            if text.hasSuffix("*") && !text.hasSuffix("**") {
                text += "*"
            } else {
                text += "**"
            }
        }

        if let lastLine = text.components(separatedBy: "\n").last {
            let trimmedLine = lastLine.trimmingCharacters(in: .whitespaces)
            let lineWithoutBullet = trimmedLine.hasPrefix("* ") ? String(trimmedLine.dropFirst(2)) : trimmedLine
            let withoutBold = lineWithoutBullet.replacingOccurrences(of: "**", with: "")
            let singleStars = withoutBold.filter { $0 == "*" }.count
            if singleStars % 2 != 0 {
                text += "*"
            }
        }

        return text
    }

    private func computeRemainingContextBudgetChars(
        contextTotal: Int32,
        nPast: Int32,
        reserveForReplyTokens: Int = 512
    ) -> Int {
        let totalTokens = max(Int(contextTotal), 512)
        let usedTokens = max(Int(nPast), 0)
        let availableTokens = max(160, totalTokens - usedTokens - reserveForReplyTokens)
        let avgCharsPerToken = 2.25
        let rawChars = Int(Double(availableTokens) * avgCharsPerToken)
        return min(max(rawChars, 420), 4400)
    }

    private func updateTopicShiftAndResetCacheIfNeeded(for query: String) {
        let currentLemmas = promptRouter.extractTopicLemmas(from: query)
        defer {
            if !currentLemmas.isEmpty {
                previousTurnTopicLemmas = currentLemmas
            }
        }
        guard !previousTurnTopicLemmas.isEmpty, !currentLemmas.isEmpty else { return }
        let intersection = previousTurnTopicLemmas.intersection(currentLemmas).count
        let unionCount = max(previousTurnTopicLemmas.union(currentLemmas).count, 1)
        let jaccardSimilarity = Double(intersection) / Double(unionCount)
        if jaccardSimilarity < 0.15 {
            self.lastTurnSnippetSignatures.removeAll()
            self.turnsSinceLastHeavyContext = 0
        }
    }

    private func resolveCachedPrefix(
        rawSystemPrompt: String?,
        includeWebSearchInstruction: Bool,
        maxSystemChars: Int,
        activeDocs: [RAGDocumentRecord],
        passportBudgetChars: Int
    ) -> (systemPrompt: String?, passportBlock: String) {
        var baseSys = self.trimSystemPrompt(rawSystemPrompt, maxChars: maxSystemChars) ?? ""
        if includeWebSearchInstruction {
            if baseSys.isEmpty {
                baseSys = Self.defaultAssistantSystemPrompt + Self.agenticWebSearchSystemInstruction
            } else if !baseSys.contains("[ПРАВИЛО ВЕБ-ПОИСКА:") {
                baseSys += Self.agenticWebSearchSystemInstruction
            }
        }

        let docsSig = activeDocs
            .map { "\($0.fileName)#\($0.charCount)#\($0.passportSummary.hashValue)" }
            .joined(separator: ";")
        let signature = "\(baseSys.hashValue)|\(docsSig)|\(passportBudgetChars)"

        if let cached = self.cachedPrefix, cached.signature == signature {
            return (
                systemPrompt: cached.systemPrompt.isEmpty ? nil : cached.systemPrompt,
                passportBlock: cached.passportBlock
            )
        }

        var passportParts: [String] = []
        var used = 0
        for doc in activeDocs {
            let trimmedPassport = self.trimContextPayload(doc.passportSummary, maxChars: max(220, passportBudgetChars / max(activeDocs.count, 1)))
            if !trimmedPassport.isEmpty && used + trimmedPassport.count + 8 <= passportBudgetChars {
                passportParts.append(trimmedPassport)
                used += trimmedPassport.count + 8
            }
        }

        let builtPassport = passportParts.joined(separator: "\n\n")
        self.cachedPrefix = CachedPrefixPayload(
            signature: signature,
            systemPrompt: baseSys,
            passportBlock: builtPassport
        )
        return (
            systemPrompt: baseSys.isEmpty ? nil : baseSys,
            passportBlock: builtPassport
        )
    }

    private func shouldOfferAgenticWebSearch(for query: String) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if lower.count < 8 { return false }

        let externalFactMarkers = [
            "курс", "цена", "стоимость", "погода", "новости", "события", "выиграл", "счёт",
            "закон", "приказ", "кодекс", "статья", "когда вышел", "релиз", "версия",
            "кто такой", "кто такая", "где находится", "адрес", "телефон", "сайт",
            "2024", "2025", "2026", "сегодня", "вчера", "сейчас", "актуальн", "последн",
            "поищи", "найди в интернете", "загугли", "стихотворение"
        ]
        return externalFactMarkers.contains(where: { lower.contains($0) })
    }

    private func hasExplicitWebLookupIntent(_ query: String) -> Bool {
        let lower = query.lowercased()
        let explicitTriggers = [
            "поищи в интернете", "найди в интернете", "поищи в сети", "найди в сети",
            "загугли", "пробей в сети", "из интернета", "в интернете"
        ]
        return explicitTriggers.contains { lower.contains($0) }
    }

    public func Send(
        message in_text: String,
        append_user_message: Bool = true,
        system_prompt: String? = nil,
        attachment: String? = nil,
        attachment_type: String? = nil,
        useRag: Bool = false,
        useWebSearch: Bool = false
    ) async {
        let trimmedInput = in_text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedInput.isEmpty || attachment != nil else { return }

        if self.predicting || self.activeGenerationID != nil {
            self.stop_predict()
            try? await Task.sleep(nanoseconds: 50_000_000)
        }

        if append_user_message {
            self.rawUserInputForRetry = in_text
            self.isRetryWithoutColdHistory = false
            let userMsg = Message(
                sender: .user,
                state: .typed,
                text: in_text,
                tok_sec: 0,
                attachment: attachment,
                attachment_type: attachment_type
            )
            appendMessageSafe(userMsg)
            ChatMemoryManager.shared.recordUserTurn(chatName: self.chat_name, text: in_text)
        } else if self.rawUserInputForRetry.isEmpty {
            self.rawUserInputForRetry = in_text
        }

        let prevUser = lastUserMessageBeforeCurrent()
        let prevAssistant = lastAssistantMessageText()
        let modelIsReady = (self.chat != nil)
        let preliminaryRoute = promptRouter.route(
            query: in_text,
            previousUserQuery: prevUser,
            previousAssistantAnswer: prevAssistant,
            supplementalContext: "",
            customSystemPrompt: system_prompt,
            useRag: useRag,
            consumePendingStates: modelIsReady
        )

        self.activeTurnUserQuery = preliminaryRoute.effectiveQuery

        if modelIsReady && preliminaryRoute.didResetTopicContext {
            self.semanticMap.notifyTopicShift()
            ChatMemoryManager.shared.notifyTopicShift(for: self.chat_name)
        }

        if let immediateChoiceReply = preliminaryRoute.immediateReplyText {
            self.activeRouteResult = preliminaryRoute
            let choiceMsg = Message(sender: .system, state: .predicted(totalSecond: 0), text: immediateChoiceReply, tok_sec: 0)
            appendMessageSafe(choiceMsg)
            ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: immediateChoiceReply)
            self.state = .completed
            self.AI_typing += 1
            self.save_chat_history_and_state()
            return
        }

        let autoTriggeredWeb = hasExplicitWebLookupIntent(in_text) || hasExplicitWebLookupIntent(preliminaryRoute.effectiveQuery)
        let effectiveUseRag = (preliminaryRoute.category == .greetingCasual) ? false : useRag
        let effectiveUseWebSearch = (preliminaryRoute.category == .greetingCasual) ? false : (useWebSearch || autoTriggeredWeb)

        if self.chat == nil {
            self.load_progress = 0.0
            self.state = .loading
            self.model_loading = true
            self.AI_typing += 1

            await Task.yield()
            try? await Task.sleep(nanoseconds: 35_000_000)

            guard self.load_model_by_chat_name_prepare(
                self.chat_name,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type
            ) == true else {
                self.finish_load(append_err_msg: true, msg_text: "Failed to initialize model.")
                return
            }
            _ = self.load_model_by_chat_name(
                self.chat_name,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type,
                useRag: effectiveUseRag,
                useWebSearch: effectiveUseWebSearch
            )
            return
        }

        guard let chatObj = self.chat, let chatModel = chatObj.model else {
            self.finish_load(append_err_msg: true, msg_text: "Model context is unavailable.")
            return
        }

        if self.lastTerminationWasLoopOrAbort && chatModel.nPast > 0 {
            chatModel.rewindContext(toPos: 0)
            chatModel.nPast = 0
            self.activeSystemRoleSignature = ""
            self.lastUserQueryNormalized = ""
            self.nPastBeforeLastTurn = 0
            self.lastTerminationWasLoopOrAbort = false
        }

        let nextRoleSignature = "\(preliminaryRoute.category.rawValue)|\(preliminaryRoute.systemPrompt.hashValue)"
        if chatModel.nPast > 0 && !self.activeSystemRoleSignature.isEmpty && self.activeSystemRoleSignature != nextRoleSignature {
            let prevCategory = self.activeRouteResult?.category
            let isSameSpecialtyFamily = (prevCategory == .calculationCheck && preliminaryRoute.category == .detailedBreakdownYes)
            if !isSameSpecialtyFamily {
                chatModel.rewindContext(toPos: 0)
                chatModel.nPast = 0
                self.cachedPrefix = nil
                self.lastUserQueryNormalized = ""
                self.nPastBeforeLastTurn = 0
            }
        }

        let normalizedCurrentQuery = preliminaryRoute.effectiveQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !normalizedCurrentQuery.isEmpty && normalizedCurrentQuery == self.lastUserQueryNormalized && self.nPastBeforeLastTurn < chatModel.nPast {
            chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
        }
        self.lastUserQueryNormalized = normalizedCurrentQuery
        self.nPastBeforeLastTurn = chatModel.nPast

        self.updateTopicShiftAndResetCacheIfNeeded(for: preliminaryRoute.effectiveQuery)

        self.applyGenerationOverrides(preliminaryRoute.generationOverrides)

        let generationID = UUID()
        self.activeGenerationID = generationID
        self.abortRequestedForCurrentGeneration = false
        self.loopGuardTriggeredForCurrentGeneration = false
        chatObj.flagExit = false
        self.predicting = true
        self.numberOfTokens = 0
        self.action_button_icon = "stop.circle"
        self.resetThinkingState()
        self.start_predicting_time = DispatchTime.now()

        let assistantMsg = Message(sender: .system, state: .none, text: "", tok_sec: 0)
        appendMessageSafe(assistantMsg)
        self.AI_typing += 1

        let dynamicBudgetChars = self.computeRemainingContextBudgetChars(
            contextTotal: chatModel.contextParams.context,
            nPast: chatModel.nPast,
            reserveForReplyTokens: Int(preliminaryRoute.generationOverrides.maxTokens)
        )

        let activeDocs = effectiveUseRag ? self.ragDocuments.filter { $0.isSelected } : []
        let activeDocNames = activeDocs.map { $0.fileName }

        let skipSemanticMapCategories: Set<PromptCategory> = [.greetingCasual, .detailedBreakdownYes, .calculationCheck, .explanationConcept]
        let shouldUseSemanticMap = effectiveUseRag || !skipSemanticMapCategories.contains(preliminaryRoute.category)
        let semanticResolution: SemanticResolutionResult? = shouldUseSemanticMap
            ? self.semanticMap.resolveQuery(preliminaryRoute.effectiveQuery, activeDocumentNames: activeDocNames)
            : nil
        let semanticHint: String? = semanticResolution.flatMap { self.semanticMap.formatContextHint(for: $0) }
        var preferredPageHint: String? = nil
        if let res = semanticResolution, case .resolved(_, let branch, _, _) = res {
            preferredPageHint = branch?.pageHint
        }

        let requiresImmediateWeb = effectiveUseWebSearch && (autoTriggeredWeb || self.queryRequiresImmediateFreshness(preliminaryRoute.effectiveQuery))
        let enableAgenticProbe = effectiveUseWebSearch && !requiresImmediateWeb && self.shouldOfferAgenticWebSearch(for: preliminaryRoute.effectiveQuery)

        let passportBudget = activeDocs.isEmpty ? 0 : min(700, dynamicBudgetChars / 5)
        let remainingForTurnContext = max(320, dynamicBudgetChars - passportBudget)
        let includeColdHistory = (chatModel.nPast == 0) && !self.isRetryWithoutColdHistory
        let dynamicCtx = await self.prepareDynamicContext(
            query: preliminaryRoute.effectiveQuery,
            isCasual: preliminaryRoute.category == .greetingCasual,
            isBreakdownYes: preliminaryRoute.category == .detailedBreakdownYes,
            useRag: effectiveUseRag,
            useWebSearch: requiresImmediateWeb,
            isColdStart: includeColdHistory,
            prefixPassportBlock: "",
            preferredPageHint: preferredPageHint,
            semanticHint: semanticHint,
            maxChars: remainingForTurnContext
        )

        let finalUserPrompt: String
        if !dynamicCtx.supplementalContext.isEmpty && !preliminaryRoute.userPrompt.contains(dynamicCtx.supplementalContext) {
            finalUserPrompt = "\(dynamicCtx.supplementalContext)\n\n\(preliminaryRoute.userPrompt)"
        } else {
            finalUserPrompt = preliminaryRoute.userPrompt
        }
        self.activeRouteResult = preliminaryRoute

        let prefixBundle = self.resolveCachedPrefix(
            rawSystemPrompt: preliminaryRoute.systemPrompt,
            includeWebSearchInstruction: enableAgenticProbe && chatModel.nPast == 0,
            maxSystemChars: max(1200, dynamicBudgetChars / 2),
            activeDocs: activeDocs,
            passportBudgetChars: passportBudget
        )

        self.state = .none
        self.agenticProbeActive = enableAgenticProbe
        self.agenticProbeBuffer = ""
        self.pendingAgenticSearchQuery = nil

        let finalSystemPrompt: String? = (chatModel.nPast == 0) ? prefixBundle.systemPrompt : nil
        if chatModel.nPast == 0 {
            self.activeSystemRoleSignature = nextRoleSignature
        }
        let groundedPrompt = finalUserPrompt

        var sourcesFooter = ""
        if !dynamicCtx.webSnippets.isEmpty {
            let links = dynamicCtx.webSnippets.prefix(3).map { item -> String in
                if !item.url.isEmpty {
                    return "[\(item.source)](\(item.url))"
                }
                return item.source
            }
            sourcesFooter = "\n\n*🔎 «\(dynamicCtx.resolvedQuery)» • Источники: \(links.joined(separator: " · "))*"
        }

        InferenceDiagnosticsManager.shared.beginSession(
            chatName: self.chat_name,
            modelName: self.model_name,
            promptText: groundedPrompt,
            systemPrompt: finalSystemPrompt,
            contextParams: chatModel.contextParams,
            sampleParams: chatModel.sampleParams,
            mtpActive: chatModel.isDraftMTPActive,
            speculativeMode: chatModel.speculativeModeDescription
        )

        let imgPath: String? = (attachment_type == "img") ? attachment : nil
        let capturedSourcesFooter = sourcesFooter
        let maxTokensBudget = preliminaryRoute.generationOverrides.maxTokens

        let streamLock = NSLock()
        var bufferedRawText = ""
        var completionFinalString = ""

        chatObj.conversation(
            groundedPrompt,
            { [weak self] str, time in
                guard let self = self else { return }
                let shouldBreakLoop = InferenceDiagnosticsManager.shared.recordToken(str)
                streamLock.lock()
                bufferedRawText += str
                streamLock.unlock()

                if shouldBreakLoop {
                    self.loopGuardTriggeredForCurrentGeneration = true
                    chatObj.flagExit = true
                }

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID, !self.abortRequestedForCurrentGeneration else {
                        return
                    }
                    if shouldBreakLoop {
                        self.stop_predict()
                        return
                    }
                    var msgCopy = assistantMsg
                    self.messages_lock.lock()
                    if let last = self.messages.last, last.id == assistantMsg.id {
                        msgCopy = last
                    }
                    self.messages_lock.unlock()

                    _ = self.process_predicted_str(str, time, &msgCopy, generationID: generationID)
                }
            },
            nil,
            { [weak self] finalStr in
                guard let self = self else { return }
                streamLock.lock()
                completionFinalString = finalStr
                let fallbackAccumulated = bufferedRawText
                streamLock.unlock()

                let resolvedText = completionFinalString.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? fallbackAccumulated
                    : completionFinalString

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID else { return }

                    if self.abortRequestedForCurrentGeneration {
                        self.finalizeGeneration(
                            generationID: generationID,
                            completionText: resolvedText,
                            sourcesFooter: "",
                            reason: self.loopGuardTriggeredForCurrentGeneration ? "LoopGuard: Stopped" : "Stopped (user)",
                            isError: false,
                            allowRetryOnEmpty: false,
                            allowThinkingFallback: false
                        )
                        return
                    }

                    if let requestedSearchQuery = self.pendingAgenticSearchQuery ?? self.extractAgenticSearchCommand(from: resolvedText) {
                        self.pendingAgenticSearchQuery = nil
                        self.agenticProbeActive = false
                        self.agenticProbeBuffer = ""
                        Task {
                            await self.continueWithAgenticWebSearch(
                                generationID: generationID,
                                assistantMsg: assistantMsg,
                                originalUserQuery: preliminaryRoute.effectiveQuery,
                                searchQuery: requestedSearchQuery,
                                existingRagContext: dynamicCtx.supplementalContext,
                                systemPrompt: finalSystemPrompt,
                                imgPath: imgPath,
                                maxTokens: maxTokensBudget
                            )
                        }
                        return
                    }

                    self.finalizeGeneration(
                        generationID: generationID,
                        completionText: resolvedText,
                        sourcesFooter: capturedSourcesFooter,
                        reason: "Completed",
                        isError: false
                    )
                }
            },
            system_prompt: finalSystemPrompt,
            img_path: imgPath,
            max_tokens: maxTokensBudget
        )
    }

    private func queryRequiresImmediateFreshness(_ query: String) -> Bool {
        let lower = query.lowercased()
        let immediateTriggers = [
            "сегодня", "сейчас", "вчера", "погода", "курс доллара", "курс евро", "курс валют",
            "новости", "последние события", "свежие данные", "в 2025", "в 2026", "2025 год", "2026 год",
            "кто выиграл", "счёт матча", "актуальная цена", "сколько сейчас стоит", "стихотворение"
        ]
        return immediateTriggers.contains { lower.contains($0) }
    }

    private func extractAgenticSearchCommand(from text: String) -> String? {
        var cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let closeRange = cleaned.range(of: "</think>") {
            cleaned = String(cleaned[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard cleaned.uppercased().hasPrefix("[SEARCH:"),
              let endBracket = cleaned.firstIndex(of: "]") else {
            return nil
        }
        let startIdx = cleaned.index(cleaned.startIndex, offsetBy: 8)
        let query = String(cleaned[startIdx..<endBracket]).trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty ? nil : query
    }

    private func continueWithAgenticWebSearch(
        generationID: UUID,
        assistantMsg: Message,
        originalUserQuery: String,
        searchQuery: String,
        existingRagContext: String,
        systemPrompt: String?,
        imgPath: String?,
        maxTokens: Int32
    ) async {
        guard self.activeGenerationID == generationID,
              !self.abortRequestedForCurrentGeneration,
              let chatObj = self.chat,
              let chatModel = chatObj.model else {
            return
        }

        self.state = .webSearch
        self.resetThinkingState()
        chatObj.flagExit = false

        let topicHint = ChatMemoryManager.shared.activeTopicHint(for: self.chat_name, excluding: originalUserQuery)
        let searchRes = await WebSearchService.searchSnippets(
            query: searchQuery,
            topicHint: topicHint,
            maxResults: 4
        )
        let freshSnippets = searchRes.snippets.filter { item in
            let sig = String(item.snippet.prefix(90)).lowercased()
            return !self.lastTurnSnippetSignatures.contains(sig)
        }
        let webSnippets = freshSnippets.isEmpty ? searchRes.snippets : freshSnippets
        let resolvedQuery = searchRes.effectiveQuery

        let remainingChars = self.computeRemainingContextBudgetChars(
            contextTotal: chatModel.contextParams.context,
            nPast: chatModel.nPast,
            reserveForReplyTokens: Int(maxTokens)
        )
        let webBlock = WebSearchService.buildPromptContext(
            snippets: webSnippets,
            resolvedQuery: resolvedQuery,
            maxChars: max(260, Int(Double(remainingChars) * 0.65))
        )
        if !webBlock.isEmpty {
            self.lastTurnSnippetSignatures.formUnion(webSnippets.map { String($0.snippet.prefix(90)).lowercased() })
            self.turnsSinceLastHeavyContext = 0
        }

        self.state = .none

        var blocks: [String] = []
        if !existingRagContext.isEmpty {
            blocks.append(existingRagContext)
        }
        if !webBlock.isEmpty {
            blocks.append(webBlock)
        }
        let combinedContext = self.trimContextPayload(blocks.joined(separator: "\n\n"), maxChars: remainingChars)

        let followUpPrompt = self.buildGroundedPrompt(
            userQuery: originalUserQuery,
            supplementalContext: combinedContext
        )

        var sourcesFooter = ""
        if !webSnippets.isEmpty {
            let links = webSnippets.prefix(3).map { item -> String in
                if !item.url.isEmpty {
                    return "[\(item.source)](\(item.url))"
                }
                return item.source
            }
            sourcesFooter = "\n\n*🔎 «\(resolvedQuery)» • Источники: \(links.joined(separator: " · "))*"
        }

        let followUpSystemPrompt: String? = (chatModel.nPast == 0) ? systemPrompt : nil

        let streamLock = NSLock()
        var bufferedRawText = ""
        var completionFinalString = ""

        chatObj.conversation(
            followUpPrompt,
            { [weak self] str, time in
                guard let self = self else { return }
                let shouldBreakLoop = InferenceDiagnosticsManager.shared.recordToken(str)
                streamLock.lock()
                bufferedRawText += str
                streamLock.unlock()

                if shouldBreakLoop {
                    self.loopGuardTriggeredForCurrentGeneration = true
                    chatObj.flagExit = true
                }

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID, !self.abortRequestedForCurrentGeneration else {
                        return
                    }
                    if shouldBreakLoop {
                        self.stop_predict()
                        return
                    }
                    var msgCopy = assistantMsg
                    self.messages_lock.lock()
                    if let last = self.messages.last, last.id == assistantMsg.id {
                        msgCopy = last
                    }
                    self.messages_lock.unlock()

                    _ = self.process_predicted_str(str, time, &msgCopy, generationID: generationID)
                }
            },
            nil,
            { [weak self] finalStr in
                guard let self = self else { return }
                streamLock.lock()
                completionFinalString = finalStr
                let fallbackAccumulated = bufferedRawText
                streamLock.unlock()

                let resolvedText = completionFinalString.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? fallbackAccumulated
                    : completionFinalString

                DispatchQueue.main.async {
                    guard self.activeGenerationID == generationID else { return }
                    self.finalizeGeneration(
                        generationID: generationID,
                        completionText: resolvedText,
                        sourcesFooter: self.abortRequestedForCurrentGeneration ? "" : sourcesFooter,
                        reason: self.abortRequestedForCurrentGeneration ? "Stopped (user)" : "Completed (WebSearch)",
                        isError: false,
                        allowRetryOnEmpty: !self.abortRequestedForCurrentGeneration
                    )
                }
            },
            system_prompt: followUpSystemPrompt,
            img_path: imgPath,
            max_tokens: maxTokens
        )
    }

    private func prepareDynamicContext(
        query: String,
        isCasual: Bool,
        isBreakdownYes: Bool,
        useRag: Bool,
        useWebSearch: Bool,
        isColdStart: Bool,
        prefixPassportBlock: String,
        preferredPageHint: String?,
        semanticHint: String?,
        maxChars: Int
    ) async -> (supplementalContext: String, webSnippets: [WebSearchSnippet], resolvedQuery: String) {
        var supplementalBlocks: [String] = []
        var webSnippets: [WebSearchSnippet] = []
        var resolvedQuery = query

        if !isCasual && !isBreakdownYes,
           let hint = semanticHint, !hint.isEmpty {
            supplementalBlocks.append(hint)
        }

        if isColdStart && !isCasual && !isBreakdownYes {
            let coldBudget = min(1100, max(280, maxChars / 4))
            let coldDialogue = ChatMemoryManager.shared.buildColdStartDialogueBlock(
                for: self.chat_name,
                excluding: query,
                maxChars: coldBudget
            )
            if !coldDialogue.isEmpty {
                supplementalBlocks.append(coldDialogue)
            }
        }

        if useRag {
            self.state = .ragSearch
            let ragBudget = useWebSearch ? Int(Double(maxChars) * 0.65) : Int(Double(maxChars) * 0.85)
            let ragContext = await self.retrieveRagSnippets(
                query: query,
                prefixPassportBlock: prefixPassportBlock,
                preferredPageHint: preferredPageHint,
                maxChars: max(280, ragBudget)
            )
            if !ragContext.isEmpty {
                supplementalBlocks.append(ragContext)
            }
        }

        if useWebSearch && WebSearchService.shouldSearchWeb(for: query) {
            self.state = .webSearch
            let topicHint = ChatMemoryManager.shared.activeTopicHint(for: self.chat_name, excluding: query)
            let searchRes = await WebSearchService.searchSnippets(
                query: query,
                topicHint: topicHint,
                maxResults: 4
            )
            let freshSnippets = searchRes.snippets.filter { item in
                let sig = String(item.snippet.prefix(90)).lowercased()
                return !self.lastTurnSnippetSignatures.contains(sig)
            }
            webSnippets = freshSnippets.isEmpty ? searchRes.snippets : freshSnippets
            resolvedQuery = searchRes.effectiveQuery

            let webBudget = useRag ? Int(Double(maxChars) * 0.35) : Int(Double(maxChars) * 0.70)
            let webBlock = WebSearchService.buildPromptContext(
                snippets: webSnippets,
                resolvedQuery: resolvedQuery,
                maxChars: max(220, webBudget)
            )
            if !webBlock.isEmpty {
                supplementalBlocks.append(webBlock)
                self.lastTurnSnippetSignatures.formUnion(webSnippets.map { String($0.snippet.prefix(90)).lowercased() })
                self.turnsSinceLastHeavyContext = 0
            }
        }

        if !useRag && !(useWebSearch && !webSnippets.isEmpty) {
            self.turnsSinceLastHeavyContext += 1
            if self.turnsSinceLastHeavyContext >= 2 {
                self.lastTurnSnippetSignatures.removeAll()
            }
        }

        let combined = supplementalBlocks.joined(separator: "\n\n")
        return (
            supplementalContext: self.trimContextPayload(combined, maxChars: maxChars),
            webSnippets: webSnippets,
            resolvedQuery: resolvedQuery
        )
    }

    private func retrieveRagSnippets(
        query: String,
        prefixPassportBlock: String,
        preferredPageHint: String?,
        maxChars: Int
    ) async -> String {
        ResetRAGUrl()
        if self.ragDocuments.isEmpty {
            await self.refreshRAGDocumentsState()
        }
        guard !self.ragDocuments.isEmpty else { return "" }

        if !self.ragIndexLoaded {
            await self.LoadRAGIndex(ragURL: self.ragUrl)
        }

        let activeDocs = self.ragDocuments.filter { $0.isSelected }
        guard !activeDocs.isEmpty else { return "" }

        var sections: [String] = []
        sections.append("[ПРАВИЛА ОТВЕТА ПО ДОКУМЕНТУ: отвечай строго по приведённым фрагментам с указанием пункта/страницы; если данных нет — прямо сообщи об этом.]")

        var usedChars = sections[0].count

        if !prefixPassportBlock.isEmpty && usedChars + prefixPassportBlock.count + 8 <= maxChars {
            sections.append(prefixPassportBlock)
            usedChars += prefixPassportBlock.count + 8
        }

        if activeDocs.count == 2 && isComparisonQuery(query) {
            let diffBudget = min(1400, maxChars - usedChars)
            if diffBudget > 300 {
                let diffReport = buildActiveDocumentsDiffReport(ragURL: self.ragUrl, maxChars: diffBudget)
                if !diffReport.isEmpty && usedChars + diffReport.count <= maxChars {
                    sections.append(diffReport)
                    usedChars += diffReport.count
                }
            }
        }

        let adaptiveTop = maxChars < 1200 ? 2 : min(max(self.ragTop, 2), 3)
        let hits = await hybridSearchDocuments(
            query: query,
            ragURL: self.ragUrl,
            top: adaptiveTop,
            preferredPageHint: preferredPageHint
        )

        let freshHits = hits.filter { !self.lastTurnSnippetSignatures.contains(self.snippetSignature($0.text)) }
        let orderedHits = freshHits.isEmpty ? hits : (freshHits + hits.filter { self.lastTurnSnippetSignatures.contains(self.snippetSignature($0.text)) })

        if !orderedHits.isEmpty {
            var hitLines: [String] = ["[ФРАГМЕНТЫ ДОКУМЕНТА]"]
            var nextSignatures: Set<String> = []
            for hit in orderedHits {
                let clean = hit.text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !clean.isEmpty else { continue }
                if usedChars + clean.count + 8 > maxChars { break }
                hitLines.append(clean)
                usedChars += clean.count + 8
                nextSignatures.insert(self.snippetSignature(clean))
            }
            if hitLines.count > 1 {
                sections.append(hitLines.joined(separator: "\n\n"))
                self.lastTurnSnippetSignatures.formUnion(nextSignatures)
                if self.lastTurnSnippetSignatures.count > 18 {
                    self.lastTurnSnippetSignatures = nextSignatures
                }
                self.turnsSinceLastHeavyContext = 0
            }
        }

        return sections.count > 1 ? sections.joined(separator: "\n\n") : ""
    }

    private func snippetSignature(_ text: String) -> String {
        String(text.prefix(110)).lowercased()
    }

    private func buildGroundedPrompt(
        userQuery: String,
        supplementalContext: String
    ) -> String {
        var payloadParts: [String] = []
        if !supplementalContext.isEmpty {
            payloadParts.append(supplementalContext)
        }
        if payloadParts.isEmpty {
            return userQuery
        }
        payloadParts.append("Вопрос пользователя:\n\(userQuery)")
        return payloadParts.joined(separator: "\n\n")
    }

    private func trimSystemPrompt(_ prompt: String?, maxChars: Int) -> String? {
        guard let prompt = prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !prompt.isEmpty else {
            return nil
        }
        if prompt.count <= maxChars {
            return prompt
        }
        return String(prompt.prefix(maxChars))
    }

    private func trimContextPayload(_ text: String, maxChars: Int) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.count <= maxChars {
            return trimmed
        }
        return DocumentClauseParser.truncateAtWordBoundary(trimmed, maxChars: maxChars)
    }

    private func sanitizeAssistantResponse(_ raw: String) -> String {
        var cleaned = raw

        if let thinkOpen = cleaned.range(of: "<think>"),
           let thinkClose = cleaned.range(of: "</think>"),
           thinkOpen.lowerBound < thinkClose.upperBound {
            cleaned.removeSubrange(thinkOpen.lowerBound..<thinkClose.upperBound)
        } else if let thinkClose = cleaned.range(of: "</think>") {
            cleaned.removeSubrange(cleaned.startIndex..<thinkClose.upperBound)
        } else if let thinkOpen = cleaned.range(of: "<think>") {
            cleaned.removeSubrange(thinkOpen.lowerBound..<cleaned.endIndex)
        }

        let turnLeakMarkers = ["\nUser:", "\nAssistant:", "\nПользователь:", "\nАссистент:", "<|im_end|>", "<|im_start|>", "</s>"]
        for marker in turnLeakMarkers {
            if let range = cleaned.range(of: marker) {
                cleaned = String(cleaned[..<range.lowerBound])
            }
        }

        cleaned = normalizeLatexDelimiters(cleaned, isFinal: true)
        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func finish_load(append_err_msg: Bool = false, msg_text: String = "") {
        self.model_loading = false
        self.state = .none
        if append_err_msg && !msg_text.isEmpty {
            appendMessageSafe(Message(sender: .system, state: .error, text: msg_text, tok_sec: 0))
            self.AI_typing += 1
        }
    }

    public func run_after_delay(delay: Int, function: @escaping () -> Void) {
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(delay)) {
            function()
        }
    }
}
