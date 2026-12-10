//
// AIChatModel.swift
// LLMFarm
//

import Foundation
import SwiftUI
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
    private var messages_lock = NSLock()
    private var activeGenerationID: UUID? = nil
    private var lastPrepareErrorDetail: String? = nil

    // Кэш стабильного префикса (системный промпт + паспорт активных RAG-документов)
    private var cachedPrefix: CachedPrefixPayload? = nil
    // Учёт уже использованных фрагментов/тем по ходам для ротации старых чанков
    private var lastTurnSnippetSignatures: Set<String> = []
    private var turnsSinceLastHeavyContext: Int = 0

    // Буфер перехвата команды [SEARCH: ...] в начале генерации (Agentic Search по принципу Gemini)
    private var searchProbeBuffer: String = ""
    private var searchProbeResolved: Bool = false
    private var pendingModelSearchQuery: String? = nil

    public var ragUrl: URL
    private var ragTop: Int = 5
    private var chunkSize: Int = 850
    private var chunkOverlap: Int = 160
    private var currentModel: EmbeddingModelType = .minilmMultiQA
    private var comparisonAlgorithm: SimilarityMetricType = .dotproduct
    private var chunkMethod: TextSplitterType = .recursive

    @Published var isThinking: Bool = false
    private var answerStarted: Bool = false
    private var thinkBuffer: String = ""

    private var lastUIUpdateTime: UInt64 = 0
    private let uiUpdateIntervalNs: UInt64 = 55_000_000

    // Кэш непустых стоп-слов и максимальной длины окна проверки (16 символов) для быстрого цикла генерации
    private var activeStopWords: [(word: String, length: Int)] = []
    private static let stopWordWindowLength: Int = 16
    private static let searchTagCleanupRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\[SEARCH:[^\\]]*\\]",
        options: [.caseInsensitive]
    )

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

    // Навигация из пузыря ошибки в чате напрямую в «Продвинутые настройки -> Прочее»
    @Published var openDiagnosticsRequested: Bool = false

    private static let defaultAssistantSystemPrompt =
        "Ты умный, точный и лаконичный ИИ-ассистент. Отвечай на языке пользователя чётко и по делу, без лишней воды. Опирайся на проверенные факты и справочные материалы, не выдумывая сомнительные биографии или теории."

    private static let deepThoughtSTEMSystemPrompt =
        "Ты Deep Thought — научный и инженерный ИИ-ассистент (математика, физика, химия, биология, программирование). Проводи строгие пошаговые рассуждения внутри <think>...</think>, проверяй формулы и расчёты, а итоговый ответ формулируй чётко, структурированно и на языке пользователя."

    private static let agenticSearchSystemInstruction = """
    [ДОСТУП К ПОИСКУ В ИНТЕРНЕТЕ]
    1. Сначала проверь свои собственные знания. Если ты точно знаешь ответ (наука, технологии, история, кулинария, программирование, общие факты) — отвечай сразу сам, полно и точно, НЕ вызывая поиск.
    2. Вызывай поиск ТОЛЬКО если нужны свежие данные (новости, цены, курсы валют, погода, события 2025–2026 гг.) или точные узкие факты/даты, в которых ты не уверен.
    3. Чтобы выполнить поиск, напиши в самом начале ответа СТРОГО одну команду без лишнего текста:
    [SEARCH: точный поисковый запрос из 3-5 слов]
    """

    public init() {
        LocalizationBundle.activate()
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
    }

    public func requestOpenDiagnosticsLog() {
        self.openDiagnosticsRequested = true
    }

    public func ResetRAGUrl() {
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
    }

    public func invalidatePrefixCache() {
        cachedPrefix = nil
        lastTurnSnippetSignatures.removeAll()
        turnsSinceLastHeavyContext = 0
    }

    /// Железобетонное восстановление активного чата, если `self.chat_name` пустой или указывает на несуществующий конфиг.
    private func resolveActiveChatNameIfEmpty() {
        let normalizedCurrent = self.chat_name
            .replacingOccurrences(of: ".json", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if !normalizedCurrent.isEmpty && normalizedCurrent != "Not selected" {
            self.chat_name = normalizedCurrent
            if let cfg = getChatInfo(normalizedCurrent) {
                if self.model_name.isEmpty, let mdl = cfg["model"] as? String {
                    self.model_name = mdl
                }
                return
            }
        }

        // 1. Пробуем стандартный список чатов
        if let chats = get_chats_list() {
            for item in chats {
                if let chatFile = item["chat"]?.replacingOccurrences(of: ".json", with: "").trimmingCharacters(in: .whitespacesAndNewlines),
                   !chatFile.isEmpty,
                   let cfg = getChatInfo(chatFile) {
                    var normalizedSelection = item
                    normalizedSelection["chat"] = chatFile
                    self.reload_chat(normalizedSelection)
                    if self.model_name.isEmpty, let mdl = cfg["model"] as? String {
                        self.model_name = mdl
                    }
                    return
                }
            }
        }

        // 2. Прямое сканирование Documents/chats/*.json (на случай если get_chats_list вернул пустоту)
        if let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let chatsDir = docsDir.appendingPathComponent("chats")
            if let files = try? FileManager.default.contentsOfDirectory(at: chatsDir, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) {
                let jsonFiles = files
                    .filter { $0.pathExtension.lowercased() == "json" }
                    .sorted {
                        let d1 = (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                        let d2 = (try? $1.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                        return d1 > d2
                    }

                for fileURL in jsonFiles {
                    let baseName = fileURL.deletingPathExtension().lastPathComponent
                    if let cfg = getChatInfo(baseName), let mdl = cfg["model"] as? String {
                        self.chat_name = baseName
                        self.model_name = mdl
                        self.Title = (cfg["title"] as? String) ?? baseName
                        self.state_dump_path = get_state_path_by_chat_name(baseName) ?? ""
                        ResetRAGUrl()
                        return
                    }
                }
            }
        }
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
        let records = await syncRAGManifestWithDocs(docsRelDir: docsRelDir, ragURL: self.ragUrl)
        self.ragDocuments = records

        let nextSignature = records.map { "\($0.fileName):\($0.isSelected):\($0.charCount)" }.joined(separator: "|")
        if previousSignature != nextSignature {
            cachedPrefix = nil
        }
    }

    public func toggleRAGDocumentSelection(fileName: String, isSelected: Bool) {
        ResetRAGUrl()
        let updated = setRAGDocumentSelected(fileName: fileName, isSelected: isSelected, ragURL: self.ragUrl)
        self.ragDocuments = updated
        cachedPrefix = nil
    }

    public func LoadRAGIndex(ragURL: URL) async {
        updateIndexComponents(
            currentModel: self.currentModel,
            comparisonAlgorithm: self.comparisonAlgorithm,
            chunkMethod: self.chunkMethod
        )
        await loadExistingIndex(url: ragURL, name: "RAG_index")
        let docsRelDir = GetRagDirRelPath(chat_name: self.chat_name) + "/docs"
        self.ragDocuments = await syncRAGManifestWithDocs(docsRelDir: docsRelDir, ragURL: ragURL)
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

    private func resetLastAssistantMessageForRetry() {
        messages_lock.lock()
        if !self.messages.isEmpty {
            self.messages[self.messages.endIndex - 1].text = ""
            self.messages[self.messages.endIndex - 1].state = .none
        }
        messages_lock.unlock()
    }

    private func recordDiagnosticError(_ detail: String, promptText: String = "") {
        let contextParams = self.chat?.model?.contextParams ?? .default
        let sampleParams = self.chat?.model?.sampleParams ?? .default
        InferenceDiagnosticsManager.shared.recordErrorEvent(
            chatName: self.chat_name,
            modelName: self.model_name,
            promptText: promptText,
            errorDetail: detail,
            contextParams: contextParams,
            sampleParams: sampleParams
        )
    }

    private func model_load_progress_callback(_ progress: Float) -> Bool {
        DispatchQueue.main.async {
            self.load_progress = progress
        }
        return true
    }

    private func eval_callback(_ t: Int) -> Bool {
        if t == 0 {
            DispatchQueue.main.async {
                self.cur_eval_token_num += 1
            }
        }
        return false
    }

    private func isDeepThoughtQwen35Model(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.contains("deepthought") || (lower.contains("qwen3.5") && lower.contains("stem"))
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
            let availMB = MemoryMonitor.availableMemoryMB()
            let fileBytes = fileSize(fromPath: self.modelURL) ?? 0
            let fileMB = Int(fileBytes / (1024 * 1024))
            let ctxVal = self.chat?.model?.contextParams.context ?? 0
            let diagDetail = "Load Model Error: \(load_result) (RAM free: \(availMB) MB, file: \(fileMB) MB, ctx: \(ctxVal))"

            self.recordDiagnosticError(diagDetail, promptText: in_text)
            self.finish_load(append_err_msg: true, msg_text: diagDetail)
            return
        }

        self.finish_load()
        var system_prompt: String? = nil
        if chatModel.nPast == 0 {
            let fallbackSystem = isDeepThoughtQwen35Model(self.model_name)
                ? Self.deepThoughtSTEMSystemPrompt
                : Self.defaultAssistantSystemPrompt
            let effectiveSystemPrompt = chatModel.contextParams.system_prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? fallbackSystem
                : chatModel.contextParams.system_prompt
            system_prompt = effectiveSystemPrompt + "\n"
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
        self.chat?.model?.contextParams.save_load_state = false
        self.chat = nil
    }

    public func remove_dump_state() {
        if !self.state_dump_path.isEmpty && FileManager.default.fileExists(atPath: self.state_dump_path) {
            try? FileManager.default.removeItem(atPath: self.state_dump_path)
        }
    }

    public func reload_chat(_ chat_selection: Dictionary<String, String>) {
        self.stop_predict()
        let rawChatName = chat_selection["chat"] ?? "Not selected"
        let nextChatName = rawChatName
            .replacingOccurrences(of: ".json", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if self.chat?.chatName != nextChatName {
            self.chat = nil
            self.invalidatePrefixCache()
        }
        self.chat_name = nextChatName.isEmpty ? "Not selected" : nextChatName
        if let selectionModel = chat_selection["model"], !selectionModel.isEmpty {
            self.model_name = selectionModel
        } else if let cfg = getChatInfo(self.chat_name), let cfgModel = cfg["model"] as? String {
            self.model_name = cfgModel
        }
        self.Title = chat_selection["title"] ?? ""
        self.is_mmodal = chat_selection["mmodal"] == "1"
        if !nextChatName.isEmpty && nextChatName != "Not selected" {
            replaceMessagesSafe(load_chat_history(nextChatName + ".json") ?? [])
        } else {
            replaceMessagesSafe([])
        }
        ChatMemoryManager.shared.syncFromMessagesIfNeeded(chatName: self.chat_name, messages: self.messages)
        self.state_dump_path = get_state_path_by_chat_name(self.chat_name) ?? ""
        ResetRAGUrl()
        self.ragIndexLoaded = false
        self.AI_typing = -Int.random(in: 0..<100000)
        Task {
            await self.refreshRAGDocumentsState()
        }
    }

    private func applyRecommendedModelPresetsIfNeeded(
        _ chat_config: inout Dictionary<String, AnyObject>,
        modelFileName: String
    ) {
        let lowerModel = modelFileName.lowercased()
        let isDeepThought = lowerModel.contains("deepthought")
        let isQwen35 = lowerModel.contains("qwen3.5") || lowerModel.contains("qwen3_5")

        guard isDeepThought || isQwen35 else { return }

        chat_config["temp"] = 0.6 as AnyObject
        chat_config["top_p"] = 0.95 as AnyObject
        chat_config["top_k"] = 20 as AnyObject
        chat_config["min_p"] = 0.0 as AnyObject
        chat_config["repeat_penalty"] = 1.05 as AnyObject
        chat_config["repeat_last_n"] = 64 as AnyObject

        let currentCtx = (chat_config["context"] as? NSNumber)?.int32Value ?? 4096
        let availRAM = MemoryMonitor.availableMemoryMB()
        if availRAM < 3600 && currentCtx > 4096 {
            chat_config["context"] = NSNumber(value: 4096)
        } else if currentCtx < 4096 {
            chat_config["context"] = NSNumber(value: 4096)
        }

        chat_config["flash_attn"] = true as AnyObject
        chat_config["use_metal"] = true as AnyObject
        if (chat_config["kv_cache_type"] as? String ?? "").isEmpty {
            chat_config["kv_cache_type"] = "Q8_0" as AnyObject
        }

        let currentFmt = ((chat_config["prompt_format"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if currentFmt.isEmpty || currentFmt == "{{prompt}}" {
            chat_config["prompt_format"] = "<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n" as AnyObject
        }
        chat_config["reverse_prompt"] = "<|im_end|>" as AnyObject
        chat_config["skip_tokens"] = "<|im_start|>" as AnyObject
        chat_config["parse_special_tokens"] = true as AnyObject
        chat_config["add_bos_token"] = false as AnyObject
        chat_config["add_eos_token"] = false as AnyObject
    }

    private func sanitizeChatConfig(_ chat_config: inout Dictionary<String, AnyObject>) {
        #if os(iOS)
        chat_config["mlock"] = false as AnyObject
        #endif

        if let modelFile = chat_config["model"] as? String, !modelFile.isEmpty {
            applyRecommendedModelPresetsIfNeeded(&chat_config, modelFileName: modelFile)
        }

        let configuredThreads = (chat_config["numberOfThreads"] as? NSNumber)?.int32Value ?? 0
        if configuredThreads <= 0 {
            chat_config["numberOfThreads"] = NSNumber(value: Self.optimalPerformanceCoreCount())
        }

        let fmt = (chat_config["prompt_format"] as? String) ?? ""
        let trimmedFmt = fmt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedFmt.isEmpty && trimmedFmt != "{{prompt}}" {
            chat_config["auto_chat_template"] = false as AnyObject
        }
    }

    private static func optimalPerformanceCoreCount() -> Int32 {
        var perfLevel0Cores: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &perfLevel0Cores, &size, nil, 0) == 0, perfLevel0Cores > 0 {
            return perfLevel0Cores
        }
        #if os(iOS)
        return 2
        #else
        return 4
        #endif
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

    public func update_chat_params() {
        let targetChatName = self.chat?.chatName ?? self.chat_name
        guard var chat_config = getChatInfo(targetChatName) else { return }
        if let cfgModel = chat_config["model"] as? String, !cfgModel.isEmpty {
            self.model_name = cfgModel
        }
        sanitizeChatConfig(&chat_config)
        var sampleParams = get_model_sample_param_by_config(chat_config)
        let contextParams = get_model_context_param_by_config(chat_config)
        applyMinP(chat_config, sampleParams: &sampleParams)
        self.chat?.model?.contextParams = contextParams
        self.chat?.model?.sampleParams = sampleParams
        self.cachedPrefix = nil
    }

    public func load_model_by_chat_name_prepare(
        _ chat_name: String,
        in_text: String,
        attachment: String? = nil,
        attachment_type: String? = nil
    ) -> Bool? {
        self.lastPrepareErrorDetail = nil
        let cleanChatName = chat_name.replacingOccurrences(of: ".json", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanChatName.isEmpty, cleanChatName != "Not selected" else {
            let errMsg = "Чат не выбран или не задан (chat_name: \(chat_name))."
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }

        guard var chat_config = getChatInfo(cleanChatName) else {
            let errMsg = "Конфигурация чата не найдена на диске: \(cleanChatName).json"
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }

        let rawModel = (chat_config["model"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !rawModel.isEmpty && rawModel != "Select model" {
            self.model_name = rawModel
        }

        guard !rawModel.isEmpty, rawModel != "Select model" else {
            let errMsg = "Модель не выбрана в настройках чата (\(cleanChatName))."
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }

        if chat_config["model_inference"] == nil {
            chat_config["model_inference"] = "llama" as AnyObject
        }

        self.chat = nil
        self.invalidatePrefixCache()
        self.model_name = rawModel

        guard let m_url = get_path_by_short_name(self.model_name) else {
            let errMsg = "Файл модели не найден на диске: \(self.model_name)"
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }
        self.modelURL = m_url

        let modelSizeBytes = fileSize(fromPath: m_url) ?? 0
        let kvType = (chat_config["kv_cache_type"] as? String ?? "Q8_0").uppercased()
        let overheadMB: UInt64 = kvType == "F16" ? 512 : (kvType == "Q4_0" ? 192 : 256)
        if modelSizeBytes > 0 && !MemoryMonitor.canSafelyLoadModel(fileSizeBytes: modelSizeBytes, contextOverheadBytes: overheadMB * 1024 * 1024) {
            let availMB = MemoryMonitor.availableMemoryMB()
            let needMB = Int(modelSizeBytes / (1024 * 1024))
            let errMsg = "Недостаточно оперативной памяти iOS: доступно \(availMB) МБ, модель требует ~\(needMB) МБ."
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }

        sanitizeChatConfig(&chat_config)

        var model_sample_param = get_model_sample_param_by_config(chat_config)
        var model_context_param = get_model_context_param_by_config(chat_config)
        if model_context_param.n_threads <= 0 {
            model_context_param.n_threads = Self.optimalPerformanceCoreCount()
        }
        applyMinP(chat_config, sampleParams: &model_sample_param)

        if let grammar = chat_config["grammar"] as? String, grammar != "<None>", !grammar.isEmpty {
            model_context_param.grammar_path = get_grammar_path_by_name(grammar)
        }

        self.chunkSize = max(chat_config["chunk_size"] as? Int ?? self.chunkSize, 850)
        self.chunkOverlap = max(chat_config["chunk_overlap"] as? Int ?? self.chunkOverlap, 160)
        self.ragTop = max(chat_config["rag_top"] as? Int ?? self.ragTop, 5)
        self.currentModel = getCurrentModelFromStr(chat_config["current_model"] as? String ?? "")
        self.comparisonAlgorithm = getComparisonAlgorithmFromStr(chat_config["comparison_algorithm"] as? String ?? "")
        self.chunkMethod = getChunkMethodFromStr(chat_config["chunk_method"] as? String ?? "")

        self.chat = AI(_modelPath: modelURL, _chatName: cleanChatName)
        guard let chat = self.chat else {
            let errMsg = "Не удалось создать экземпляр движка AI для модели \(self.model_name)."
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }
        chat.initModel(model_context_param.model_inference, contextParams: model_context_param)
        guard let chatModel = chat.model else {
            let errMsg = "Не удалось инициализировать бэкенд инференса (\(model_context_param.model_inference))."
            self.lastPrepareErrorDetail = errMsg
            self.recordDiagnosticError(errMsg, promptText: in_text)
            return nil
        }
        chatModel.sampleParams = model_sample_param
        chatModel.contextParams = model_context_param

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
        guard !self.chat_name.isEmpty, self.chat_name != "Not selected" else { return }
        save_chat_history(self.messages, self.chat_name + ".json")
        self.chat?.model?.save_state()
    }

    private func resetThinkingState() {
        self.isThinking = false
        self.answerStarted = false
        self.thinkBuffer = ""
        self.searchProbeBuffer = ""
        self.searchProbeResolved = false
    }

    private func finalizeGeneration(
        generationID: UUID,
        completionText: String = "",
        sourcesFooter: String = "",
        reason: String = "Completed",
        isError: Bool = false
    ) {
        guard self.activeGenerationID == generationID else { return }
        self.activeGenerationID = nil

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds) / 1_000_000_000
        self.total_sec = max(elapsed, 0.001)
        let generatedCount = self.numberOfTokens
        let speed = Double(generatedCount) / self.total_sec

        var finalizedMessage: Message?
        messages_lock.lock()
        if !messages.isEmpty {
            let idx = messages.endIndex - 1
            let rawBase = messages[idx].text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? completionText
                : messages[idx].text
            var cleanedText = self.sanitizeAssistantResponse(rawBase)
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
        messages_lock.unlock()

        if let last_message = finalizedMessage {
            if !last_message.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: last_message.text)
            }
            VoiceAssistantManager.shared.appendStreamingText(last_message.text, messageID: last_message.id, isFinal: true)
        }

        self.predicting = false
        self.tok_sec = speed
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        self.AI_typing += 1
        self.resetThinkingState()
        self.state = isError ? .none : .completed

        InferenceDiagnosticsManager.shared.finishSession(
            reason: reason,
            durationSec: self.total_sec,
            isError: isError
        )
        self.save_chat_history_and_state()

        if isError {
            self.chat = nil
            self.invalidatePrefixCache()
        }
    }

    public func stop_predict(is_error: Bool = false) {
        self.chat?.flagExit = true
        if let genID = self.activeGenerationID {
            self.finalizeGeneration(
                generationID: genID,
                reason: is_error ? "Error / Aborted" : "Stopped (stop_word or user)",
                isError: is_error
            )
            return
        }

        self.predicting = false
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        self.AI_typing = 0
        self.resetThinkingState()
        if is_error {
            self.chat = nil
            self.invalidatePrefixCache()
        }
    }

    public func check_stop_words(_ token: String, _ message_text: inout String) -> Bool {
        guard !activeStopWords.isEmpty else { return true }

        let tailWindow = message_text.suffix(Self.stopWordWindowLength)

        for entry in activeStopWords {
            if token == entry.word || tailWindow.hasSuffix(entry.word) {
                if message_text.count >= entry.length {
                    message_text.removeLast(entry.length)
                }
                return false
            }
        }
        return true
    }

    private func prepareActiveStopWords(from contextParams: ModelAndContextParams) {
        self.activeStopWords = contextParams.reverse_prompt
            .filter { !$0.isEmpty }
            .map { (word: $0, length: $0.count) }
    }

    private enum SearchProbeResult {
        case pending
        case triggered(String)
        case normalText(String)
    }

    private func evaluateAgenticSearchProbe(_ chunk: String, allowProbe: Bool) -> SearchProbeResult {
        if !allowProbe || self.searchProbeResolved {
            return .normalText(chunk)
        }

        self.searchProbeBuffer += chunk
        let trimmed = self.searchProbeBuffer.trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed.isEmpty {
            return .pending
        }

        let targetPrefix = "[SEARCH:"
        let upperTrimmed = trimmed.uppercased()

        if targetPrefix.hasPrefix(upperTrimmed) {
            return .pending
        }

        if upperTrimmed.hasPrefix(targetPrefix) {
            if let closeBracket = trimmed.firstIndex(of: "]") {
                let startContent = trimmed.index(trimmed.startIndex, offsetBy: targetPrefix.count)
                let rawQuery = String(trimmed[startContent..<closeBracket]).trimmingCharacters(in: .whitespacesAndNewlines)
                self.searchProbeResolved = true
                self.searchProbeBuffer = ""
                if !rawQuery.isEmpty {
                    return .triggered(rawQuery)
                }
                return .normalText("")
            }
            if trimmed.count > 140 {
                self.searchProbeResolved = true
                let flushed = self.searchProbeBuffer
                self.searchProbeBuffer = ""
                return .normalText(flushed)
            }
            return .pending
        }

        self.searchProbeResolved = true
        let flushed = self.searchProbeBuffer
        self.searchProbeBuffer = ""
        return .normalText(flushed)
    }

    public func process_predicted_str(
        _ str: String,
        _ time: Double,
        _ message: inout Message,
        generationID: UUID,
        allowAgenticSearchProbe: Bool = false,
        onAgenticSearchTriggered: ((String) -> Void)? = nil
    ) -> Bool {
        guard self.activeGenerationID == generationID else {
            return false
        }

        let check = check_stop_words(str, &message.text)
        if !check {
            update_last_message(&message, force: true)
            self.stop_predict()
            return false
        }
        if self.chat?.flagExit == true || self.chat_name != self.chat?.chatName {
            return false
        }

        self.numberOfTokens += 1

        if self.answerStarted {
            switch evaluateAgenticSearchProbe(str, allowProbe: allowAgenticSearchProbe) {
            case .pending:
                return true
            case .triggered(let modelQuery):
                onAgenticSearchTriggered?(modelQuery)
                return false
            case .normalText(let textChunk):
                guard !textChunk.isEmpty else { return true }
                message.state = .predicting
                message.text += textChunk
                update_last_message(&message)
                VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
                return true
            }
        }

        self.thinkBuffer += str

        if let range = self.thinkBuffer.range(of: "</think>") {
            self.answerStarted = true
            self.isThinking = false
            let after = String(self.thinkBuffer[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            self.thinkBuffer = ""

            switch evaluateAgenticSearchProbe(after, allowProbe: allowAgenticSearchProbe) {
            case .pending:
                message.state = .predicting
                message.text = ""
                return true
            case .triggered(let modelQuery):
                onAgenticSearchTriggered?(modelQuery)
                return false
            case .normalText(let textChunk):
                message.state = .predicting
                message.text = textChunk
                update_last_message(&message, force: true)
                VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
                return true
            }
        }

        if self.thinkBuffer.contains("<think>") {
            if !self.isThinking {
                self.isThinking = true
            }
            message.state = .predicting
            message.text = ""
            return true
        }

        let couldBeThink = self.thinkBuffer.hasPrefix("<") && "<think>".hasPrefix(self.thinkBuffer)

        if !couldBeThink {
            self.answerStarted = true
            let flushed = self.thinkBuffer
            self.thinkBuffer = ""

            switch evaluateAgenticSearchProbe(flushed, allowProbe: allowAgenticSearchProbe) {
            case .pending:
                message.state = .predicting
                return true
            case .triggered(let modelQuery):
                onAgenticSearchTriggered?(modelQuery)
                return false
            case .normalText(let textChunk):
                message.state = .predicting
                message.text += textChunk
                update_last_message(&message, force: true)
                VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
                return true
            }
        }

        return true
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
        return min(max(rawChars, 420), max(1200, Int(Double(totalTokens) * avgCharsPerToken)))
    }

    private func resolveCachedPrefix(
        rawSystemPrompt: String?,
        maxSystemChars: Int,
        activeDocs: [RAGDocumentRecord],
        passportBudgetChars: Int
    ) -> (systemPrompt: String?, passportBlock: String) {
        let normalizedSys = self.trimSystemPrompt(rawSystemPrompt, maxChars: maxSystemChars) ?? ""
        let docsSig = activeDocs
            .map { "\($0.fileName)#\($0.charCount)#\($0.passportSummary.hashValue)" }
            .joined(separator: ";")
        let signature = "\(normalizedSys.hashValue)|\(docsSig)|\(passportBudgetChars)"

        if let cached = self.cachedPrefix, cached.signature == signature {
            return (
                systemPrompt: cached.systemPrompt.isEmpty ? nil : cached.systemPrompt,
                passportBlock: cached.passportBlock
            )
        }

        var passportParts: [String] = []
        var used = 0
        for doc in activeDocs {
            let perDocMax = max(420, passportBudgetChars / max(activeDocs.count, 1))
            let trimmedPassport = self.trimContextPayload(doc.passportSummary, maxChars: perDocMax)
            if !trimmedPassport.isEmpty && used + trimmedPassport.count + 8 <= max(passportBudgetChars, 460) {
                passportParts.append(trimmedPassport)
                used += trimmedPassport.count + 8
            }
        }

        let builtPassport = passportParts.joined(separator: "\n\n")
        self.cachedPrefix = CachedPrefixPayload(
            signature: signature,
            systemPrompt: normalizedSys,
            passportBlock: builtPassport
        )
        return (
            systemPrompt: normalizedSys.isEmpty ? nil : normalizedSys,
            passportBlock: builtPassport
        )
    }

    public func Send(
        message in_text: String,
        append_user_message: Bool = true,
        system_prompt: String? = nil,
        attachment: String? = nil,
        attachment_type: String? = nil,
        useRag: Bool = false,
        useWebSearch: Bool = false,
        forcedModelSearchQuery: String? = nil
    ) async {
        let trimmedInput = in_text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedInput.isEmpty || attachment != nil else { return }

        resolveActiveChatNameIfEmpty()

        if forcedModelSearchQuery == nil {
            if append_user_message {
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
            } else {
                ChatMemoryManager.shared.recordUserTurn(chatName: self.chat_name, text: in_text)
            }
        }

        if self.chat == nil {
            self.state = .loading
            guard self.load_model_by_chat_name_prepare(
                self.chat_name,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type
            ) == true else {
                let errMsg = self.lastPrepareErrorDetail ?? "Failed to initialize model."
                if self.lastPrepareErrorDetail == nil {
                    self.recordDiagnosticError(errMsg, promptText: in_text)
                }
                self.finish_load(append_err_msg: true, msg_text: errMsg)
                return
            }
            _ = self.load_model_by_chat_name(
                self.chat_name,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type,
                useRag: useRag,
                useWebSearch: useWebSearch
            )
            return
        }

        guard let chatObj = self.chat, let chatModel = chatObj.model else {
            let errMsg = "Model context is unavailable."
            self.recordDiagnosticError(errMsg, promptText: in_text)
            self.finish_load(append_err_msg: true, msg_text: errMsg)
            return
        }

        let generationID = UUID()
        self.activeGenerationID = generationID
        self.pendingModelSearchQuery = nil
        chatObj.flagExit = false
        self.predicting = true
        self.numberOfTokens = 0
        self.action_button_icon = "stop.circle"
        self.resetThinkingState()
        self.prepareActiveStopWords(from: chatModel.contextParams)
        self.start_predicting_time = DispatchTime.now()

        let assistantMsg: Message
        if forcedModelSearchQuery != nil, let existingLast = self.messages.last, existingLast.sender == .system {
            assistantMsg = existingLast
            resetLastAssistantMessageForRetry()
        } else {
            assistantMsg = Message(sender: .system, state: .none, text: "", tok_sec: 0)
            appendMessageSafe(assistantMsg)
        }
        self.AI_typing += 1

        let dynamicBudgetChars = self.computeRemainingContextBudgetChars(
            contextTotal: chatModel.contextParams.context,
            nPast: chatModel.nPast,
            reserveForReplyTokens: 512
        )

        let activeDocs = useRag ? self.ragDocuments.filter { $0.isSelected } : []
        let passportBudget = activeDocs.isEmpty ? 0 : max(460, min(1400, dynamicBudgetChars / 4))

        let isImmediateWebSearch = useWebSearch && (
            forcedModelSearchQuery != nil || WebSearchService.requiresImmediateSearch(for: in_text)
        )
        let allowAgenticSearchProbe = useWebSearch && !isImmediateWebSearch && !useRag

        let fallbackSystem = isDeepThoughtQwen35Model(self.model_name)
            ? Self.deepThoughtSTEMSystemPrompt
            : Self.defaultAssistantSystemPrompt

        var effectiveRawSystemPrompt = system_prompt
        if allowAgenticSearchProbe {
            let baseSys = (system_prompt ?? fallbackSystem).trimmingCharacters(in: .whitespacesAndNewlines)
            effectiveRawSystemPrompt = baseSys + "\n\n" + Self.agenticSearchSystemInstruction
        }

        let prefixBundle = self.resolveCachedPrefix(
            rawSystemPrompt: effectiveRawSystemPrompt,
            maxSystemChars: max(900, dynamicBudgetChars / 3),
            activeDocs: activeDocs,
            passportBudgetChars: passportBudget
        )

        let remainingForTurnContext = max(320, dynamicBudgetChars - prefixBundle.passportBlock.count)
        let dynamicCtx = await self.prepareDynamicContext(
            query: in_text,
            useRag: useRag,
            performWebSearchNow: isImmediateWebSearch,
            forcedWebQuery: forcedModelSearchQuery,
            isColdStart: chatModel.nPast == 0,
            prefixPassportBlock: prefixBundle.passportBlock,
            maxChars: remainingForTurnContext
        )

        self.state = .none

        let finalSystemPrompt = prefixBundle.systemPrompt
        let groundedPrompt = self.buildGroundedPrompt(
            userQuery: in_text,
            supplementalContext: dynamicCtx.supplementalContext
        )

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
            sampleParams: chatModel.sampleParams
        )

        let imgPath: String? = (attachment_type == "img") ? attachment : nil
        let capturedSourcesFooter = sourcesFooter

        let streamLock = NSLock()
        var bufferedRawText = ""
        var completionFinalString = ""

        chatObj.conversation(
            groundedPrompt,
            { str, time in
                let shouldBreakLoop = InferenceDiagnosticsManager.shared.recordToken(str)
                streamLock.lock()
                bufferedRawText += str
                streamLock.unlock()

                if shouldBreakLoop {
                    chatObj.flagExit = true
                }

                DispatchQueue.main.async {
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

                    _ = self.process_predicted_str(
                        str,
                        time,
                        &msgCopy,
                        generationID: generationID,
                        allowAgenticSearchProbe: allowAgenticSearchProbe,
                        onAgenticSearchTriggered: { modelSearchQuery in
                            self.pendingModelSearchQuery = modelSearchQuery
                            chatObj.flagExit = true
                        }
                    )
                }
            },
            nil,
            { finalStr in
                streamLock.lock()
                completionFinalString = finalStr
                let fallbackAccumulated = bufferedRawText
                streamLock.unlock()

                let resolvedText = completionFinalString.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? fallbackAccumulated
                    : completionFinalString

                DispatchQueue.main.async {
                    if let triggeredQuery = self.pendingModelSearchQuery, self.activeGenerationID == generationID {
                        self.pendingModelSearchQuery = nil
                        self.activeGenerationID = nil
                        Task {
                            await self.Send(
                                message: in_text,
                                append_user_message: false,
                                system_prompt: system_prompt,
                                attachment: attachment,
                                attachment_type: attachment_type,
                                useRag: useRag,
                                useWebSearch: true,
                                forcedModelSearchQuery: triggeredQuery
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
            img_path: imgPath
        )
    }

    private func prepareDynamicContext(
        query: String,
        useRag: Bool,
        performWebSearchNow: Bool,
        forcedWebQuery: String?,
        isColdStart: Bool,
        prefixPassportBlock: String,
        maxChars: Int
    ) async -> (supplementalContext: String, webSnippets: [WebSearchSnippet], resolvedQuery: String) {
        var supplementalBlocks: [String] = []
        var webSnippets: [WebSearchSnippet] = []
        var resolvedQuery = forcedWebQuery ?? query

        if isColdStart {
            let coldBudget = min(1000, max(250, maxChars / 4))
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
            let ragBudget = performWebSearchNow ? Int(Double(maxChars) * 0.65) : Int(Double(maxChars) * 0.85)
            let ragContext = await self.retrieveRagSnippets(
                query: query,
                prefixPassportBlock: prefixPassportBlock,
                maxChars: max(250, ragBudget)
            )
            if !ragContext.isEmpty {
                supplementalBlocks.append(ragContext)
            }
        }

        if performWebSearchNow {
            self.state = .webSearch
            let searchInput = forcedWebQuery ?? query
            let topicHint = (forcedWebQuery != nil)
                ? ""
                : ChatMemoryManager.shared.activeTopicHint(for: self.chat_name, excluding: query)
            let searchRes = await WebSearchService.searchSnippets(
                query: searchInput,
                topicHint: topicHint,
                maxResults: 4,
                isModelGeneratedQuery: forcedWebQuery != nil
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
                self.lastTurnSnippetSignatures = Set(webSnippets.map { String($0.snippet.prefix(90)).lowercased() })
                self.turnsSinceLastHeavyContext = 0
            }
        }

        if !useRag && !(performWebSearchNow && !webSnippets.isEmpty) {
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
        maxChars: Int
    ) async -> String {
        ResetRAGUrl()
        await self.refreshRAGDocumentsState()
        guard !self.ragDocuments.isEmpty else { return "" }

        if !self.ragIndexLoaded {
            await self.LoadRAGIndex(ragURL: self.ragUrl)
        } else {
            await ensureDocumentsIndexed(ragURL: self.ragUrl, chunkSize: self.chunkSize, chunkOverlap: self.chunkOverlap)
        }

        let activeDocs = self.ragDocuments.filter { $0.isSelected }
        guard !activeDocs.isEmpty else { return "" }

        var sections: [String] = []
        sections.append("""
        [ИНСТРУКЦИЯ ПО АНАЛИЗУ ДОКУМЕНТОВ]
        1. Отвечай строго на основе приведённого Паспорта документа и найденных фрагментов.
        2. Если в документе указан закрытый перечень услуг, условий или показаний, а запрошенного пункта там нет — прямо ответь, что он НЕ предусмотрен документом.
        3. Обращай особое внимание на модальные глаголы («вправе» / «обязан»), отрицания («не», «за исключением», «кроме») и сроки («рабочие» / «календарные» дни). Всегда указывай номер пункта и страницу.
        """)

        var usedChars = sections.joined(separator: "\n").count

        if !prefixPassportBlock.isEmpty {
            let availableForPassport = max(420, maxChars - usedChars - 350)
            let fittedPassport = self.trimContextPayload(prefixPassportBlock, maxChars: availableForPassport)
            sections.append(fittedPassport)
            usedChars += fittedPassport.count + 10
        }

        if activeDocs.count == 2 {
            let diffBudget = isComparisonQuery(query) ? min(2200, maxChars - usedChars) : min(1100, (maxChars - usedChars) / 2)
            if diffBudget > 350 {
                let diffReport = buildActiveDocumentsDiffReport(ragURL: self.ragUrl, maxChars: diffBudget)
                if !diffReport.isEmpty && usedChars + diffReport.count <= maxChars {
                    sections.append(diffReport)
                    usedChars += diffReport.count
                }
            }
        }

        let adaptiveTop = maxChars < 1200 ? 2 : (maxChars < 2400 ? 4 : max(self.ragTop, 6))
        let hits = await hybridSearchDocuments(query: query, ragURL: self.ragUrl, top: adaptiveTop)

        let freshHits = hits.filter { !self.lastTurnSnippetSignatures.contains(self.snippetSignature($0.text)) }
        let orderedHits = freshHits.isEmpty ? hits : (freshHits + hits.filter { self.lastTurnSnippetSignatures.contains(self.snippetSignature($0.text)) })

        if !orderedHits.isEmpty {
            var hitLines: [String] = ["[НАЙДЕННЫЕ ФРАГМЕНТЫ ДОКУМЕНТОВ (\(orderedHits.count))]"]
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
                self.lastTurnSnippetSignatures = nextSignatures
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
        return String(trimmed.prefix(maxChars))
    }

    private func sanitizeAssistantResponse(_ raw: String) -> String {
        var cleaned = raw

        if let thinkOpen = cleaned.range(of: "<think>"),
           let thinkClose = cleaned.range(of: "</think>"),
           thinkOpen.lowerBound < thinkClose.upperBound {
            cleaned.removeSubrange(thinkOpen.lowerBound..<thinkClose.upperBound)
        }

        if let regex = Self.searchTagCleanupRegex {
            let range = NSRange(cleaned.startIndex..<cleaned.endIndex, in: cleaned)
            cleaned = regex.stringByReplacingMatches(in: cleaned, options: [], range: range, withTemplate: "")
        }

        let turnLeakMarkers = ["\nUser:", "\nAssistant:", "\nПользователь:", "\nАссистент:", "<|im_end|>", "</s>"]
        for marker in turnLeakMarkers {
            if let range = cleaned.range(of: marker) {
                cleaned = String(cleaned[..<range.lowerBound])
            }
        }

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
