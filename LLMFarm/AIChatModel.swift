//
//  AIChatModel.swift
//  LLMFarm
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
    private var lastContextModeSignature: String = "offline"

    public var ragUrl: URL
    private var ragTop: Int = 3
    private var chunkSize: Int = 256
    private var chunkOverlap: Int = 100
    private var currentModel: EmbeddingModelType = .minilmMultiQA
    private var comparisonAlgorithm: SimilarityMetricType = .dotproduct
    private var chunkMethod: TextSplitterType = .recursive

    @Published var isThinking: Bool = false
    private var answerStarted: Bool = false
    private var thinkBuffer: String = ""

    private var lastUIUpdateTime: UInt64 = 0
    private let uiUpdateIntervalNs: UInt64 = 40_000_000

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

    private static let defaultAntiHallucinationSystemPrompt =
        "Ты точный и честный ИИ-ассистент. Внимательно учитывай историю нашего диалога и отвечай строго по фактам на языке пользователя. Никогда не выдумывай цитаты, стихи, даты или имена: если точный ответ неизвестен, прямо сообщи об этом."

    public init() {
        LocalizationBundle.activate()
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
    }

    public func ResetRAGUrl() {
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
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

        self.finish_load()
        var system_prompt: String? = nil
        if chatModel.nPast == 0 {
            let effectiveSystemPrompt = chatModel.contextParams.system_prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? Self.defaultAntiHallucinationSystemPrompt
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
        let nextChatName = chat_selection["chat"] ?? "Not selected"
        if self.chat?.chatName != nextChatName {
            self.chat = nil
        }
        self.chat_name = nextChatName
        self.Title = chat_selection["title"] ?? ""
        self.is_mmodal = chat_selection["mmodal"] == "1"
        messages_lock.lock()
        if let chatFile = chat_selection["chat"] {
            self.messages = load_chat_history(chatFile + ".json") ?? []
        } else {
            self.messages = []
        }
        messages_lock.unlock()
        ChatMemoryManager.shared.syncFromMessagesIfNeeded(chatName: self.chat_name, messages: self.messages)
        self.state_dump_path = get_state_path_by_chat_name(chat_name) ?? ""
        ResetRAGUrl()
        self.ragIndexLoaded = false
        self.lastContextModeSignature = "offline"
        self.AI_typing = -Int.random(in: 0..<100000)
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

    private func applyMinP(_ chat_config: Dictionary<String, AnyObject>,
                           sampleParams: inout ModelSampleParams) {
        if let minPVal = chat_config["min_p"] as? Double {
            sampleParams.min_p = Float(minPVal)
        } else if let minPFloat = chat_config["min_p"] as? Float {
            sampleParams.min_p = minPFloat
        }
    }

    public func update_chat_params() {
        guard var chat_config = getChatInfo(self.chat?.chatName ?? "") else { return }
        sanitizeChatConfig(&chat_config)
        var sampleParams = get_model_sample_param_by_config(chat_config)
        let contextParams = get_model_context_param_by_config(chat_config)
        applyMinP(chat_config, sampleParams: &sampleParams)
        self.chat?.model?.contextParams = contextParams
        self.chat?.model?.sampleParams = sampleParams
    }

    public func load_model_by_chat_name_prepare(_ chat_name: String, in_text: String, attachment: String? = nil, attachment_type: String? = nil) -> Bool? {
        guard var chat_config = getChatInfo(chat_name),
              chat_config["model_inference"] != nil,
              let model = chat_config["model"] as? String else {
            return nil
        }

        self.chat = nil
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

        sanitizeChatConfig(&chat_config)

        var model_sample_param = get_model_sample_param_by_config(chat_config)
        var model_context_param = get_model_context_param_by_config(chat_config)
        applyMinP(chat_config, sampleParams: &model_sample_param)

        if let grammar = chat_config["grammar"] as? String, grammar != "<None>", !grammar.isEmpty {
            model_context_param.grammar_path = get_grammar_path_by_name(grammar)
        }

        self.chunkSize = chat_config["chunk_size"] as? Int ?? self.chunkSize
        self.chunkOverlap = chat_config["chunk_overlap"] as? Int ?? self.chunkOverlap
        self.ragTop = chat_config["rag_top"] as? Int ?? self.ragTop
        self.currentModel = getCurrentModelFromStr(chat_config["current_model"] as? String ?? "")
        self.comparisonAlgorithm = getComparisonAlgorithmFromStr(chat_config["comparison_algorithm"] as? String ?? "")
        self.chunkMethod = getChunkMethodFromStr(chat_config["chunk_method"] as? String ?? "")

        self.chat = AI(_modelPath: modelURL, _chatName: chat_name)
        guard let chat = self.chat else { return nil }
        chat.initModel(model_context_param.model_inference, contextParams: model_context_param)
        guard let chatModel = chat.model else { return nil }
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
        save_chat_history(self.messages, self.chat_name + ".json")
        self.chat?.model?.save_state()
    }

    private func resetThinkingState() {
        self.isThinking = false
        self.answerStarted = false
        self.thinkBuffer = ""
    }

    public func stop_predict(is_error: Bool = false) {
        self.chat?.flagExit = true
        let elapsed = Double((DispatchTime.now().uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds)) / 1_000_000_000
        self.total_sec = max(elapsed, 0.001)
        if let last_message = messages.last {
            messages_lock.lock()
            if last_message.state == .predicting || last_message.state == .none {
                messages[messages.endIndex - 1].state = .predicted(totalSecond: self.total_sec)
                messages[messages.endIndex - 1].tok_sec = Double(self.numberOfTokens) / self.total_sec
            }
            if is_error {
                messages[messages.endIndex - 1].state = .error
            }
            messages_lock.unlock()
            if !last_message.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: last_message.text)
            }
            VoiceAssistantManager.shared.appendStreamingText(last_message.text, messageID: last_message.id, isFinal: true)
        }
        self.predicting = false
        self.tok_sec = Double(self.numberOfTokens) / self.total_sec
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        self.AI_typing = 0
        self.resetThinkingState()
        InferenceDiagnosticsManager.shared.finishSession(
            reason: is_error ? "Error / Aborted" : "Stopped (stop_word or user)",
            durationSec: self.total_sec
        )
        self.save_chat_history_and_state()
        if is_error {
            self.chat = nil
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

    public func process_predicted_str(_ str: String, _ time: Double, _ message: inout Message) -> Bool {
        let check = check_stop_words(str, &message.text)
        if !check {
            self.stop_predict()
        }
        if !check || self.chat?.flagExit == true || self.chat_name != self.chat?.chatName {
            return false
        }

        self.numberOfTokens += 1
        let shouldBreakLoop = InferenceDiagnosticsManager.shared.recordToken(str)
        if shouldBreakLoop {
            self.stop_predict()
            return false
        }

        if self.answerStarted {
            message.state = .predicting
            message.text += str
            update_last_message(&message)
            VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
            return true
        }

        self.thinkBuffer += str

        if let range = self.thinkBuffer.range(of: "</think>") {
            self.answerStarted = true
            self.isThinking = false
            let after = String(self.thinkBuffer[range.upperBound...])
            self.thinkBuffer = ""
            message.state = .predicting
            message.text = after.trimmingCharacters(in: .whitespacesAndNewlines)
            update_last_message(&message, force: true)
            VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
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

        let couldBeThink = self.thinkBuffer.hasPrefix("<") && "<think>".hasPrefix(self.thinkBuffer)

        if !couldBeThink {
            self.answerStarted = true
            let flushed = self.thinkBuffer
            self.thinkBuffer = ""
            message.state = .predicting
            message.text += flushed
            update_last_message(&message, force: true)
            VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: false)
            return true
        }

        message.state = .predicting
        return true
    }

    public func finish_load(append_err_msg: Bool = false, msg_text: String = "") {
        if append_err_msg {
            self.messages.append(Message(sender: .system, state: .error, text: msg_text, tok_sec: 0))
            self.stop_predict(is_error: true)
        }
        self.state = .completed
        if !self.title_backup.isEmpty {
            self.Title = self.title_backup
        }
    }

    public func finish_completion(_ final_str: String, _ message: inout Message) {
        self.cur_t_name = ""
        self.load_progress = 0
        self.AI_typing = 0
        let elapsed = Double((DispatchTime.now().uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds)) / 1_000_000_000
        self.total_sec = max(elapsed, 0.001)
        if self.chat_name == self.chat?.chatName, self.chat?.flagExit != true {
            if !self.answerStarted && !self.thinkBuffer.isEmpty && !self.isThinking {
                message.text += self.thinkBuffer
            }
            message.tok_sec = self.tok_sec != 0 ? self.tok_sec : Double(self.numberOfTokens) / self.total_sec
            message.state = .predicted(totalSecond: self.total_sec)
            update_last_message(&message, force: true)
            if !message.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: message.text)
            }
            VoiceAssistantManager.shared.appendStreamingText(message.text, messageID: message.id, isFinal: true)
        }
        self.predicting = false
        self.numberOfTokens = 0
        self.action_button_icon = "paperplane"
        if final_str.hasPrefix("[Error]") {
            self.messages.append(Message(sender: .system, state: .error, text: "Eval \(final_str)", tok_sec: 0))
        }
        InferenceDiagnosticsManager.shared.finishSession(
            reason: final_str.isEmpty ? "Completed (EOS)" : "Completed: \(final_str)",
            durationSec: self.total_sec
        )
        self.resetThinkingState()
        self.save_chat_history_and_state()
    }

    public func LoadRAGIndex(ragURL: URL) async {
        updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
        await loadExistingIndex(url: ragURL, name: "RAG_index")
        ragIndexLoaded = true
    }

    // MARK: - Intent-роутинг и единый агрегатор источников (Память + RAG + Web)

    /// Определяет, является ли сообщение разговорной/аналитической обработкой уже сказанного
    /// (перевод, пересказ, объяснение смысла, сокращение), для которой не нужен новый поиск в сети/RAG.
    private func isConversationalFollowUpOnly(_ query: String) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        guard lower.count <= 140 else { return false }

        let analyticalMarkers = [
            "смысл", "объясни", "переведи", "сократи", "перепиши", "подытожь", "резюме",
            "что ты думаешь", "оцени", "проанализируй", "разбери", "эти строки", "этот текст",
            "об этом", "почему так", "проще", "своими словами",
            "explain", "translate", "summarize", "rewrite", "shorter", "what do you think", "these lines"
        ]
        let externalLookupMarkers = [
            "найди", "поищи", "загугли", "в интернете", "в файле", "в документе",
            "пришли", "цитат", "дата", "когда", "кто написал", "источник", "ссылк",
            "search", "find", "lookup", "source", "quote", "when", "who wrote"
        ]

        let hasAnalytical = analyticalMarkers.contains { lower.contains($0) }
        let hasLookup = externalLookupMarkers.contains { lower.contains($0) }
        return hasAnalytical && !hasLookup
    }

    private func trimToSentenceBoundary(_ text: String, maxChars: Int) -> String {
        guard text.count > maxChars else { return text }
        let slice = String(text.prefix(maxChars))
        if let lastDot = slice.lastIndex(where: { $0 == "." || $0 == "!" || $0 == "?" || $0 == "\n" }),
           slice.distance(from: slice.startIndex, to: lastDot) > maxChars / 2 {
            return String(slice[...lastDot])
        }
        return slice + "…"
    }

    public func Send(message in_text: String, append_user_message: Bool = true, system_prompt: String? = nil, attachment: String? = nil, attachment_type: String? = nil, useRag: Bool = false, useWebSearch: Bool = false) async {
        self.AI_typing += 1

        if append_user_message {
            let requestMessage = Message(sender: .user, state: .typed, text: in_text, tok_sec: 0, attachment: attachment, attachment_type: attachment_type)
            self.messages.append(requestMessage)
            ChatMemoryManager.shared.recordUserTurn(chatName: self.chat_name, text: in_text)
        }

        if self.chat == nil {
            guard load_model_by_chat_name_prepare(chat_name, in_text: in_text, attachment: attachment, attachment_type: attachment_type) != nil else {
                return
            }
        }

        if self.chat?.model?.context == nil {
            self.state = .loading
            title_backup = Title
            Title = "loading..."
            if self.load_model_by_chat_name(
                self.chat_name,
                in_text: in_text,
                attachment: attachment,
                attachment_type: attachment_type,
                useRag: useRag,
                useWebSearch: useWebSearch
            ) == nil {
                finish_load(append_err_msg: true, msg_text: "Model load error")
            }
            return
        }

        // Динамический бюджет символов под окно контекста устройства (~1 токен ≈ 2.6 символа для кириллицы)
        let ctxTokens = Int(self.chat?.model?.contextParams.context ?? 4096)
        let totalPromptBudgetChars = max(2400, Int(Double(ctxTokens) * 2.6 * 0.65))
        let memoryBudgetChars = Int(Double(totalPromptBudgetChars) * 0.32)
        let externalSourcesBudgetChars = Int(Double(totalPromptBudgetChars) * 0.52)

        let skipExternalLookup = isConversationalFollowUpOnly(in_text)
        var ragChunks: [String] = []
        var webSnippets: [WebSearchSnippet] = []
        var webQueryUsed = ""

        // 1. Локальный поиск по документам (RAG)
        if useRag && !skipExternalLookup {
            if !self.ragIndexLoaded {
                self.state = .ragIndexLoading
                await self.LoadRAGIndex(ragURL: self.ragUrl)
            }
            self.state = .ragSearch
            let results = await searchIndexWithQuery(query: in_text, top: self.ragTop) ?? []
            let relevantRag = results.filter { $0.score > 0.12 }
            for (idx, item) in relevantRag.enumerated() {
                let sourceName = item.metadata["source"] ?? "Документ"
                let cleanChunk = item.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleanChunk.isEmpty {
                    ragChunks.append("[Файл \(idx + 1): \(sourceName)]\n\(cleanChunk)")
                }
            }
        }

        // 2. Поиск в интернете (WebSearch)
        if useWebSearch && !skipExternalLookup {
            self.state = .webSearch
            let memoryCtx = ChatMemoryManager.shared.recentContextKeywords(for: self.chat_name, excluding: in_text)
            let searchOutcome = await WebSearchService.searchSnippets(
                query: in_text,
                recentDialogueContext: memoryCtx,
                maxResults: 3
            )
            webSnippets = searchOutcome.snippets
            webQueryUsed = searchOutcome.effectiveQuery
        }

        // 3. Проверка режима и извлечение початовой памяти из ChatMemoryManager
        let modeSignature = "\(useRag ? "rag1" : "rag0")_\(useWebSearch ? "web1" : "web0")"
        let modeChanged = (modeSignature != lastContextModeSignature)
        lastContextModeSignature = modeSignature

        let nPast = self.chat?.model?.nPast ?? 0
        let needFullDialogueInPrompt = (nPast == 0) || modeChanged || !ragChunks.isEmpty || !webSnippets.isEmpty
        let memoryBlock = ChatMemoryManager.shared.buildPromptMemoryBlock(
            for: self.chat_name,
            excluding: in_text,
            includeFullRecentTurns: needFullDialogueInPrompt,
            maxChars: memoryBudgetChars
        )

        // 4. Единый плоский агрегатор источников: Память -> Файлы (RAG) -> Интернет (Web)
        var sourceSections: [String] = []
        if !ragChunks.isEmpty {
            sourceSections.append("Фрагменты из прикреплённых файлов пользователя:\n" + ragChunks.joined(separator: "\n\n"))
        }
        if !webSnippets.isEmpty {
            let webFormatted = webSnippets.enumerated().map { idx, item in
                "[\(idx + 1)] \(item.title) (\(item.source))\nURL: \(item.url)\n\(item.snippet)"
            }.joined(separator: "\n\n---\n\n")
            sourceSections.append("Материалы из интернета (запрос: «\(webQueryUsed)»):\n" + webFormatted)
        }

        let trimmedExternal = trimToSentenceBoundary(
            sourceSections.joined(separator: "\n\n====================\n\n"),
            maxChars: externalSourcesBudgetChars
        )

        var finalPromptText = in_text
        if !trimmedExternal.isEmpty {
            finalPromptText = """
            Используй контекст текущего чата и приведённые ниже проверенные источники.
            Приоритет источников: 1) прикреплённые файлы пользователя; 2) материалы из интернета; 3) история чата.
            Правила: опирайся строго на факты и цитаты из источников, не выдумывай отсутствующие строки или даты, отвечай на языке пользователя.

            \(memoryBlock.isEmpty ? "" : "\(memoryBlock)\n\n")\(trimmedExternal)

            Запрос пользователя: \(in_text)
            """
        } else if !memoryBlock.isEmpty && (nPast == 0 || modeChanged) {
            finalPromptText = """
            \(memoryBlock)

            Запрос пользователя: \(in_text)
            """
        }

        if !ragChunks.isEmpty {
            let ragPreview = ragChunks.joined(separator: "\n\n---\n\n")
            let requestMessage = Message(sender: .user_rag, state: .typed, text: in_text, tok_sec: 0, attachment: ragPreview, attachment_type: "rag")
            self.messages.append(requestMessage)
        }

        self.state = .completed
        self.chat?.chatName = self.chat_name
        self.chat?.flagExit = false

        self.resetThinkingState()
        self.lastUIUpdateTime = 0

        var message = Message(sender: .system, text: "", tok_sec: 0)
        self.messages.append(message)
        VoiceAssistantManager.shared.beginStreamingSession(for: message.id)
        self.numberOfTokens = 0
        self.total_sec = 0.0
        self.predicting = true
        self.action_button_icon = "stop.circle"
        InferenceDiagnosticsManager.shared.beginSession(
            chatName: self.chat_name,
            modelName: self.model_name,
            promptText: finalPromptText,
            systemPrompt: system_prompt,
            contextParams: self.chat?.model?.contextParams,
            sampleParams: self.chat?.model?.sampleParams
        )
        let img_real_path = get_path_by_short_name(attachment ?? "unknown", dest: "cache/images")
        self.start_predicting_time = DispatchTime.now()
        self.chat?.conversation(finalPromptText, { str, time in
            _ = self.process_predicted_str(str, time, &message)
        }, { _, _ in }, { final_str in
            self.finish_completion(final_str, &message)
        }, system_prompt: system_prompt, img_path: img_real_path)
    }
}
