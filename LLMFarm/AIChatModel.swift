//
//  AIChatModel.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import NaturalLanguage
import JavaScriptCore
#if canImport(Vision)
import Vision
#endif
#if canImport(EventKit)
import EventKit
#endif
#if os(iOS)
import UIKit
import ImageIO
#endif
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA
import llmfarm_core

enum ModelLoadState {
    case not_loaded
    case loading
    case loaded
    case error
    case ragIndexLoading
    case ragSearch
    case webSearch
}

/// ВАЖНО: `RAGDocumentRecord` уже объявлен в `RAG/RAG.swift:48`. Не дублируем.

/// Потокобезопасный контейнер для одного значения.
final class StateBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: T

    init(_ value: T) { self._value = value }

    var value: T {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _value
        }
        set {
            lock.lock()
            _value = newValue
            lock.unlock()
        }
    }
}

@MainActor
final class AIChatModel: ObservableObject {

    // MARK: - Публикуемое состояние UI

    @Published var messages: [Message] = []
    @Published var AI_typing: Int = 0
    @Published var isThinking: Bool = false
    @Published var state: ModelLoadState = .not_loaded
    @Published var model_loading: Bool = false
    @Published var model_loaded: Bool = false
    @Published var title: String = ""
    @Published var chat_name: String = "default"
    @Published var model_name: String = ""
    @Published var numberOfTokens: Int = 0
    @Published var total_sec: Double = 0.0
    @Published var action_button_icon: String = "paperplane"

    // MARK: - Фактически загруженная в память модель

    private var loadedModelFileName: String = ""
    private var loadedChatName: String = ""

    // MARK: - Совместимость с UI

    var Title: String {
        get { title }
        set { title = newValue }
    }

    var predicting: Bool { AI_typing > 0 }

    @Published var load_progress: Double = 0.0
    @Published var ragIndexLoaded: Bool = false
    @Published var ragDocuments: [RAGDocumentRecord] = []
    @Published var ragDocumentsState: [String: Bool] = [:]

    // MARK: - Конфигурация

    @Published var is_mmodal: Bool = false
    @Published var useRag: Bool = false
    @Published var useWebSearch: Bool = false
    @Published var ragTop: Int = 3
    @Published var thinking_mode: String = "auto"

    var ragUrl: URL = URL(fileURLWithPath: "")
    var chat: AI? = nil
    var modelConfig: [String: AnyObject] = [:]
    var detectedPreset: DetectedModelPreset? = nil

    // MARK: - Потокобезопасные флаги

    private let abortBox = StateBox(false)
    private let loopGuardBox = StateBox(false)

    private var abortRequestedForCurrentGeneration: Bool {
        get { abortBox.value }
        set { abortBox.value = newValue }
    }

    private var loopGuardTriggeredForCurrentGeneration: Bool {
        get { loopGuardBox.value }
        set { loopGuardBox.value = newValue }
    }

    private var activeGenerationID: UUID? = nil
    private var lastTerminationWasLoopOrAbort: Bool = false
    private var stoppedByStopWordForCurrentGeneration: Bool = false

    // MARK: - Маршрутизатор, семантическая карта, память

    let promptRouter = PromptRouter()
    let semanticMap = SemanticContextMapManager()

    private var activeSystemRoleSignature: String = ""
    private var activePrefixSnapshotSignature: String = ""
    private var lastTurnSnippetSignatures: Set<String> = []
    private var turnsSinceLastHeavyContext: Int = 0
    private var lastUserQueryNormalized: String = ""
    private var nPastBeforeLastTurn: Int32 = 0

    private var baseSampleParams: ModelSampleParams? = nil
    private var basePromptFormat: String? = nil

    // MARK: - Буферы потокового парсера

    private var currentStreamedAnswer: String = ""
    private var thinkBuffer: String = ""
    private var answerStarted: Bool = false
    private var mathEvalTailBuffer: String = ""

    private var agenticProbeActive: Bool = false
    private var agenticProbeBuffer: String = ""
    private var pendingAgenticSearchQuery: String? = nil

    // MARK: - Агент умного дома (Home Assistant / Wi-Fi / HomeKit)

    private var smartHomeAgent: HomeAssistantAgent? = nil
    private var lastSmartHomeConfigSignature: String = ""

    // MARK: - Инициализация

    public init() {
        LocalizationBundle.activate()
        LLaMa.warmUpBackendInBackground()
        #if os(iOS)
        UIDevice.current.isBatteryMonitoringEnabled = true
        #endif
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
    }

    // MARK: - Вспомогательная проверка имени модели

    private func normalizedModelFileName(from raw: String?) -> String {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return ""
        }
        return URL(fileURLWithPath: raw).lastPathComponent
    }

    // MARK: - Управление сессией чата

    func updateChatTarget(chatName: String) {
        let trimmed = chatName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if self.chat_name != trimmed {
            self.chat_name = trimmed
            let ragDir = GetRagDirRelPath(chat_name: trimmed)
            if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                self.ragUrl = docs.appendingPathComponent(ragDir)
                self.semanticMap.bindStorageDirectory(self.ragUrl)
            }
            self.promptRouter.resetState()
            self.activeSystemRoleSignature = ""
            self.activePrefixSnapshotSignature = ""
            self.lastTurnSnippetSignatures.removeAll()
            self.lastUserQueryNormalized = ""
            self.nPastBeforeLastTurn = 0
            self.chat?.model?.rewindContext(toPos: 0)
            self.refreshRAGDocumentsState()
        }
    }

    func createNewChatSession(newChatName: String, keepLoadedModel: Bool = true) {
        stop_predict()
        self.messages.removeAll()
        self.promptRouter.resetState()
        self.semanticMap.reset()
        self.activeSystemRoleSignature = ""
        self.activePrefixSnapshotSignature = ""
        self.lastTurnSnippetSignatures.removeAll()
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false

        self.chat_name = newChatName
        let ragDir = GetRagDirRelPath(chat_name: newChatName)
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            self.ragUrl = docs.appendingPathComponent(ragDir)
            self.semanticMap.bindStorageDirectory(self.ragUrl)
        }

        if keepLoadedModel, let loadedModel = self.chat?.model {
            loadedModel.rewindContext(toPos: 0)
            self.loadedChatName = newChatName
        } else {
            unloadModel()
        }
        self.refreshRAGDocumentsState()
    }

    func createNewChatSession(titlePrefix: String, icon: String) -> Dictionary<String, String>? {
        stop_predict()
        self.messages.removeAll()
        self.promptRouter.resetState()
        self.semanticMap.reset()
        self.activeSystemRoleSignature = ""
        self.activePrefixSnapshotSignature = ""
        self.lastTurnSnippetSignatures.removeAll()
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false

        let shortID = String(UUID().uuidString.prefix(8).lowercased())
        let newChatName = "rag_\(shortID)"
        let newTitle = "\(titlePrefix) • \(shortID)"

        let modelFile: String
        if let m = self.modelConfig["model"] as? String, !m.isEmpty {
            modelFile = m
        } else if !self.model_name.isEmpty {
            modelFile = self.model_name
        } else {
            modelFile = "Select model"
        }

        var options: [String: Any] = [:]
        for (k, v) in self.modelConfig { options[k] = v }
        options["model"] = modelFile
        options["title"] = newTitle
        options["icon"] = icon

        _ = CreateChat(options, edit_chat_dialog: false, chat_name: newChatName)

        self.chat_name = newChatName
        self.title = newTitle

        var newConfig: [String: AnyObject] = [:]
        for (k, v) in options { newConfig[k] = v as AnyObject }
        self.modelConfig = newConfig

        let ragDir = GetRagDirRelPath(chat_name: newChatName)
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            self.ragUrl = docs.appendingPathComponent(ragDir)
            self.semanticMap.bindStorageDirectory(self.ragUrl)
        }

        if let loadedModel = self.chat?.model {
            loadedModel.rewindContext(toPos: 0)
            self.loadedChatName = newChatName
        }

        return [
            "chat": newChatName,
            "title": newTitle,
            "model": modelFile,
            "chat_style": "DocC"
        ]
    }

    func unloadModel() {
        stop_predict()
        self.chat?.model?.unload()
        self.chat = nil
        self.model_loaded = false
        self.model_loading = false
        self.state = .not_loaded
        self.baseSampleParams = nil
        self.basePromptFormat = nil
        self.load_progress = 0.0
        self.loadedModelFileName = ""
        self.loadedChatName = ""
        self.activeSystemRoleSignature = ""
        self.activePrefixSnapshotSignature = ""
        self.lastTurnSnippetSignatures.removeAll()
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false
    }

    func stop_predict() {
        self.abortRequestedForCurrentGeneration = true
        self.AI_typing = 0
        self.isThinking = false
        self.action_button_icon = "paperplane"
        VoiceAssistantManager.shared.stopSpeaking()
        self.chat?.stop()
    }

    // MARK: - Совместимость: методы из OneShortQuery / UI

    func ResetRAGUrl() {
        let ragDir = GetRagDirRelPath(chat_name: self.chat_name)
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            self.ragUrl = docs.appendingPathComponent(ragDir)
            self.semanticMap.bindStorageDirectory(self.ragUrl)
        }
        self.ragIndexLoaded = false
        self.refreshRAGDocumentsState()
    }

    func LoadRAGIndex(ragURL: URL) async {
        self.ragUrl = ragURL
        self.ragIndexLoaded = true
    }

    func save_chat_history_and_state() {
        save_chat_history(self.messages, self.chat_name + ".json")
        ChatMemoryManager.shared.syncFromMessagesIfNeeded(chatName: self.chat_name, messages: self.messages)
    }

    func reload_chat(_ selection: Dictionary<String, String>?) {
        guard let selection = selection, let newChatName = selection["chat"] else { return }
        let prevChatName = self.chat_name
        updateChatTarget(chatName: newChatName)

        var targetModelFile = normalizedModelFileName(from: selection["model"])
        if let configAny = getChatInfo(newChatName) {
            var config: [String: AnyObject] = [:]
            for (k, v) in configAny { config[k] = v as AnyObject }
            self.modelConfig = config
            if let t = config["title"] as? String { self.title = t }
            if let m = config["model"] as? String {
                self.model_name = m
                targetModelFile = normalizedModelFileName(from: m)
            }
        }

        // КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ: если в памяти загружена другая модель (или другой чат),
        // выгружаем старую модель, чтобы следующий запрос загрузил правильную.
        if self.model_loaded && (
            (!targetModelFile.isEmpty && targetModelFile != self.loadedModelFileName) ||
            (prevChatName != newChatName && targetModelFile.isEmpty)
        ) {
            unloadModel()
        } else if self.model_loaded && prevChatName != newChatName {
            self.chat?.model?.rewindContext(toPos: 0)
            self.loadedChatName = newChatName
        }

        self.messages = load_chat_history(newChatName + ".json") ?? []
        self.ragIndexLoaded = false
    }

    func hard_reload_chat() {
        stop_predict()
        self.chat?.model?.rewindContext(toPos: 0)
        self.promptRouter.resetState()
        self.semanticMap.reset()
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.lastTerminationWasLoopOrAbort = false
        self.messages.removeAll()
        self.refreshRAGDocumentsState()
    }

    func refreshRAGDocumentsState() {
        guard let docsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            self.ragDocuments = []
            self.ragIndexLoaded = false
            return
        }

        let ragDir = docsURL.appendingPathComponent(GetRagDirRelPath(chat_name: self.chat_name))
        let manifestURL = ragDir.appendingPathComponent("RAG_manifest.json")

        var docs: [RAGDocumentRecord] = []
        if let data = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(RAGChatManifest.self, from: data) {
            docs = manifest.documents.map { doc in
                let selected = self.ragDocumentsState[doc.fileName] ?? doc.isSelected
                return RAGDocumentRecord(
                    fileName: doc.fileName,
                    pageCount: doc.pageCount,
                    charCount: doc.charCount,
                    fileSizeBytes: doc.fileSizeBytes,
                    isSelected: selected,
                    passportSummary: doc.passportSummary,
                    clauses: doc.clauses
                )
            }
        }

        self.ragDocuments = docs
        self.ragIndexLoaded = !docs.isEmpty
    }

    func toggleRAGDocumentSelection(fileName: String, isSelected: Bool) {
        self.ragDocumentsState[fileName] = isSelected
        let updated = setRAGDocumentSelected(
            fileName: fileName,
            isSelected: isSelected,
            ragURL: self.ragUrl,
            semanticMap: self.semanticMap
        )
        if !updated.isEmpty {
            self.ragDocuments = updated
        } else {
            self.ragDocuments = self.ragDocuments.map { doc in
                guard doc.fileName == fileName else { return doc }
                return RAGDocumentRecord(
                    fileName: doc.fileName,
                    pageCount: doc.pageCount,
                    charCount: doc.charCount,
                    fileSizeBytes: doc.fileSizeBytes,
                    isSelected: isSelected,
                    passportSummary: doc.passportSummary,
                    clauses: doc.clauses
                )
            }
        }
    }

    // MARK: - Загрузка конфигурации модели

    func load_model_by_chat_name_prepare(
        _ chatName: String,
        in_text query: String,
        attachment: String?
    ) -> (modelPath: String, contextParams: ModelContextParams, sampleParams: ModelSampleParams, preset: DetectedModelPreset)? {
        guard let configAny = getChatInfo(chatName) else { return nil }
        var config: [String: AnyObject] = [:]
        for (k, v) in configAny { config[k] = v as AnyObject }
        guard let prepared = load_model_by_chat_name_prepare(chatName: chatName, config: config) else {
            return nil
        }
        let aiInstance = AI(_modelPath: prepared.modelPath, _chatName: chatName)
        aiInstance.initModel(prepared.contextParams.model_inference, contextParams: prepared.contextParams)
        aiInstance.model?.sampleParams = prepared.sampleParams
        aiInstance.model?.parse_skip_tokens()
        self.chat = aiInstance
        return prepared
    }

    func load_model_by_chat_name_prepare(chatName: String, config: [String: AnyObject]) -> (
        modelPath: String,
        contextParams: ModelContextParams,
        sampleParams: ModelSampleParams,
        preset: DetectedModelPreset
    )? {
        self.chat_name = chatName
        self.modelConfig = config

        let ragDir = GetRagDirRelPath(chat_name: chatName)
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            self.ragUrl = docs.appendingPathComponent(ragDir)
            self.semanticMap.bindStorageDirectory(self.ragUrl)
        }

        guard let rawModelFile = config["model"] as? String, !rawModelFile.isEmpty else { return nil }

        let resolvedPath: String
        if FileManager.default.fileExists(atPath: rawModelFile) {
            resolvedPath = rawModelFile
        } else if let helperPath = get_path_by_short_name(rawModelFile, dest: "models") {
            resolvedPath = helperPath
        } else if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            resolvedPath = docs.appendingPathComponent("models").appendingPathComponent(rawModelFile).path
        } else {
            resolvedPath = rawModelFile
        }

        guard FileManager.default.fileExists(atPath: resolvedPath) else { return nil }

        self.model_name = URL(fileURLWithPath: resolvedPath).lastPathComponent
        let explicitThinking: Bool?
        switch self.thinking_mode.lowercased() {
        case "on": explicitThinking = true
        case "off": explicitThinking = false
        default: explicitThinking = nil
        }

        let preset = ModelPresetDetector.detect(
            from: self.model_name, filePath: resolvedPath, enableThinking: explicitThinking
        )
        self.detectedPreset = preset

        var sanitizedConfig = config
        if sanitizedConfig["context"] == nil { sanitizedConfig["context"] = preset.recommendedContext as AnyObject }
        if sanitizedConfig["kv_cache_type"] == nil { sanitizedConfig["kv_cache_type"] = preset.kvCacheType as AnyObject }
        if self.model_name.contains("DEMO") || rawModelFile.contains("DEMO") {
            sanitizedConfig["context"] = 4096 as AnyObject
            sanitizedConfig["flash_attn"] = false as AnyObject
            sanitizedConfig["kv_cache_type"] = "F16" as AnyObject
        }
        #if os(iOS)
        sanitizedConfig["mlock"] = false as AnyObject
        if let ubatch = sanitizedConfig["n_ubatch"] as? Int, ubatch > 256 {
            sanitizedConfig["n_ubatch"] = 256 as AnyObject
        }
        #endif

        var ctxParams = get_model_context_param_by_config(sanitizedConfig)
        if (config["prompt_format"] as? String)?.isEmpty ?? true {
            ctxParams.prompt_format = preset.promptFormat
            ctxParams.auto_chat_template = preset.autoChatTemplate
            ctxParams.parse_special_tokens = preset.parseSpecialTokens
            ctxParams.add_bos_token = preset.addBosToken
            ctxParams.add_eos_token = preset.addEosToken
            if ctxParams.reverse_prompt.isEmpty && !preset.reversePrompt.isEmpty {
                ctxParams.reverse_prompt = [preset.reversePrompt]
            }
            if ctxParams.skip_tokens_str.isEmpty && !preset.skipTokens.isEmpty {
                ctxParams.skip_tokens_str = preset.skipTokens
            }
        }

        if ctxParams.use_mtp,
           ctxParams.draft_model_path == nil,
           let autoDraft = ModelPresetDetector.findCompatibleDraftModel(for: self.model_name, filePath: resolvedPath) {
            ctxParams.draft_model_path = autoDraft
            ctxParams.draft_n_max = max(ctxParams.draft_n_max, preset.draftNMax)
            ctxParams.draft_p_min = preset.draftPMin
        }

        var smpParams = get_model_sample_param_by_config(sanitizedConfig)
        if config["temp"] == nil { smpParams.temp = preset.temp }
        if config["top_k"] == nil { smpParams.top_k = preset.topK }
        if config["top_p"] == nil { smpParams.top_p = preset.topP }
        if config["min_p"] == nil { smpParams.min_p = preset.minP }
        if config["repeat_penalty"] == nil { smpParams.repeat_penalty = preset.repeatPenalty }
        if config["repeat_last_n"] == nil { smpParams.repeat_last_n = preset.repeatLastN }

        self.is_mmodal = preset.isVisionModel || (ctxParams.clip_model_path != nil)
        return (resolvedPath, ctxParams, smpParams, preset)
    }

    func load_model_by_chat_name(
        chatName: String,
        config: [String: AnyObject],
        pendingMessage: String? = nil,
        pendingAttachment: String? = nil,
        pendingAttachmentType: String? = nil,
        precomputedRoute: PromptRouteResult? = nil
    ) {
        guard !self.model_loading else { return }
        guard let prepared = load_model_by_chat_name_prepare(chatName: chatName, config: config) else {
            self.state = .error
            return
        }

        // Если в памяти осталась другая модель — гарантированно выгружаем её перед загрузкой новой
        let targetFile = URL(fileURLWithPath: prepared.modelPath).lastPathComponent
        if self.chat?.model != nil && (!self.loadedModelFileName.isEmpty && self.loadedModelFileName != targetFile) {
            self.chat?.model?.unload()
            self.chat = nil
            self.model_loaded = false
        }

        self.model_loading = true
        self.state = .loading
        self.load_progress = 0.0

        let aiInstance = AI(_modelPath: prepared.modelPath, _chatName: chatName)
        aiInstance.initModel(prepared.contextParams.model_inference, contextParams: prepared.contextParams)
        aiInstance.model?.sampleParams = prepared.sampleParams
        aiInstance.model?.parse_skip_tokens()

        let abortBox = self.abortBox
        aiInstance.model?.evalCallback = { _ in
            return abortBox.value
        }

        self.chat = aiInstance
        self.baseSampleParams = prepared.sampleParams
        self.basePromptFormat = prepared.contextParams.prompt_format

        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                try aiInstance.loadModel_sync()
                await MainActor.run {
                    guard let self = self else { return }
                    self.model_loading = false
                    self.model_loaded = true
                    self.loadedModelFileName = targetFile
                    self.loadedChatName = chatName
                    self.state = .loaded
                    self.load_progress = 1.0
                    self.after_model_load(
                        pendingMessage: pendingMessage,
                        pendingAttachment: pendingAttachment,
                        pendingAttachmentType: pendingAttachmentType,
                        precomputedRoute: precomputedRoute
                    )
                }
            } catch {
                await MainActor.run {
                    guard let self = self else { return }
                    self.model_loading = false
                    self.model_loaded = false
                    self.loadedModelFileName = ""
                    self.loadedChatName = ""
                    self.state = .error
                }
            }
        }
    }

    func after_model_load(
        pendingMessage: String?,
        pendingAttachment: String?,
        pendingAttachmentType: String?,
        precomputedRoute: PromptRouteResult?
    ) {
        ChatMemoryManager.shared.syncFromMessagesIfNeeded(chatName: self.chat_name, messages: self.messages)
        if let lastUser = self.messages.last(where: { $0.sender == .user })?.text {
            self.promptRouter.seedTopicFromHistory(userQuery: lastUser)
        }
        if let pending = pendingMessage, !pending.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            Task {
                await self.dispatchPreparedGeneration(
                    rawQuery: pending,
                    attachment: pendingAttachment,
                    attachmentType: pendingAttachmentType,
                    precomputedRoute: precomputedRoute,
                    appendUserBubble: false
                )
            }
        }
    }

    // MARK: - Термо/энерго-бюджет токенов

    private func resolveThermalAwareMaxTokens(_ requested: Int32, chatModel: LLaMa) -> Int32 {
        #if os(iOS)
        let processInfo = ProcessInfo.processInfo
        if processInfo.isLowPowerModeEnabled { return min(requested, 950) }
        let thermal = processInfo.thermalState
        if thermal == .critical { return min(requested, 850) }
        if thermal == .serious && requested > 1150 { return 1150 }
        let batteryState = UIDevice.current.batteryState
        let isPluggedIn = (batteryState == .charging || batteryState == .full)
        if isPluggedIn && thermal == .nominal { return requested }
        #endif
        let nCtx = max(chatModel.contextParams.context, 512)
        if chatModel.nPast > (nCtx * 3) / 4 && requested > 1500 { return 1500 }
        return requested
    }

    // MARK: - Отправка сообщения

    func Send(
        message: String,
        attachment: String? = nil,
        attachment_type: String? = nil,
        useRag: Bool? = nil,
        useWebSearch: Bool? = nil
    ) {
        if let u = useRag { self.useRag = u }
        if let w = useWebSearch { self.useWebSearch = w }

        let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || (attachment != nil && !(attachment?.isEmpty ?? true)) else { return }

        if self.AI_typing > 0 { stop_predict() }

        let userMsg = Message(sender: .user, state: .typed, text: trimmed)
        self.messages.append(userMsg)
        ChatMemoryManager.shared.recordUserTurn(chatName: self.chat_name, text: trimmed)

        let prevUser = self.messages.dropLast().last(where: { $0.sender == .user })?.text ?? ""
        let prevAssistant = self.messages.dropLast().last(where: { $0.sender == .system && $0.state != .error })?.text ?? ""
        let customSys = (self.modelConfig["system_prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveRoute = self.promptRouter.route(
            query: trimmed,
            previousUserQuery: prevUser,
            previousAssistantAnswer: prevAssistant,
            supplementalContext: "",
            customSystemPrompt: (customSys?.isEmpty ?? true) ? nil : customSys,
            useRag: self.useRag,
            consumePendingStates: true
        )

        // Перехват команд умного дома работает ТОЛЬКО если пользователь явно включил интеграцию AI (ha_ai_enabled)
        if attachment == nil, UserDefaults.standard.bool(forKey: "ha_ai_enabled"), self.shouldRouteToSmartHome(query: trimmed) {
            Task {
                await self.dispatchSmartHomeIntent(rawQuery: trimmed)
            }
            return
        }

        // Страховка от рассинхрона: если в modelConfig указана другая модель, чем реально загружена в память,
        // выгружаем старую и загружаем нужную.
        let expectedModelFile = normalizedModelFileName(from: self.modelConfig["model"] as? String)
        let modelMismatch = self.model_loaded && !expectedModelFile.isEmpty && expectedModelFile != self.loadedModelFileName
        if modelMismatch {
            unloadModel()
        }

        if self.chat?.model == nil || !self.model_loaded {
            if !self.modelConfig.isEmpty {
                load_model_by_chat_name(
                    chatName: self.chat_name,
                    config: self.modelConfig,
                    pendingMessage: trimmed,
                    pendingAttachment: attachment,
                    pendingAttachmentType: attachment_type,
                    precomputedRoute: effectiveRoute
                )
            }
            return
        }

        Task {
            await self.dispatchPreparedGeneration(
                rawQuery: trimmed,
                attachment: attachment,
                attachmentType: attachment_type,
                precomputedRoute: effectiveRoute,
                appendUserBubble: false
            )
        }
    }

    // MARK: - Маршрутизация и выполнение команд умного дома

    private func buildSmartHomeBackendFromDefaults() -> (backend: CompositeSmartHomeBackend, signature: String, hasAnySource: Bool) {
        let defaults = UserDefaults.standard
        let haEnabled = defaults.bool(forKey: "ha_enabled")
        let haURLStr = (defaults.string(forKey: "ha_server_url") ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let haToken = defaults.string(forKey: "ha_long_lived_token") ?? ""
        let wifiEnabled = defaults.object(forKey: "wifi_direct_enabled") == nil ? true : defaults.bool(forKey: "wifi_direct_enabled")
        let hkEnabled = defaults.bool(forKey: "homekit_enabled")

        var backends: [SmartHomeBackend] = []
        var hasCustomWiFi = false

        if wifiEnabled {
            if let data = defaults.data(forKey: "com.llmfarm.custom_wifi_devices_v1"),
               let decoded = try? JSONDecoder().decode([CustomWiFiDeviceConfig].self, from: data),
               !decoded.isEmpty {
                hasCustomWiFi = true
                backends.append(DirectWiFiAndShortcutsBackend(initialDevices: decoded))
            }
        }

        var haActive = false
        if haEnabled, let url = URL(string: haURLStr), !haToken.isEmpty {
            haActive = true
            backends.append(HomeAssistantRESTBackend(baseURL: url, longLivedToken: haToken))
        }

        if hkEnabled {
            backends.append(AppleHomeKitBackend())
        }

        let sig = "\(haActive)|\(haURLStr)|\(haToken.hashValue)|\(hasCustomWiFi)|\(hkEnabled)"
        return (CompositeSmartHomeBackend(backends: backends), sig, haActive || hasCustomWiFi || hkEnabled)
    }

    private func resolveSmartHomeAgent() -> HomeAssistantAgent? {
        let built = buildSmartHomeBackendFromDefaults()
        guard built.hasAnySource else { return nil }
        guard let chatObj = self.chat else { return nil }

        if let existing = self.smartHomeAgent, self.lastSmartHomeConfigSignature == built.signature {
            return existing
        }

        let agent = HomeAssistantAgent(aiEngine: chatObj, backend: built.backend)
        self.smartHomeAgent = agent
        self.lastSmartHomeConfigSignature = built.signature
        return agent
    }

    private func shouldRouteToSmartHome(query: String) -> Bool {
        guard UserDefaults.standard.bool(forKey: "ha_ai_enabled") else { return false }
        let built = buildSmartHomeBackendFromDefaults()
        guard built.hasAnySource else { return false }
        let lower = query.lowercased()

        // 1. Проверяем прямые совпадения с названиями или комнатами уже загруженных устройств
        if let agent = self.smartHomeAgent, !agent.cachedDevices.isEmpty {
            for dev in agent.cachedDevices {
                let dName = dev.name.lowercased()
                let dRoom = dev.room.lowercased()
                if (dName.count >= 3 && lower.contains(dName)) || (dRoom.count >= 3 && lower.contains(dRoom)) {
                    return true
                }
            }
        }

        // 2. Проверяем триггерные фразы управления умным домом
        let actionKeywords = [
            "включи", "выключи", "вруби", "выруби", "погаси", "зажги", "переключи",
            "яркость", "температур", "термостат", "кондиционер", "обогревател",
            "шторы", "жалюзи", "розетк", "люстр", "торшер", "подсветк", "чайник", "увлажнител",
            "turn on", "turn off", "switch on", "switch off", "dim", "brightness"
        ]
        return actionKeywords.contains(where: { lower.contains($0) })
    }

    private func dispatchSmartHomeIntent(rawQuery: String) async {
        let built = buildSmartHomeBackendFromDefaults()
        guard built.hasAnySource else { return }

        let defaults = UserDefaults.standard
        let customModelPath = defaults.string(forKey: "ha_dedicated_model_path") ?? ""
        let autoUnloadSec = defaults.object(forKey: "ha_auto_unload_sec") as? Int ?? 30
        let resolvedMicroPath: String
        if !customModelPath.isEmpty, FileManager.default.fileExists(atPath: customModelPath) {
            resolvedMicroPath = customModelPath
        } else {
            resolvedMicroPath = DedicatedSmartHomeEngine.availableCompactModels().first?.fullPath ?? ""
        }

        let generationID = UUID()
        self.activeGenerationID = generationID
        self.abortRequestedForCurrentGeneration = false
        self.AI_typing += 1
        self.action_button_icon = "stop.circle.fill"

        var assistantMessage = Message(sender: .system, state: .predicting, text: "Выполняю команду умного дома...")
        self.messages.append(assistantMessage)
        VoiceAssistantManager.shared.beginStreamingSession(for: assistantMessage.id)

        // Если активна тяжёлая модель чата и не задана принудительная микро-модель — используем её с откатом nPast;
        // иначе запускаем изолированный энергосберегающий микро-движок без загрузки тяжёлого чата!
        if let chatModel = self.chat?.model, self.model_loaded, customModelPath.isEmpty, let agent = resolveSmartHomeAgent() {
            let savedNPast = chatModel.nPast
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                agent.handleUserRequest(rawQuery) { [weak self] command, executed in
                    Task { @MainActor in
                        guard let self = self else {
                            continuation.resume()
                            return
                        }
                        chatModel.rewindContext(toPos: savedNPast)
                        self.finishSmartHomeTurn(command: command, executed: executed, assistantMessage: &assistantMessage)
                        continuation.resume()
                    }
                }
            }
            return
        }

        guard !resolvedMicroPath.isEmpty else {
            let errCmd = SmartHomeCommand(action: "chat_only", entity_id: "none", value: "none", reply: "Не найдена компактная модель для умного дома.")
            finishSmartHomeTurn(command: errCmd, executed: false, assistantMessage: &assistantMessage)
            return
        }

        let result = await DedicatedSmartHomeEngine.shared.executeVoiceOrTextCommand(
            rawQuery,
            modelPath: resolvedMicroPath,
            backend: built.backend,
            backendSignature: built.signature,
            autoUnloadSeconds: autoUnloadSec
        )
        finishSmartHomeTurn(command: result.command, executed: result.executed, assistantMessage: &assistantMessage)
    }

    private func finishSmartHomeTurn(command: SmartHomeCommand, executed: Bool, assistantMessage: inout Message) {
        self.activeGenerationID = nil
        self.AI_typing = max(0, self.AI_typing - 1)
        self.action_button_icon = "paperplane"

        let replyText: String
        if command.action == "chat_only" {
            replyText = command.reply
        } else if executed {
            replyText = command.reply.isEmpty ? "Готово." : command.reply
        } else {
            replyText = command.reply.isEmpty
                ? "Не удалось выполнить команду для устройства \(command.entity_id)."
                : "\(command.reply) (устройство не ответило)"
        }

        assistantMessage.text = replyText
        assistantMessage.state = .typed
        if !self.messages.isEmpty {
            self.messages[self.messages.count - 1] = assistantMessage
        }
        VoiceAssistantManager.shared.appendStreamingText(replyText, messageID: assistantMessage.id, isFinal: true)
        ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: replyText)
    }

    private func dispatchPreparedGeneration(
        rawQuery: String,
        attachment: String?,
        attachmentType: String?,
        precomputedRoute: PromptRouteResult?,
        appendUserBubble: Bool
    ) async {
        guard let chatObj = self.chat, let chatModel = chatObj.model else { return }

        if appendUserBubble {
            let userMsg = Message(sender: .user, state: .typed, text: rawQuery)
            self.messages.append(userMsg)
            ChatMemoryManager.shared.recordUserTurn(chatName: self.chat_name, text: rawQuery)
        }

        let normalizedQuery = rawQuery.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if self.lastTerminationWasLoopOrAbort {
            chatModel.rewindContext(toPos: 0)
            self.activeSystemRoleSignature = ""
            self.lastTerminationWasLoopOrAbort = false
        } else if !normalizedQuery.isEmpty && normalizedQuery == self.lastUserQueryNormalized && self.nPastBeforeLastTurn < chatModel.nPast {
            chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
        }
        self.lastUserQueryNormalized = normalizedQuery
        self.nPastBeforeLastTurn = chatModel.nPast

        let prevUser = self.messages.dropLast().last(where: { $0.sender == .user })?.text ?? ""
        let prevAssistant = self.messages.dropLast().last(where: { $0.sender == .system && $0.state != .error })?.text ?? ""
        let customSys = (self.modelConfig["system_prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)

        let routeResult = precomputedRoute ?? self.promptRouter.route(
            query: rawQuery,
            previousUserQuery: prevUser,
            previousAssistantAnswer: prevAssistant,
            supplementalContext: "",
            customSystemPrompt: (customSys?.isEmpty ?? true) ? nil : customSys,
            useRag: self.useRag,
            consumePendingStates: true
        )

        if routeResult.didResetTopicContext {
            ChatMemoryManager.shared.notifyTopicShift(for: self.chat_name)
            self.semanticMap.notifyTopicShift()
            self.lastTurnSnippetSignatures.removeAll()
        }

        applyGenerationOverrides(routeResult.generationOverrides, to: chatModel)

        let prefixBundle = resolveCachedPrefix(
            routeResult: routeResult,
            customSystemPrompt: (customSys?.isEmpty ?? true) ? nil : customSys
        )

        let nextRoleSignature = "\(routeResult.category.rawValue)|\((prefixBundle.systemPrompt ?? "").hashValue)"
        self.activeSystemRoleSignature = nextRoleSignature
        let finalSystemPrompt: String? = prefixBundle.systemPrompt

        let maxTokensBudget = resolveThermalAwareMaxTokens(routeResult.generationOverrides.maxTokens, chatModel: chatModel)
        let remainingForTurnContext = computeRemainingContextBudgetChars(chatModel: chatModel, reservedOutputTokens: maxTokensBudget)

        let dynamicBundle = await prepareDynamicContext(
            routeResult: routeResult,
            prefixPassportBlock: prefixBundle.passportBlock,
            maxBudgetChars: remainingForTurnContext
        )

        let finalUserPrompt = self.promptRouter.route(
            query: rawQuery,
            previousUserQuery: prevUser,
            previousAssistantAnswer: prevAssistant,
            supplementalContext: dynamicBundle.contextText,
            customSystemPrompt: (customSys?.isEmpty ?? true) ? nil : customSys,
            useRag: self.useRag && routeResult.category != .greetingCasual,
            consumePendingStates: false
        ).userPrompt

        var ocrSupplement = ""
        var resolvedImgPath: String? = (attachmentType == "img") ? attachment : nil
        if attachmentType == "img", let rawImgPath = attachment, !rawImgPath.isEmpty {
            let ocrText = await self.extractTextViaVisionOCR(imagePath: rawImgPath)
            let minOcrLength = self.is_mmodal ? 12 : 3
            if ocrText.count >= minOcrLength {
                let compactOCR = self.trimContextPayload(ocrText, maxChars: max(450, remainingForTurnContext / 2))
                ocrSupplement = "[РАСПОЗНАННЫЙ ТЕКСТ С ИЗОБРАЖЕНИЯ (OCR)]\n\(compactOCR)"
                if !self.is_mmodal { resolvedImgPath = nil }
            }
        }

        let calendarHint = self.fetchAuthorizedCalendarScheduleHint(
            for: routeResult.category,
            query: routeResult.effectiveQuery
        )

        let extraDeviceBlocks = [ocrSupplement, calendarHint]
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")
        let groundedPrompt = extraDeviceBlocks.isEmpty
            ? finalUserPrompt
            : "\(extraDeviceBlocks)\n\n\(finalUserPrompt)"

        let prefixHash = "\(nextRoleSignature)_\(prefixBundle.passportBlock.hashValue)"
        self.activePrefixSnapshotSignature = prefixHash
        if chatModel.nPast == 0, let sys = finalSystemPrompt, !sys.isEmpty {
            let restored = chatModel.restorePrefixSnapshot(signature: prefixHash, systemPrompt: sys)
            chatModel.pendingPrefixSnapshotSignature = restored ? "" : prefixHash
        } else {
            chatModel.pendingPrefixSnapshotSignature = ""
        }

        let generationID = UUID()
        self.activeGenerationID = generationID
        self.abortRequestedForCurrentGeneration = false
        self.loopGuardTriggeredForCurrentGeneration = false
        self.stoppedByStopWordForCurrentGeneration = false

        self.currentStreamedAnswer = ""
        self.thinkBuffer = ""
        self.mathEvalTailBuffer = ""
        self.answerStarted = false
        self.isThinking = false
        self.AI_typing += 1
        self.action_button_icon = "stop.circle.fill"

        let shouldEnableAgenticProbe = self.useWebSearch
            && dynamicBundle.sourcesFooter.isEmpty
            && shouldActivateAgenticWebProbe(for: routeResult)
        self.agenticProbeActive = shouldEnableAgenticProbe
        self.agenticProbeBuffer = ""
        self.pendingAgenticSearchQuery = nil

        var assistantMessage = Message(sender: .system, state: .predicting, text: "")
        self.messages.append(assistantMessage)
        VoiceAssistantManager.shared.beginStreamingSession(for: assistantMessage.id)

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

        let capturedSourcesFooter = dynamicBundle.sourcesFooter
        let capturedRoute = routeResult
        let startTime = DispatchTime.now()
        var tokenCounter = 0

        chatObj.conversation(
            groundedPrompt,
            { [weak self] str, _ in
                guard let self = self else { return }
                tokenCounter += 1
                Task { @MainActor in
                    guard self.activeGenerationID == generationID else { return }
                    _ = self.processIncomingStreamToken(
                        str,
                        generationID: generationID,
                        message: &assistantMessage,
                        sourcesFooter: capturedSourcesFooter,
                        routeResult: capturedRoute
                    )
                }
            },
            nil,
            { [weak self] fullText in
                guard let self = self else { return }
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - startTime.uptimeNanoseconds) / 1_000_000_000.0
                Task { @MainActor in
                    guard self.activeGenerationID == generationID else { return }
                    self.numberOfTokens = tokenCounter
                    self.total_sec = elapsed

                    if let searchQuery = self.pendingAgenticSearchQuery {
                        self.pendingAgenticSearchQuery = nil
                        await self.executeAgenticSearchContinuation(
                            searchQuery: searchQuery,
                            originalPrompt: groundedPrompt,
                            systemPrompt: finalSystemPrompt,
                            maxTokens: maxTokensBudget,
                            generationID: generationID,
                            routeResult: capturedRoute
                        )
                        return
                    }

                    let resolvedText = self.currentStreamedAnswer.isEmpty ? fullText : self.currentStreamedAnswer
                    let engineError = self.chat?.model?.lastError?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let hasEngineError = (engineError != nil && !(engineError?.isEmpty ?? true))
                    let finishReason: String
                    if let engineError = engineError, !engineError.isEmpty {
                        finishReason = engineError
                    } else if resolvedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        finishReason = "empty_response"
                    } else {
                        finishReason = "Completed"
                    }

                    self.finalizeGeneration(
                        generationID: generationID,
                        completionText: resolvedText,
                        sourcesFooter: capturedSourcesFooter,
                        routeResult: capturedRoute,
                        reason: finishReason,
                        isError: hasEngineError
                    )
                }
            },
            system_prompt: finalSystemPrompt,
            img_path: resolvedImgPath,
            max_tokens: maxTokensBudget
        )
    }

    // MARK: - Overrides / восстановление параметров сэмплирования

    private func applyGenerationOverrides(_ overrides: GenerationOverrides, to chatModel: LLaMa) {
        if self.baseSampleParams == nil { self.baseSampleParams = chatModel.sampleParams }
        if self.basePromptFormat == nil { self.basePromptFormat = chatModel.contextParams.prompt_format }

        chatModel.sampleParams.temp = overrides.temperature
        chatModel.sampleParams.top_p = overrides.topP
        chatModel.sampleParams.repeat_penalty = overrides.repeatPenalty

        if let preset = self.detectedPreset, preset.supportsThinking {
            let resolveThink: Bool
            switch self.thinking_mode.lowercased() {
            case "on": resolveThink = true
            case "off": resolveThink = false
            default: resolveThink = overrides.requiresThinking
            }
            chatModel.contextParams.prompt_format = ModelPresetDetector.promptFormat(
                for: preset, enableThinking: resolveThink
            )
        }
    }

    private func restoreBaseSampleParamsIfNeeded() {
        guard let chatModel = self.chat?.model else { return }
        if let baseSample = self.baseSampleParams {
            chatModel.sampleParams = baseSample
        }
        if let baseFormat = self.basePromptFormat {
            chatModel.contextParams.prompt_format = baseFormat
        }
    }

    // MARK: - Потоковая обработка токенов

    @discardableResult
    private func processIncomingStreamToken(
        _ str: String,
        generationID: UUID,
        message: inout Message,
        sourcesFooter: String,
        routeResult: PromptRouteResult
    ) -> Bool {
        if self.abortRequestedForCurrentGeneration || self.activeGenerationID != generationID { return false }

        if InferenceDiagnosticsManager.shared.recordTokenAndCheckLoop(str) {
            self.loopGuardTriggeredForCurrentGeneration = true
            self.chat?.flagExit = true
            self.finalizeGeneration(
                generationID: generationID,
                completionText: self.currentStreamedAnswer,
                sourcesFooter: sourcesFooter,
                routeResult: routeResult,
                reason: "Completed (LoopGuard)",
                isError: false,
                allowRetryOnEmpty: false,
                allowThinkingFallback: false
            )
            return false
        }

        var candidateText = self.currentStreamedAnswer + str
        let check = check_stop_words(str, &candidateText)
        if !check {
            self.stoppedByStopWordForCurrentGeneration = true
            self.currentStreamedAnswer = candidateText
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: true)
            self.chat?.flagExit = true
            self.finalizeGeneration(
                generationID: generationID,
                completionText: self.currentStreamedAnswer,
                sourcesFooter: sourcesFooter,
                routeResult: routeResult,
                reason: "Completed (stop_word)",
                isError: false,
                allowRetryOnEmpty: false,
                allowThinkingFallback: false
            )
            return false
        }

        if self.agenticProbeActive {
            return handleAgenticProbeToken(str, message: &message)
        }

        return consumeNormalStreamChunk(str, message: &message)
    }

    private func shouldActivateAgenticWebProbe(for routeResult: PromptRouteResult) -> Bool {
        guard routeResult.category == .explanationConcept || routeResult.category == .factWebFresh else {
            return false
        }
        let lower = routeResult.effectiveQuery.lowercased()
        let probeTriggers = ["кто такой", "кто такая", "сейчас", "актуальн", "последн", "курс", "цена", "когда вышел", "who is", "current", "latest"]
        return probeTriggers.contains(where: { lower.contains($0) })
    }

    private func handleAgenticProbeToken(_ str: String, message: inout Message) -> Bool {
        self.agenticProbeBuffer += str

        if self.agenticProbeBuffer.contains("<think>") && !self.agenticProbeBuffer.contains("</think>") {
            if !self.isThinking {
                self.isThinking = true
                message.state = .predicting
                update_last_message(&message, force: true)
            }
            return true
        }

        if let searchRange = self.agenticProbeBuffer.range(of: #"\[SEARCH:\s*([^\]]+)\]"#, options: .regularExpression) {
            let tag = String(self.agenticProbeBuffer[searchRange])
            let query = tag
                .replacingOccurrences(of: "[SEARCH:", with: "")
                .replacingOccurrences(of: "]", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)

            self.agenticProbeActive = false
            self.agenticProbeBuffer = ""
            self.isThinking = false
            InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()

            if !query.isEmpty {
                self.pendingAgenticSearchQuery = query
                self.chat?.flagExit = true
                return false
            }
        }

        let visibleAfterThink: String
        if let closeRange = self.agenticProbeBuffer.range(of: "</think>") {
            if self.isThinking {
                InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
            }
            self.isThinking = false
            visibleAfterThink = String(self.agenticProbeBuffer[closeRange.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            visibleAfterThink = self.agenticProbeBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        if !visibleAfterThink.isEmpty && !visibleAfterThink.hasPrefix("[") && visibleAfterThink.count >= 24 {
            let flushed = self.agenticProbeBuffer
            self.agenticProbeActive = false
            self.agenticProbeBuffer = ""
            self.isThinking = false
            self.answerStarted = false
            self.thinkBuffer = ""
            return consumeNormalStreamChunk(flushed, message: &message)
        }

        return true
    }

    // MARK: - ⚠️ ИСПРАВЛЕНО: убран `inout message` — теперь локальный `workingMessage`

    private func executeAgenticSearchContinuation(
        searchQuery: String,
        originalPrompt: String,
        systemPrompt: String?,
        maxTokens: Int32,
        generationID: UUID,
        routeResult: PromptRouteResult
    ) async {
        guard let chatObj = self.chat, let chatModel = chatObj.model else { return }

        // Локальная копия последнего сообщения — НЕ `inout` параметр.
        // Это ключевое исправление ошибки "escaping closure captures 'inout' parameter".
        var workingMessage = self.messages.last ?? Message(sender: .system, state: .predicting, text: "")

        let topicHint = ChatMemoryManager.shared.activeTopicHint(for: self.chat_name, excluding: searchQuery)
        let (snippets, effectiveSearchQuery) = await WebSearchService.searchSnippets(
            query: searchQuery, topicHint: topicHint, maxResults: 3
        )
        let webBlock = WebSearchService.buildPromptContext(
            snippets: snippets, resolvedQuery: effectiveSearchQuery, maxChars: 1800
        )
        let footer = snippets.isEmpty
            ? ""
            : "\n\n*🔎 Источники:* " + snippets.map { "[\($0.title)](\($0.url))" }.joined(separator: " • ")

        chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
        self.currentStreamedAnswer = ""
        self.thinkBuffer = ""
        self.mathEvalTailBuffer = ""
        self.answerStarted = false
        self.isThinking = false
        InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()

        let enrichedPrompt = webBlock.isEmpty ? originalPrompt : "\(webBlock)\n\n\(originalPrompt)"

        let continuationStart = DispatchTime.now()
        var continuationTokens = 0

        chatObj.conversation(
            enrichedPrompt,
            { [weak self] str, _ in
                guard let self = self else { return }
                continuationTokens += 1
                Task { @MainActor in
                    guard self.activeGenerationID == generationID else { return }
                    _ = self.processIncomingStreamToken(
                        str,
                        generationID: generationID,
                        message: &workingMessage,
                        sourcesFooter: footer,
                        routeResult: routeResult
                    )
                }
            },
            nil,
            { [weak self] fullText in
                guard let self = self else { return }
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - continuationStart.uptimeNanoseconds) / 1_000_000_000.0
                Task { @MainActor in
                    guard self.activeGenerationID == generationID else { return }
                    self.numberOfTokens = continuationTokens
                    self.total_sec = elapsed
                    let resolved = self.currentStreamedAnswer.isEmpty ? fullText : self.currentStreamedAnswer
                    let engineError = self.chat?.model?.lastError?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let hasEngineError = (engineError != nil && !(engineError?.isEmpty ?? true))
                    let finishReason: String
                    if let engineError = engineError, !engineError.isEmpty {
                        finishReason = engineError
                    } else if resolved.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        finishReason = "empty_response (AgenticWeb)"
                    } else {
                        finishReason = "Completed (AgenticWeb)"
                    }
                    self.finalizeGeneration(
                        generationID: generationID,
                        completionText: resolved,
                        sourcesFooter: footer,
                        routeResult: routeResult,
                        reason: finishReason,
                        isError: hasEngineError
                    )
                }
            },
            system_prompt: systemPrompt,
            img_path: nil,
            max_tokens: maxTokens
        )
    }

    private func consumeNormalStreamChunk(_ chunk: String, message: inout Message) -> Bool {
        if self.answerStarted {
            self.currentStreamedAnswer += self.processStreamingMathBuffer(chunk)

            if let closeRange = self.currentStreamedAnswer.range(of: "</think>") {
                self.isThinking = false
                InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
                let after = String(self.currentStreamedAnswer[closeRange.upperBound...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                self.currentStreamedAnswer = self.evaluateInlineMathExpressions(in: after)
            }

            message.state = .predicting
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: false)
            VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
            return true
        }

        self.thinkBuffer += chunk
        let trimmed = self.thinkBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return true }

        if let range = self.thinkBuffer.range(of: "</think>") {
            self.isThinking = false
            self.answerStarted = true
            InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
            let after = String(self.thinkBuffer[range.upperBound...])
            self.thinkBuffer = ""
            let processed = self.processStreamingMathBuffer(after.trimmingCharacters(in: .whitespacesAndNewlines))
            self.currentStreamedAnswer = self.evaluateInlineMathExpressions(in: processed)
            message.state = .predicting
            message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
            update_last_message(&message, force: true)
            VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
            return true
        }

        let couldBeThink = trimmed.hasPrefix("<think>")
            || ("<think>".hasPrefix(trimmed) && trimmed.count < 7)

        if couldBeThink {
            if !self.isThinking {
                self.isThinking = true
                message.state = .predicting
                update_last_message(&message, force: true)
            }
            return true
        }

        self.isThinking = false
        self.answerStarted = true
        let flushed = self.thinkBuffer
        self.thinkBuffer = ""
        let processed = self.processStreamingMathBuffer(flushed)
        self.currentStreamedAnswer += self.evaluateInlineMathExpressions(in: processed)
        message.state = .predicting
        message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
        update_last_message(&message, force: true)
        VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
        return true
    }

    // MARK: - JavaScriptCore сопроцессор

    private func processStreamingMathBuffer(_ incoming: String) -> String {
        let combined = self.mathEvalTailBuffer + incoming
        self.mathEvalTailBuffer = ""

        if let openRange = combined.range(of: "[[eval:", options: .backwards) {
            let tailAfterOpen = combined[openRange.lowerBound...]
            if !tailAfterOpen.contains("]]") && tailAfterOpen.count <= 160 {
                self.mathEvalTailBuffer = String(tailAfterOpen)
                let readyPrefix = String(combined[..<openRange.lowerBound])
                return evaluateInlineMathExpressions(in: readyPrefix)
            }
        }
        return evaluateInlineMathExpressions(in: combined)
    }

    private func normalizeMathExpressionForJS(_ expr: String) -> String {
        guard let regex = try? NSRegularExpression(
            pattern: #"(?<![.\w])(sqrt|pow|sin|cos|tan|log|exp|abs|round|floor|ceil|PI|E)\b"#,
            options: []
        ) else { return expr }
        let range = NSRange(location: 0, length: (expr as NSString).length)
        return regex.stringByReplacingMatches(in: expr, options: [], range: range, withTemplate: "Math.$1")
    }

    private func evaluateInlineMathExpressions(in text: String) -> String {
        guard text.contains("[[eval:"),
              let regex = try? NSRegularExpression(pattern: #"\[\[eval:\s*([^\]]+)\]\]"#) else { return text }

        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        guard !matches.isEmpty, let jsCtx = JSContext() else { return text }

        let allowedCharset = CharacterSet(charactersIn: "0123456789+-*/%()., MathsqrtpowsincostanlogexpabsroundfloorceilPIE")
        let posixLocale = Locale(identifier: "en_US_POSIX")
        var mutable = text

        for match in matches.reversed() where match.numberOfRanges > 1 {
            let fullRange = match.range(at: 0)
            let exprRange = match.range(at: 1)
            let rawExpr = nsText.substring(with: exprRange)
                .replacingOccurrences(of: "_", with: "")
                .replacingOccurrences(of: ",", with: ".")
                .replacingOccurrences(of: "^", with: "**")
                .trimmingCharacters(in: .whitespacesAndNewlines)

            guard !rawExpr.isEmpty,
                  rawExpr.count <= 140,
                  rawExpr.unicodeScalars.allSatisfy({ allowedCharset.contains($0) }) else { continue }

            let jsExpr = normalizeMathExpressionForJS(rawExpr)
            if let val = jsCtx.evaluateScript(jsExpr), val.isNumber {
                let num = val.toDouble()
                if num.isFinite {
                    let formatted: String
                    if abs(num.rounded() - num) < 1e-9 && abs(num) < 1e12 {
                        formatted = String(format: "%.0f", locale: posixLocale, num)
                    } else {
                        formatted = String(format: "%.4f", locale: posixLocale, num)
                            .replacingOccurrences(of: #"0+$"#, with: "", options: .regularExpression)
                            .replacingOccurrences(of: #"\.$"#, with: "", options: .regularExpression)
                    }
                    if let swiftRange = Range(fullRange, in: mutable) {
                        mutable.replaceSubrange(swiftRange, with: formatted)
                    }
                }
            }
        }
        return mutable
    }

    // MARK: - Завершение генерации

    private func finalizeGeneration(
        generationID: UUID,
        completionText: String,
        sourcesFooter: String = "",
        routeResult: PromptRouteResult? = nil,
        reason: String,
        isError: Bool,
        allowRetryOnEmpty: Bool = true,
        allowThinkingFallback: Bool = true
    ) {
        guard self.activeGenerationID == generationID else { return }

        self.activeGenerationID = nil
        let wasUserAborted = self.abortRequestedForCurrentGeneration && !self.stoppedByStopWordForCurrentGeneration
        let wasLoopGuard = self.loopGuardTriggeredForCurrentGeneration
        self.abortRequestedForCurrentGeneration = false
        self.loopGuardTriggeredForCurrentGeneration = false
        self.stoppedByStopWordForCurrentGeneration = false
        self.isThinking = false
        self.AI_typing = max(0, self.AI_typing - 1)
        self.action_button_icon = "paperplane"
        self.restoreBaseSampleParamsIfNeeded()

        if wasUserAborted || wasLoopGuard || reason.contains("LoopGuard") {
            self.lastTerminationWasLoopOrAbort = true
        }

        let rawCombined = self.thinkBuffer.isEmpty ? completionText : (self.thinkBuffer + completionText)
        let hasUnclosedThink = rawCombined.contains("<think>") && !rawCombined.contains("</think>")
        if allowThinkingFallback && !wasUserAborted && hasUnclosedThink && self.currentStreamedAnswer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            InferenceDiagnosticsManager.shared.resetLoopDetectorAfterThinking()
            Task {
                await self.handleTruncatedThinkingFallbackIfNeeded(
                    partialThink: rawCombined,
                    sourcesFooter: sourcesFooter,
                    routeResult: routeResult
                )
            }
            return
        }

        let finalReason = wasUserAborted ? "Aborted by user" : reason
        InferenceDiagnosticsManager.shared.finishSession(reason: finalReason, durationSec: self.total_sec)

        let flushedTail = self.mathEvalTailBuffer
        self.mathEvalTailBuffer = ""
        let sanitized = sanitizeAssistantResponse(completionText + flushedTail)
        let finalBody = sanitized.isEmpty && !allowRetryOnEmpty ? "Ответ прерван." : sanitized
        let fullDisplayedText = sourcesFooter.isEmpty ? finalBody : (finalBody + sourcesFooter)

        if !self.messages.isEmpty {
            var lastMsg = self.messages[self.messages.count - 1]
            lastMsg.text = fullDisplayedText
            if isError {
                lastMsg.state = .error
            } else {
                lastMsg.tokens_count = self.numberOfTokens
                lastMsg.tok_sec = self.total_sec > 0 ? Double(self.numberOfTokens) / self.total_sec : 0.0
                lastMsg.state = .predicted(totalSecond: self.total_sec)
            }
            self.messages[self.messages.count - 1] = lastMsg
            if wasUserAborted {
                VoiceAssistantManager.shared.stopSpeaking()
            } else {
                VoiceAssistantManager.shared.appendStreamingText(finalBody, messageID: lastMsg.id, isFinal: true)
            }
        }

        if !isError && !wasUserAborted && !finalBody.isEmpty {
            ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: finalBody)
            let effectiveQuery = routeResult?.effectiveQuery ?? (self.messages.last(where: { $0.sender == .user })?.text ?? "")
            self.semanticMap.indexAssistantResponse(userQuery: effectiveQuery, assistantResponse: finalBody)

            if let route = routeResult, route.offersDetailedBreakdown {
                self.promptRouter.recordCalculationOffer(sourceQuery: route.effectiveQuery, answerText: finalBody)
            }
        }
    }

    private func handleTruncatedThinkingFallbackIfNeeded(
        partialThink: String,
        sourcesFooter: String,
        routeResult: PromptRouteResult?
    ) async {
        guard let chatObj = self.chat, let chatModel = chatObj.model else { return }

        chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
        let draftSummary = partialThink
            .replacingOccurrences(of: "<think>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .suffix(600)

        let recoveryQuery = routeResult?.effectiveQuery ?? (self.messages.last(where: { $0.sender == .user })?.text ?? "")
        let recoveryPrompt = """
        Краткий черновик расчёта:
        \(draftSummary)

        На основе этого черновика сразу напиши чёткий и лаконичный итоговый ответ на вопрос: \(recoveryQuery)
        """

        if let preset = self.detectedPreset, preset.supportsThinking {
            chatModel.contextParams.prompt_format = ModelPresetDetector.promptFormat(for: preset, enableThinking: false)
        }

        let customSys = (self.modelConfig["system_prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveRecoverySys = (customSys?.isEmpty ?? true) ? routeResult?.systemPrompt : customSys

        let recoveryID = UUID()
        self.activeGenerationID = recoveryID
        self.currentStreamedAnswer = ""
        self.thinkBuffer = ""
        self.mathEvalTailBuffer = ""
        self.answerStarted = true
        self.AI_typing += 1
        self.action_button_icon = "stop.circle.fill"

        var lastMsg = self.messages.last ?? Message(sender: .system, state: .predicting, text: "")

        chatObj.conversation(
            recoveryPrompt,
            { [weak self] str, _ in
                guard let self = self else { return }
                Task { @MainActor in
                    guard self.activeGenerationID == recoveryID else { return }
                    _ = self.consumeNormalStreamChunk(str, message: &lastMsg)
                }
            },
            nil,
            { [weak self] fullText in
                guard let self = self else { return }
                Task { @MainActor in
                    guard self.activeGenerationID == recoveryID else { return }
                    let resolved = self.currentStreamedAnswer.isEmpty ? fullText : self.currentStreamedAnswer
                    let engineError = self.chat?.model?.lastError?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let hasEngineError = (engineError != nil && !(engineError?.isEmpty ?? true))
                    let finishReason: String
                    if let engineError = engineError, !engineError.isEmpty {
                        finishReason = engineError
                    } else if resolved.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        finishReason = "empty_response (ThinkingRecovery)"
                    } else {
                        finishReason = "Completed (ThinkingRecovery)"
                    }
                    self.finalizeGeneration(
                        generationID: recoveryID,
                        completionText: resolved,
                        sourcesFooter: sourcesFooter,
                        routeResult: routeResult,
                        reason: finishReason,
                        isError: hasEngineError,
                        allowRetryOnEmpty: false,
                        allowThinkingFallback: false
                    )
                }
            },
            system_prompt: effectiveRecoverySys,
            img_path: nil,
            max_tokens: 650
        )
    }

    // MARK: - Vision OCR

    private func extractTextViaVisionOCR(imagePath: String) async -> String {
        #if canImport(Vision) && os(iOS)
        guard FileManager.default.fileExists(atPath: imagePath),
              let uiImage = UIImage(contentsOfFile: imagePath),
              let cgImage = uiImage.cgImage else { return "" }

        let cgOrientation = Self.cgImageOrientation(from: uiImage.imageOrientation)

        return await Task.detached(priority: .userInitiated) {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = true
            request.recognitionLanguages = ["ru-RU", "en-US"]

            let handler = VNImageRequestHandler(cgImage: cgImage, orientation: cgOrientation, options: [:])
            do {
                try handler.perform([request])
                let observations = request.results ?? []
                let lines = observations.compactMap { $0.topCandidates(1).first?.string }
                return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            } catch {
                return ""
            }
        }.value
        #else
        return ""
        #endif
    }

    #if os(iOS)
    private static func cgImageOrientation(from uiOrientation: UIImage.Orientation) -> CGImagePropertyOrientation {
        switch uiOrientation {
        case .up: return .up
        case .down: return .down
        case .left: return .left
        case .right: return .right
        case .upMirrored: return .upMirrored
        case .downMirrored: return .downMirrored
        case .leftMirrored: return .leftMirrored
        case .rightMirrored: return .rightMirrored
        @unknown default: return .up
        }
    }
    #endif

    // MARK: - Календарь (EventKit)

    private func fetchAuthorizedCalendarScheduleHint(for category: PromptCategory, query: String) -> String {
        #if canImport(EventKit)
        guard category == .planningSteps else { return "" }
        let lower = query.lowercased()
        let scheduleMarkers = ["календар", "расписан", "сегодня", "завтра", "недел", "встреч", "слот", "schedule", "calendar", "tomorrow"]
        guard scheduleMarkers.contains(where: { lower.contains($0) }) else { return "" }

        let status = EKEventStore.authorizationStatus(for: .event)
        let isAuthorized: Bool
        if #available(iOS 17.0, *) {
            isAuthorized = (status == .fullAccess)
        } else {
            isAuthorized = (status == .authorized)
        }
        guard isAuthorized else { return "" }

        let store = EKEventStore()
        let start = Date()
        guard let end = Calendar.current.date(byAdding: .day, value: 5, to: start) else { return "" }
        let predicate = store.predicateForEvents(withStart: start, end: end, calendars: nil)
        let events = store.events(matching: predicate).prefix(6)
        guard !events.isEmpty else { return "" }

        let df = DateFormatter()
        df.locale = Locale(identifier: "ru_RU")
        df.dateFormat = "dd.MM HH:mm"

        let lines = events.map { ev in
            "- \(df.string(from: ev.startDate)): \(ev.title ?? "Событие")"
        }
        return "[БЛИЖАЙШИЕ СОБЫТИЯ ИЗ КАЛЕНДАРЯ]\n" + lines.joined(separator: "\n")
        #else
        return ""
        #endif
    }

    // MARK: - Сборка префикса, RAG, холодный старт

    private func resolveCachedPrefix(
        routeResult: PromptRouteResult,
        customSystemPrompt: String?
    ) -> (systemPrompt: String?, passportBlock: String) {
        let baseSys = customSystemPrompt ?? routeResult.systemPrompt
        guard self.useRag else { return (systemPrompt: baseSys, passportBlock: "") }

        let docRoots = self.semanticMap.roots.filter { $0.isDocument }
        guard !docRoots.isEmpty else { return (systemPrompt: baseSys, passportBlock: "") }

        let passports = docRoots.map { doc -> String in
            let branchesPreview = doc.branches.prefix(6).map { $0.title }.joined(separator: "; ")
            return "Документ «\(doc.entityName)» (\(doc.branches.count) разд.): \(branchesPreview)"
        }.joined(separator: "\n")

        let passportBlock = "[ПАСПОРТ АКТИВНЫХ ДОКУМЕНТОВ]\n\(passports)"
        return (systemPrompt: baseSys, passportBlock: passportBlock)
    }

    private func prepareDynamicContext(
        routeResult: PromptRouteResult,
        prefixPassportBlock: String,
        maxBudgetChars: Int
    ) async -> (contextText: String, sourcesFooter: String) {
        var blocks: [String] = []
        var sourcesFooter = ""
        var budget = maxBudgetChars

        if !prefixPassportBlock.isEmpty {
            let trimmedPassport = trimContextPayload(prefixPassportBlock, maxChars: max(280, budget / 3))
            blocks.append(trimmedPassport)
            budget = max(300, budget - trimmedPassport.count)
        }

        if (self.chat?.model?.nPast ?? 0) == 0 {
            let skipLatest = (routeResult.activeEntitiesSummary != nil)
            let coldBlock = ChatMemoryManager.shared.buildColdStartDialogueBlock(
                for: self.chat_name,
                excluding: routeResult.effectiveQuery,
                skipLatestExchange: skipLatest,
                maxChars: min(1400, budget / 2)
            )
            if !coldBlock.isEmpty {
                blocks.append(coldBlock)
                budget = max(250, budget - coldBlock.count)
            }
        }

        if self.useRag && routeResult.category != .greetingCasual {
            var handledByDiff = false
            if isComparisonQuery(routeResult.effectiveQuery) {
                let diffReport = buildActiveDocumentsDiffReport(ragURL: self.ragUrl, maxChars: budget)
                if !diffReport.isEmpty {
                    blocks.append(diffReport)
                    budget = max(200, budget - diffReport.count)
                    let docNames = self.semanticMap.roots.filter { $0.isDocument }.map { $0.entityName }
                    if !docNames.isEmpty {
                        sourcesFooter = "\n\n*🔎 Сравнение документов:* \(docNames.joined(separator: " vs "))"
                    }
                    handledByDiff = true
                }
            }

            if !handledByDiff {
                let activeDocNames = self.semanticMap.roots.filter { $0.isDocument }.map { $0.entityName }
                let resolution = self.semanticMap.resolveQuery(routeResult.effectiveQuery, activeDocumentNames: activeDocNames)
                if let mapHint = self.semanticMap.formatContextHint(for: resolution) {
                    blocks.append(mapHint)
                }

                let preferredPage: String?
                if case .resolved(_, let branch, _, _) = resolution {
                    preferredPage = branch?.pageHint
                } else {
                    preferredPage = nil
                }

                let ragResult = await retrieveRagSnippets(
                    query: routeResult.effectiveQuery,
                    preferredPageHint: preferredPage,
                    maxChars: budget
                )
                if !ragResult.text.isEmpty {
                    blocks.append(ragResult.text)
                    sourcesFooter = ragResult.footer
                    budget = max(200, budget - ragResult.text.count)
                }
            }
        }

        if self.useWebSearch && routeResult.category == .factWebFresh {
            let topicHint = ChatMemoryManager.shared.activeTopicHint(for: self.chat_name, excluding: routeResult.effectiveQuery)
            let (webHits, effectiveWebQuery) = await WebSearchService.searchSnippets(
                query: routeResult.effectiveQuery, topicHint: topicHint, maxResults: 3
            )
            if !webHits.isEmpty {
                let webText = WebSearchService.buildPromptContext(
                    snippets: webHits, resolvedQuery: effectiveWebQuery, maxChars: budget
                )
                if !webText.isEmpty { blocks.append(webText) }
                sourcesFooter = "\n\n*🔎 Источники:* " + webHits.map { "[\($0.title)](\($0.url))" }.joined(separator: " • ")
            }
        }

        return (contextText: blocks.joined(separator: "\n\n"), sourcesFooter: sourcesFooter)
    }

    private func retrieveRagSnippets(
        query: String,
        preferredPageHint: String?,
        maxChars: Int
    ) async -> (text: String, footer: String) {
        let adaptiveTop = maxChars < 1200 ? 2 : min(max(self.ragTop, 2), 3)
        let rawHits = await hybridSearchDocuments(
            query: query, ragURL: self.ragUrl, top: adaptiveTop * 2, preferredPageHint: preferredPageHint
        )
        let candidatePairs = rawHits.map { (text: $0.text, score: $0.score) }
        let hits = self.semanticMap.rerankCandidateTexts(
            query: query, candidates: candidatePairs, topK: adaptiveTop
        )

        let freshHits = hits.filter { !self.lastTurnSnippetSignatures.contains(self.snippetSignature($0.text)) }
        let chosen = freshHits.isEmpty ? hits : freshHits
        guard !chosen.isEmpty else { return ("", "") }

        for item in chosen {
            self.lastTurnSnippetSignatures.insert(self.snippetSignature(item.text))
        }
        if self.lastTurnSnippetSignatures.count > 18 {
            self.lastTurnSnippetSignatures.removeAll()
        }

        let perChunkLimit = max(280, maxChars / chosen.count)
        let formattedChunks = chosen.enumerated().map { idx, item in
            let trimmed = trimContextPayload(item.text, maxChars: perChunkLimit)
            return "[Фрагмент \(idx + 1)]\n\(trimmed)"
        }.joined(separator: "\n\n")

        let docNames = self.semanticMap.roots.filter { $0.isDocument }.map { $0.entityName }
        let footer = docNames.isEmpty ? "" : "\n\n*🔎 Документы:* \(docNames.joined(separator: ", "))"
        return (text: formattedChunks, footer: footer)
    }

    private func snippetSignature(_ text: String) -> String {
        let prefix = text.prefix(120).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        return "\(prefix.hashValue)_\(text.count)"
    }

    private func computeRemainingContextBudgetChars(chatModel: LLaMa, reservedOutputTokens: Int32) -> Int {
        let totalCtxTokens = Int(max(chatModel.contextParams.context, 1024))
        let usedTokens = Int(chatModel.nPast)
        let outputReserve = Int(reservedOutputTokens)
        let availableTokens = max(256, totalCtxTokens - usedTokens - outputReserve - 160)
        return min(3600, availableTokens * 2)
    }

    private func trimContextPayload(_ text: String, maxChars: Int) -> String {
        guard text.count > maxChars, maxChars > 32 else { return text }
        let idx = text.index(text.startIndex, offsetBy: maxChars)
        if let spaceIdx = text[..<idx].lastIndex(of: " ") {
            return String(text[..<spaceIdx]) + "…"
        }
        return String(text[..<idx]) + "…"
    }

    // MARK: - Стоп-слова, форматирование

    func check_stop_words(_ incoming: String, _ candidateText: inout String) -> Bool {
        guard let chatModel = self.chat?.model else { return true }
        let stops = chatModel.contextParams.reverse_prompt
        guard !stops.isEmpty else { return true }

        for stopWord in stops where !stopWord.isEmpty {
            if let range = candidateText.range(of: stopWord) {
                candidateText = String(candidateText[..<range.lowerBound])
                return false
            }
        }
        return true
    }

    private func update_last_message(_ message: inout Message, force: Bool) {
        guard !self.messages.isEmpty else { return }
        self.messages[self.messages.count - 1] = message
    }

    private func formatStreamingMarkdown(_ text: String) -> String {
        return normalizeLatexDelimiters(text, isFinal: false)
    }

    private func normalizeLatexDelimiters(_ text: String, isFinal: Bool) -> String {
        var result = text
            .replacingOccurrences(of: #"\\\[([\s\S]*?)\\\]"#, with: "$$$1$$", options: .regularExpression)
            .replacingOccurrences(of: #"\\\((.*?)\\\)"#, with: "$$1$", options: .regularExpression)

        if isFinal {
            result = result.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return result
    }

    private func sanitizeAssistantResponse(_ raw: String) -> String {
        var cleaned = evaluateInlineMathExpressions(in: raw)

        while let thinkOpen = cleaned.range(of: "<think>"),
              let thinkClose = cleaned.range(of: "</think>"),
              thinkOpen.lowerBound < thinkClose.upperBound {
            cleaned.removeSubrange(thinkOpen.lowerBound..<thinkClose.upperBound)
        }
        if let thinkClose = cleaned.range(of: "</think>") {
            cleaned.removeSubrange(cleaned.startIndex..<thinkClose.upperBound)
        }
        if let thinkOpen = cleaned.range(of: "<think>") {
            cleaned.removeSubrange(thinkOpen.lowerBound..<cleaned.endIndex)
        }

        let controlTokens = [
            "<|im_end|>", "<|im_start|>",
            "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>",
            "<|eot_id|>", "<end_of_turn>", "</s>"
        ]
        for token in controlTokens {
            cleaned = cleaned.replacingOccurrences(of: token, with: "")
        }

        return normalizeLatexDelimiters(cleaned, isFinal: true)
    }
}
