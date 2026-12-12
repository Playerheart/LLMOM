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

    private enum TurnIntent {
        case casualGreetingOrChat
        case confirmedDetailedBreakdown
        case continuation
        case calculationAndPhysics
        case codeAndEngineering
        case documentOrFactGrounded
        case complexMultiPart
        case standard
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
    private var abortRequestedForCurrentGeneration: Bool = false

    // Семантическая карта диалога и документов
    private let semanticMap = SemanticContextMapManager()
    private var activeTurnUserQuery: String = ""
    private var emptyGenerationRetryCount: Int = 0

    // Состояние предложения подробного разбора (сбрасывается при смене темы или отказе)
    private var pendingDetailedBreakdownOffer: Bool = false
    private var offeredBreakdownTopicLemmas: Set<String> = []
    private var offeredBreakdownSourceQuery: String = ""
    private var offeredBreakdownLastAnswer: String = ""
    private var activeTurnIntentForCurrentGeneration: TurnIntent = .standard

    // Кэш стабильного префикса (системный промпт + паспорт активных RAG-документов)
    private var cachedPrefix: CachedPrefixPayload? = nil
    // Учёт уже использованных фрагментов и смены темы по ходам для ротации старых чанков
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

    // MARK: - Категориальные системные промпты

    private static let defaultAssistantSystemPrompt =
        "Ты умный, точный и лаконичный ИИ-ассистент. Отвечай на языке пользователя чётко и по делу, оформляя ответ в аккуратный Markdown. Опирайся только на проверенные факты и не выдумывай данные."

    private static let casualChatSystemPrompt =
        "Ты дружелюбный и живой собеседник. На приветствия и бытовые реплики отвечай естественно, тепло и коротко (1–3 предложения), без лекций, справочных статей, заголовков и списков, если тебя о них не просили."

    private static let calculationAndPhysicsSystemPrompt =
        """
        Ты точный инженер-расчётчик. При решении расчётных и физических задач строго соблюдай формат:
        1. **Формула и единицы:** запиши рабочую формулу с корректными единицами измерения (не путай удельное сопротивление ρ [Ом·мм²/м] с погонным сопротивлением [Ом/м], и не умножай уже заданную площадь сечения S на π).
        2. **Расчёт:** подставь числа и вычисли результат.
        3. **Проверка:** кратко проверь размерность и физический/практический смысл результата (например, допустимый ток/нагрев для провода или реалистичность величины).
        4. **Предложение разбора:** в самом конце одной короткой строкой спроси: «Сделать подробный пошаговый разбор?». НЕ пиши подробный разбор заранее без подтверждения пользователя.
        """

    private static let confirmedBreakdownSystemPrompt =
        "Пользователь подтвердил запрос на подробный разбор. Дай чёткий, последовательный и понятный разбор по шагам для предыдущей задачи: объясни физический смысл каждой величины, промежуточные преобразования единиц, ход вычислений и практический вывод."

    private static let codeAndEngineeringSystemPrompt =
        "Ты опытный инженер-разработчик. Пиши чистый, рабочий и оптимизированный код без лишней воды и несуществующих API. При исправлении ошибок кратко укажи суть изменения."

    private static let documentGroundedSystemPrompt =
        "Ты аналитик документов и фактов. Отвечай строго по приведённым фрагментам и проверенным источникам с указанием пунктов/страниц. Если данных недостаточно — прямо сообщи об этом без домыслов."

    private static let complexMultiPartSystemPrompt =
        "Ты системный аналитик. Разбери многосоставной запрос по порядку: выдели все условия и подвопросы, ответь на каждый структурированно и связно, ничего не упуская."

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
        lastTurnSnippetSignatures.removeAll()
        turnsSinceLastHeavyContext = 0
        previousTurnTopicLemmas.removeAll()
        clearPendingBreakdownOffer()
    }

    private func clearPendingBreakdownOffer() {
        pendingDetailedBreakdownOffer = false
        offeredBreakdownTopicLemmas.removeAll()
        offeredBreakdownSourceQuery = ""
        offeredBreakdownLastAnswer = ""
    }

    // MARK: - Классификация намерений и контроль состояния предложения разбора

    private func isExplicitAffirmation(_ query: String) -> Bool {
        let normalized = query
            .lowercased()
            .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines))

        let exactAffirmations: Set<String> = [
            "да", "давай", "ага", "угу", "конечно", "разумеется", "хочу", "нужно", "надо",
            "сделай", "распиши", "разбери", "покажи", "объясни", "да сделай", "давай подробно",
            "подробный разбор", "сделай подробный разбор", "распиши подробно", "разбери подробно",
            "yes", "yeah", "sure", "please", "do it"
        ]
        if exactAffirmations.contains(normalized) {
            return true
        }

        let affirmationPrefixes = [
            "да,", "да ", "давай,", "давай ", "конечно,", "конечно ", "сделай ", "распиши ", "разбери "
        ]
        if affirmationPrefixes.contains(where: { normalized.hasPrefix($0) }) && normalized.count <= 48 {
            return true
        }

        return false
    }

    private func isTopicShiftedFromOfferedBreakdown(_ query: String) -> Bool {
        guard !offeredBreakdownTopicLemmas.isEmpty else { return false }
        let currentLemmas = extractTopicLemmas(from: query)
        // Если в новом запросе появились новые содержательные слова и нет пересечения с темой задачи — это смена темы (= отказ)
        if currentLemmas.isEmpty {
            return false
        }
        return offeredBreakdownTopicLemmas.isDisjoint(with: currentLemmas)
    }

    private func classifyTurnIntent(_ query: String, useRag: Bool) -> TurnIntent {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()

        // 1. Проверка активного предложения подробного разбора
        if pendingDetailedBreakdownOffer {
            if isExplicitAffirmation(trimmed) && !isTopicShiftedFromOfferedBreakdown(trimmed) {
                return .confirmedDetailedBreakdown
            } else {
                // Пользователь сказал «нет», задал новый вопрос или перешёл на другую тему -> считаем отказом
                clearPendingBreakdownOffer()
            }
        }

        // 2. Явные команды продолжения
        let continuationExactOrPrefix = [
            "продолжай", "продолжи", "дальше", "далее", "не останавливайся",
            "раскрой подробнее", "подробнее", "весь закон целиком", "целиком",
            "continue", "go on", "more"
        ]
        if continuationExactOrPrefix.contains(where: {
            lower == $0
            || lower.hasPrefix($0 + " ")
            || lower.hasPrefix($0 + ",")
            || lower.hasPrefix($0 + ".")
            || lower.hasPrefix($0 + "!")
        }) {
            return .continuation
        }

        // 3. Код и разработка
        let codeMarkers = [
            "```", "swift", "python", "c++", "xcode", "ошибк", "компил", "баг",
            "код", "функц", "класс", "метод", "скрипт", "рефактор", "исправь код"
        ]
        if codeMarkers.contains(where: { lower.contains($0) }) {
            return .codeAndEngineering
        }

        // 4. Расчёты, физика, электротехника, математика (включая короткие команды «реши», «рассчитай»)
        let calculationKeywords = [
            "реши", "рассчитай", "расчитай", "вычисли", "посчитай", "найди ", "определи ",
            "формул", "уравнен", "закон ома", "сопротивлен", "напряжен", "сила тока", "силу тока",
            "мощност", "сечен", "провод", "кабел", "мм²", "мм2", "вольт", "ампер", "ом", "ватт", "квт",
            "корень", "дроб", "процент", "площад", "объем", "объём", "скорост", "ускорен", "масс"
        ]
        let hasDigit = trimmed.rangeOfCharacter(from: .decimalDigits) != nil
        let hasMathOperator = trimmed.contains("+") || trimmed.contains("=") || trimmed.contains("*") || trimmed.contains("/") || trimmed.contains("^")
        if calculationKeywords.contains(where: { lower.contains($0) }) || (hasDigit && (hasMathOperator || trimmed.count <= 80)) {
            return .calculationAndPhysics
        }

        // 5. Документы / RAG / нормативные акты
        if useRag || lower.contains("договор") || lower.contains("пункт ") || lower.contains("статья ") || lower.contains("по документу") {
            return .documentOrFactGrounded
        }

        // 6. Приветствия и чисто бытовые реплики (строгий белый список, без захвата коротких команд)
        let greetingsAndCasual: Set<String> = [
            "привет", "приветик", "здравствуй", "здравствуйте", "доброе утро", "добрый день",
            "добрый вечер", "доброй ночи", "хай", "hi", "hello", "hey", "yo",
            "как дела", "как ты", "как сам", "что нового", "как настроение", "чем занят",
            "спасибо", "спс", "благодарю", "понял", "понятно", "ясно", "ок", "окей", "okay",
            "ладно", "хорошо", "супер", "круто", "нет", "не надо", "не нужно", "пока", "до связи",
            "отлично, помоги мне", "помоги мне"
        ]
        let normalizedCasual = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        if greetingsAndCasual.contains(normalizedCasual) {
            return .casualGreetingOrChat
        }

        // 7. Сложные многосоставные запросы
        let questionMarks = trimmed.filter { $0 == "?" }.count
        let newlineCount = trimmed.filter { $0 == "\n" }.count
        let complexConjunctions = [
            " с учетом ", " с учётом ", " при условии ", " если ", " но при этом ",
            " а также ", " во-первых", " во вторых", " раздели ", " сравни ",
            " с одной стороны", " с другой стороны", " сперва ", " сначала ", " затем "
        ]
        let hasComplexStructure = questionMarks >= 2
            || newlineCount >= 2
            || trimmed.count >= 220
            || complexConjunctions.contains(where: { lower.contains($0) })

        if hasComplexStructure {
            return .complexMultiPart
        }

        return .standard
    }

    private func systemPromptForIntent(_ intent: TurnIntent, customSystemPrompt: String?) -> String? {
        if let custom = customSystemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines), !custom.isEmpty {
            return custom
        }
        switch intent {
        case .casualGreetingOrChat:
            return Self.casualChatSystemPrompt
        case .calculationAndPhysics:
            return Self.calculationAndPhysicsSystemPrompt
        case .confirmedDetailedBreakdown:
            return Self.confirmedBreakdownSystemPrompt
        case .codeAndEngineering:
            return Self.codeAndEngineeringSystemPrompt
        case .documentOrFactGrounded:
            return Self.documentGroundedSystemPrompt
        case .complexMultiPart:
            return Self.complexMultiPartSystemPrompt
        case .continuation, .standard:
            return Self.defaultAssistantSystemPrompt
        }
    }

    private func lastAssistantMessageText() -> String {
        messages_lock.lock()
        defer { messages_lock.unlock() }
        for msg in messages.reversed() {
            if msg.sender == .system {
                let clean = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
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

    private func prepareUserQueryForModel(rawQuery: String, intent: TurnIntent) -> String {
        let trimmed = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        switch intent {
        case .casualGreetingOrChat:
            return trimmed

        case .confirmedDetailedBreakdown:
            let prevTask = offeredBreakdownSourceQuery.isEmpty ? lastUserMessageBeforeCurrent() : offeredBreakdownSourceQuery
            let prevAns = offeredBreakdownLastAnswer.isEmpty ? lastAssistantMessageText() : offeredBreakdownLastAnswer
            return """
            Пользователь ответил «Да» и просит подробный пошаговый разбор предыдущего решения.
            Исходная задача/контекст: «\(prevTask)»
            Краткий ответ, который нужно подробно разобрать: «\(prevAns)»
            Распиши решение по шагам с объяснением формул, единиц измерения и проверки результата.
            """

        case .calculationAndPhysics:
            let lower = trimmed.lowercased()
            let isShortCommand = lower.count <= 24 && (lower.contains("реши") || lower.contains("рассчитай") || lower.contains("расчитай") || lower.contains("посчитай") || lower.contains("вычисли"))
            if isShortCommand {
                let prevContext = lastUserMessageBeforeCurrent()
                if !prevContext.isEmpty {
                    return """
                    Выполни расчёт по условиям из диалога: «\(prevContext)».
                    Дай: 1) формулу с единицами измерения, 2) вычисление, 3) краткую проверку физического смысла, и в конце предложи сделать подробный пошаговый разбор (без самого разбора).
                    """
                }
            }
            return """
            \(trimmed)

            Требование к ответу: приведи формулу с единицами измерения, расчёт и краткую проверку результата. В конце предложи сделать подробный пошаговый разбор, но сам подробный разбор не пиши до подтверждения.
            """

        case .continuation:
            let prev = lastAssistantMessageText()
            if !prev.isEmpty {
                let tail = String(prev.suffix(360)).trimmingCharacters(in: .whitespacesAndNewlines)
                return """
                Продолжи ответ дальше без повтора уже написанных фраз. Развей мысль следующими шагами, примерами или важными деталями.
                Конец предыдущего фрагмента: «\(tail)»
                Запрос: \(trimmed)
                """
            }
            return "Продолжи развёрнутый и связный ответ по теме диалога, не повторяя предыдущие тезисы."

        case .complexMultiPart:
            return """
            Ответь внимательно на все части запроса по порядку, ничего не упуская и сохраняя логику связей между условиями:
            \(trimmed)
            """

        case .codeAndEngineering, .documentOrFactGrounded, .standard:
            return trimmed
        }
    }

    /// Создаёт новый чат на базе текущих параметров/модели (сохраняя загруженную модель в памяти при совпадении модели)
    /// и возвращает словарь чата для перехода в него.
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
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0

        if let existingChat, let existingModel = existingChat.model {
            existingChat.chatName = newChatFileName
            existingModel.rewindContext(toPos: 0)
            existingModel.nPast = 0
            self.chat = existingChat
        } else {
            self.chat = nil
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

        self.finish_load()
        var system_prompt: String? = nil
        if chatModel.nPast == 0 {
            let intent = classifyTurnIntent(in_text, useRag: useRag)
            let customPrompt = chatModel.contextParams.system_prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil
                : chatModel.contextParams.system_prompt
            if let resolved = systemPromptForIntent(intent, customSystemPrompt: customPrompt) {
                system_prompt = resolved + "\n"
            }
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
            self.invalidatePrefixCache()
            self.semanticMap.reset()
        }
        self.chat_name = nextChatName
        self.Title = chat_selection["title"] ?? ""
        self.is_mmodal = chat_selection["mmodal"] == "1"
        self.emptyGenerationRetryCount = 0
        self.lastUserQueryNormalized = ""
        self.nPastBeforeLastTurn = 0
        self.clearPendingBreakdownOffer()
        if let chatFile = chat_selection["chat"] {
            replaceMessagesSafe(load_chat_history(chatFile + ".json") ?? [])
        } else {
            replaceMessagesSafe([])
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
                self.semanticMap.indexAssistantResponse(userQuery: lastUser, assistantResponse: msg.text)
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
        if ModelPresetDetector.isSTEMReasoningModel(fileName: modelFileName) {
            if chat_config["temp"] == nil {
                chat_config["temp"] = detected.temp as AnyObject
            }
            if chat_config["min_p"] == nil {
                chat_config["min_p"] = detected.minP as AnyObject
            }
            if chat_config["enable_thinking"] == nil {
                chat_config["enable_thinking"] = true as AnyObject
                chat_config["prompt_format"] = ModelPresetDetector.qwen3PromptFormat(enableThinking: true) as AnyObject
                chat_config["auto_chat_template"] = false as AnyObject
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
        self.cachedPrefix = nil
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
        self.invalidatePrefixCache()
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
        self.agenticProbeActive = false
        self.agenticProbeBuffer = ""
        self.pendingAgenticSearchQuery = nil
    }

    private func finalizeGeneration(
        generationID: UUID,
        completionText: String = "",
        sourcesFooter: String = "",
        reason: String = "Completed",
        isError: Bool = false,
        allowRetryOnEmpty: Bool = true
    ) {
        guard self.activeGenerationID == generationID else { return }
        self.activeGenerationID = nil
        let wasUserAborted = self.abortRequestedForCurrentGeneration
        self.abortRequestedForCurrentGeneration = false

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - self.start_predicting_time.uptimeNanoseconds) / 1_000_000_000
        self.total_sec = max(elapsed, 0.001)
        let generatedCount = self.numberOfTokens
        let speed = Double(generatedCount) / self.total_sec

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
                // Если это был расчётный ответ и модель сама не добавила предложение разбора — аккуратно добавляем его
                if !isError && !wasUserAborted && self.activeTurnIntentForCurrentGeneration == .calculationAndPhysics {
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
            if allowRetryOnEmpty && self.emptyGenerationRetryCount < 1, let chatModel = self.chat?.model {
                self.emptyGenerationRetryCount += 1
                chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
                let retryQuery = self.activeTurnUserQuery
                let intent = classifyTurnIntent(retryQuery, useRag: !self.ragDocuments.filter({ $0.isSelected }).isEmpty)
                let shouldUseRagRetry = !self.ragDocuments.filter({ $0.isSelected }).isEmpty && intent != .casualGreetingOrChat
                if !retryQuery.isEmpty {
                    Task {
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
            self.state = .completed
            return
        }

        self.emptyGenerationRetryCount = 0
        self.state = isError ? .none : .completed

        if let last_message = finalizedMessage {
            let cleanFinal = last_message.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanFinal.isEmpty {
                ChatMemoryManager.shared.recordAssistantTurn(chatName: self.chat_name, text: cleanFinal)
                if self.activeTurnIntentForCurrentGeneration != .casualGreetingOrChat
                    && self.activeTurnIntentForCurrentGeneration != .confirmedDetailedBreakdown {
                    self.semanticMap.indexAssistantResponse(userQuery: self.activeTurnUserQuery, assistantResponse: cleanFinal)
                }

                // Обновляем состояние ожидания подтверждения подробного разбора
                if !isError && !wasUserAborted && self.activeTurnIntentForCurrentGeneration == .calculationAndPhysics {
                    self.pendingDetailedBreakdownOffer = true
                    self.offeredBreakdownSourceQuery = self.activeTurnUserQuery
                    self.offeredBreakdownLastAnswer = cleanFinal
                    self.offeredBreakdownTopicLemmas = self.extractTopicLemmas(from: "\(self.activeTurnUserQuery) \(cleanFinal)")
                } else {
                    self.clearPendingBreakdownOffer()
                }
            }
            VoiceAssistantManager.shared.appendStreamingText(last_message.text, messageID: last_message.id, isFinal: true)
        }

        InferenceDiagnosticsManager.shared.finishSession(
            reason: wasUserAborted ? "Stopped (user)" : reason,
            durationSec: self.total_sec
        )
        self.save_chat_history_and_state()

        if isError {
            self.chat = nil
            self.invalidatePrefixCache()
        }
    }

    public func stop_predict(is_error: Bool = false) {
        self.abortRequestedForCurrentGeneration = true
        self.chat?.flagExit = true
        VoiceAssistantManager.shared.stopSpeaking()

        if let genID = self.activeGenerationID {
            self.finalizeGeneration(
                generationID: genID,
                reason: is_error ? "Error / Aborted" : "Stopped (stop_word or user)",
                isError: is_error,
                allowRetryOnEmpty: false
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
                message.state = .predicting
                message.text = self.formatStreamingMarkdown(self.currentStreamedAnswer)
                update_last_message(&message, force: true)
                VoiceAssistantManager.shared.appendStreamingText(self.currentStreamedAnswer, messageID: message.id, isFinal: false)
                return true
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

        let couldBeThink = self.thinkBuffer.hasPrefix("<") && "<think>".hasPrefix(self.thinkBuffer)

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

    private func formatStreamingMarkdown(_ raw: String) -> String {
        var text = raw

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

    // MARK: - Динамический бюджет контекста (context - nPast)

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

    // MARK: - Детектор смены темы для мгновенного сброса ротации

    private func extractTopicLemmas(from text: String) -> Set<String> {
        let stopLemmas: Set<String> = [
            "расчет", "расчёт", "задача", "цифра", "число", "вопрос", "пример", "ответ",
            "написать", "решить", "рассчитать", "сделать", "подробный", "разбор", "давай"
        ]
        let tagger = NLTagger(tagSchemes: [.lemma])
        tagger.string = text.lowercased()
        var lemmas: Set<String> = []
        let options: NLTagger.Options = [.omitWhitespace, .omitPunctuation]
        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let token = (tag?.rawValue ?? String(text[range])).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            if token.count >= 4 && !stopLemmas.contains(token) {
                lemmas.insert(token)
            }
            return true
        }
        return lemmas
    }

    private func updateTopicShiftAndResetCacheIfNeeded(for query: String) {
        let currentLemmas = extractTopicLemmas(from: query)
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

    // MARK: - Кэш префикса (системный промпт + паспорт документов)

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
            "2024", "2025", "2026", "сегодня", "вчера", "сейчас", "актуальн", "последн"
        ]
        if externalFactMarkers.contains(where: { lower.contains($0) }) {
            return true
        }
        return false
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

        let intent = self.classifyTurnIntent(in_text, useRag: useRag)
        self.activeTurnIntentForCurrentGeneration = intent

        let effectiveUseRag = (intent == .casualGreetingOrChat) ? false : useRag
        let effectiveUseWebSearch = (intent == .casualGreetingOrChat) ? false : useWebSearch

        self.activeTurnUserQuery = in_text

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

        let normalizedCurrentQuery = in_text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !normalizedCurrentQuery.isEmpty && normalizedCurrentQuery == self.lastUserQueryNormalized && self.nPastBeforeLastTurn < chatModel.nPast {
            chatModel.rewindContext(toPos: self.nPastBeforeLastTurn)
        }
        self.lastUserQueryNormalized = normalizedCurrentQuery
        self.nPastBeforeLastTurn = chatModel.nPast

        self.updateTopicShiftAndResetCacheIfNeeded(for: in_text)

        let generationID = UUID()
        self.activeGenerationID = generationID
        self.abortRequestedForCurrentGeneration = false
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
            reserveForReplyTokens: 512
        )

        let activeDocs = effectiveUseRag ? self.ragDocuments.filter { $0.isSelected } : []
        let activeDocNames = activeDocs.map { $0.fileName }

        let shouldUseSemanticMap = (intent != .casualGreetingOrChat && intent != .confirmedDetailedBreakdown)
        let semanticResolution: SemanticResolutionResult? = shouldUseSemanticMap
            ? self.semanticMap.resolveQuery(in_text, activeDocumentNames: activeDocNames)
            : nil
        let semanticHint: String? = semanticResolution.flatMap { self.semanticMap.formatContextHint(for: $0) }
        var preferredPageHint: String? = nil
        if let res = semanticResolution, case .resolved(_, let branch, _) = res {
            preferredPageHint = branch?.pageHint
        }

        let requiresImmediateWeb = effectiveUseWebSearch && self.queryRequiresImmediateFreshness(in_text)
        let enableAgenticProbe = effectiveUseWebSearch && !requiresImmediateWeb && self.shouldOfferAgenticWebSearch(for: in_text)

        let effectiveRawSystemPrompt = self.systemPromptForIntent(intent, customSystemPrompt: system_prompt)

        let passportBudget = activeDocs.isEmpty ? 0 : min(700, dynamicBudgetChars / 5)
        let prefixBundle = self.resolveCachedPrefix(
            rawSystemPrompt: effectiveRawSystemPrompt,
            includeWebSearchInstruction: enableAgenticProbe && chatModel.nPast == 0,
            maxSystemChars: max(680, dynamicBudgetChars / 3),
            activeDocs: activeDocs,
            passportBudgetChars: passportBudget
        )

        let remainingForTurnContext = max(320, dynamicBudgetChars - prefixBundle.passportBlock.count)
        let dynamicCtx = await self.prepareDynamicContext(
            query: in_text,
            intent: intent,
            useRag: effectiveUseRag,
            useWebSearch: requiresImmediateWeb,
            isColdStart: chatModel.nPast == 0,
            prefixPassportBlock: prefixBundle.passportBlock,
            preferredPageHint: preferredPageHint,
            semanticHint: semanticHint,
            maxChars: remainingForTurnContext
        )

        self.state = .none
        self.agenticProbeActive = enableAgenticProbe
        self.agenticProbeBuffer = ""
        self.pendingAgenticSearchQuery = nil

        let finalSystemPrompt = prefixBundle.systemPrompt
        let preparedUserPrompt = self.prepareUserQueryForModel(rawQuery: in_text, intent: intent)
        let groundedPrompt = self.buildGroundedPrompt(
            userQuery: preparedUserPrompt,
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
            sampleParams: chatModel.sampleParams,
            mtpActive: chatModel.isDraftMTPActive,
            speculativeMode: chatModel.speculativeModeDescription
        )

        let imgPath: String? = (attachment_type == "img") ? attachment : nil
        let capturedSourcesFooter = sourcesFooter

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
                            reason: "Stopped (user)",
                            isError: false,
                            allowRetryOnEmpty: false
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
                                originalUserQuery: in_text,
                                searchQuery: requestedSearchQuery,
                                existingRagContext: dynamicCtx.supplementalContext,
                                systemPrompt: finalSystemPrompt,
                                imgPath: imgPath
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

    private func queryRequiresImmediateFreshness(_ query: String) -> Bool {
        let lower = query.lowercased()
        let immediateTriggers = [
            "сегодня", "сейчас", "вчера", "погода", "курс доллара", "курс евро", "курс валют",
            "новости", "последние события", "свежие данные", "в 2025", "в 2026", "2025 год", "2026 год",
            "кто выиграл", "счёт матча", "актуальная цена", "сколько сейчас стоит"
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
        imgPath: String?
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
            reserveForReplyTokens: 512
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
            system_prompt: systemPrompt,
            img_path: imgPath
        )
    }

    private func prepareDynamicContext(
        query: String,
        intent: TurnIntent,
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

        if intent != .casualGreetingOrChat && intent != .confirmedDetailedBreakdown,
           let hint = semanticHint, !hint.isEmpty {
            supplementalBlocks.append(hint)
        }

        if isColdStart && intent != .casualGreetingOrChat {
            let coldBudget = min(1400, max(300, maxChars / 4))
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
