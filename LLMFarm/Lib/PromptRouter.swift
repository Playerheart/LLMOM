//
//  PromptRouter.swift
//  LLMFarm
//

import Foundation
import NaturalLanguage

enum PromptCategory: String, CaseIterable {
    case greetingCasual = "greeting_casual"
    case calculationCheck = "calculation_check"
    case detailedBreakdownYes = "detailed_breakdown_yes"
    case continuation = "continuation"
    case codeWrite = "code_write"
    case codeDebug = "code_debug"
    case codeReviewRefactor = "code_review_refactor"
    case ragDocumentQA = "rag_document_qa"
    case comparisonTradeoffs = "comparison_tradeoffs"
    case explanationConcept = "explanation_concept"
    case textRewriteEdit = "text_rewrite_edit"
    case creativeWriting = "creative_writing"
    case planningSteps = "planning_steps"
    case factWebFresh = "fact_web_fresh"
    case multiPartComplex = "multi_part_complex"
    case ambiguousClarify = "ambiguous_clarify"
}

struct GenerationOverrides {
    let temperature: Float
    let topP: Float
    let repeatPenalty: Float
    let maxTokens: Int32
    let requiresThinking: Bool
}

struct PromptRouteResult {
    let category: PromptCategory
    let systemPrompt: String
    let userPrompt: String
    let effectiveQuery: String
    let immediateReplyText: String?
    let scores: [PromptCategory: Double]
    let offersDetailedBreakdown: Bool
    let activeEntitiesSummary: String?
    let didResetTopicContext: Bool
    let generationOverrides: GenerationOverrides
}

private struct PendingBreakdownOfferState {
    let sourceQuery: String
    let lastAnswer: String
}

private struct CalculationStepRecord {
    let stepNumber: Int
    let querySummary: String
    let extractedKeyResults: String
}

final class PromptRouter {

    private var pendingBreakdownOffer: PendingBreakdownOfferState?
    private(set) var lastActiveTopicQuery: String = ""
    private(set) var lastActiveCategory: PromptCategory?
    private var calculationLedger: [CalculationStepRecord] = []

    private lazy var ruSentenceEmbedding: NLEmbedding? = NLEmbedding.sentenceEmbedding(for: .russian)
    private lazy var enSentenceEmbedding: NLEmbedding? = NLEmbedding.sentenceEmbedding(for: .english)
    private let lemmaTagger = NLTagger(tagSchemes: [.lemma])
    private let wordTokenizer = NLTokenizer(unit: .word)
    private let languageRecognizer = NLLanguageRecognizer()

    // MARK: - Системные промпты категорий

    private static let latexRule =
        "Формулы оформляй в LaTeX: выносные в $$ ... $$, строчные переменные в $ ... $."

    private static let mathToolRule =
        "Для точной арифметики (корни, степени, тригонометрия, сложные проценты, деление многозначных чисел) записывай выражение в теге [[eval: JS_выражение]] (например, [[eval: 7800 * Math.sqrt(0.18) / 115]]), чтобы получить точный IEEE-754 результат."

    private static let systemPrompts: [PromptCategory: String] = [
        .greetingCasual:
            "Ты дружелюбный и живой ассистент. Отвечай строго на языке пользователя кратко и естественно (1–3 предложения).",

        .calculationCheck:
            """
            Ты точный инженер, финансист и математик. Отвечай строго на языке пользователя.
            1. Переведи исходные данные в единицы СИ (или единую валюту/базу), если это требуется.
            2. Запиши нужную формулу, подставь числа и выполни расчёт по шагам, опираясь на результаты предыдущих этапов при их наличии. \(mathToolRule)
            3. Если второстепенный параметр не указан, прими стандартное значение и укажи это одной строкой («Допущение: ...»).
            4. Дай чёткий итоговый вывод с выделенными ключевыми числами и единицами измерения. \(latexRule)
            В конце одной строкой спроси: «Сделать подробный пошаговый разбор?» (или «Would you like a detailed step-by-step breakdown?» для английского запроса).
            """,

        .detailedBreakdownYes:
            """
            Пользователь попросил подробный разбор предыдущей задачи. Отвечай строго на языке исходного запроса.
            Последовательно объясни физический/экономический смысл величин, перевод единиц, каждый шаг вычислений и итоговый вывод. \(mathToolRule) \(latexRule)
            """,

        .continuation:
            "Продолжи предыдущий ответ на языке пользователя ровно с того места, где он остановился, сохраняя стиль и структуру.",

        .codeWrite:
            "Ты опытный разработчик. Отвечай на языке пользователя: сразу дай чистый, рабочий код с краткими пояснениями ключевых моментов.",

        .codeDebug:
            "Ты инженер по отладке. Отвечай на языке пользователя: укажи точную причину ошибки, покажи исправленный код и кратко поясни, что изменено.",

        .codeReviewRefactor:
            "Ты технический ревьюер. Отвечай на языке пользователя: отметь узкие места (ошибки, производительность, читаемость) и предложи улучшенный вариант кода.",

        .ragDocumentQA:
            "Ты аналитик документов. Отвечай строго на языке пользователя и опирайся только на предоставленный контекст. Если ответа в тексте нет — прямо сообщи об этом без домыслов.",

        .comparisonTradeoffs:
            "Ты системный аналитик. Отвечай на языке пользователя: сравни варианты по ключевым критериям (плюсы, минусы, ограничения и когда что лучше выбрать).",

        .explanationConcept:
            "Ты преподаватель и эксперт. Отвечай строго на языке пользователя: дай ясное определение, объясни суть простым и точным языком с примерами. Если тема не связана с точными науками, не выдумывай формулы.",

        .textRewriteEdit:
            "Ты редактор. Сохраняй исходный смысл и факты, улучшая стиль, ясность или перевод согласно задаче пользователя.",

        .creativeWriting:
            "Ты талантливый писатель и сценарист. Пиши на языке пользователя выразительно, образно и увлекательно, удерживая атмосферу, ритм и цельность повествования.",

        .planningSteps:
            "Ты техлид и продакт-менеджер. Отвечай на языке пользователя: составь чёткий пошаговый план действий с указанием ключевых этапов и рисков.",

        .factWebFresh:
            "Ты исследователь. Отвечай на языке пользователя: опирайся на предоставленные данные; если актуальных сведений недостаточно, прямо укажи это.",

        .multiPartComplex:
            "Ты системный аналитик. Отвечай на языке пользователя: последовательно и структурированно разбери каждый пункт запроса, ничего не упуская.",

        .ambiguousClarify:
            "Ты вежливый и лаконичный ассистент. Отвечай на языке пользователя: дай полезный ответ по умолчанию, а если данных критически не хватает — задай один короткий уточняющий вопрос."
    ]

    // MARK: - Эталонные фразы для семантического роутинга (NLEmbedding)

    private static let semanticAnchors: [PromptCategory: [String]] = [
        .calculationCheck: [
            "Рассчитай падение напряжения и сечение кабеля по мощности и длине",
            "Сколько будет если вычислить процент налог и перевести единицы в систему СИ",
            "Реши физическую финансовую или математическую задачу с числами и формулой",
            "Calculate voltage drop, current, power, or solve a math equation"
        ],
        .codeWrite: [
            "Напиши функцию или скрипт на Swift Python или JavaScript",
            "Реализуй алгоритм парсер или класс с примером использования",
            "Write a clean function or script implementation in code"
        ],
        .codeDebug: [
            "Исправь ошибку баг краш или исключение в этом коде",
            "Почему код не компилируется падает или работает неправильно",
            "Fix this bug crash exception or compiler error in my code"
        ],
        .codeReviewRefactor: [
            "Отрефактори улучши и оптимизируй этот участок кода",
            "Сделай код-ревью найди узкие места и упрости архитектуру",
            "Refactor optimize and review this code for better performance"
        ],
        .comparisonTradeoffs: [
            "Сравни два варианта в чём разница плюсы и минусы что лучше выбрать",
            "Compare these two approaches pros cons and tradeoffs"
        ],
        .explanationConcept: [
            "Объясни простыми словами что это такое и как это работает",
            "Расскажи историю смысл и основные принципы этого явления",
            "Explain what this concept means and how it works in simple terms"
        ],
        .textRewriteEdit: [
            "Перепиши сократи переведи или отредактируй этот текст и письмо",
            "Rewrite summarize translate or polish this text"
        ],
        .creativeWriting: [
            "Напиши художественный рассказ сцену вступление стихотворение или сюжет",
            "Write a creative short story opening scene or poem with vivid imagery"
        ],
        .planningSteps: [
            "Составь пошаговый план действий дорожную карту и чек-лист запуска",
            "Create a step by step plan roadmap and checklist"
        ],
        .ragDocumentQA: [
            "Найди ответ в прикреплённом документе договоре или фрагменте текста",
            "Find the answer according to the provided document or text"
        ]
    ]

    // MARK: - Параметры генерации

    static func generationOverrides(
        for category: PromptCategory,
        query: String = "",
        entityCount: Int = 0
    ) -> GenerationOverrides {
        switch category {
        case .calculationCheck:
            let maxTok: Int32 = query.count > 120 ? 2000 : 1500
            return GenerationOverrides(temperature: 0.10, topP: 0.85, repeatPenalty: 1.03, maxTokens: maxTok, requiresThinking: true)

        case .detailedBreakdownYes:
            return GenerationOverrides(temperature: 0.15, topP: 0.88, repeatPenalty: 1.03, maxTokens: 1800, requiresThinking: true)

        case .codeDebug:
            return GenerationOverrides(temperature: 0.12, topP: 0.85, repeatPenalty: 1.05, maxTokens: 1600, requiresThinking: true)

        case .codeWrite, .codeReviewRefactor:
            return GenerationOverrides(temperature: 0.15, topP: 0.85, repeatPenalty: 1.05, maxTokens: 1400, requiresThinking: false)

        case .ragDocumentQA, .factWebFresh:
            return GenerationOverrides(temperature: 0.08, topP: 0.80, repeatPenalty: 1.05, maxTokens: 800, requiresThinking: false)

        case .explanationConcept, .textRewriteEdit:
            return GenerationOverrides(temperature: 0.30, topP: 0.90, repeatPenalty: 1.08, maxTokens: 850, requiresThinking: false)

        case .creativeWriting:
            return GenerationOverrides(temperature: 0.72, topP: 0.94, repeatPenalty: 1.10, maxTokens: 1200, requiresThinking: false)

        case .multiPartComplex:
            return GenerationOverrides(temperature: 0.25, topP: 0.90, repeatPenalty: 1.07, maxTokens: 1700, requiresThinking: true)

        case .comparisonTradeoffs, .planningSteps, .continuation:
            return GenerationOverrides(temperature: 0.30, topP: 0.90, repeatPenalty: 1.08, maxTokens: 1100, requiresThinking: false)

        case .greetingCasual:
            return GenerationOverrides(temperature: 0.65, topP: 0.92, repeatPenalty: 1.10, maxTokens: 200, requiresThinking: false)

        case .ambiguousClarify:
            return GenerationOverrides(temperature: 0.35, topP: 0.88, repeatPenalty: 1.07, maxTokens: 350, requiresThinking: false)
        }
    }

    // MARK: - Управление состоянием диалога и реестром расчётов

    func resetState() {
        pendingBreakdownOffer = nil
        lastActiveTopicQuery = ""
        lastActiveCategory = nil
        calculationLedger.removeAll()
    }

    func seedTopicFromHistory(userQuery: String) {
        let trimmed = userQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let tokens = tokenizeWords(trimmed)
        if !isPureGreetingOrThanks(tokens: tokens, rawLower: trimmed.lowercased())
            && !isShortAffirmation(tokens: tokens, rawLower: trimmed.lowercased())
            && tokens.count >= 3 {
            lastActiveTopicQuery = trimmed
        }
    }

    func recordCalculationOffer(sourceQuery: String, answerText: String) {
        pendingBreakdownOffer = PendingBreakdownOfferState(
            sourceQuery: sourceQuery,
            lastAnswer: answerText
        )

        let compactQuery = String(sourceQuery.prefix(110)).trimmingCharacters(in: .whitespacesAndNewlines)
        let extractedResults = extractKeyCalculationResults(from: answerText)
        guard !compactQuery.isEmpty, !extractedResults.isEmpty else { return }

        if calculationLedger.last?.querySummary == compactQuery {
            calculationLedger[calculationLedger.count - 1] = CalculationStepRecord(
                stepNumber: calculationLedger.count,
                querySummary: compactQuery,
                extractedKeyResults: extractedResults
            )
        } else {
            let nextStep = calculationLedger.count + 1
            calculationLedger.append(CalculationStepRecord(
                stepNumber: nextStep,
                querySummary: compactQuery,
                extractedKeyResults: extractedResults
            ))
            if calculationLedger.count > 4 {
                calculationLedger.removeFirst(calculationLedger.count - 4)
            }
        }
    }

    func clearBreakdownOffer() {
        pendingBreakdownOffer = nil
    }

    func extractTopicLemmas(from text: String) -> Set<String> {
        let lowered = text.lowercased()
        guard !lowered.isEmpty else { return [] }
        lemmaTagger.string = lowered
        var result: Set<String> = []
        let options: NLTagger.Options = [.omitWhitespace, .omitPunctuation]
        lemmaTagger.enumerateTags(in: lowered.startIndex..<lowered.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let token = (tag?.rawValue ?? String(lowered[range]))
                .lowercased()
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if token.count >= 4 {
                result.insert(token)
            }
            return true
        }
        return result
    }

    private func isEnglishDominant(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let hasCyrillic = trimmed.range(of: #"[А-Яа-яЁё]"#, options: .regularExpression) != nil
        if hasCyrillic { return false }

        languageRecognizer.reset()
        languageRecognizer.processString(trimmed)
        if languageRecognizer.dominantLanguage == .english {
            return true
        }
        let latinCount = trimmed.unicodeScalars.filter { ("A"..."Z").contains($0) || ("a"..."z").contains($0) }.count
        return latinCount >= 3
    }

    private func selectEmbedding(for text: String) -> NLEmbedding? {
        if isEnglishDominant(text) {
            return enSentenceEmbedding ?? ruSentenceEmbedding
        }
        return ruSentenceEmbedding ?? enSentenceEmbedding
    }

    // MARK: - Главный метод маршрутизации

    func route(
        query: String,
        previousUserQuery: String,
        previousAssistantAnswer: String,
        supplementalContext: String,
        customSystemPrompt: String?,
        useRag: Bool,
        consumePendingStates: Bool = true
    ) -> PromptRouteResult {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        let tokens = tokenizeWords(lower)
        let tokenSet = Set(tokens)
        let isEnglish = isEnglishDominant(trimmed)

        // 1. Подтверждение подробного разбора после расчёта («да», «распиши подробнее»)
        if let offer = pendingBreakdownOffer {
            if isShortAffirmation(tokens: tokens, rawLower: lower) {
                if consumePendingStates {
                    pendingBreakdownOffer = nil
                    lastActiveCategory = .detailedBreakdownYes
                    if !offer.sourceQuery.isEmpty {
                        lastActiveTopicQuery = offer.sourceQuery
                    }
                }
                let offerIsEnglish = isEnglishDominant(offer.sourceQuery)
                let sys = resolveSystemPrompt(category: .detailedBreakdownYes, custom: customSystemPrompt)
                let ledgerContext = buildCalculationLedgerContext(isEnglish: offerIsEnglish)
                let usr: String
                if offerIsEnglish {
                    usr = """
                    Original problem: \(offer.sourceQuery)
                    Summary answer: \(offer.lastAnswer)
                    \(ledgerContext)
                    \(supplementalContext.trimmingCharacters(in: .whitespacesAndNewlines))

                    Provide a detailed step-by-step breakdown of this problem.
                    """.trimmingCharacters(in: .whitespacesAndNewlines)
                } else {
                    usr = """
                    Исходная задача: \(offer.sourceQuery)
                    Краткий ответ: \(offer.lastAnswer)
                    \(ledgerContext)
                    \(supplementalContext.trimmingCharacters(in: .whitespacesAndNewlines))

                    Выполни подробный пошаговый разбор этой задачи.
                    """.trimmingCharacters(in: .whitespacesAndNewlines)
                }

                return PromptRouteResult(
                    category: .detailedBreakdownYes,
                    systemPrompt: sys,
                    userPrompt: usr,
                    effectiveQuery: offer.sourceQuery,
                    immediateReplyText: nil,
                    scores: [.detailedBreakdownYes: 1.0],
                    offersDetailedBreakdown: false,
                    activeEntitiesSummary: nil,
                    didResetTopicContext: false,
                    generationOverrides: Self.generationOverrides(for: .detailedBreakdownYes, query: offer.sourceQuery)
                )
            } else if consumePendingStates {
                pendingBreakdownOffer = nil
            }
        }

        // 2. Чистые приветствия / благодарности / вопросы о боте (не сбрасывают тему на «ок» или «понятно»)
        if isPureGreetingOrThanks(tokens: tokens, rawLower: lower) {
            let isHardReset = tokenSet.contains("привет") || tokenSet.contains("здравствуйте") || tokenSet.contains("hello") || tokenSet.contains("hi") || tokenSet.contains("пока") || tokenSet.contains("bye")
            let hadTopic = !lastActiveTopicQuery.isEmpty
            if consumePendingStates {
                if isHardReset {
                    lastActiveTopicQuery = ""
                    lastActiveCategory = nil
                    calculationLedger.removeAll()
                } else if lastActiveCategory == nil {
                    // Вопросы о боте («Кто ты», «Как дела») не должны становиться темой следующего вопроса
                    lastActiveTopicQuery = ""
                }
            }
            return PromptRouteResult(
                category: .greetingCasual,
                systemPrompt: resolveSystemPrompt(category: .greetingCasual, custom: customSystemPrompt),
                userPrompt: trimmed,
                effectiveQuery: trimmed,
                immediateReplyText: nil,
                scores: [.greetingCasual: 0.98],
                offersDetailedBreakdown: false,
                activeEntitiesSummary: nil,
                didResetTopicContext: isHardReset && hadTopic,
                generationOverrides: Self.generationOverrides(for: .greetingCasual, query: trimmed)
            )
        }

        // 3. Команда продолжения («продолжай», «дальше», «допиши финальный абзац...»)
        let rawPrev = previousUserQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        let prevTokens = tokenizeWords(rawPrev.lowercased())
        let sanitizedPrev = (!rawPrev.isEmpty && !isPureGreetingOrThanks(tokens: prevTokens, rawLower: rawPrev.lowercased())) ? rawPrev : ""
        let activeTopic = !lastActiveTopicQuery.isEmpty ? lastActiveTopicQuery : sanitizedPrev
        if isContinuation(tokens: tokens, rawLower: lower) {
            if consumePendingStates {
                lastActiveCategory = .continuation
            }
            let tail = String(previousAssistantAnswer.suffix(360)).trimmingCharacters(in: .whitespacesAndNewlines)
            let usr: String
            if isEnglish {
                let topicLabel = activeTopic.isEmpty ? "current dialogue" : activeTopic
                if tail.isEmpty {
                    usr = "Topic: \(topicLabel)\n\(trimmed)"
                } else if tokens.count <= 2 {
                    usr = "Topic: \(topicLabel)\nPrevious response excerpt:\n\"\(tail)\"\n\nContinue the response seamlessly from where it stopped."
                } else {
                    usr = "Topic: \(topicLabel)\nPrevious response excerpt:\n\"\(tail)\"\n\n\(trimmed)"
                }
            } else {
                if tail.isEmpty {
                    usr = "Тема: \(activeTopic.isEmpty ? "текущий диалог" : activeTopic)\n\(trimmed)"
                } else if tokens.count <= 2 {
                    usr = "Тема: \(activeTopic.isEmpty ? "текущий диалог" : activeTopic)\nПредыдущий фрагмент ответа:\n«\(tail)»\n\nПродолжи ответ ровно с места остановки."
                } else {
                    usr = "Тема: \(activeTopic.isEmpty ? "текущий диалог" : activeTopic)\nПредыдущий фрагмент ответа:\n«\(tail)»\n\n\(trimmed)"
                }
            }

            return PromptRouteResult(
                category: .continuation,
                systemPrompt: resolveSystemPrompt(category: .continuation, custom: customSystemPrompt),
                userPrompt: usr,
                effectiveQuery: activeTopic.isEmpty ? trimmed : activeTopic,
                immediateReplyText: nil,
                scores: [.continuation: 0.95],
                offersDetailedBreakdown: false,
                activeEntitiesSummary: nil,
                didResetTopicContext: false,
                generationOverrides: Self.generationOverrides(for: .continuation, query: trimmed)
            )
        }

        // 4. Двухсигнальный детектор непрерывности темы (отличает уточнение от резкой смены темы)
        let continuity = evaluateTopicContinuity(
            trimmed: trimmed,
            lower: lower,
            tokens: tokens,
            tokenSet: tokenSet,
            activeTopic: activeTopic,
            previousAssistantAnswer: previousAssistantAnswer
        )
        let isFollowUp = continuity.isFollowUp

        // 5. Гибридная классификация (NLEmbedding + структурные признаки по целым токенам)
        let evaluation = computeHybridScores(
            query: trimmed,
            lower: lower,
            tokens: tokens,
            tokenSet: tokenSet,
            useRag: useRag,
            isFollowUp: isFollowUp
        )
        var scores = evaluation.scores

        let best = scores.max { $0.value < $1.value }
        let finalCategory = (best?.value ?? 0) >= 0.22 ? (best?.key ?? .explanationConcept) : .explanationConcept
        scores[finalCategory] = max(scores[finalCategory] ?? 0.35, 0.35)

        let didResetTopic = continuity.explicitShift || (!isFollowUp && !lastActiveTopicQuery.isEmpty)
        let effectiveTopic: String
        if isFollowUp && !activeTopic.isEmpty && activeTopic != trimmed {
            effectiveTopic = "\(activeTopic) (\(trimmed))"
        } else {
            effectiveTopic = trimmed
        }

        if consumePendingStates {
            if didResetTopic {
                calculationLedger.removeAll()
            }
            if !isFollowUp {
                lastActiveTopicQuery = trimmed
            }
            lastActiveCategory = finalCategory
        }

        let ledgerBlock = (isFollowUp && (finalCategory == .calculationCheck || finalCategory == .multiPartComplex || finalCategory == .comparisonTradeoffs))
            ? buildCalculationLedgerContext(isEnglish: isEnglish)
            : ""

        let localeHint = Self.deviceLocaleContextLine(for: finalCategory, isEnglish: isEnglish)
        let combinedSupplemental = [supplementalContext, localeHint]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")

        let usr = buildUserPrompt(
            category: finalCategory,
            query: trimmed,
            context: combinedSupplemental,
            calculationLedgerBlock: ledgerBlock,
            activeTopic: activeTopic,
            previousAssistantAnswer: previousAssistantAnswer,
            includeFollowUpContext: isFollowUp,
            isEnglish: isEnglish
        )

        var resolvedSys = resolveSystemPrompt(category: finalCategory, custom: customSystemPrompt)
        var resolvedOverrides = Self.generationOverrides(for: finalCategory, query: effectiveTopic)

        // Если включён RAG и пользователь просит сложный числовой расчёт по документу —
        // сохраняем строгую опору на документ, но активируем <think> и достаточный бюджет токенов для арифметики.
        if finalCategory == .ragDocumentQA && evaluation.calcSignal >= 0.55 {
            resolvedOverrides = GenerationOverrides(
                temperature: 0.10,
                topP: 0.85,
                repeatPenalty: 1.04,
                maxTokens: 1400,
                requiresThinking: true
            )
            if customSystemPrompt == nil {
                resolvedSys += " При расчётах по данным документа приводи формулу, подстановку чисел и промежуточные шаги. \(Self.mathToolRule) \(Self.latexRule)"
            }
        } else if finalCategory == .multiPartComplex && evaluation.calcSignal >= 0.45 && customSystemPrompt == nil {
            resolvedSys += " \(Self.mathToolRule) \(Self.latexRule)"
        }

        return PromptRouteResult(
            category: finalCategory,
            systemPrompt: resolvedSys,
            userPrompt: usr,
            effectiveQuery: effectiveTopic,
            immediateReplyText: nil,
            scores: scores,
            offersDetailedBreakdown: finalCategory == .calculationCheck,
            activeEntitiesSummary: isFollowUp ? activeTopic : nil,
            didResetTopicContext: didResetTopic,
            generationOverrides: resolvedOverrides
        )
    }

    static func deviceLocaleContextLine(for category: PromptCategory, isEnglish: Bool = false) -> String {
        guard category == .calculationCheck || category == .factWebFresh || category == .planningSteps else {
            return ""
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: isEnglish ? "en_US_POSIX" : "ru_RU")
        formatter.dateFormat = "yyyy-MM-dd (EEEE), HH:mm"
        let nowStr = formatter.string(from: Date())
        let tz = TimeZone.current.identifier
        let currency = Locale.current.currency?.identifier ?? "KZT"
        if isEnglish {
            return "[DEVICE LOCAL CONTEXT: date \(nowStr), time zone \(tz), local currency \(currency), SI units]"
        }
        return "[ЛОКАЛЬНЫЙ КОНТЕКСТ УСТРОЙСТВА: дата \(nowStr), часовой пояс \(tz), локальная валюта \(currency), система единиц СИ]"
    }

    // MARK: - Извлечение ключевых результатов для цепочки многоходовых расчётов

    private func extractKeyCalculationResults(from answer: String) -> String {
        var cleaned = answer
        if let endThink = cleaned.range(of: "</think>") {
            cleaned = String(cleaned[endThink.upperBound...])
        }
        if let breakdownIdx = cleaned.range(of: "Сделать подробный") ?? cleaned.range(of: "Would you like a detailed") {
            cleaned = String(cleaned[..<breakdownIdx.lowerBound])
        }

        let lines = cleaned
            .components(separatedBy: .newlines)
            .map { line -> String in
                var s = line.trimmingCharacters(in: .whitespacesAndNewlines)
                while s.hasPrefix("-") || s.hasPrefix("*") || s.hasPrefix("•") {
                    s = String(s.dropFirst()).trimmingCharacters(in: .whitespaces)
                }
                return s.replacingOccurrences(of: "**", with: "")
            }
            .filter { line in
                guard !line.isEmpty else { return false }
                let low = line.lowercased()
                return !low.hasPrefix("допущение") && !low.hasPrefix("assumption")
            }

        let unitRegex = try? NSRegularExpression(
            pattern: #"\d+(?:[.,]\d+)?\s*(?:\\text\{)?(?:квт·ч|квт|вт|мвт|мм²|мм2|см²|м²|м³|м3|ком|мом|ом|м/с|км/ч|об/мин|кпа|мпа|па|бар|кг|тг|руб|kzt|usd|eur|мес|лет|год|гц|ма|мв|а|в|kw|kwh|mw|mm2|ohm|hz|pa|bar|kg|rpm|v|a|%)(?:\})?(?![а-яёa-z])"#,
            options: [.caseInsensitive]
        )

        var highlights: [String] = []
        for line in lines.reversed() {
            let hasDigits = line.rangeOfCharacter(from: .decimalDigits) != nil
            guard hasDigits else { continue }

            let lowerLine = line.lowercased()
            let nsLine = line as NSString
            let hasUnit = unitRegex?.firstMatch(in: line, range: NSRange(location: 0, length: nsLine.length)) != nil
            let isResultLine = line.contains("=")
                || line.contains("≈")
                || line.contains(":")
                || hasUnit
                || lowerLine.hasPrefix("итог")
                || lowerLine.hasPrefix("ответ")
                || lowerLine.hasPrefix("total")
                || lowerLine.hasPrefix("result")
            if isResultLine {
                let compact = line
                    .replacingOccurrences(of: "$$", with: "")
                    .replacingOccurrences(of: "$", with: "")
                highlights.insert(String(compact.prefix(110)), at: 0)
                if highlights.count >= 3 { break }
            }
        }

        if highlights.isEmpty, let lastNumeric = lines.reversed().first(where: { $0.rangeOfCharacter(from: .decimalDigits) != nil }) {
            highlights.append(String(lastNumeric.prefix(110)))
        }

        return highlights.joined(separator: "; ")
    }

    private func buildCalculationLedgerContext(isEnglish: Bool = false) -> String {
        guard !calculationLedger.isEmpty else { return "" }
        if isEnglish {
            let rows = calculationLedger.map { step in
                "Step \(step.stepNumber) (\(step.querySummary)): \(step.extractedKeyResults)"
            }
            return "[PREVIOUS CALCULATION CHAIN]\n" + rows.joined(separator: "\n")
        }
        let rows = calculationLedger.map { step in
            "Этап \(step.stepNumber) (\(step.querySummary)): \(step.extractedKeyResults)"
        }
        return "[ЦЕПОЧКА ПРЕДЫДУЩИХ РАСЧЁТОВ]\n" + rows.joined(separator: "\n")
    }

    // MARK: - Токенизация и классификация

    private func tokenizeWords(_ text: String) -> [String] {
        wordTokenizer.string = text
        var result: [String] = []
        wordTokenizer.enumerateTokens(in: text.startIndex..<text.endIndex) { range, _ in
            let w = String(text[range]).lowercased()
            if !w.isEmpty {
                result.append(w)
            }
            return true
        }
        return result
    }

    private func computeHybridScores(
        query: String,
        lower: String,
        tokens: [String],
        tokenSet: Set<String>,
        useRag: Bool,
        isFollowUp: Bool
    ) -> (scores: [PromptCategory: Double], calcSignal: Double) {
        var scores: [PromptCategory: Double] = [:]
        for cat in PromptCategory.allCases {
            scores[cat] = 0.05
        }

        // А. Семантическое сходство через встроенный NLEmbedding (если доступен на устройстве)
        // ВАЖНО: .ragDocumentQA исключён из семантического скоринга при useRag == false,
        // чтобы обычные вопросы никогда не получали роль «аналитик документов».
        let semantic = computeSemanticScores(for: query, includeRag: useRag)
        let hasSemantic = !semantic.isEmpty
        if hasSemantic {
            for (cat, sim) in semantic {
                scores[cat, default: 0] += sim * 0.55
            }
        }
        let structuralWeight = hasSemantic ? 0.55 : 1.0

        // Б. Структурные сигналы по целым словам
        let hasDigits = query.rangeOfCharacter(from: .decimalDigits) != nil
        let hasMathOperators = query.contains("=") || query.contains("+") || query.contains("*") || query.contains("/") || query.contains("^") || query.contains("×") || query.contains("÷")

        let calcExactWords: Set<String> = [
            "ток", "напряжение", "сопротивление", "мощность", "сечение", "вольт", "ампер",
            "ватт", "квт", "ом", "джоуль", "паскаль", "уравнение", "дискриминант", "интеграл",
            "производная", "вероятность", "процент", "ндс", "маржа", "ипотека", "ипотеку", "кредит",
            "пеня", "пени", "неустойка", "неустойки", "ставка", "ставки", "аннуитет", "напор", "расход",
            "кпд", "тариф", "окупаемость", "эквайринг", "себестоимость", "прибыль", "оборот",
            "дважды", "плюс", "минус", "умножить", "разделить", "корень", "sqrt",
            "volt", "amp", "watt", "ohm", "equation", "integral", "derivative", "vat", "margin", "formula"
        ]
        let calcPrefixes = [
            "рассчит", "расчит", "расчет", "расчёт", "вычисл", "посчита", "реши", "прикин", "перевед", "пересчита",
            "формул", "корн", "напряжен", "сопротивлен", "мощност", "сечен", "просадк", "падени", "автомат",
            "окупаем", "дальност", "скорост", "высота",
            "calculat", "comput", "solv", "convert", "resistan", "voltag", "current"
        ]
        let calcHits = countMatches(tokens: tokens, exact: calcExactWords, prefixes: calcPrefixes)
        var calcSignal = Double(min(calcHits, 3)) * 0.24
        if hasDigits && hasMathOperators {
            calcSignal += 0.55
        } else if hasDigits && calcHits > 0 {
            calcSignal += 0.35
        } else if hasDigits && tokens.count <= 14 {
            calcSignal += 0.14
        } else if tokenSet.contains("сколько") && (hasMathOperators || calcHits > 0) {
            calcSignal += 0.18
        }
        scores[.calculationCheck, default: 0] += calcSignal * structuralWeight

        // Код: написание / отладка / рефакторинг
        let codeExactWords: Set<String> = [
            "swift", "python", "javascript", "typescript", "sql", "html", "css", "json",
            "xcode", "git", "docker", "api", "regex", "код", "коде", "скрипт", "класс", "метод",
            "питон", "питоне", "питона", "свифт", "свифте", "джаваскрипт", "тайпскрипт",
            "func", "let", "var", "def", "import", "return", "async", "await", "struct",
            "enum", "protocol", "actor", "void", "const", "print", "println",
            "code", "script", "class", "method", "function", "snippet", "endpoint"
        ]
        let codePrefixes = ["функц", "реализ", "имплемент", "алгоритм", "парсер", "компил", "implement", "algorithm"]
        let hasRawCodeSyntax = (query.contains("{") && query.contains("}"))
            || query.contains("()")
            || query.contains("->")
            || (query.contains("[") && query.contains("]") && (query.contains("=") || query.contains(":")))
        let codeHits = countMatches(tokens: tokens, exact: codeExactWords, prefixes: codePrefixes)
            + (query.contains("```") ? 2 : 0)
            + (hasRawCodeSyntax ? 1 : 0)

        let debugPrefixes = ["ошибк", "баг", "краш", "исправ", "почин", "пофикс", "утечк", "стектрейс", "дедлок", "вылета", "пада", "error", "bug", "crash", "fix", "debug", "exception", "traceback"]
        let hasBrokenPhrase = lower.contains("не работает") || lower.contains("не компилируется") || lower.contains("не собирается") || lower.contains("doesn't work") || lower.contains("not working")
        let debugHits = countMatches(tokens: tokens, exact: ["exception", "segfault", "timeout"], prefixes: debugPrefixes)
            + (hasBrokenPhrase ? 1 : 0)

        let refactorPrefixes = ["рефактор", "отрефактор", "оптимизир", "ускор", "ревью", "улучш", "refactor", "optimiz", "review"]
        let refactorHits = countMatches(tokens: tokens, exact: [], prefixes: refactorPrefixes)

        if codeHits > 0 || debugHits > 0 || refactorHits > 0 {
            scores[.codeWrite, default: 0] += Double(min(codeHits, 3)) * 0.25 * structuralWeight
            // Для codeDebug требуем либо явный маркер кода, либо минимум 2 признака отладки,
            // чтобы бытовое «не работает кнопка» не уходило к инженеру по отладке.
            if debugHits > 0 && (codeHits > 0 || debugHits >= 2) {
                scores[.codeDebug, default: 0] += (0.35 + Double(min(debugHits, 2)) * 0.22) * structuralWeight
            } else if debugHits > 0 {
                scores[.codeDebug, default: 0] *= 0.45
            }
            if refactorHits > 0 {
                scores[.codeReviewRefactor, default: 0] += (0.35 + Double(min(refactorHits, 2)) * 0.22) * structuralWeight
            }
        } else {
            // Защита от ложных срабатываний «инженер по отладке» на бытовых вопросах
            // вроде «Дважды два сколько будет» или «Что такое яблоко».
            scores[.codeWrite, default: 0] *= 0.35
            scores[.codeDebug, default: 0] *= 0.25
            scores[.codeReviewRefactor, default: 0] *= 0.35
        }

        // RAG / Документы (строго при useRag == true)
        let docPrefixes = ["документ", "договор", "пункт", "стать", "отчет", "отчёт", "регламент", "document", "contract", "clause", "section", "report"]
        let docHits = countMatches(tokens: tokens, exact: ["файл", "текст", "file", "pdf"], prefixes: docPrefixes)
        if useRag {
            scores[.ragDocumentQA, default: 0] += (0.48 + Double(min(docHits, 2)) * 0.15) * structuralWeight
        } else {
            scores[.ragDocumentQA] = 0.0
        }

        // Сравнение
        let comparePrefixes = ["сравн", "отлич", "разниц", "выбра", "compar", "differ", "tradeoff"]
        let compareHits = countMatches(tokens: tokens, exact: ["vs", "versus", "лучше", "хуже", "сводную", "таблицу"], prefixes: comparePrefixes)
        if compareHits > 0 {
            scores[.comparisonTradeoffs, default: 0] += (0.32 + Double(min(compareHits, 2)) * 0.20) * structuralWeight
        }

        // Объяснение / Справка
        let explainPrefixes = ["объясн", "расскаж", "определен", "истор", "причин", "устройств", "explain", "defin", "history"]
        let explainHits = countMatches(tokens: tokens, exact: ["почему", "зачем", "откуда", "суть", "смысл", "что", "кто", "why", "how"], prefixes: explainPrefixes)
        if explainHits > 0 && !hasBrokenPhrase {
            scores[.explanationConcept, default: 0] += (0.28 + Double(min(explainHits, 2)) * 0.20) * structuralWeight
        }

        // Художественное письмо / Креатив
        let creativePrefixes = ["рассказ", "сюжет", "стих", "сказк", "сценари", "персонаж", "синопсис", "вступлен", "роман", "поэм", "нейминг", "концепц", "story", "poem", "fiction", "screenplay", "novel"]
        let creativeHits = countMatches(tokens: tokens, exact: ["глава", "главы", "сцена", "сцены", "слоган", "название", "scene", "chapter"], prefixes: creativePrefixes)
        if creativeHits > 0 {
            scores[.creativeWriting, default: 0] += (0.36 + Double(min(creativeHits, 2)) * 0.22) * structuralWeight
        }

        // Редактура / Перевод
        let editPrefixes = ["перевед", "перепис", "сократ", "перефраз", "отредакт", "резюмир", "оформ", "translat", "rewrit", "summar", "edit", "rephras"]
        let editHits = countMatches(tokens: tokens, exact: ["саммари", "письмо", "summary"], prefixes: editPrefixes)
        if editHits > 0 {
            scores[.textRewriteEdit, default: 0] += (0.35 + Double(min(editHits, 2)) * 0.20) * structuralWeight
        }

        // Планирование
        let planPrefixes = ["план", "этап", "инструкц", "гайд", "роадмап", "пошагов", "чеклист", "чек-лист", "roadmap", "checklist", "guide", "plan"]
        let planHits = countMatches(tokens: tokens, exact: ["шаги", "steps"], prefixes: planPrefixes)
        if planHits > 0 {
            scores[.planningSteps, default: 0] += (0.32 + Double(min(planHits, 2)) * 0.20) * structuralWeight
        }

        // Свежие факты / Поиск
        let freshExact: Set<String> = ["сегодня", "вчера", "сейчас", "новости", "погода", "курс", "релиз", "today", "yesterday", "news", "weather", "latest"]
        if !tokenSet.isDisjoint(with: freshExact) && calcHits == 0 {
            scores[.factWebFresh, default: 0] += 0.42 * structuralWeight
        }

        // Многосоставной запрос
        let questionMarks = query.filter { $0 == "?" }.count
        let lineBreaks = query.filter { $0 == "\n" }.count
        if questionMarks >= 2 || lineBreaks >= 3 {
            scores[.multiPartComplex, default: 0] += 0.35 * structuralWeight
        }

        // Наследование домена при коротком уточнении в диалоге
        // ВАЖНО:
        // 1) .ragDocumentQA никогда не наследуется при useRag == false.
        // 2) .explanationConcept не наследуется, если в запросе появился явный расчёт.
        if isFollowUp, let prevCat = lastActiveCategory {
            if calcSignal >= 0.40 || (hasDigits && hasMathOperators) {
                scores[.calculationCheck, default: 0] += 0.40
            } else if explainHits > 0 && calcHits == 0 && !hasBrokenPhrase {
                scores[.explanationConcept, default: 0] += 0.35
            } else if compareHits > 0 && calcHits == 0 {
                scores[.comparisonTradeoffs, default: 0] += 0.36
            } else if prevCat != .ragDocumentQA || useRag {
                scores[prevCat, default: 0] += 0.38
            }
        }

        return (scores: scores, calcSignal: calcSignal)
    }

    private func computeSemanticScores(for query: String, includeRag: Bool) -> [PromptCategory: Double] {
        guard let emb = selectEmbedding(for: query) else { return [:] }

        var result: [PromptCategory: Double] = [:]
        for (category, anchors) in Self.semanticAnchors {
            if category == .ragDocumentQA && !includeRag {
                continue
            }
            var bestSim = 0.0
            for anchor in anchors {
                let dist = emb.distance(between: query, and: anchor)
                if dist.isFinite {
                    let sim = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
                    if sim > bestSim {
                        bestSim = sim
                    }
                }
            }
            result[category] = bestSim
        }
        return result
    }

    private func countMatches(tokens: [String], exact: Set<String>, prefixes: [String]) -> Int {
        var count = 0
        for token in tokens {
            if exact.contains(token) || prefixes.contains(where: { token.hasPrefix($0) }) {
                count += 1
            }
        }
        return count
    }

    // MARK: - Двухсигнальный детектор непрерывности / смены темы

    private func evaluateTopicContinuity(
        trimmed: String,
        lower: String,
        tokens: [String],
        tokenSet: Set<String>,
        activeTopic: String,
        previousAssistantAnswer: String
    ) -> (isFollowUp: Bool, explicitShift: Bool) {
        let explicitShiftMarkers = [
            "смени тему", "сменим тему", "другая тема", "другой вопрос", "новый вопрос",
            "забей на", "отвлечёмся", "отвлечемся", "кстати, посчитай", "кстати, рассчитай",
            "change topic", "new topic", "new question", "unrelated", "forget the code", "forget that"
        ]
        if explicitShiftMarkers.contains(where: { lower.contains($0) }) {
            return (isFollowUp: false, explicitShift: true)
        }

        guard !activeTopic.isEmpty, !previousAssistantAnswer.isEmpty else {
            return (isFollowUp: false, explicitShift: false)
        }

        // Явные эллиптические зачины («а если...», «а при...», «теперь по...», «what if...»)
        let followUpStarts = [
            "а если", "а при", "а для", "а с ", "а без", "а по ", "а в ", "а на ",
            "а сколько", "а какой", "а какая", "а почему", "а как", "а теперь", "теперь ", "тогда ",
            "what if", "and if", "and for", "with ", "without ", "how about", "why "
        ]
        if tokens.count <= 14 && followUpStarts.contains(where: { lower.hasPrefix($0) }) {
            return (isFollowUp: true, explicitShift: false)
        }

        let currentLemmas = extractTopicLemmas(from: trimmed)
        let activeLemmas = extractTopicLemmas(from: activeTopic)
        let novelLemmas = currentLemmas.subtracting(activeLemmas)
        let activeEmbedding = selectEmbedding(for: trimmed)

        // Длинные многошаговые запросы («Этап 2: ...», «На основе предыдущего расчёта...»)
        if tokens.count > 11 || trimmed.count > 105 {
            let sequentialStepMarkers = [
                "этап ", "шаг ", "пункт ", "на основе", "исходя из", "с учётом", "с учетом",
                "из предыдущ", "выбранн", "полученн", "step ", "stage ", "based on", "using the"
            ]
            if sequentialStepMarkers.contains(where: { lower.contains($0) }) {
                return (isFollowUp: true, explicitShift: false)
            }

            if let emb = activeEmbedding {
                let dist = emb.distance(between: trimmed, and: activeTopic)
                if dist.isFinite {
                    let sim = 1.0 - (dist / 2.0)
                    if sim >= 0.45 || (!currentLemmas.isDisjoint(with: activeLemmas) && sim >= 0.36) {
                        return (isFollowUp: true, explicitShift: false)
                    }
                    return (isFollowUp: false, explicitShift: true)
                }
            }

            if !currentLemmas.isDisjoint(with: activeLemmas) {
                return (isFollowUp: true, explicitShift: false)
            }
            return (isFollowUp: false, explicitShift: true)
        }

        // Чистые местоимения-связки («он», «его», «туда», «этого», «it», «them») без новых тем
        let strictPronouns: Set<String> = [
            "он", "она", "оно", "они", "его", "её", "ее", "их", "него", "неё", "них",
            "этого", "этому", "этим", "этом", "там", "туда",
            "подробнее", "поподробнее", "детальнее", "разверни",
            "медный", "алюминиевый", "трехфазный", "трёхфазный",
            "details", "elaborate", "it", "they", "them"
        ]
        if !tokenSet.isDisjoint(with: strictPronouns) && novelLemmas.count <= 2 {
            return (isFollowUp: true, explicitShift: false)
        }

        let softEllipsisWords: Set<String> = ["поясни", "пример", "уточни", "example", "more", "clarify"]
        if !tokenSet.isDisjoint(with: softEllipsisWords) && novelLemmas.count <= 2 {
            return (isFollowUp: true, explicitShift: false)
        }

        // Короткие и средние уточняющие вопросы (<= 11 слов)
        let sharesDomainLemma = !currentLemmas.isDisjoint(with: activeLemmas)
        if let emb = activeEmbedding {
            let dist = emb.distance(between: trimmed, and: activeTopic)
            if dist.isFinite {
                let sim = 1.0 - (dist / 2.0)
                if sharesDomainLemma && sim >= 0.34 {
                    return (isFollowUp: true, explicitShift: false)
                }
                if sim >= 0.48 {
                    return (isFollowUp: true, explicitShift: false)
                }
                if sim < 0.40 && !sharesDomainLemma {
                    return (isFollowUp: false, explicitShift: true)
                }
            }
        }

        if sharesDomainLemma {
            return (isFollowUp: true, explicitShift: false)
        }

        return (isFollowUp: false, explicitShift: false)
    }

    private func isShortAffirmation(tokens: [String], rawLower: String) -> Bool {
        guard !tokens.isEmpty, tokens.count <= 4, rawLower.count <= 34 else { return false }

        // Отсекаем условные согласия и смену параметров вроде «да, но для 380»
        if rawLower.rangeOfCharacter(from: .decimalDigits) != nil {
            return false
        }
        let exclusionWords: Set<String> = ["но", "кроме", "только", "для", "but", "except", "only", "for"]
        if !Set(tokens).isDisjoint(with: exclusionWords) {
            return false
        }

        let explicitBreakdownPhrases = [
            "распиши подробно", "сделай разбор", "пошаговый разбор", "давай подробно",
            "да распиши", "да разбери", "show breakdown", "step by step", "detailed breakdown"
        ]
        if explicitBreakdownPhrases.contains(where: { rawLower.contains($0) }) {
            return true
        }

        guard tokens.count <= 3 else { return false }
        let pureAffirmSet: Set<String> = [
            "да", "давай", "ага", "угу", "конечно", "разумеется",
            "распиши", "разбери", "подробнее", "поподробнее",
            "yes", "yeah", "yep", "sure", "please", "breakdown"
        ]
        return !Set(tokens).isDisjoint(with: pureAffirmSet)
    }

    private func isContinuation(tokens: [String], rawLower: String) -> Bool {
        guard !tokens.isEmpty, tokens.count <= 7, rawLower.count <= 65, !rawLower.contains("?") else {
            return false
        }
        let contSet: Set<String> = [
            "продолжай", "продолжи", "дальше", "далее", "допиши", "закончи", "ещё", "еще",
            "continue", "more", "finish"
        ]
        return !Set(tokens).isDisjoint(with: contSet)
    }

    private func isPureGreetingOrThanks(tokens: [String], rawLower: String) -> Bool {
        if tokens.count <= 4 {
            let casualOnly: Set<String> = [
                "привет", "приветик", "здравствуй", "здравствуйте", "хай", "хелло", "салют", "здарова",
                "спасибо", "спс", "благодарю", "пока", "бывай", "ок", "окей", "понятно", "ясно",
                "hi", "hello", "hey", "thanks", "thank", "bye", "goodbye", "ok", "okay"
            ]
            if !tokens.isEmpty && tokens.allSatisfy({ casualOnly.contains($0) || $0 == "доброе" || $0 == "утро" || $0 == "добрый" || $0 == "день" || $0 == "вечер" }) {
                return true
            }
        }
        let botQuestions = ["как дела", "как ты", "кто ты", "ты тут", "ты здесь", "how are you", "who are you"]
        return botQuestions.contains(where: { rawLower.contains($0) }) && tokens.count <= 5
    }

    // MARK: - Сборка промптов

    private func resolveSystemPrompt(category: PromptCategory, custom: String?) -> String {
        if let customTrimmed = custom?.trimmingCharacters(in: .whitespacesAndNewlines), !customTrimmed.isEmpty {
            return customTrimmed
        }
        return Self.systemPrompts[category] ?? Self.systemPrompts[.explanationConcept]!
    }

    private func buildUserPrompt(
        category: PromptCategory,
        query: String,
        context: String,
        calculationLedgerBlock: String,
        activeTopic: String,
        previousAssistantAnswer: String,
        includeFollowUpContext: Bool,
        isEnglish: Bool
    ) -> String {
        let trimmedCtx = context.trimmingCharacters(in: .whitespacesAndNewlines)
        var sections: [String] = []

        if !trimmedCtx.isEmpty {
            sections.append(isEnglish ? "Context:\n\(trimmedCtx)" : "Контекст:\n\(trimmedCtx)")
        }

        if !calculationLedgerBlock.isEmpty {
            sections.append(calculationLedgerBlock)
        }

        if includeFollowUpContext && !activeTopic.isEmpty && activeTopic != query {
            let prevSummary = String(previousAssistantAnswer.prefix(400)).trimmingCharacters(in: .whitespacesAndNewlines)
            if isEnglish {
                sections.append("Previous question in dialogue: \(activeTopic)")
                if !prevSummary.isEmpty {
                    sections.append("Previous answer excerpt: \(prevSummary)")
                }
            } else {
                sections.append("Предыдущий вопрос в диалоге: \(activeTopic)")
                if !prevSummary.isEmpty {
                    sections.append("Фрагмент предыдущего ответа: \(prevSummary)")
                }
            }
        }

        sections.append(query)
        return sections.joined(separator: "\n\n")
    }
}
