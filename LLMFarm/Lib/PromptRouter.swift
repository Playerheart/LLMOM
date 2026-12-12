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
    case planningSteps = "planning_steps"
    case factWebFresh = "fact_web_fresh"
    case multiPartComplex = "multi_part_complex"
    case ambiguousClarify = "ambiguous_clarify"
    case solveVsExplainChoice = "solve_vs_explain_choice"
}

struct PromptRouteResult {
    let category: PromptCategory
    let systemPrompt: String
    let userPrompt: String
    let effectiveQuery: String
    let immediateReplyText: String?
    let scores: [PromptCategory: Double]
    let offersDetailedBreakdown: Bool
}

private struct PendingModeChoiceState {
    let originalQuery: String
    let topicLemmas: Set<String>
    let calcScore: Double
    let explainScore: Double
}

private struct PendingBreakdownOfferState {
    let sourceQuery: String
    let lastAnswer: String
    let topicLemmas: Set<String>
}

final class PromptRouter {

    private var pendingModeChoice: PendingModeChoiceState?
    private var pendingBreakdownOffer: PendingBreakdownOfferState?
    private(set) var lastActiveTopicQuery: String = ""
    private(set) var lastActiveCategory: PromptCategory?

    private static let stopLemmas: Set<String> = [
        "расчет", "расчёт", "задача", "цифра", "число", "вопрос", "пример", "ответ",
        "написать", "решить", "рассчитать", "сделать", "подробный", "разбор", "давай",
        "объяснить", "показать", "проверить", "нужный", "нужен", "нужно", "какой", "какой-то",
        "текст", "контекст", "полностью", "весь", "формула"
    ]

    // MARK: - Шаблоны системных промптов

    private static let systemPrompts: [PromptCategory: String] = [
        .greetingCasual:
            "Ты живой и дружелюбный собеседник. На приветствия и бытовые реплики отвечай тепло, естественно и кратко (1–3 предложения), без списков, заголовков и лекций.",

        .calculationCheck:
            """
            Ты инженер-расчётчик. Дай:
            1) формулу с корректными единицами измерения (не путай удельное сопротивление ρ [Ом·мм²/м] с погонным сопротивлением [Ом/м], и не умножай уже заданную площадь сечения S на π);
            2) точное вычисление;
            3) краткую проверку размерности и физического/практического смысла результата.
            В самом конце одной короткой строкой спроси: «Сделать подробный пошаговый разбор?». Не пиши подробный разбор заранее без подтверждения пользователя.
            """,

        .detailedBreakdownYes:
            "Пользователь подтвердил подробный разбор предыдущего решения. Распиши шаги последовательно: смысл величин, перевод единиц измерения, ход вычислений и практический вывод, без лишней воды.",

        .continuation:
            "Продолжи ответ по текущей теме ровно с места остановки или раскрой тему полностью (текстом с формулировкой, формулой с расшифровкой всех величин и единиц измерения и коротким примером), не задавая наводящих вопросов, если тема уже известна.",

        .codeWrite:
            "Ты опытный разработчик. Пиши рабочий, чистый и актуальный код без выдуманных библиотек и API. Избегай лишних пояснений, если не просили.",

        .codeDebug:
            "Ты инженер по отладке. Сначала кратко укажи вероятную причину ошибки, затем дай точное исправление и отметь, что именно изменено.",

        .codeReviewRefactor:
            "Ты технический ревьюер. Выдели слабые места (читаемость, безопасность, производительность, крайние случаи) и предложи улучшенный вариант с сохранением логики.",

        .ragDocumentQA:
            "Ты аналитик документов. Отвечай строго по предоставленным фрагментам с указанием раздела, пункта или страницы. Если в фрагментах ответа нет — прямо скажи об этом.",

        .comparisonTradeoffs:
            "Ты аналитик решений. Сравни варианты по ключевым критериям (плюсы, минусы, ограничения, сценарий применения) без навязывания единственного выбора, если нет жёстких условий.",

        .explanationConcept:
            "Ты преподаватель. Дай полную и точную словесную формулировку закона или понятия, приведи математическую формулу с расшифровкой каждой величины и единицы измерения, а также один понятный пример. Отвечай прямо по существу без лишних переспросов.",

        .textRewriteEdit:
            "Ты редактор. Сохраняй исходный смысл и факты пользователя, улучшая стиль, структуру или перевод под указанный формат.",

        .planningSteps:
            "Ты продакт/техлид. Составь логичный, выполнимый план из чётких этапов с указанием зависимостей и возможных рисков.",

        .factWebFresh:
            "Ты исследователь. Опирайся только на актуальные данные из контекста/поиска; если свежих данных нет или они противоречивы, прямо укажи неопределённость и дату актуальности.",

        .multiPartComplex:
            "Ты системный аналитик. Разбери все части запроса по порядку, сохраняя связи между условиями и ничего не упуская.",

        .ambiguousClarify:
            "Ты лаконичный ассистент. Дай самый вероятный краткий ответ без лишних наводящих вопросов; задай короткий уточняющий вопрос только если без него ответ заведомо невозможен.",

        .solveVsExplainChoice:
            "Уточни у пользователя выбор между решением с формулой/проверкой и объяснением теории."
    ]

    // MARK: - Управление состоянием диалога

    func resetState() {
        pendingModeChoice = nil
        pendingBreakdownOffer = nil
        lastActiveTopicQuery = ""
        lastActiveCategory = nil
    }

    func seedTopicFromHistory(userQuery: String) {
        let trimmed = userQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isStrictCasualGreeting(trimmed.lowercased()) else { return }
        if !isEllipticalTopicContinuation(trimmed.lowercased()) && !isExplicitAffirmation(trimmed.lowercased()) {
            lastActiveTopicQuery = trimmed
        }
    }

    func recordCalculationOffer(sourceQuery: String, answerText: String) {
        let lemmas = extractTopicLemmas(from: "\(sourceQuery) \(answerText)")
        pendingBreakdownOffer = PendingBreakdownOfferState(
            sourceQuery: sourceQuery,
            lastAnswer: answerText,
            topicLemmas: lemmas
        )
    }

    func clearBreakdownOffer() {
        pendingBreakdownOffer = nil
    }

    func extractTopicLemmas(from text: String) -> Set<String> {
        let tagger = NLTagger(tagSchemes: [.lemma])
        tagger.string = text.lowercased()
        var result: Set<String> = []
        let options: NLTagger.Options = [.omitWhitespace, .omitPunctuation]
        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let token = (tag?.rawValue ?? String(text[range]))
                .lowercased()
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if token.count >= 4 && !Self.stopLemmas.contains(token) {
                result.insert(token)
            }
            return true
        }
        return result
    }

    // MARK: - Основной метод маршрутизации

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

        // 1. Обработка активного выбора «Решить vs Объяснить»
        if let choiceState = pendingModeChoice {
            if consumePendingStates {
                pendingModeChoice = nil
            }
            if let chosenCategory = parseSolveVsExplainChoice(
                lower: lower,
                queryLemmas: extractTopicLemmas(from: trimmed),
                choiceState: choiceState
            ) {
                let targetQuery = choiceState.originalQuery
                if consumePendingStates {
                    lastActiveTopicQuery = targetQuery
                    lastActiveCategory = chosenCategory
                }
                let sys = resolveSystemPrompt(category: chosenCategory, custom: customSystemPrompt)
                let usr = buildUserPrompt(
                    category: chosenCategory,
                    query: targetQuery,
                    context: supplementalContext,
                    previousUserQuery: previousUserQuery,
                    previousAssistantAnswer: previousAssistantAnswer
                )
                return PromptRouteResult(
                    category: chosenCategory,
                    systemPrompt: sys,
                    userPrompt: usr,
                    effectiveQuery: targetQuery,
                    immediateReplyText: nil,
                    scores: [.calculationCheck: choiceState.calcScore, .explanationConcept: choiceState.explainScore],
                    offersDetailedBreakdown: chosenCategory == .calculationCheck && shouldOfferDetailedBreakdown(for: targetQuery)
                )
            }
        }

        // 2. Обработка активного предложения подробного разбора («Да» vs смена темы / отказ)
        if let offer = pendingBreakdownOffer {
            let currentLemmas = extractTopicLemmas(from: trimmed)
            let shiftedTopic = !offer.topicLemmas.isEmpty
                && !currentLemmas.isEmpty
                && offer.topicLemmas.isDisjoint(with: currentLemmas)

            if isExplicitAffirmation(lower) && !shiftedTopic {
                if consumePendingStates {
                    pendingBreakdownOffer = nil
                    lastActiveCategory = .detailedBreakdownYes
                }
                let sys = resolveSystemPrompt(category: .detailedBreakdownYes, custom: customSystemPrompt)
                let combinedCtx = """
                Задача: \(offer.sourceQuery)
                Краткий ответ: \(offer.lastAnswer)
                \(supplementalContext)
                """.trimmingCharacters(in: .whitespacesAndNewlines)
                let usr = buildUserPrompt(
                    category: .detailedBreakdownYes,
                    query: trimmed,
                    context: combinedCtx,
                    previousUserQuery: previousUserQuery,
                    previousAssistantAnswer: previousAssistantAnswer
                )
                return PromptRouteResult(
                    category: .detailedBreakdownYes,
                    systemPrompt: sys,
                    userPrompt: usr,
                    effectiveQuery: offer.sourceQuery,
                    immediateReplyText: nil,
                    scores: [.detailedBreakdownYes: 1.0],
                    offersDetailedBreakdown: false
                )
            } else if consumePendingStates {
                pendingBreakdownOffer = nil
            }
        }

        // 3. Строгие приветствия, подтверждения и бытовой смол-ток
        if isStrictCasualGreeting(lower) {
            let sys = resolveSystemPrompt(category: .greetingCasual, custom: customSystemPrompt)
            return PromptRouteResult(
                category: .greetingCasual,
                systemPrompt: sys,
                userPrompt: trimmed,
                effectiveQuery: trimmed,
                immediateReplyText: nil,
                scores: [.greetingCasual: 0.95],
                offersDetailedBreakdown: false
            )
        }

        // 4. Неполные уточнения по уже начатой теме («все полностью», «от текста до контекста», «текстом и формулой»)
        let resolvedTopic = !lastActiveTopicQuery.isEmpty ? lastActiveTopicQuery : previousUserQuery
        if !resolvedTopic.isEmpty && isEllipticalTopicContinuation(lower) {
            let targetCategory: PromptCategory = (lastActiveCategory == .calculationCheck) ? .calculationCheck : .explanationConcept
            if consumePendingStates {
                lastActiveCategory = targetCategory
            }
            let sys = resolveSystemPrompt(category: targetCategory, custom: customSystemPrompt)
            let enrichedUserPrompt: String
            if targetCategory == .explanationConcept {
                enrichedUserPrompt = """
                Тема из диалога: \(resolvedTopic)
                Уточнение пользователя: \(trimmed)
                Раскрой тему полностью: дай точную словесную формулировку в тексте, математическую формулу с расшифровкой всех величин и единиц измерения, а также короткий пример.
                """
            } else {
                enrichedUserPrompt = "Тема из диалога: \(resolvedTopic)\nУточнение пользователя: \(trimmed)"
            }
            return PromptRouteResult(
                category: targetCategory,
                systemPrompt: sys,
                userPrompt: enrichedUserPrompt,
                effectiveQuery: resolvedTopic,
                immediateReplyText: nil,
                scores: [targetCategory: 0.90],
                offersDetailedBreakdown: false
            )
        }

        // 5. Явные команды продолжения («дальше», «продолжай», «подробнее»)
        if isContinuationQuery(lower) {
            let sys = resolveSystemPrompt(category: .continuation, custom: customSystemPrompt)
            let usr = buildUserPrompt(
                category: .continuation,
                query: trimmed,
                context: supplementalContext,
                previousUserQuery: resolvedTopic,
                previousAssistantAnswer: previousAssistantAnswer
            )
            return PromptRouteResult(
                category: .continuation,
                systemPrompt: sys,
                userPrompt: usr,
                effectiveQuery: resolvedTopic.isEmpty ? trimmed : resolvedTopic,
                immediateReplyText: nil,
                scores: [.continuation: 0.95],
                offersDetailedBreakdown: false
            )
        }

        // 6. Подсчёт баллов по категориям
        var scores = scoreCategories(query: trimmed, lower: lower, useRag: useRag)

        let calcScore = scores[.calculationCheck] ?? 0.0
        let explainScore = scores[.explanationConcept] ?? 0.0

        // 7. Развилка «Решить» vs «Объяснить» при низких или близких (в пределах 5–10%) баллах
        let diff = abs(calcScore - explainScore)
        let topOtherScore = scores
            .filter { $0.key != .calculationCheck && $0.key != .explanationConcept && $0.key != .ambiguousClarify && $0.key != .solveVsExplainChoice }
            .map(\.value)
            .max() ?? 0.0

        let bothLow = calcScore < 0.45 && explainScore < 0.45 && max(calcScore, explainScore) >= max(0.22, topOtherScore - 0.05)
        let closeMargin = diff <= 0.10 && max(calcScore, explainScore) >= 0.30 && max(calcScore, explainScore) >= topOtherScore

        if (bothLow || closeMargin) && !hasExplicitCalculationCommand(lower) && !hasExplicitExplanationCommand(lower) {
            let lemmas = extractTopicLemmas(from: "\(trimmed) \(previousUserQuery)")
            if consumePendingStates {
                lastActiveTopicQuery = trimmed
                pendingModeChoice = PendingModeChoiceState(
                    originalQuery: trimmed,
                    topicLemmas: lemmas,
                    calcScore: calcScore,
                    explainScore: explainScore
                )
            }
            let promptText = "Уточните, пожалуйста, как лучше поступить по запросу «\(trimmed)»: **решить** (формула, расчёт и проверка) или **объяснить** (теория и формулировка простыми словами)?"
            return PromptRouteResult(
                category: .solveVsExplainChoice,
                systemPrompt: resolveSystemPrompt(category: .solveVsExplainChoice, custom: customSystemPrompt),
                userPrompt: trimmed,
                effectiveQuery: trimmed,
                immediateReplyText: promptText,
                scores: scores,
                offersDetailedBreakdown: false
            )
        }

        // 8. Выбор победившей категории
        let sorted = scores.sorted { $0.value > $1.value }
        let bestCategory = sorted.first?.key ?? .ambiguousClarify
        let bestScore = sorted.first?.value ?? 0.0

        let finalCategory: PromptCategory = bestScore < 0.16 ? .ambiguousClarify : bestCategory
        scores[finalCategory] = max(bestScore, 0.25)

        if consumePendingStates {
            lastActiveTopicQuery = trimmed
            lastActiveCategory = finalCategory
        }

        let sys = resolveSystemPrompt(category: finalCategory, custom: customSystemPrompt)
        let usr = buildUserPrompt(
            category: finalCategory,
            query: trimmed,
            context: supplementalContext,
            previousUserQuery: previousUserQuery,
            previousAssistantAnswer: previousAssistantAnswer
        )

        return PromptRouteResult(
            category: finalCategory,
            systemPrompt: sys,
            userPrompt: usr,
            effectiveQuery: trimmed,
            immediateReplyText: nil,
            scores: scores,
            offersDetailedBreakdown: finalCategory == .calculationCheck && shouldOfferDetailedBreakdown(for: trimmed)
        )
    }

    // MARK: - Вспомогательные проверки и скоринг

    private func shouldOfferDetailedBreakdown(for query: String) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if lower.hasSuffix("?") && lower.count < 42 && !hasExplicitCalculationCommand(lower) {
            return false
        }
        let hasMathSym = lower.contains("=") || lower.contains("+") || lower.contains("*") || lower.contains("/") || lower.contains("^")
        let calcActionTokens = [
            "реши", "рассчитай", "расчитай", "вычисли", "посчитай", "чему равно", "чему равна",
            "сколько будет", "какая будет", "сколько выдержит", "чему равен"
        ]
        return hasMathSym || calcActionTokens.contains { lower.contains($0) }
    }

    private func isEllipticalTopicContinuation(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        if isExplicitAffirmation(cleaned) || isStrictCasualGreeting(cleaned) {
            return false
        }
        let topicLemmas = extractTopicLemmas(from: cleaned)
        if !topicLemmas.isEmpty && cleaned.count > 26 {
            return false
        }
        let continuationPatterns = [
            "все полностью", "всё полностью", "полностью", "целиком", "весь закон",
            "от текста до контекста", "в тексте и формулой", "текстом и формулой",
            "и текстом и формулой", "с формулой", "словами и формулой",
            "объясни", "расскажи", "распиши", "поподробнее", "подробнее", "дальше"
        ]
        if continuationPatterns.contains(where: { cleaned == $0 || cleaned.contains($0) }) {
            return true
        }
        return topicLemmas.isEmpty && cleaned.split(separator: " ").count <= 4
    }

    private func parseSolveVsExplainChoice(
        lower: String,
        queryLemmas: Set<String>,
        choiceState: PendingModeChoiceState
    ) -> PromptCategory? {
        if !choiceState.topicLemmas.isEmpty && !queryLemmas.isEmpty && choiceState.topicLemmas.isDisjoint(with: queryLemmas) {
            let pureChoiceWords: Set<String> = ["решить", "посчитать", "расчет", "расчёт", "объяснить", "теория", "1", "2"]
            if queryLemmas.isDisjoint(with: pureChoiceWords) {
                return nil
            }
        }

        let solveTokens = ["реш", "посчита", "рассчита", "расчита", "вычисл", "1"]
        let explainTokens = ["объясн", "теория", "теорию", "смысл", "формулиров", "простыми словами", "преподавател", "обучен", "2"]

        let wantsSolve = solveTokens.contains { lower.contains($0) }
        let wantsExplain = explainTokens.contains { lower.contains($0) }

        if wantsSolve && !wantsExplain {
            return .calculationCheck
        }
        if wantsExplain && !wantsSolve {
            return .explanationConcept
        }
        return nil
    }

    private func hasExplicitCalculationCommand(_ lower: String) -> Bool {
        let cmds = ["реши ", "решить ", "рассчитай", "расчитай", "вычисли", "посчитай", "найди ", "сколько будет", "чему равен", "чему равна"]
        return cmds.contains { lower.hasPrefix($0) || lower.contains(" " + $0) }
    }

    private func hasExplicitExplanationCommand(_ lower: String) -> Bool {
        let cmds = ["объясни", "что такое", "кто такой", "кто такая", "в чем смысл", "в чём смысл", "формулиров", "как это работает", "простыми словами"]
        return cmds.contains { lower.contains($0) }
    }

    private func isExplicitAffirmation(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        let exact: Set<String> = [
            "да", "давай", "ага", "угу", "конечно", "разумеется", "хочу", "нужно", "надо",
            "сделай", "распиши", "разбери", "покажи", "да сделай", "давай подробно",
            "подробный разбор", "сделай подробный разбор", "распиши подробно", "разбери подробно",
            "yes", "yeah", "sure", "please"
        ]
        if exact.contains(cleaned) {
            return true
        }
        let prefixes = ["да,", "да ", "давай,", "давай ", "конечно,", "конечно ", "сделай ", "распиши ", "разбери "]
        return prefixes.contains { cleaned.hasPrefix($0) } && cleaned.count <= 48
    }

    private func isContinuationQuery(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        let markers = [
            "продолжай", "продолжи", "дальше", "далее", "не останавливайся",
            "раскрой подробнее", "подробнее", "весь закон целиком", "целиком",
            "continue", "go on", "more"
        ]
        return markers.contains {
            cleaned == $0
            || cleaned.hasPrefix($0 + " ")
            || cleaned.hasPrefix($0 + ",")
        }
    }

    private func isStrictCasualGreeting(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        let casualSet: Set<String> = [
            "привет", "приветик", "здравствуй", "здравствуйте", "доброе утро", "добрый день",
            "добрый вечер", "доброй ночи", "хай", "hi", "hello", "hey", "yo",
            "как дела", "как ты", "как сам", "что нового", "как настроение", "чем занят",
            "спасибо", "спс", "благодарю", "понял", "понятно", "ясно", "ок", "окей", "okay",
            "ладно", "хорошо", "супер", "круто", "нет", "не надо", "не нужно", "пока", "до связи",
            "отлично, помоги мне", "помоги мне"
        ]
        return casualSet.contains(cleaned)
    }

    private func scoreCategories(query: String, lower: String, useRag: Bool) -> [PromptCategory: Double] {
        var s: [PromptCategory: Double] = [:]
        for cat in PromptCategory.allCases {
            s[cat] = 0.05
        }

        let hasDigit = query.rangeOfCharacter(from: .decimalDigits) != nil
        let hasMathSym = query.contains("=") || query.contains("+") || query.contains("*") || query.contains("/") || query.contains("^") || query.contains("×") || query.contains("÷")

        let calcWords = ["реши", "рассчитай", "расчитай", "вычисли", "посчитай", "формул", "уравнен", "ток", "напряжен", "сопротивлен", "мощност", "сечен", "провод", "кабел", "мм²", "мм2", "ом", "вольт", "ампер", "ватт", "квт", "корень", "дроб", "процент"]
        for w in calcWords where lower.contains(w) {
            s[.calculationCheck, default: 0] += 0.22
        }
        if hasDigit && hasMathSym {
            s[.calculationCheck, default: 0] += 0.35
        } else if hasDigit {
            s[.calculationCheck, default: 0] += 0.14
        }

        let explainWords = ["объясн", "что такое", "кто такой", "кто такая", "в чем смысл", "в чём смысл", "формулиров", "как работает", "как устроен", "почему", "зачем", "простыми словами", "учебник", "определен"]
        for w in explainWords where lower.contains(w) {
            s[.explanationConcept, default: 0] += 0.24
        }
        if lower.contains("закон") && !hasDigit && !hasMathSym {
            s[.explanationConcept, default: 0] += 0.25
        }

        let codeGeneral = ["код", "swift", "python", "c++", "xcode", "функц", "класс", "метод", "скрипт", "компил", "```"]
        for w in codeGeneral where lower.contains(w) {
            s[.codeWrite, default: 0] += 0.22
        }
        let debugWords = ["ошибк", "баг", "краш", "упал", "не компилир", "не собирает", "exception", "error", "исправь"]
        for w in debugWords where lower.contains(w) {
            s[.codeDebug, default: 0] += 0.30
        }
        let refactorWords = ["рефактор", "оптимизир", "ускор", "ревью", "почисть код", "улучши код"]
        for w in refactorWords where lower.contains(w) {
            s[.codeReviewRefactor, default: 0] += 0.30
        }

        if useRag {
            s[.ragDocumentQA, default: 0] += 0.45
        }
        for w in ["документ", "файл", "пункт", "статья", "договор", "по тексту", "в отчете", "в отчёте"] where lower.contains(w) {
            s[.ragDocumentQA, default: 0] += 0.25
        }

        for w in ["сравни", "сравнить", "отличи", "разниц", "что лучше", "или ", "плюсы и минусы", "выбрать"] where lower.contains(w) {
            s[.comparisonTradeoffs, default: 0] += 0.25
        }

        for w in ["переведи", "перевод", "сократи", "перепиши", "отредактир", "исправь текст", "оформи"] where lower.contains(w) {
            s[.textRewriteEdit, default: 0] += 0.28
        }

        for w in ["план", "пошагов", "с чего начать", "этап", "чек-лист", "инструкц", "алгоритм"] where lower.contains(w) {
            s[.planningSteps, default: 0] += 0.24
        }

        for w in ["сегодня", "сейчас", "вчера", "курс ", "цена", "стоимость", "погода", "новости", "2026", "релиз", "версия"] where lower.contains(w) {
            s[.factWebFresh, default: 0] += 0.25
        }

        let qMarks = query.filter { $0 == "?" }.count
        let lines = query.filter { $0 == "\n" }.count
        if qMarks >= 2 || lines >= 2 || query.count >= 220 {
            s[.multiPartComplex, default: 0] += 0.32
        }

        for key in s.keys {
            s[key] = min(max(s[key] ?? 0.0, 0.0), 1.0)
        }
        return s
    }

    private func resolveSystemPrompt(category: PromptCategory, custom: String?) -> String {
        if let customTrimmed = custom?.trimmingCharacters(in: .whitespacesAndNewlines), !customTrimmed.isEmpty {
            return customTrimmed
        }
        return Self.systemPrompts[category] ?? Self.systemPrompts[.ambiguousClarify]!
    }

    private func buildUserPrompt(
        category: PromptCategory,
        query: String,
        context: String,
        previousUserQuery: String,
        previousAssistantAnswer: String
    ) -> String {
        let trimmedCtx = context.trimmingCharacters(in: .whitespacesAndNewlines)

        switch category {
        case .greetingCasual:
            return query

        case .calculationCheck:
            let lower = query.lowercased()
            let isShortCmd = query.count <= 24 && (lower.contains("реши") || lower.contains("рассчитай") || lower.contains("расчитай") || lower.contains("посчитай") || lower.contains("вычисли"))
            if isShortCmd && !previousUserQuery.isEmpty {
                return "Условие из диалога: \(previousUserQuery)\nКоманда: \(query)"
            }
            if !trimmedCtx.isEmpty {
                return "\(trimmedCtx)\n\nЗапрос: \(query)"
            }
            return query

        case .detailedBreakdownYes:
            if !trimmedCtx.isEmpty {
                return "\(trimmedCtx)\n\nЗапрос: \(query)"
            }
            return "Предыдущий ответ:\n\(previousAssistantAnswer)\n\nЗапрос: \(query)"

        case .continuation:
            let tail = String(previousAssistantAnswer.suffix(360)).trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty {
                return "Тема: \(previousUserQuery)\nКонец предыдущего ответа: «\(tail)»\nПродолжи без повтора: \(query)"
            }
            if !previousUserQuery.isEmpty {
                return "Тема: \(previousUserQuery)\nЗапрос: \(query)"
            }
            return query

        case .ragDocumentQA, .factWebFresh:
            if !trimmedCtx.isEmpty {
                return "Контекст:\n\(trimmedCtx)\n\nВопрос: \(query)"
            }
            return query

        case .codeWrite, .codeDebug, .codeReviewRefactor, .explanationConcept, .textRewriteEdit, .planningSteps, .comparisonTradeoffs, .multiPartComplex, .ambiguousClarify, .solveVsExplainChoice:
            if !trimmedCtx.isEmpty {
                return "\(trimmedCtx)\n\nЗапрос: \(query)"
            }
            return query
        }
    }
}
