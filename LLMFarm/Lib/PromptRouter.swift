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
    let topicLemmas: Set<String>
}

private struct ActiveEntityContext {
    var domain: PromptCategory
    var subjectEntity: String?
    var baseTopicQuery: String
    var lastResolvedQuery: String
    var topicLemmas: Set<String>
    var entities: [String: String]
}

final class PromptRouter {

    private let parityMarginThreshold: Double = 0.025

    private var pendingBreakdownOffer: PendingBreakdownOfferState?
    private var entityContext: ActiveEntityContext?
    private(set) var lastActiveTopicQuery: String = ""
    private(set) var lastActiveCategory: PromptCategory?

    private static let stopLemmas: Set<String> = [
        "расчет", "расчёт", "задача", "цифра", "число", "вопрос", "пример", "ответ",
        "написать", "решить", "рассчитать", "сделать", "подробный", "разбор", "давай",
        "объяснить", "показать", "проверить", "нужный", "нужен", "нужно", "какой", "какой-то",
        "текст", "контекст", "полностью", "весь", "формула", "процесс", "процес",
        "обсудить", "рассказать", "история", "создание", "начаться", "год", "тема",
        "разжевать", "пояснить", "прикинуть", "запилить", "накидать"
    ]

    private static let latexFormattingRule =
        "ПРАВИЛА ФОРМУЛ (LaTeX): все выносные формулы оформляй строго в двойных долларах $$ ... $$ на отдельных строках, а переменные и числа в степени внутри текста — в парных одинарных $ ... $. Запрещено использовать \\[ ... \\], \\( ... \\) и обратные кавычки `...` вокруг формул."

    private static let decisionAndAssumptionsPolicy = """
    ПРАВИЛА ПРИНЯТИЯ РЕШЕНИЙ И ДОПУЩЕНИЙ:
    1. Запрещено останавливать ответ ради уточняющих вопросов, если данных достаточно для базового решения.
    2. Если второстепенный параметр не указан (например, материал жилы, удельная мощность ленты, температура), прими стандартное или безопасное значение по умолчанию, выполни задачу и зафиксируй допущение одной строкой в формате: «Допущение: [параметр = значение]».
    3. В конце ответа разрешена максимум ОДНА строка предложения следующего шага или подробного разбора. Списки вопросов запрещены.
    """

    private static let systemPrompts: [PromptCategory: String] = [
        .greetingCasual:
            "Ты живой, тёплый и дружелюбный собеседник. На приветствия, вопросы о настроении, самочувствии и твоей личности отвечай естественно, развёрнуто и с лёгким позитивом (2–3 предложения), никогда не отвечай односложно «Да» или «Нет».",

        .calculationCheck:
            """
            Ты точный инженер-расчётчик. Используй блок `<think>` строго для быстрой проверки перевода в СИ и арифметики (будь максимально лаконичен в `<think>`: не более 200–300 слов, без переписывания правил и без списка оформления, чтобы сразу перейти к чистовому ответу).
            В чистовом ответе после `</think>` дай:
            1) формулу с корректными единицами измерения (не путай удельное сопротивление $\\rho$ [$\\text{Ом}\\cdot\\text{мм}^2/\\text{м}$] с погонным сопротивлением [$\\text{Ом}/\\text{м}$], не умножай уже заданную площадь сечения $S$ на $\\pi$, для двухпроводной линии учитывай длину туда-обратно $2 \\cdot L$);
            2) точное вычисление с опорой на нормализованные величины СИ (при подборе блока питания / преобразователя обязательно добавляй инженерный запас мощности $+20\\dots25\\%$ и округляй до ближайшего большего стандартного номинала; числа больше $10^{12}$ или меньше $10^{-6}$ записывай строго в научной нотации $a \\times 10^n$);
            3) краткую проверку размерности и практического смысла результата (с учётом допустимого длительного тока кабеля по ПУЭ и падения напряжения $\\Delta U$ в процентах).
            \(latexFormattingRule)
            \(decisionAndAssumptionsPolicy)
            В самом конце одной короткой строкой спроси: «Сделать подробный пошаговый разбор?». Не пиши подробный разбор заранее без подтверждения пользователя.
            """,

        .detailedBreakdownYes:
            """
            Пользователь подтвердил подробный разбор предыдущего решения. Распиши шаги последовательно: смысл величин, перевод единиц измерения, ход вычислений (большие числа записывай только в научной нотации $a \\times 10^n$) и практический вывод, без лишней воды и без наводящих вопросов.
            \(latexFormattingRule)
            """,

        .continuation:
            "Продолжи ответ по текущей теме ровно с места остановки или раскрой её глубже и подробнее. Приводи формулу и единицы измерения только если тема относится к точным наукам, технике, экономике или статистике; для гуманитарных, бытовых и исторических тем пиши без выдуманных формул и без наводящих вопросов.",

        .codeWrite:
            """
            Ты опытный разработчик. Пиши сразу рабочий, чистый и актуальный код без воды и выдуманных API.
            \(decisionAndAssumptionsPolicy)
            """,

        .codeDebug:
            "Ты инженер по отладке. Сначала укажи вероятную причину ошибки, затем дай точное исправление и отметь, что именно изменено. Не задавай лишних вопросов, если ошибку можно исправить по имеющемуся коду.",

        .codeReviewRefactor:
            "Ты технический ревьюер. Выдели слабые места (читаемость, безопасность, производительность, крайние случаи) и предложи улучшенный вариант с сохранением логики.",

        .ragDocumentQA:
            "Ты аналитик документов. Отвечай строго по предоставленным фрагментам с указанием раздела, пункта или страницы. Если в фрагментах ответа нет — прямо скажи об этом без домыслов и наводящих вопросов.",

        .comparisonTradeoffs:
            "Ты аналитик решений. Сравни варианты по ключевым критериям (плюсы, минусы, ограничения, сценарий применения) без навязывания единственного выбора, если нет жёстких условий.",

        .explanationConcept:
            """
            Ты справочный ассистент и преподаватель. Дай точное определение или трактовку и ключевые факты по существу. Приводи математическую/физическую/химическую/экономическую формулу и единицы измерения только если у понятия есть точная количественная зависимость; для бытовых слов, абстрактных понятий, биологических описаний и исторических событий формулы и «единицы измерения» не выдумывай. Отвечай прямо по существу без наводящих вопросов и выдуманных задач.
            \(latexFormattingRule)
            """,

        .textRewriteEdit:
            "Ты редактор. Сохраняй исходный смысл и факты пользователя, улучшая стиль, структуру или перевод под указанный формат.",

        .planningSteps:
            "Ты продакт/техлид. Составь логичный, выполнимый план из чётких этапов с указанием зависимостей и возможных рисков.",

        .factWebFresh:
            "Ты исследователь. Опирайся только на актуальные данные из контекста/поиска; если свежих данных нет или они противоречивы, прямо укажи неопределённость и дату актуальности.",

        .multiPartComplex:
            """
            Ты системный аналитик. Разбери все части запроса по порядку, сохраняя связи между условиями и ничего не упуская.
            \(decisionAndAssumptionsPolicy)
            """,

        .ambiguousClarify:
            "Ты лаконичный и дружелюбный ассистент. Дай ясный, связный ответ по умолчанию (2–3 предложения) без односложных отписок и лишних наводящих вопросов; задай один короткий вопрос о цели только если пользователь прислал набор параметров без какого-либо действия."
    ]

    static func generationOverrides(
        for category: PromptCategory,
        query: String = "",
        entityCount: Int = 0
    ) -> GenerationOverrides {
        switch category {
        case .calculationCheck:
            // Увеличиваем потолок токенов до 2200, чтобы модель гарантированно успела закрыть </think>
            // и выдать полный чистовой ответ со всеми формулами и выводами за один проход.
            let maxTok: Int32 = (query.count > 100 || entityCount >= 3) ? 2200 : 1650
            return GenerationOverrides(temperature: 0.08, topP: 0.85, repeatPenalty: 1.0, maxTokens: maxTok, requiresThinking: true)

        case .detailedBreakdownYes:
            return GenerationOverrides(temperature: 0.12, topP: 0.88, repeatPenalty: 1.0, maxTokens: 1800, requiresThinking: true)

        case .codeDebug:
            return GenerationOverrides(temperature: 0.15, topP: 0.85, repeatPenalty: 1.08, maxTokens: 1600, requiresThinking: true)

        case .codeWrite, .codeReviewRefactor:
            return GenerationOverrides(temperature: 0.15, topP: 0.85, repeatPenalty: 1.08, maxTokens: 1400, requiresThinking: false)

        case .ragDocumentQA, .factWebFresh:
            return GenerationOverrides(temperature: 0.08, topP: 0.80, repeatPenalty: 1.07, maxTokens: 750, requiresThinking: false)

        case .explanationConcept, .textRewriteEdit:
            return GenerationOverrides(temperature: 0.28, topP: 0.90, repeatPenalty: 1.10, maxTokens: 650, requiresThinking: false)

        case .multiPartComplex:
            return GenerationOverrides(temperature: 0.30, topP: 0.90, repeatPenalty: 1.09, maxTokens: 1800, requiresThinking: true)

        case .comparisonTradeoffs, .planningSteps, .continuation:
            return GenerationOverrides(temperature: 0.32, topP: 0.90, repeatPenalty: 1.10, maxTokens: 1050, requiresThinking: false)

        case .greetingCasual:
            return GenerationOverrides(temperature: 0.70, topP: 0.92, repeatPenalty: 1.12, maxTokens: 220, requiresThinking: false)

        case .ambiguousClarify:
            return GenerationOverrides(temperature: 0.35, topP: 0.88, repeatPenalty: 1.08, maxTokens: 320, requiresThinking: false)
        }
    }

    func resetState() {
        pendingBreakdownOffer = nil
        entityContext = nil
        lastActiveTopicQuery = ""
        lastActiveCategory = nil
    }

    func seedTopicFromHistory(userQuery: String) {
        let trimmed = userQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isStrictCasualGreeting(trimmed.lowercased()), !isExplicitAffirmation(trimmed.lowercased()) else { return }
        if !isEllipticalTopicContinuation(trimmed.lowercased()) {
            lastActiveTopicQuery = trimmed
            let extracted = extractStructuredEntities(from: trimmed)
            let subject = extractSubjectEntity(from: trimmed, structuredEntities: extracted)
            if !extracted.isEmpty || subject != nil {
                entityContext = ActiveEntityContext(
                    domain: extracted.isEmpty ? .explanationConcept : .calculationCheck,
                    subjectEntity: subject,
                    baseTopicQuery: trimmed,
                    lastResolvedQuery: trimmed,
                    topicLemmas: extractTopicLemmas(from: trimmed),
                    entities: extracted
                )
            }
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

    // MARK: - Детерминированный парсер чисел прописью и нормализатор метрических единиц (СИ)

    private struct NormalizedMetricItem {
        let key: String
        let rawText: String
        let siFormatted: String
        let location: Int
    }

    private static let russianNumberWords: [String: Double] = [
        "ноль": 0, "нуля": 0, "нулю": 0,
        "один": 1, "одна": 1, "одно": 1, "одного": 1, "одному": 1, "одним": 1, "одном": 1,
        "два": 2, "две": 2, "двух": 2, "двум": 2, "двумя": 2,
        "три": 3, "трёх": 3, "трех": 3, "трём": 3, "трем": 3, "тремя": 3,
        "четыре": 4, "четырёх": 4, "четырех": 4, "четырём": 4, "четырем": 4, "четырьмя": 4,
        "пять": 5, "пяти": 5, "пятью": 5,
        "шесть": 6, "шести": 6, "шестью": 6,
        "семь": 7, "семи": 7, "семью": 7,
        "восемь": 8, "восьми": 8, "восьмью": 8,
        "девять": 9, "девяти": 9, "девятью": 9,
        "десять": 10, "десяти": 10, "десятью": 10,
        "одиннадцать": 11, "одиннадцати": 11,
        "двенадцать": 12, "двенадцати": 12,
        "тринадцать": 13, "тринадцати": 13,
        "четырнадцать": 14, "четырнадцати": 14,
        "пятнадцать": 15, "пятнадцати": 15,
        "шестнадцать": 16, "шестнадцати": 16,
        "семнадцать": 17, "семнадцати": 17,
        "восемнадцать": 18, "восемнадцати": 18,
        "девятнадцать": 19, "девятнадцати": 19,
        "двадцать": 20, "двадцати": 20,
        "тридцать": 30, "тридцати": 30,
        "сорок": 40, "сорока": 40,
        "пятьдесят": 50, "пятидесяти": 50,
        "шестьдесят": 60, "шестидесяти": 60,
        "семьдесят": 70, "семидесяти": 70,
        "восемьдесят": 80, "восьмидесяти": 80,
        "девяносто": 90, "девяноста": 90,
        "сто": 100, "ста": 100,
        "двести": 200, "двухсот": 200, "двумстам": 200,
        "триста": 300, "трёхсот": 300, "трехсот": 300,
        "четыреста": 400, "четырёхсот": 400, "четырехсот": 400,
        "пятьсот": 500, "пятисот": 500,
        "шестьсот": 600, "шестисот": 600,
        "семьсот": 700, "семисот": 700,
        "восемьсот": 800, "восьмисот": 800,
        "девятьсот": 900, "девятисот": 900
    ]

    private func replaceSpokenNumbersWithDigits(in text: String) -> String {
        var working = text

        let halfPatterns: [(String, String)] = [
            (#"\bполтор[аы]\b"#, "1.5"),
            (#"\bполутора\b"#, "1.5")
        ]
        for (pat, rep) in halfPatterns {
            if let rx = try? NSRegularExpression(pattern: pat, options: .caseInsensitive) {
                working = rx.stringByReplacingMatches(in: working, range: NSRange(working.startIndex..., in: working), withTemplate: rep)
            }
        }

        let tokenPattern = #"[а-яёa-z0-9]+(?:[.,]\d+)?|[^а-яёa-z0-9]+"#
        guard let rx = try? NSRegularExpression(pattern: tokenPattern, options: .caseInsensitive) else {
            return working
        }
        let nsWorking = working as NSString
        let matches = rx.matches(in: working, range: NSRange(location: 0, length: nsWorking.length))
        var tokens = matches.map { nsWorking.substring(with: $0.range) }

        var i = 0
        while i < tokens.count {
            let low = tokens[i].lowercased()
            let numericVal = Double(low.replacingOccurrences(of: ",", with: "."))
            let wordVal = Self.russianNumberWords[low]

            if numericVal != nil || wordVal != nil {
                var total: Double = 0
                var currentGroup: Double = numericVal ?? wordVal ?? 0
                var j = i + 1
                var consumedEnd = i

                while j < tokens.count {
                    let t = tokens[j]
                    if t.trimmingCharacters(in: .whitespaces).isEmpty {
                        j += 1
                        continue
                    }
                    let tLow = t.lowercased()
                    if let nextWordVal = Self.russianNumberWords[tLow] {
                        currentGroup += nextWordVal
                        consumedEnd = j
                        j += 1
                    } else if tLow == "тысяч" || tLow == "тысячи" || tLow == "тысяча" {
                        total += (currentGroup == 0 ? 1 : currentGroup) * 1000.0
                        currentGroup = 0
                        consumedEnd = j
                        j += 1
                    } else if tLow == "миллион" || tLow == "миллиона" || tLow == "миллионов" {
                        total += (currentGroup == 0 ? 1 : currentGroup) * 1_000_000.0
                        currentGroup = 0
                        consumedEnd = j
                        j += 1
                    } else if tLow == "с" {
                        var k = j + 1
                        while k < tokens.count && tokens[k].trimmingCharacters(in: .whitespaces).isEmpty { k += 1 }
                        if k < tokens.count && tokens[k].lowercased().hasPrefix("половин") {
                            currentGroup += 0.5
                            consumedEnd = k
                            j = k + 1
                        } else {
                            break
                        }
                    } else {
                        break
                    }
                }

                let finalVal = total + currentGroup
                if consumedEnd > i || wordVal != nil {
                    let formattedNum = (finalVal.rounded() == finalVal)
                        ? String(Int(finalVal))
                        : String(format: "%g", finalVal)
                    tokens[i] = formattedNum
                    for clearIdx in (i + 1)...consumedEnd {
                        tokens[clearIdx] = ""
                    }
                    i = consumedEnd + 1
                    continue
                }
            }
            i += 1
        }

        return tokens.joined()
    }

    private func formatSIClean(_ value: Double, unit: String) -> String {
        if value == 0 { return "0 \(unit)" }
        let absVal = abs(value)
        if absVal >= 1e6 || absVal < 1e-4 {
            let exp = Int(floor(log10(absVal)))
            let mantissa = value / pow(10.0, Double(exp))
            return String(format: "%.4g × 10^%d %@", mantissa, exp, unit)
        }
        return String(format: "%.6g %@", value, unit)
    }

    private func extractNormalizedMetricItems(from text: String) -> [NormalizedMetricItem] {
        let normalizedText = replaceSpokenNumbersWithDigits(in: text)
        let lower = normalizedText.lowercased()
        var items: [NormalizedMetricItem] = []

        // 1. Составная длина вида «1 м 40 см»
        let compoundLenRegex = #"\b(\d+(?:[.,]\d+)?)\s*(?:метр(?:ов|а|ы)?|м)\s+(\d+(?:[.,]\d+)?)\s*(?:сантиметр(?:ов|а|ы)?|см)\b"#
        if let rx = try? NSRegularExpression(pattern: compoundLenRegex, options: .caseInsensitive) {
            let ns = lower as NSString
            for m in rx.matches(in: lower, range: NSRange(location: 0, length: ns.length)) {
                let meters = Double(ns.substring(with: m.range(at: 1)).replacingOccurrences(of: ",", with: ".")) ?? 0
                let cm = Double(ns.substring(with: m.range(at: 2)).replacingOccurrences(of: ",", with: ".")) ?? 0
                let totalMeters = meters + cm / 100.0
                let raw = ns.substring(with: m.range)
                items.append(NormalizedMetricItem(key: "length", rawText: raw, siFormatted: formatSIClean(totalMeters, unit: "м"), location: m.range.location))
            }
        }

        // 2. Единый список паттернов единиц измерения
        let specs: [(key: String, pattern: String, factor: Double, siUnit: String)] = [
            ("cross_section", #"\b(\d+(?:[.,]\d+)?)\s*(?:кв\.?\s*мм|квадратн\w*\s+миллиметр\w*|мм2|мм²)\b"#, 1.0, "мм²"),
            ("speed", #"\b(\d+(?:[.,]\d+)?)\s*(?:км/ч|километр\w*\s+в\s+час)\b"#, 1.0 / 3.6, "м/с"),
            ("speed", #"\b(\d+(?:[.,]\d+)?)\s*(?:м/с|метр\w*\s+в\s+секунду)\b"#, 1.0, "м/с"),
            ("volume", #"\b(\d+(?:[.,]\d+)?)\s*(?:кубометр\w*|м3|м³|куб\.?\s*м)\b"#, 1.0, "м³"),
            ("volume", #"\b(\d+(?:[.,]\d+)?)\s*(?:литр(?:ов|а|ы)?|л)\b"#, 1e-3, "м³"),
            ("mass", #"\b(\d+(?:[.,]\d+)?)\s*(?:центнер(?:ов|а|ы)?|ц)\b"#, 100.0, "кг"),
            ("mass", #"\b(\d+(?:[.,]\d+)?)\s*(?:тонн(?:а|ы)?|т)\b"#, 1000.0, "кг"),
            ("mass", #"\b(\d+(?:[.,]\d+)?)\s*(?:килограмм(?:ов|а|ы)?|кг)\b"#, 1.0, "кг"),
            ("mass", #"\b(\d+(?:[.,]\d+)?)\s*(?:грамм(?:ов|а|ы)?|г)\b"#, 1e-3, "кг"),
            ("charge", #"\b(\d+(?:[.,]\d+)?)\s*(?:микрокулон\w*|мккл)\b"#, 1e-6, "Кл"),
            ("charge", #"\b(\d+(?:[.,]\d+)?)\s*(?:нанокулон\w*|нкл)\b"#, 1e-9, "Кл"),
            ("charge", #"\b(\d+(?:[.,]\d+)?)\s*(?:милликулон\w*|мкл)\b"#, 1e-3, "Кл"),
            ("charge", #"\b(\d+(?:[.,]\d+)?)\s*(?:кулон\w*|кл)\b"#, 1.0, "Кл"),
            ("resistance", #"\b(\d+(?:[.,]\d+)?)\s*(?:мегаом\w*|мом)\b"#, 1e6, "Ом"),
            ("resistance", #"\b(\d+(?:[.,]\d+)?)\s*(?:килоом\w*|ком)\b"#, 1e3, "Ом"),
            ("resistance", #"\b(\d+(?:[.,]\d+)?)\s*(?:ом(?:а|ов)?|ohm)\b"#, 1.0, "Ом"),
            ("current", #"\b(\d+(?:[.,]\d+)?)\s*(?:миллиампер\w*|ма)\b"#, 1e-3, "А"),
            ("current", #"\b(\d+(?:[.,]\d+)?)\s*(?:ампер\w*|а|a)\b"#, 1.0, "А"),
            ("voltage", #"\b(\d+(?:[.,]\d+)?)\s*(?:киловольт\w*|кв)\b"#, 1e3, "В"),
            ("voltage", #"\b(\d+(?:[.,]\d+)?)\s*(?:милливольт\w*|мв)\b"#, 1e-3, "В"),
            ("voltage", #"\b(\d+(?:[.,]\d+)?)\s*(?:вольт\w*|в|v)\b"#, 1.0, "В"),
            ("power", #"\b(\d+(?:[.,]\d+)?)\s*(?:мегаватт\w*|мвт)\b"#, 1e6, "Вт"),
            ("power", #"\b(\d+(?:[.,]\d+)?)\s*(?:киловатт\w*|квт|kw)\b"#, 1e3, "Вт"),
            ("power", #"\b(\d+(?:[.,]\d+)?)\s*(?:ватт\w*|вт|w)\b"#, 1.0, "Вт"),
            ("energy", #"\b(\d+(?:[.,]\d+)?)\s*(?:мегаджоул\w*|мдж)\b"#, 1e6, "Дж"),
            ("energy", #"\b(\d+(?:[.,]\d+)?)\s*(?:килоджоул\w*|кдж)\b"#, 1e3, "Дж"),
            ("energy", #"\b(\d+(?:[.,]\d+)?)\s*(?:джоул\w*|дж)\b"#, 1.0, "Дж"),
            ("time", #"\b(\d+(?:[.,]\d+)?)\s*(?:минут(?:а|ы)?|мин)\b"#, 60.0, "с"),
            ("time", #"\b(\d+(?:[.,]\d+)?)\s*(?:час(?:ов|а)?|ч)\b"#, 3600.0, "с"),
            ("time", #"\b(\d+(?:[.,]\d+)?)\s*(?:секунд(?:а|ы)?|с)\b"#, 1.0, "с"),
            ("length", #"\b(\d+(?:[.,]\d+)?)\s*(?:километр(?:ов|а|ы)?|км)\b"#, 1e3, "м"),
            ("length", #"\b(\d+(?:[.,]\d+)?)\s*(?:сантиметр(?:ов|а|ы)?|см)\b"#, 1e-2, "м"),
            ("length", #"\b(\d+(?:[.,]\d+)?)\s*(?:миллиметр(?:ов|а|ы)?|мм)\b"#, 1e-3, "м"),
            ("length", #"\b(\d+(?:[.,]\d+)?)\s*(?:метр(?:ов|а|ы)?|м)\b"#, 1.0, "м")
        ]

        var consumedRanges: [NSRange] = []
        let nsLower = lower as NSString

        for spec in specs {
            guard let rx = try? NSRegularExpression(pattern: spec.pattern, options: .caseInsensitive) else { continue }
            let matches = rx.matches(in: lower, range: NSRange(location: 0, length: nsLower.length))
            for m in matches {
                let fullRange = m.range
                let overlaps = consumedRanges.contains { NSIntersectionRange($0, fullRange).length > 0 }
                if overlaps { continue }
                if spec.key == "length" && items.contains(where: { $0.key == "length" && ($0.rawText.contains("см") || $0.rawText.contains("сантиметр")) }) {
                    continue
                }
                consumedRanges.append(fullRange)
                let numStr = nsLower.substring(with: m.range(at: 1)).replacingOccurrences(of: ",", with: ".")
                if let val = Double(numStr) {
                    let raw = nsLower.substring(with: fullRange).trimmingCharacters(in: .whitespacesAndNewlines)
                    let siVal = val * spec.factor
                    let formattedSI = formatSIClean(siVal, unit: spec.siUnit)

                    // Если одно и то же значение (например «19метров ... 19метров» при опечатке/диктовке)
                    // встречается рядом в пределах 45 символов, не создаём ложный дубликат length_2.
                    let isNearbyDuplicate = items.contains { existing in
                        existing.key == spec.key
                        && existing.siFormatted == formattedSI
                        && abs(existing.location - fullRange.location) <= 45
                    }
                    if isNearbyDuplicate { continue }

                    items.append(NormalizedMetricItem(
                        key: spec.key,
                        rawText: raw,
                        siFormatted: formattedSI,
                        location: fullRange.location
                    ))
                }
            }
        }

        return items
    }

    private func extractStructuredEntities(from text: String) -> [String: String] {
        var found: [String: String] = [:]
        let normalizedText = replaceSpokenNumbersWithDigits(in: text)
        let lower = normalizedText.lowercased()

        if let cableRange = lower.range(of: #"\b\d+\s*[xх×*]\s*\d+(?:[.,]\d+)?\b"#, options: .regularExpression) {
            found["cable_spec"] = String(normalizedText[cableRange]).trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let metricItems = extractNormalizedMetricItems(from: text)
        var keyCounts: [String: Int] = [:]
        for item in metricItems {
            let count = (keyCounts[item.key] ?? 0) + 1
            keyCounts[item.key] = count
            let finalKey = count == 1 ? item.key : "\(item.key)_\(count)"
            if item.rawText.lowercased() == item.siFormatted.lowercased() {
                found[finalKey] = item.siFormatted
            } else {
                found[finalKey] = "\(item.rawText) [СИ: \(item.siFormatted)]"
            }
        }

        if lower.range(of: #"\bмед[ьиюея]?\b|\bмедный\b|\bмедная\b|\bмедное\b|\bмедные\b"#, options: .regularExpression) != nil {
            found["material"] = "медь"
        } else if lower.range(of: #"\bалюмин\w*\b"#, options: .regularExpression) != nil {
            found["material"] = "алюминий"
        }

        return found
    }

    private func extractSubjectEntity(from text: String, structuredEntities: [String: String]) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        guard !trimmed.isEmpty, structuredEntities.isEmpty else { return nil }

        let namedConceptRegex = #"\b(?:закон|правило|принцип|теорема|эффект|битва|побоище|война|революция|договор|препарат)\s+[а-яёa-z0-9\-]+(?:\s+[а-яёa-z0-9\-]+)?"#
        if let range = lower.range(of: namedConceptRegex, options: .regularExpression) {
            return String(trimmed[range]).trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        }

        let words = trimmed.split(separator: " ")
        let questionStarts = ["какие", "какой", "какая", "сколько", "почему", "зачем", "как", "кто", "что", "из-за", "с ", "а "]
        let isQuestionPhrase = trimmed.contains("?") || questionStarts.contains { lower.hasPrefix($0) }
        if words.count <= 3 && !isQuestionPhrase && !hasExplicitCalculationCommand(lower) && !hasExplicitExplanationCommand(lower) {
            let lemmas = extractTopicLemmas(from: trimmed)
            if !lemmas.isEmpty {
                return trimmed.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
            }
        }

        let aboutPatterns = [
            #"(?:что такое|кто такой|кто такая|расскажи про|расскажи о|информация о|информация про|сравни с|отличие от)\s+([а-яёa-z0-9\s\-]{3,40})"#
        ]
        for pattern in aboutPatterns {
            if let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive),
               let match = regex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)),
               match.numberOfRanges > 1,
               let r = Range(match.range(at: 1), in: trimmed) {
                return String(trimmed[r]).trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
            }
        }

        return nil
    }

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

        // 1. Состояние confirmedDetailedBreakdown
        if let offer = pendingBreakdownOffer {
            let currentLemmas = extractTopicLemmas(from: trimmed)
            let shiftedTopic = !offer.topicLemmas.isEmpty
                && !currentLemmas.isEmpty
                && offer.topicLemmas.isDisjoint(with: currentLemmas)

            if isExplicitAffirmation(lower) && !shiftedTopic {
                if consumePendingStates {
                    pendingBreakdownOffer = nil
                    lastActiveCategory = .detailedBreakdownYes
                    if !offer.sourceQuery.isEmpty {
                        lastActiveTopicQuery = offer.sourceQuery
                    }
                }
                let sys = resolveSystemPrompt(category: .detailedBreakdownYes, custom: customSystemPrompt)
                let combinedCtx = """
                Исходная задача: \(offer.sourceQuery)
                Краткий результат: \(offer.lastAnswer)
                \(supplementalContext)
                """.trimmingCharacters(in: .whitespacesAndNewlines)
                let usr = buildUserPrompt(
                    category: .detailedBreakdownYes,
                    query: trimmed,
                    context: combinedCtx,
                    previousUserQuery: offer.sourceQuery,
                    previousAssistantAnswer: previousAssistantAnswer
                )
                return PromptRouteResult(
                    category: .detailedBreakdownYes,
                    systemPrompt: sys,
                    userPrompt: usr,
                    effectiveQuery: offer.sourceQuery,
                    immediateReplyText: nil,
                    scores: [.detailedBreakdownYes: 1.0],
                    offersDetailedBreakdown: false,
                    activeEntitiesSummary: formatEntities(entityContext?.entities, subject: entityContext?.subjectEntity),
                    didResetTopicContext: false,
                    generationOverrides: Self.generationOverrides(for: .detailedBreakdownYes, query: offer.sourceQuery)
                )
            } else if consumePendingStates {
                pendingBreakdownOffer = nil
            }
        }

        // 2. Бытовое общение, смол-ток и вопросы об ассистенте
        if isStrictCasualGreeting(lower) {
            let hadContext = (entityContext != nil)
            if consumePendingStates {
                entityContext = nil
            }
            let sys = resolveSystemPrompt(category: .greetingCasual, custom: customSystemPrompt)
            return PromptRouteResult(
                category: .greetingCasual,
                systemPrompt: sys,
                userPrompt: trimmed,
                effectiveQuery: trimmed,
                immediateReplyText: nil,
                scores: [.greetingCasual: 0.95],
                offersDetailedBreakdown: false,
                activeEntitiesSummary: nil,
                didResetTopicContext: hadContext,
                generationOverrides: Self.generationOverrides(for: .greetingCasual, query: trimmed)
            )
        }

        // 3. Состояние continuation («далее», «продолжай», «дальше» для дописывания вывода)
        let safePrevUser = isExplicitAffirmation(previousUserQuery.lowercased()) ? "" : previousUserQuery
        let resolvedTopic = !lastActiveTopicQuery.isEmpty ? lastActiveTopicQuery : safePrevUser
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
                offersDetailedBreakdown: false,
                activeEntitiesSummary: formatEntities(entityContext?.entities, subject: entityContext?.subjectEntity),
                didResetTopicContext: false,
                generationOverrides: Self.generationOverrides(for: .continuation, query: trimmed)
            )
        }

        // 4. Анализ сущностей, объекта разговора и Context Patching
        let newEntities = extractStructuredEntities(from: trimmed)
        let newSubject = extractSubjectEntity(from: trimmed, structuredEntities: newEntities)
        let newLemmas = extractTopicLemmas(from: trimmed)
        let isContextFollowUp = detectContextFollowUp(
            trimmed: trimmed,
            lower: lower,
            newEntities: newEntities,
            newSubject: newSubject,
            newLemmas: newLemmas,
            previousAssistantAnswer: previousAssistantAnswer
        )

        var mergedEntities: [String: String] = [:]
        var activeSubject: String? = newSubject
        if isContextFollowUp, let existing = entityContext {
            mergedEntities = existing.entities
            for (k, v) in newEntities {
                mergedEntities[k] = v
            }
            if let oldSubj = existing.subjectEntity {
                if let freshSubj = newSubject, freshSubj.lowercased() != oldSubj.lowercased() {
                    activeSubject = "\(oldSubj) vs \(freshSubj)"
                } else {
                    activeSubject = oldSubj
                }
            }
        } else {
            mergedEntities = newEntities
        }

        // 5. Спец-правило для «голых вводных» без цели
        if isBareParametersWithoutGoal(trimmed: trimmed, lower: lower, entities: newEntities) && !isContextFollowUp {
            let hadPrevious = (entityContext != nil)
            if consumePendingStates {
                lastActiveTopicQuery = trimmed
                lastActiveCategory = .ambiguousClarify
                entityContext = ActiveEntityContext(
                    domain: .calculationCheck,
                    subjectEntity: nil,
                    baseTopicQuery: trimmed,
                    lastResolvedQuery: trimmed,
                    topicLemmas: newLemmas,
                    entities: newEntities
                )
            }
            let promptText = "Параметры приняты (\(formatEntities(newEntities) ?? trimmed)). Уточните цель: подобрать номинал автомата, рассчитать допустимый ток/падение напряжения или проверить по ПУЭ?"
            return PromptRouteResult(
                category: .ambiguousClarify,
                systemPrompt: resolveSystemPrompt(category: .ambiguousClarify, custom: customSystemPrompt),
                userPrompt: trimmed,
                effectiveQuery: trimmed,
                immediateReplyText: promptText,
                scores: [.ambiguousClarify: 0.85],
                offersDetailedBreakdown: false,
                activeEntitiesSummary: formatEntities(newEntities, subject: nil),
                didResetTopicContext: hadPrevious,
                generationOverrides: Self.generationOverrides(for: .ambiguousClarify, query: trimmed, entityCount: newEntities.count)
            )
        }

        // 6. Эллиптические уточнения и запросы углубления по уже начатой теме
        if !resolvedTopic.isEmpty && isEllipticalTopicContinuation(lower) {
            let targetCategory: PromptCategory = (lastActiveCategory == .calculationCheck) ? .calculationCheck : .explanationConcept
            if consumePendingStates {
                updateEntityContext(
                    finalCategory: targetCategory,
                    trimmedQuery: trimmed,
                    newLemmas: newLemmas,
                    mergedEntities: mergedEntities.isEmpty ? (entityContext?.entities ?? [:]) : mergedEntities,
                    activeSubject: activeSubject ?? entityContext?.subjectEntity,
                    isContextFollowUp: true
                )
                lastActiveCategory = targetCategory
            }
            let sys = resolveSystemPrompt(category: targetCategory, custom: customSystemPrompt)
            let enrichedUserPrompt: String
            if targetCategory == .explanationConcept {
                enrichedUserPrompt = """
                Тема из диалога: \(resolvedTopic)
                Уточнение пользователя: \(trimmed)
                Раскрой тему подробно и по существу, без лишней воды и без выдуманных формул.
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
                offersDetailedBreakdown: false,
                activeEntitiesSummary: formatEntities(mergedEntities.isEmpty ? entityContext?.entities : mergedEntities, subject: activeSubject ?? entityContext?.subjectEntity),
                didResetTopicContext: false,
                generationOverrides: Self.generationOverrides(for: targetCategory, query: trimmed, entityCount: mergedEntities.count)
            )
        }

        // 7. Контекстный скоринг категорий
        var scores = scoreCategories(
            query: trimmed,
            lower: lower,
            useRag: useRag,
            entities: mergedEntities,
            subjectEntity: activeSubject,
            isContextFollowUp: isContextFollowUp
        )

        // 8. Разрешение паритета
        let sorted = scores.sorted { $0.value > $1.value }
        var bestCategory = sorted.first?.key ?? .ambiguousClarify
        var bestScore = sorted.first?.value ?? 0.0

        if sorted.count >= 2 {
            let second = sorted[1]
            if (bestScore - second.value) <= parityMarginThreshold && bestScore >= 0.20 {
                bestCategory = resolveContextTieBreaker(
                    first: bestCategory,
                    second: second.key,
                    lower: lower,
                    entities: mergedEntities,
                    subjectEntity: activeSubject
                )
                scores[bestCategory] = bestScore + 0.03
                bestScore += 0.03
            }
        }

        let finalCategory: PromptCategory = bestScore < 0.16 ? .ambiguousClarify : bestCategory
        scores[finalCategory] = max(bestScore, 0.25)

        let didResetTopicContext = (!isContextFollowUp && entityContext != nil)

        // 9. Обновление контекста сущностей
        if consumePendingStates {
            updateEntityContext(
                finalCategory: finalCategory,
                trimmedQuery: trimmed,
                newLemmas: newLemmas,
                mergedEntities: mergedEntities,
                activeSubject: activeSubject,
                isContextFollowUp: isContextFollowUp
            )
            if !isExplicitAffirmation(lower) {
                lastActiveTopicQuery = isContextFollowUp ? (entityContext?.baseTopicQuery ?? trimmed) : trimmed
            }
            lastActiveCategory = finalCategory
        }

        let sys = resolveSystemPrompt(category: finalCategory, custom: customSystemPrompt)
        let effectiveTopic: String
        if isContextFollowUp {
            if lower.hasPrefix("что такое ") || lower.hasPrefix("кто такой ") {
                effectiveTopic = trimmed
            } else {
                effectiveTopic = entityContext?.baseTopicQuery ?? trimmed
            }
        } else {
            effectiveTopic = trimmed
        }

        let usr = buildUserPrompt(
            category: finalCategory,
            query: trimmed,
            context: supplementalContext,
            previousUserQuery: effectiveTopic,
            previousAssistantAnswer: previousAssistantAnswer,
            patchedEntities: mergedEntities.isEmpty ? nil : mergedEntities,
            subjectEntity: activeSubject
        )

        return PromptRouteResult(
            category: finalCategory,
            systemPrompt: sys,
            userPrompt: usr,
            effectiveQuery: effectiveTopic,
            immediateReplyText: nil,
            scores: scores,
            offersDetailedBreakdown: finalCategory == .calculationCheck && shouldOfferDetailedBreakdown(for: trimmed),
            activeEntitiesSummary: formatEntities(mergedEntities, subject: activeSubject),
            didResetTopicContext: didResetTopicContext,
            generationOverrides: Self.generationOverrides(for: finalCategory, query: effectiveTopic, entityCount: mergedEntities.count)
        )
    }

    private func detectContextFollowUp(
        trimmed: String,
        lower: String,
        newEntities: [String: String],
        newSubject: String?,
        newLemmas: Set<String>,
        previousAssistantAnswer: String
    ) -> Bool {
        guard let existing = entityContext, !previousAssistantAnswer.isEmpty else {
            return false
        }

        let codeOrDocMarkers = ["swift", "python", "c++", "xcode", "ошибк", "баг", "краш", "код", "функц", "класс", "документ", "договор", "напиши скрипт"]
        if codeOrDocMarkers.contains(where: { lower.contains($0) }) && existing.domain != .codeWrite && existing.domain != .codeDebug {
            return false
        }

        if let freshSubj = newSubject, let oldSubj = existing.subjectEntity {
            let freshLemmas = extractTopicLemmas(from: freshSubj)
            let oldLemmas = extractTopicLemmas(from: oldSubj)
            let isComparison = lower.contains("сравни") || lower.contains("отличи") || lower.contains("разниц")
            if !freshLemmas.isEmpty && !oldLemmas.isEmpty && freshLemmas.isDisjoint(with: oldLemmas) && !isComparison {
                return false
            }
        }

        if existing.subjectEntity != nil && existing.entities.isEmpty && !newEntities.isEmpty {
            return false
        }

        let followUpPrefixes = ["а если", "а при", "если ", "при ", "а для", "для ", "а по", "а с ", "а без ", "теперь ", "тогда ", "из-за чего", "какие ", "сколько ", "кто ", "как ", "с какими", "сравни"]
        let hasFollowUpMarker = followUpPrefixes.contains { lower.hasPrefix($0) || lower.contains(" " + $0) }

        if existing.subjectEntity != nil && (newSubject == nil || hasFollowUpMarker) {
            let hasPronounOrEllipsis = lower.contains(" он") || lower.contains(" она") || lower.contains(" его") || lower.contains(" её") || lower.contains(" них") || trimmed.contains("?") || hasFollowUpMarker
            if hasPronounOrEllipsis && trimmed.count <= 105 {
                return true
            }
        }

        let sameDomainEntities = !newEntities.isEmpty && !Set(newEntities.keys).isDisjoint(with: Set(existing.entities.keys).union(["length", "material", "voltage", "resistance", "current", "power", "cable_spec", "cross_section"]))
        let topicOverlap = !existing.topicLemmas.isDisjoint(with: newLemmas) || newLemmas.isEmpty

        return (hasFollowUpMarker && (sameDomainEntities || topicOverlap)) || (sameDomainEntities && lower.count < 60 && !hasExplicitExplanationCommand(lower))
    }

    private func isBareParametersWithoutGoal(trimmed: String, lower: String, entities: [String: String]) -> Bool {
        guard !entities.isEmpty else { return false }
        let itLogMarkers = ["мс", "ms", "fps", "мб", "гб", "ram", "cpu", "gpu", "токен"]
        if itLogMarkers.contains(where: { lower.contains($0) }) {
            return false
        }
        let wordsCount = trimmed.split(separator: " ").count
        if wordsCount > 6 || trimmed.contains("?") || trimmed.contains("=") {
            return false
        }
        let actionMarkers = [
            "реши", "рассчитай", "расчитай", "вычисли", "посчитай", "подбери", "какой",
            "сколько", "выдержит", "хватит", "объясни", "что такое", "проверь", "покажи", "напиши"
        ]
        return !actionMarkers.contains { lower.contains($0) }
    }

    private func resolveContextTieBreaker(
        first: PromptCategory,
        second: PromptCategory,
        lower: String,
        entities: [String: String],
        subjectEntity: String?
    ) -> PromptCategory {
        let pair: Set<PromptCategory> = [first, second]

        if pair == [.calculationCheck, .explanationConcept] {
            if !entities.isEmpty || hasExplicitCalculationCommand(lower) {
                return .calculationCheck
            }
            if subjectEntity != nil {
                return .explanationConcept
            }
            return .explanationConcept
        }

        if pair == [.calculationCheck, .ragDocumentQA] {
            let docMarkers = ["документ", "файл", "пункт", "подпункт", "статья", "договор", "по тексту", "в отчете", "в отчёте", "таблиц"]
            return docMarkers.contains(where: { lower.contains($0) }) ? .ragDocumentQA : .calculationCheck
        }

        if let activeDomain = entityContext?.domain, pair.contains(activeDomain) {
            return activeDomain
        }

        return first
    }

    private func updateEntityContext(
        finalCategory: PromptCategory,
        trimmedQuery: String,
        newLemmas: Set<String>,
        mergedEntities: [String: String],
        activeSubject: String?,
        isContextFollowUp: Bool
    ) {
        let trackableDomains: Set<PromptCategory> = [.calculationCheck, .explanationConcept, .ragDocumentQA, .comparisonTradeoffs, .codeWrite, .codeDebug]
        guard trackableDomains.contains(finalCategory) else {
            entityContext = nil
            return
        }

        if isContextFollowUp, var existing = entityContext {
            existing.lastResolvedQuery = trimmedQuery
            existing.entities = mergedEntities
            if let subj = activeSubject {
                existing.subjectEntity = subj
            }
            existing.topicLemmas.formUnion(newLemmas)
            if finalCategory == .calculationCheck {
                existing.domain = .calculationCheck
            }
            entityContext = existing
        } else {
            entityContext = ActiveEntityContext(
                domain: finalCategory,
                subjectEntity: activeSubject,
                baseTopicQuery: trimmedQuery,
                lastResolvedQuery: trimmedQuery,
                topicLemmas: newLemmas,
                entities: mergedEntities
            )
        }
    }

    private func formatEntities(_ entities: [String: String]?, subject: String? = nil) -> String? {
        var items: [String] = []
        if let subj = subject, !subj.isEmpty {
            items.append("subject: \(subj)")
        }
        if let entities = entities, !entities.isEmpty {
            items.append(contentsOf: entities.sorted { $0.key < $1.key }.map { "\($0.key): \($0.value)" })
        }
        return items.isEmpty ? nil : items.joined(separator: ", ")
    }

    private func shouldOfferDetailedBreakdown(for query: String) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        if lower.hasSuffix("?") && lower.count < 42 && !hasExplicitCalculationCommand(lower) {
            return false
        }
        let hasMathSym = lower.contains("=") || lower.contains("+") || lower.contains("*") || lower.contains("/") || lower.contains("^")
        let calcActionTokens = [
            "реши", "рассчитай", "расчитай", "вычисли", "посчитай", "чему равно", "чему равна",
            "сколько будет", "какая будет", "сколько выдержит", "чему равен", "подбери", "раздели", "умнож"
        ]
        return hasMathSym || calcActionTokens.contains { lower.contains($0) }
    }

    private func isEllipticalTopicContinuation(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        if isExplicitAffirmation(cleaned) || isStrictCasualGreeting(cleaned) {
            return false
        }
        let topicLemmas = extractTopicLemmas(from: cleaned)
        if !topicLemmas.isEmpty && cleaned.count > 42 {
            return false
        }
        let continuationPatterns = [
            "все полностью", "всё полностью", "полностью", "целиком", "весь закон",
            "от текста до контекста", "в тексте и формулой", "текстом и формулой",
            "и текстом и формулой", "с формулой", "словами и формулой",
            "объясни", "расскажи", "распиши", "поподробнее", "подробнее",
            "расскажи подробнее", "раскрой подробнее", "раскрой тему",
            "что ещё", "что еще", "и что дальше", "а дальше", "разверни",
            "детальнее", "глубже", "по полочкам", "в деталях"
        ]
        if continuationPatterns.contains(where: { cleaned == $0 || cleaned.contains($0) }) {
            return true
        }
        return topicLemmas.isEmpty && cleaned.split(separator: " ").count <= 3
    }

    private func hasExplicitCalculationCommand(_ lower: String) -> Bool {
        let cmds = [
            "реши ", "решить ", "рассчитай", "расчитай", "вычисли", "посчитай",
            "прикинь", "найди ", "сколько будет", "сколько выйдет", "сколько нужно",
            "чему равен", "чему равна", "подбери", "хватит ли", "потянет ли", "выдержит ли",
            "вывезет ли", "не выбьет ли", "не сгорит ли", "не просядет ли", "перекинь в",
            "накинь ндс", "вытащи налог", "пересчитай", "раздели", "умнож"
        ]
        return cmds.contains { lower.hasPrefix($0) || lower.contains(" " + $0) }
    }

    private func hasExplicitExplanationCommand(_ lower: String) -> Bool {
        let cmds = [
            "объясни", "что такое", "кто такой", "кто такая", "в чем смысл", "в чём смысл",
            "в чем суть", "в чём суть", "в чём соль", "в чем соль", "формулиров",
            "как это работает", "простыми словами", "на пальцах", "для чайников",
            "разжуй", "поясни за", "ликбез", "трактовк", "давай обсудим", "обсудим",
            "поговорим о", "расскажи о", "расскажи про", "что за зверь"
        ]
        return cmds.contains { lower.contains($0) }
    }

    private func isExplicitAffirmation(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        let exact: Set<String> = [
            "да", "давай", "валяй", "жги", "погнали", "ага", "угу", "конечно", "разумеется",
            "хочу", "нужно", "надо", "сделай", "распиши", "разбери", "покажи", "показывай",
            "да сделай", "давай подробно", "хочу подробнее", "интересно распиши",
            "разложи по полочкам", "подробный разбор", "сделай подробный разбор",
            "распиши подробно", "разбери подробно", "ок давай", "хорошо давай",
            "го подробно", "давай со всеми выкладками", "хочу видеть расчёт", "хочу видеть расчет",
            "yes", "yeah", "sure", "please", "do it"
        ]
        if exact.contains(cleaned) {
            return true
        }
        let prefixes = ["да,", "да ", "давай,", "давай ", "конечно,", "конечно ", "сделай ", "распиши ", "разбери ", "ок, давай", "хорошо, давай", "го "]
        return prefixes.contains { cleaned.hasPrefix($0) } && cleaned.count <= 48
    }

    private func isContinuationQuery(_ lower: String) -> Bool {
        let cleaned = lower.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        let markers = [
            "продолжай", "продолжи", "дальше", "далее", "не останавливайся", "не обрывай",
            "допиши", "закончи", "ещё", "еще", "что дальше", "а дальше",
            "жми дальше", "го дальше", "не стопай", "докрути", "накинь ещё", "накинь еще",
            "continue", "go on", "more", "keep going"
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
            "привет", "приветик", "прив", "здравствуй", "здравствуйте", "доброе утро", "добрый день",
            "добрый вечер", "доброй ночи", "хай", "хелло", "hi", "hello", "hey", "yo", "ку", "салют",
            "здарова", "здорово", "доброго", "живой",
            "как дела", "как ты", "как сам", "как жизнь", "что нового", "как настроение", "чем занят",
            "ты тут", "ты здесь", "на связи", "работаешь",
            "спасибо", "спс", "благодарю", "спасибо большое", "от души", "благодарочка",
            "понял", "понятно", "ясно", "принято", "ок", "окей", "okay", "добро",
            "ладно", "хорошо", "отлично", "супер", "класс", "круто", "крутяк", "огонь", "пушка",
            "топ", "имба", "чётко", "четко", "красава", "замечательно", "шикарно", "норм", "нормально",
            "нет", "не надо", "не нужно", "пока", "до связи", "до свидания", "спокойной ночи", "удачи", "хорошего дня", "бывай",
            "отлично помоги мне", "помоги мне", "погнали", "начнем", "начнём"
        ]
        if casualSet.contains(cleaned) {
            return true
        }
        // Вопросы о самочувствии, настроении и личности самого ассистента
        let assistantChitChatMarkers = [
            "у тебя есть настроение", "как твоё настроение", "как твое настроение",
            "у тебя есть эмоциональные", "у тебя есть эмоции", "у тебя есть чувства",
            "кем ты себя ощущаешь", "кто ты такой", "кто ты такая", "ты живой", "ты человек"
        ]
        return assistantChitChatMarkers.contains { cleaned.contains($0) }
    }

    private func scoreCategories(
        query: String,
        lower: String,
        useRag: Bool,
        entities: [String: String],
        subjectEntity: String?,
        isContextFollowUp: Bool
    ) -> [PromptCategory: Double] {
        var s: [PromptCategory: Double] = [:]
        for cat in PromptCategory.allCases {
            s[cat] = 0.05
        }

        let hasDigit = query.rangeOfCharacter(from: .decimalDigits) != nil || !entities.isEmpty
        let hasMathSym = query.contains("=") || query.contains("+") || query.contains("*") || query.contains("/") || query.contains("^") || query.contains("×") || query.contains("÷")

        let wordsCount = query.split(separator: " ").count
        let isShortTermLookup = wordsCount <= 4 && !hasDigit && !hasMathSym && !hasExplicitCalculationCommand(lower)
        let conceptMarkers = [
            "закон", "правило", "принцип", "теорема", "эффект", "явление", "формула",
            "определение", "понятие", "битва", "война", "препарат", "нация", "государство",
            "революция", "эпоха", "культура", "традиция", "феномен", "термин", "каганат",
            "пуэ", "гост", "снип", "кодекс"
        ]
        if isShortTermLookup && (conceptMarkers.contains(where: { lower.contains($0) }) || subjectEntity != nil) {
            s[.explanationConcept, default: 0] += 0.55
        }

        if isContextFollowUp && subjectEntity != nil && entities.isEmpty {
            s[.explanationConcept, default: 0] += 0.42
        }

        let explainWords = [
            "объясн", "что такое", "кто такой", "кто такая", "в чем смысл", "в чём смысл",
            "в чем суть", "в чём суть", "в чём соль", "в чем соль", "формулиров",
            "как работает", "как устроен", "почему", "зачем", "откуда", "простыми словами",
            "на пальцах", "для чайников", "разжуй", "поясни за", "ликбез", "что за зверь",
            "учебник", "определен", "трактовк", "дозировк", "совместим", "побочк",
            "противопоказан", "механизм действия", "последстви", "причин", "предпосыл",
            "итог", "значен", "роль ", "давай обсудим", "обсудим", "поговорим",
            "расскажи", "истор", "создан", "формирован", "возникновен", "становлен",
            "в каком году", "когда начался", "с чего начался", "какие были",
            "составь список", "список событий", "хронолог", "от появления", "до исчезновения"
        ]
        for w in explainWords where lower.contains(w) {
            s[.explanationConcept, default: 0] += 0.26
        }

        let calcWords = [
            "реши", "рассчитай", "расчитай", "вычисли", "посчитай", "прикинь", "уравнен",
            "ток", "напряжен", "напруг", "просадк", "сопротивлен", "мощност", "сечен",
            "провод", "кабел", "медях", "люмин", "мм²", "мм2", "вольт", "ампер", "ватт",
            "квт", "корень", "дроб", "процент", "автомат", "номинал", "уставк", "падение",
            "потер", "нагрузк", "кпд", "хватит ли", "потянет ли", "выдержит ли", "вывезет ли",
            "не выбьет ли", "не сгорит ли", "не просядет ли", "сколько выйдет", "сколько нужно",
            "переведи в", "перекинь в", "маржа", "маржинальност", "юнит-экономик", "окупаемост",
            "roi", "ндс", "чистыми", "грязными", "сложный процент", "косинус фи", "пусковой ток",
            "раздели", "умнож", "округл", "преобразовател", "блок питания", "светодиод"
        ]
        for w in calcWords where lower.contains(w) {
            s[.calculationCheck, default: 0] += 0.22
        }
        if hasDigit && hasMathSym {
            s[.calculationCheck, default: 0] += 0.36
        } else if hasDigit {
            s[.calculationCheck, default: 0] += 0.16
        }
        if isContextFollowUp && !entities.isEmpty {
            s[.calculationCheck, default: 0] += 0.38
        }

        let codeGeneral = [
            "код", "swift", "python", "c++", "xcode", "javascript", "typescript", "sql",
            "функц", "класс", "метод", "скрипт", "компил", "запрос", "реализуй", "имплементируй",
            "алгоритм на", "запили", "накидай код", "набросай скрипт", "бойлерплейт", "сниппет",
            "парсер", "мидлвар", "эндпоинт", "миграц", "юнит-тест", "мок", "регулярк", "```"
        ]
        for w in codeGeneral where lower.contains(w) {
            s[.codeWrite, default: 0] += 0.24
        }
        let debugWords = [
            "ошибк", "баг", "краш", "упал", "не компилир", "не собирает", "не работает",
            "вылетает", "падает", "ложится", "отваливает", "ругается", "крашится", "exception",
            "error", "исправь", "почини", "пофикси", "разрули баг", "поправь", "утечк",
            "течёт память", "стектрейс", "трейсбек", "сегфолт", "дедлок", "таймаут", "сломался билд"
        ]
        for w in debugWords where lower.contains(w) {
            s[.codeDebug, default: 0] += 0.32
        }
        let refactorWords = [
            "рефактор", "отрефактор", "оптимизир", "ускор", "ревью", "почисть код",
            "улучши код", "сделай красиво", "причеши код", "костыл", "велосипед",
            "спагетти", "ботлнек", "узкое место", "техдолг", "тормозит", "тупит", "фризит"
        ]
        for w in refactorWords where lower.contains(w) {
            s[.codeReviewRefactor, default: 0] += 0.32
        }

        if useRag {
            s[.ragDocumentQA, default: 0] += 0.45
        }
        let docAndLawWords = [
            "документ", "файл", "пункт", "подпункт", "статья", "договор", "по тексту", "в отчете", "в отчёте",
            "что сказано", "найди в тексте", "мелким шрифтом", "подводные камни", "неустойк", "пеня",
            "форс-мажор", "расторжен", "санпин", "тр тс", "техрегламент", "штраф", "ответственност", "срок действия"
        ]
        for w in docAndLawWords where lower.contains(w) {
            s[.ragDocumentQA, default: 0] += useRag ? 0.26 : 0.10
        }

        let compareWords = [
            "сравни", "сравнить", "отличи", "разниц", "что лучше", "что выбрать",
            "плюсы и минусы", "за и против", "стоит ли брать", "стоит ли переплачивать",
            "или лучше", "по сравнению", "что профитнее", "что живучее", "что надёжнее",
            "бенчмарк", "versus", "vs", "на чаше весов"
        ]
        for w in compareWords where lower.contains(w) {
            s[.comparisonTradeoffs, default: 0] += 0.28
        }

        let editWords = [
            "переведи", "перевод", "сократи", "перепиши", "перефразир", "отредактир",
            "исправь текст", "оформи", "выжми суть", "выжми воду", "убери воду",
            "сделай короче", "саммари", "tl;dr", "напиши письмо", "рыбу письма",
            "составь заявление", "составь претензию", "резюмируй", "причеши текст", "инфостиль"
        ]
        for w in editWords where lower.contains(w) {
            s[.textRewriteEdit, default: 0] += 0.28
        }

        let planWords = [
            "план", "пошагов", "с чего начать", "с чего вообще заходить", "этап", "чек-лист",
            "инструкц", "гайд", "мануал", "дорожная карта", "roadmap", "роадмап",
            "порядок действий", "алгоритм действий", "пайплайн", "порядок запуска",
            "как подготовиться", "как настроить", "разбей на спринт"
        ]
        for w in planWords where lower.contains(w) {
            s[.planningSteps, default: 0] += 0.24
        }

        let freshWords = [
            "сегодня", "сейчас", "вчера", "курс ", "нынче курс", "почём сейчас", "почем сейчас",
            "цена", "стоимость", "погода", "новости", "2026", "релиз", "версия",
            "актуальн", "свежи", "свежак", "последн", "апдейт", "когда выйдет", "пробей в сети", "загугли"
        ]
        for w in freshWords where lower.contains(w) {
            s[.factWebFresh, default: 0] += 0.25
        }

        let qMarks = query.filter { $0 == "?" }.count
        let lines = query.filter { $0 == "\n" }.count
        if qMarks >= 2 || lines >= 2 || query.count >= 220 {
            s[.multiPartComplex, default: 0] += 0.34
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
        previousAssistantAnswer: String,
        patchedEntities: [String: String]? = nil,
        subjectEntity: String? = nil
    ) -> String {
        let trimmedCtx = context.trimmingCharacters(in: .whitespacesAndNewlines)

        switch category {
        case .greetingCasual:
            return query

        case .calculationCheck:
            var parts: [String] = []
            if !trimmedCtx.isEmpty {
                parts.append(trimmedCtx)
            }
            if !previousUserQuery.isEmpty && previousUserQuery != query {
                parts.append("Базовый контекст задачи: \(previousUserQuery)")
            }
            if let entitiesStr = formatEntities(patchedEntities, subject: subjectEntity), !entitiesStr.isEmpty {
                parts.append("Проверенные величины и перевод в СИ: \(entitiesStr)")
            }
            parts.append("Текущий запрос: \(query)")
            return parts.joined(separator: "\n")

        case .detailedBreakdownYes:
            if !trimmedCtx.isEmpty {
                return "\(trimmedCtx)\n\nВыполни подробный пошаговый разбор этой задачи."
            }
            return "Краткий результат:\n\(previousAssistantAnswer)\n\nВыполни подробный пошаговый разбор."

        case .continuation:
            let safeTopic = (previousUserQuery.isEmpty || isExplicitAffirmation(previousUserQuery.lowercased()))
                ? "текущая тема"
                : previousUserQuery
            let tail = String(previousAssistantAnswer.suffix(320))
                .replacingOccurrences(of: "0000000000", with: "0...0")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty {
                return "Тема: \(safeTopic)\nОборванный фрагмент: «\(tail)»\nПродолжи ответ и дай итоговый результат."
            }
            return "Тема: \(safeTopic)\nПродолжи и заверши ответ."

        case .ragDocumentQA, .factWebFresh:
            if !trimmedCtx.isEmpty {
                return "Контекст:\n\(trimmedCtx)\n\nВопрос: \(query)"
            }
            return query

        case .explanationConcept, .comparisonTradeoffs:
            var parts: [String] = []
            if !trimmedCtx.isEmpty {
                parts.append(trimmedCtx)
            }
            if let subj = subjectEntity, !subj.isEmpty, !query.lowercased().contains(subj.lowercased()) {
                parts.append("Объект/тема диалога: \(subj)")
            }
            parts.append("Вопрос: \(query)")
            return parts.joined(separator: "\n")

        case .codeWrite, .codeDebug, .codeReviewRefactor, .textRewriteEdit, .planningSteps, .multiPartComplex, .ambiguousClarify:
            if !trimmedCtx.isEmpty {
                return "\(trimmedCtx)\n\nЗапрос: \(query)"
            }
            return query
        }
    }
}
