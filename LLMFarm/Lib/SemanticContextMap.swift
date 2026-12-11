import Foundation
import NaturalLanguage

// MARK: - Модели графа семантической карты

public struct SemanticBranch: Codable, Identifiable, Equatable {
    public let id: UUID
    public var title: String              // Например: "Кулинария" или "Приложение 1. Список застрахованных"
    public var keywords: Set<String>      // Леммы ключевых слов ветки
    public var summary: String            // Краткая выжимка фактов ветки
    public var pageHint: String?          // Для документов: "Стр. 7"
    public var lastActivatedTurn: Int
    public var weight: Double

    public init(
        title: String,
        keywords: Set<String>,
        summary: String,
        pageHint: String? = nil,
        lastActivatedTurn: Int = 0,
        weight: Double = 1.0
    ) {
        self.id = UUID()
        self.title = title
        self.keywords = keywords
        self.summary = summary
        self.pageHint = pageHint
        self.lastActivatedTurn = lastActivatedTurn
        self.weight = weight
    }
}

public struct SemanticRootNode: Codable, Identifiable, Equatable {
    public let id: UUID
    public var entityName: String         // Например: "Картофель" или "Договор.pdf"
    public var entityLemmas: Set<String>
    public var branches: [SemanticBranch]
    public var lastActivatedTurn: Int
    public var isDocument: Bool

    public init(
        entityName: String,
        entityLemmas: Set<String>,
        branches: [SemanticBranch] = [],
        lastActivatedTurn: Int = 0,
        isDocument: Bool = false
    ) {
        self.id = UUID()
        self.entityName = entityName
        self.entityLemmas = entityLemmas
        self.branches = branches
        self.lastActivatedTurn = lastActivatedTurn
        self.isDocument = isDocument
    }
}

public enum SemanticResolutionResult {
    /// Точно определена цепочка: Корень -> Ветка (например: "Картофель -> Кулинария")
    case resolved(root: SemanticRootNode, branch: SemanticBranch?, confidence: Double)
    /// Обнаружена неоднозначность — нужен наводящий вопрос пользователю
    case needsClarification(question: String, candidates: [(root: SemanticRootNode, branch: SemanticBranch?)])
    /// Самостоятельный новый вопрос / смена темы
    case independentTopic
}

// MARK: - Менеджер семантической карты диалога и документов

public final class SemanticContextMapManager {
    public private(set) var roots: [SemanticRootNode] = []
    private var currentTurn: Int = 0

    // Синонимические ассоциации для связывания неполных вопросов с ветками
    private let semanticAssociations: [String: Set<String>] = [
        "блюдо": ["кулинария", "готовка", "рецепт", "пища", "еда", "приготовление", "жарка", "варка"],
        "рецепт": ["кулинария", "блюдо", "готовка", "приготовление"],
        "витамин": ["состав", "химия", "нутриент", "польза", "элемент", "минерал"],
        "калория": ["состав", "пищевой", "кулинария", "польза"],
        "завод": ["промышленность", "производство", "переработка", "крахмал"],
        "сумма": ["финансы", "оплата", "премия", "стоимость", "тариф", "приложение"],
        "иин": ["реквизит", "застрахованный", "паспорт", "список", "приложение"],
        "услуга": ["перечень", "помощь", "лечение", "диагностика", "приложение"]
    ]

    public init() {}

    public func reset() {
        roots.removeAll()
        currentTurn = 0
    }

    // MARK: 1. Построение/обновление карты из ответа модели

    public func indexAssistantResponse(userQuery: String, assistantResponse: String) {
        currentTurn += 1
        let cleanResponse = stripThinkBlocks(from: assistantResponse)
        guard !cleanResponse.isEmpty else { return }

        // 1. Определяем корневую сущность из запроса пользователя или первого предложения ответа
        let queryNouns = extractNounsAndLemmas(from: userQuery)
        let responseFirstSentence = cleanResponse.components(separatedBy: CharacterSet(charactersIn: ".!\n")).first ?? ""
        let rootCandidateTitle = extractPrimaryTopicTitle(from: userQuery, fallbackSentence: responseFirstSentence)

        guard !rootCandidateTitle.isEmpty else { return }
        let rootLemmas = extractAllLemmas(from: rootCandidateTitle)

        // Ищем существующий корень или создаём новый
        let rootIndex: Int
        if let existingIdx = roots.firstIndex(where: { !$0.isDocument && !rootLemmas.isDisjoint(with: $0.entityLemmas) }) {
            rootIndex = existingIdx
            roots[rootIndex].lastActivatedTurn = currentTurn
        } else {
            let newRoot = SemanticRootNode(
                entityName: rootCandidateTitle,
                entityLemmas: rootLemmas.union(queryNouns),
                branches: [],
                lastActivatedTurn: currentTurn,
                isDocument: false
            )
            roots.append(newRoot)
            rootIndex = roots.count - 1
        }

        // 2. Разбиваем ответ на смысловые ветки (по заголовкам Markdown, буллитам или абзацам)
        let extractedBranches = extractBranchesFromText(cleanResponse)
        for branch in extractedBranches {
            if let bIdx = roots[rootIndex].branches.firstIndex(where: { !$0.keywords.isDisjoint(with: branch.keywords) && $0.title.lowercased() == branch.title.lowercased() }) {
                roots[rootIndex].branches[bIdx].summary = branch.summary
                roots[rootIndex].branches[bIdx].keywords.formUnion(branch.keywords)
                roots[rootIndex].branches[bIdx].lastActivatedTurn = currentTurn
            } else {
                var newBranch = branch
                newBranch.lastActivatedTurn = currentTurn
                roots[rootIndex].branches.append(newBranch)
            }
        }

        // Ограничиваем память графа последними 6 корневыми темами
        if roots.count > 6 {
            roots.sort { $0.lastActivatedTurn > $1.lastActivatedTurn }
            roots = Array(roots.prefix(6))
        }
    }

    // MARK: 2. Построение карты документа при индексации RAG

    public func indexDocumentStructure(fileName: String, pages: [(pageNumber: Int, text: String)]) {
        let docLemmas = extractAllLemmas(from: fileName)
        var branches: [SemanticBranch] = []

        let sectionRegex = try? NSRegularExpression(
            pattern: #"(?m)^(?:Глава|Раздел|Статья|Приложение|Пункт|\d+\.)\s*[^\n]{3,90}"#,
            options: [.caseInsensitive]
        )

        for page in pages {
            let nsText = page.text as NSString
            let matches = sectionRegex?.matches(in: page.text, range: NSRange(location: 0, length: nsText.length)) ?? []

            if matches.isEmpty {
                // Если явных заголовков нет — берём смысловую выжимку страницы
                let preview = String(page.text.prefix(180)).replacingOccurrences(of: "\n", with: " ")
                let kw = extractAllLemmas(from: preview)
                if !kw.isEmpty {
                    branches.append(SemanticBranch(
                        title: "Страница \(page.pageNumber)",
                        keywords: kw,
                        summary: preview,
                        pageHint: "Стр. \(page.pageNumber)"
                    ))
                }
            } else {
                for match in matches {
                    let heading = nsText.substring(with: match.range).trimmingCharacters(in: .whitespacesAndNewlines)
                    let afterStart = min(nsText.length, match.range.location + match.range.length)
                    let contextLen = min(220, nsText.length - afterStart)
                    let snippet = contextLen > 0 ? nsText.substring(with: NSRange(location: afterStart, length: contextLen)) : ""
                    let combined = "\(heading) \(snippet)"
                    let kw = extractAllLemmas(from: combined)

                    branches.append(SemanticBranch(
                        title: heading,
                        keywords: kw,
                        summary: snippet.trimmingCharacters(in: .whitespacesAndNewlines),
                        pageHint: "Стр. \(page.pageNumber)"
                    ))
                }
            }
        }

        roots.removeAll { $0.isDocument && $0.entityName == fileName }
        roots.append(SemanticRootNode(
            entityName: fileName,
            entityLemmas: docLemmas,
            branches: branches,
            lastActivatedTurn: currentTurn,
            isDocument: true
        ))
    }

    // MARK: 3. Разрешение нового запроса по карте контекста

    public func resolveQuery(_ query: String, activeDocumentNames: [String] = []) -> SemanticResolutionResult {
        guard !roots.isEmpty else { return .independentTopic }

        let queryLemmas = expandedLemmas(for: query)
        let queryNouns = extractNounsAndLemmas(from: query)
        let isElliptical = isFollowUpOrEllipticalQuery(query, nouns: queryNouns)

        // Фильтруем корни: диалоговые + только активные документы
        let candidateRoots = roots.filter { !$0.isDocument || activeDocumentNames.contains($0.entityName) }
        guard !candidateRoots.isEmpty else { return .independentTopic }

        var scoredPaths: [(root: SemanticRootNode, branch: SemanticBranch?, score: Double)] = []

        for root in candidateRoots {
            let rootOverlap = jaccardScore(queryLemmas, root.entityLemmas)
            let recencyBonus = (root.lastActivatedTurn == currentTurn) ? 0.18 : 0.0

            if root.branches.isEmpty {
                let total = rootOverlap + (isElliptical ? recencyBonus : 0.0)
                if total > 0.2 {
                    scoredPaths.append((root, nil, total))
                }
                continue
            }

            for branch in root.branches {
                let branchOverlap = jaccardScore(queryLemmas, branch.keywords)
                // Если вопрос неполный ("дай самые популярные блюда?"), бонус даётся последнему активному корню
                let contextLinkBonus = (isElliptical && root.lastActivatedTurn == currentTurn) ? 0.25 : 0.0
                let score = (branchOverlap * 1.4) + (rootOverlap * 0.8) + contextLinkBonus + recencyBonus

                if score >= 0.28 {
                    scoredPaths.append((root, branch, min(1.0, score)))
                }
            }
        }

        scoredPaths.sort { $0.score > $1.score }
        guard let best = scoredPaths.first else {
            return .independentTopic
        }

        // Проверяем, нет ли второй конкурирующей ветки с близким весом (неоднозначность)
        if scoredPaths.count >= 2 {
            let second = scoredPaths[1]
            let isDifferentRoot = best.root.id != second.root.id
            let isCloseScore = (best.score - second.score) < 0.15

            if isElliptical && isCloseScore && (isDifferentRoot || best.score < 0.62) {
                let clarification = buildClarificationQuestion(first: best, second: second)
                return .needsClarification(
                    question: clarification,
                    candidates: [(best.root, best.branch), (second.root, second.branch)]
                )
            }
        }

        // Если уверенность средняя и вопрос очень короткий/двусмысленный — мягко уточняем
        if isElliptical && best.score >= 0.32 && best.score < 0.52 {
            let branchLabel = best.branch.map { " («\($0.title)»)" } ?? ""
            let question = "Уточните, пожалуйста, речь идёт о теме **«\(best.root.entityName)»**\(branchLabel)?"
            return .needsClarification(question: question, candidates: [(best.root, best.branch)])
        }

        return .resolved(root: best.root, branch: best.branch, confidence: best.score)
    }

    /// Формирует компактный системный якорь для LLM (экономит токены и удерживает тему)
    public func formatContextHint(for resolution: SemanticResolutionResult) -> String? {
        switch resolution {
        case .resolved(let root, let branch, _):
            if let branch {
                let page = branch.pageHint.map { " [\($0)]" } ?? ""
                return "[КАРТА КОНТЕКСТА: \(root.entityName) → \(branch.title)\(page)]"
            } else {
                return "[КАРТА КОНТЕКСТА: \(root.entityName)]"
            }
        case .needsClarification(let question, _):
            return "[ИНСТРУКЦИЯ УТОЧНЕНИЯ: Запрос пользователя неоднозначен. Задай короткий наводящий вопрос: «\(question)» и дождись подтверждения.]"
        case .independentTopic:
            return nil
        }
    }

    // MARK: - Вспомогательные NLP-методы (Apple NaturalLanguage)

    private func buildClarificationQuestion(
        first: (root: SemanticRootNode, branch: SemanticBranch?, score: Double),
        second: (root: SemanticRootNode, branch: SemanticBranch?, score: Double)
    ) -> String {
        let opt1 = first.branch != nil ? "\(first.root.entityName) — \(first.branch!.title)" : first.root.entityName
        let opt2 = second.branch != nil ? "\(second.root.entityName) — \(second.branch!.title)" : second.root.entityName
        return "Уточните, пожалуйста, о чём именно идёт речь: **\(opt1)** или **\(opt2)**?"
    }

    private func isFollowUpOrEllipticalQuery(_ query: String, nouns: Set<String>) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let words = lower.split(separator: " ")
        let pronouns = ["он", "она", "оно", "они", "его", "её", "их", "это", "этого", "том", "там", "ещё", "еще", "подробнее", "какие", "сколько"]
        if words.count <= 6 { return true }
        if words.contains(where: { pronouns.contains(String($0)) }) && nouns.count <= 1 { return true }
        return false
    }

    private func extractPrimaryTopicTitle(from query: String, fallbackSentence: String) -> String {
        let nouns = extractOrderedNouns(from: query)
        if let mainNoun = nouns.first {
            return mainNoun.prefix(1).uppercased() + mainNoun.dropFirst()
        }
        let fallbackNouns = extractOrderedNouns(from: fallbackSentence)
        if let fallbackNoun = fallbackNouns.first {
            return fallbackNoun.prefix(1).uppercased() + fallbackNoun.dropFirst()
        }
        return ""
    }

    private func extractBranchesFromText(_ text: String) -> [SemanticBranch] {
        var result: [SemanticBranch] = []
        let lines = text.components(separatedBy: .newlines)

        var currentTitle = "Общие сведения"
        var currentBuffer: [String] = []

        func flushBranch() {
            let body = currentBuffer.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            guard body.count >= 15 else {
                currentBuffer.removeAll()
                return
            }
            let kw = extractAllLemmas(from: "\(currentTitle) \(body)")
            if !kw.isEmpty {
                result.append(SemanticBranch(
                    title: currentTitle,
                    keywords: kw,
                    summary: String(body.prefix(180))
                ))
            }
            currentBuffer.removeAll()
        }

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }

            // Заголовки Markdown (## Кулинария) или жирные пункты списка (- **Кулинария:** ...)
            if line.hasPrefix("#") {
                flushBranch()
                currentTitle = line.replacingOccurrences(of: "#", with: "")
                    .trimmingCharacters(in: CharacterSet(charactersIn: " :*"))
            } else if let colonRange = line.range(of: ":") {
                let prefix = String(line[..<colonRange.lowerBound])
                    .replacingOccurrences(of: "*", with: "")
                    .replacingOccurrences(of: "-", with: "")
                    .trimmingCharacters(in: .whitespaces)
                if prefix.count >= 3 && prefix.count <= 45 {
                    flushBranch()
                    currentTitle = prefix
                    let rest = String(line[colonRange.upperBound...]).trimmingCharacters(in: .whitespaces)
                    if !rest.isEmpty { currentBuffer.append(rest) }
                } else {
                    currentBuffer.append(line)
                }
            } else {
                currentBuffer.append(line)
            }
        }
        flushBranch()
        return result
    }

    private func expandedLemmas(for text: String) -> Set<String> {
        var lemmas = extractAllLemmas(from: text)
        for lemma in lemmas {
            if let related = semanticAssociations[lemma] {
                lemmas.formUnion(related)
            }
        }
        return lemmas
    }

    private func extractAllLemmas(from text: String) -> Set<String> {
        var result = Set<String>()
        let tagger = NLTagger(tagSchemes: [.lemma, .lexicalClass])
        tagger.string = text.lowercased()
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace, .omitOther]

        tagger.enumerateTags(in: tagger.string.startIndex..<tagger.string.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let token = String(tagger.string[range])
            let lemma = (tag?.rawValue ?? token).lowercased()
            if lemma.count >= 3 {
                result.insert(lemma)
            }
            return true
        }
        return result
    }

    private func extractNounsAndLemmas(from text: String) -> Set<String> {
        var result = Set<String>()
        let tagger = NLTagger(tagSchemes: [.lexicalClass, .lemma])
        tagger.string = text.lowercased()
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        tagger.enumerateTags(in: tagger.string.startIndex..<tagger.string.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = tagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(tagger.string[range])).lowercased()
                if val.count >= 3 { result.insert(val) }
            }
            return true
        }
        return result
    }

    private func extractOrderedNouns(from text: String) -> [String] {
        var result: [String] = []
        let tagger = NLTagger(tagSchemes: [.lexicalClass, .lemma])
        tagger.string = text.lowercased()
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        tagger.enumerateTags(in: tagger.string.startIndex..<tagger.string.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = tagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(tagger.string[range])).lowercased()
                if val.count >= 3 && !result.contains(val) { result.append(val) }
            }
            return true
        }
        return result
    }

    private func jaccardScore(_ a: Set<String>, _ b: Set<String>) -> Double {
        guard !a.isEmpty && !b.isEmpty else { return 0.0 }
        let intersection = a.intersection(b).count
        if intersection == 0 { return 0.0 }
        return Double(intersection) / Double(min(a.count, b.count))
    }

    private func stripThinkBlocks(from text: String) -> String {
        if let endRange = text.range(of: "</think>") {
            return String(text[endRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if text.hasPrefix("<think>") { return "" }
        return text
    }
}
