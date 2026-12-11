//
//  SemanticContextMap.swift
//  LLMFarm
//
//  Семантическая карта диалога и документов:
//  - Строит иерархическое дерево тем из ответов модели
//  - Строит структурную карту документа при индексации (Глава / Пункт / Страница)
//  - Поддерживает частичную персистентную запись карты на диск
//  - Связывает уточняющие вопросы с актуальной веткой и задаёт уточнение
//    только при реальной конкуренции близких по теме вариантов
//

import Foundation
import NaturalLanguage

public struct SemanticBranch: Codable, Identifiable, Equatable {
    public let id: UUID
    public var title: String
    public var chapterTitle: String?
    public var keywords: Set<String>
    public var summary: String
    public var pageHint: String?
    public var clauseNumber: String?
    public var lastActivatedTurn: Int
    public var weight: Double

    public init(
        title: String,
        chapterTitle: String? = nil,
        keywords: Set<String>,
        summary: String,
        pageHint: String? = nil,
        clauseNumber: String? = nil,
        lastActivatedTurn: Int = 0,
        weight: Double = 1.0
    ) {
        self.id = UUID()
        self.title = title
        self.chapterTitle = chapterTitle
        self.keywords = keywords
        self.summary = summary
        self.pageHint = pageHint
        self.clauseNumber = clauseNumber
        self.lastActivatedTurn = lastActivatedTurn
        self.weight = weight
    }
}

public struct SemanticRootNode: Codable, Identifiable, Equatable {
    public let id: UUID
    public var entityName: String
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
    case resolved(root: SemanticRootNode, branch: SemanticBranch?, confidence: Double)
    case needsClarification(question: String, candidates: [(root: SemanticRootNode, branch: SemanticBranch?)])
    case independentTopic
}

public final class SemanticContextMapManager {
    public private(set) var roots: [SemanticRootNode] = []
    private var currentTurn: Int = 0
    private var storageURL: URL?

    private let semanticAssociations: [String: Set<String>] = [
        "блюдо": ["кулинария", "готовка", "рецепт", "пища", "еда", "приготовление", "жарка", "варка", "пюре"],
        "рецепт": ["кулинария", "блюдо", "готовка", "приготовление"],
        "готовить": ["кулинария", "блюдо", "рецепт", "приготовление"],
        "витамин": ["состав", "химия", "нутриент", "польза", "элемент", "минерал", "миллиграмм"],
        "калория": ["состав", "пищевой", "кулинария", "польза"],
        "завод": ["промышленность", "производство", "переработка", "крахмал", "спирт"],
        "предмет": ["договор", "глава", "страхование", "обязательство", "премия", "выплата", "иностранец"],
        "договор": ["предмет", "страхование", "сторона", "срок", "расторжение", "премия", "выплата"],
        "сумма": ["финансы", "оплата", "премия", "стоимость", "тариф", "приложение", "тенге", "мрп"],
        "иин": ["реквизит", "застрахованный", "паспорт", "список", "приложение", "страхователь"],
        "услуга": ["перечень", "помощь", "лечение", "диагностика", "приложение", "стационар"],
        "выплата": ["страховой", "случай", "уведомление", "документ", "глава"],
        "клиника": ["медицинский", "сеть", "приложение", "адрес", "телефон", "алматы", "ассистанс"]
    ]

    public init() {}

    /// Подключает частичное сохранение карты на диск в папку чата
    public func bindStorageDirectory(_ dirURL: URL) {
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        let target = dirURL.appendingPathComponent("semantic_map.json")
        self.storageURL = target
        if roots.isEmpty,
           let data = try? Data(contentsOf: target),
           let decoded = try? JSONDecoder().decode([SemanticRootNode].self, from: data) {
            self.roots = decoded
            self.currentTurn = decoded.map { $0.lastActivatedTurn }.max() ?? 0
        }
    }

    private func persistIfPossible() {
        guard let url = storageURL else { return }
        // На диск сохраняем компактные узлы без раздувания памяти
        let compactRoots = roots.map { root -> SemanticRootNode in
            var copy = root
            if copy.branches.count > 48 {
                copy.branches = Array(copy.branches.prefix(48))
            }
            return copy
        }
        if let data = try? JSONEncoder().encode(compactRoots) {
            try? data.write(to: url, options: .atomic)
        }
    }

    public func reset() {
        roots.removeAll()
        currentTurn = 0
        if let url = storageURL {
            try? FileManager.default.removeItem(at: url)
        }
    }

    // MARK: 1. Индексация ответа ассистента в карту диалога

    public func indexAssistantResponse(userQuery: String, assistantResponse: String) {
        currentTurn += 1
        let cleanResponse = stripThinkBlocks(from: assistantResponse)
        guard !cleanResponse.isEmpty else { return }

        let queryNouns = extractNounsAndLemmas(from: userQuery)
        let responseFirstSentence = cleanResponse.components(separatedBy: CharacterSet(charactersIn: ".!\n")).first ?? ""
        let rootCandidateTitle = extractPrimaryTopicTitle(from: userQuery, fallbackSentence: responseFirstSentence)

        guard !rootCandidateTitle.isEmpty else { return }
        let rootLemmas = extractAllLemmas(from: rootCandidateTitle)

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

        let extractedBranches = extractBranchesFromText(cleanResponse)
        for branch in extractedBranches {
            if let bIdx = roots[rootIndex].branches.firstIndex(where: {
                !$0.keywords.isDisjoint(with: branch.keywords) && $0.title.lowercased() == branch.title.lowercased()
            }) {
                roots[rootIndex].branches[bIdx].summary = branch.summary
                roots[rootIndex].branches[bIdx].keywords.formUnion(branch.keywords)
                roots[rootIndex].branches[bIdx].lastActivatedTurn = currentTurn
            } else {
                var newBranch = branch
                newBranch.lastActivatedTurn = currentTurn
                roots[rootIndex].branches.append(newBranch)
            }
        }

        if roots.count > 8 {
            let docRoots = roots.filter { $0.isDocument }
            let dialogRoots = roots.filter { !$0.isDocument }
                .sorted { $0.lastActivatedTurn > $1.lastActivatedTurn }
                .prefix(6)
            roots = docRoots + dialogRoots
        }
        persistIfPossible()
    }

    // MARK: 2. Построение структурной карты документа из точных пунктов

    public func indexDocumentClauses(fileName: String, clauses: [ParsedDocumentClause]) {
        let docLemmas = extractAllLemmas(from: fileName)
        var branches: [SemanticBranch] = []

        for clause in clauses {
            let titlePrefix = clause.clauseNumber != nil ? "п. \(clause.clauseNumber!): " : ""
            let branchTitle = "\(titlePrefix)\(clause.title)"
            let chapterContext = clause.chapter ?? ""
            let combinedForKeywords = "\(chapterContext) \(branchTitle) \(clause.content)"
            let kw = extractAllLemmas(from: combinedForKeywords)

            guard !kw.isEmpty else { continue }
            branches.append(SemanticBranch(
                title: branchTitle,
                chapterTitle: clause.chapter,
                keywords: kw,
                summary: DocumentClauseParser.truncateAtWordBoundary(clause.content, maxChars: 220),
                pageHint: "Стр. \(clause.pageNumber)",
                clauseNumber: clause.clauseNumber,
                lastActivatedTurn: currentTurn
            ))
        }

        roots.removeAll { $0.isDocument && $0.entityName == fileName }
        roots.append(SemanticRootNode(
            entityName: fileName,
            entityLemmas: docLemmas,
            branches: branches,
            lastActivatedTurn: currentTurn,
            isDocument: true
        ))
        persistIfPossible()
    }

    public func removeDocument(fileName: String) {
        roots.removeAll { $0.isDocument && $0.entityName == fileName }
        persistIfPossible()
    }

    // MARK: 3. Разрешение нового запроса по семантической карте

    public func resolveQuery(_ query: String, activeDocumentNames: [String] = []) -> SemanticResolutionResult {
        guard !roots.isEmpty else { return .independentTopic }

        let queryLemmas = expandedLemmas(for: query)
        let queryNouns = extractNounsAndLemmas(from: query)
        let isElliptical = isFollowUpOrEllipticalQuery(query, nouns: queryNouns)

        let candidateRoots = roots.filter { !$0.isDocument || activeDocumentNames.contains($0.entityName) }
        guard !candidateRoots.isEmpty else { return .independentTopic }

        var scoredPaths: [(root: SemanticRootNode, branch: SemanticBranch?, score: Double)] = []

        for root in candidateRoots {
            let rootOverlap = jaccardScore(queryLemmas, root.entityLemmas)
            let recencyBonus = (!root.isDocument && root.lastActivatedTurn == currentTurn) ? 0.18 : 0.0

            if root.branches.isEmpty {
                let total = rootOverlap + (isElliptical ? recencyBonus : 0.0)
                if total > 0.2 {
                    scoredPaths.append((root, nil, total))
                }
                continue
            }

            for branch in root.branches {
                let branchOverlap = jaccardScore(queryLemmas, branch.keywords)
                let contextLinkBonus = (isElliptical && !root.isDocument && root.lastActivatedTurn == currentTurn) ? 0.24 : 0.0
                let clauseNumberBonus: Double
                if let cNum = branch.clauseNumber, query.contains(cNum) {
                    clauseNumberBonus = 0.45
                } else {
                    clauseNumberBonus = 0.0
                }

                let score = (branchOverlap * 1.4) + (rootOverlap * 0.75) + contextLinkBonus + recencyBonus + clauseNumberBonus
                if score >= 0.30 {
                    scoredPaths.append((root, branch, min(1.0, score)))
                }
            }
        }

        scoredPaths.sort { $0.score > $1.score }
        guard let best = scoredPaths.first else {
            return .independentTopic
        }

        // Уточнение запрашиваем только при реальной смысловой близости обоих кандидатов
        // и пересечении хотя бы одной общей леммы с запросом, чтобы не подсовывать левые темы
        if scoredPaths.count >= 2 {
            let second = scoredPaths[1]
            let isDifferentBranch = best.branch?.id != second.branch?.id
            let isCloseScore = abs(best.score - second.score) < 0.08
            let secondHasDirectMatch = !(second.branch?.keywords.isDisjoint(with: queryLemmas) ?? true)

            if isElliptical && isDifferentBranch && isCloseScore && secondHasDirectMatch && best.score < 0.58 {
                let clarification = buildClarificationQuestion(first: best, second: second)
                return .needsClarification(
                    question: clarification,
                    candidates: [(best.root, best.branch), (second.root, second.branch)]
                )
            }
        }

        return .resolved(root: best.root, branch: best.branch, confidence: best.score)
    }

    public func formatContextHint(for resolution: SemanticResolutionResult) -> String? {
        switch resolution {
        case .resolved(let root, let branch, _):
            if let branch {
                let page = branch.pageHint.map { " [\($0)]" } ?? ""
                let chapter = branch.chapterTitle.map { " | \($0)" } ?? ""
                return "[КАРТА КОНТЕКСТА: \(root.entityName)\(chapter) → \(branch.title)\(page)]"
            } else {
                return "[КАРТА КОНТЕКСТА: \(root.entityName)]"
            }
        case .needsClarification(let question, _):
            return "[ИНСТРУКЦИЯ УТОЧНЕНИЯ: Запрос пользователя неоднозначен. Задай короткий наводящий вопрос: «\(question)» и дождись ответа.]"
        case .independentTopic:
            return nil
        }
    }

    // MARK: - NLP-утилиты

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
        let pronouns = ["он", "она", "оно", "они", "его", "её", "их", "это", "этого", "том", "там", "ещё", "еще", "подробнее", "какие", "сколько", "дай"]
        if words.count <= 4 { return true }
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
                    summary: DocumentClauseParser.truncateAtWordBoundary(body, maxChars: 180)
                ))
            }
            currentBuffer.removeAll()
        }

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty { continue }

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
        let lowerText = text.lowercased()
        let tagger = NLTagger(tagSchemes: [.lemma, .lexicalClass])
        tagger.string = lowerText
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace, .omitOther]

        tagger.enumerateTags(in: lowerText.startIndex..<lowerText.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let token = String(lowerText[range])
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
        let lowerText = text.lowercased()
        let tagger = NLTagger(tagSchemes: [.lexicalClass, .lemma])
        tagger.string = lowerText
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        tagger.enumerateTags(in: lowerText.startIndex..<lowerText.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = tagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(lowerText[range])).lowercased()
                if val.count >= 3 { result.insert(val) }
            }
            return true
        }
        return result
    }

    private func extractOrderedNouns(from text: String) -> [String] {
        var result: [String] = []
        let lowerText = text.lowercased()
        let tagger = NLTagger(tagSchemes: [.lexicalClass, .lemma])
        tagger.string = lowerText
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        tagger.enumerateTags(in: lowerText.startIndex..<lowerText.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = tagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(lowerText[range])).lowercased()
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
