//
//  SemanticContextMap.swift
//  LLMFarm
//

import Foundation
import NaturalLanguage
import Accelerate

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
    case resolved(root: SemanticRootNode, branch: SemanticBranch?, alternativeBranch: SemanticBranch?, confidence: Double)
    case independentTopic
}

public final class SemanticContextMapManager {
    public private(set) var roots: [SemanticRootNode] = []
    private var currentTurn: Int = 0
    private var storageURL: URL?

    private lazy var ruSentenceEmbedding: NLEmbedding? = NLEmbedding.sentenceEmbedding(for: .russian)
    private lazy var enSentenceEmbedding: NLEmbedding? = NLEmbedding.sentenceEmbedding(for: .english)

    private let nlpLock = NSLock()
    private let lemmaTagger = NLTagger(tagSchemes: [.lemma])
    private let lexicalLemmaTagger = NLTagger(tagSchemes: [.lexicalClass, .lemma])
    private let languageRecognizer = NLLanguageRecognizer()

    public init() {}

    public func bindStorageDirectory(_ dirURL: URL) {
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        let target = dirURL.appendingPathComponent("semantic_map.json")
        let didSwitchDirectory = (self.storageURL != target)
        self.storageURL = target

        if didSwitchDirectory {
            self.roots.removeAll()
            self.currentTurn = 0
        }

        if roots.isEmpty,
           let data = try? Data(contentsOf: target),
           let decoded = try? JSONDecoder().decode([SemanticRootNode].self, from: data) {
            self.roots = decoded
            self.currentTurn = decoded.map { $0.lastActivatedTurn }.max() ?? 0
        }
    }

    private func persistIfPossible() {
        guard let url = storageURL else { return }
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

    /// Сдвигает счётчик ходов при смене темы в PromptRouter
    public func notifyTopicShift() {
        currentTurn += 2
    }

    public func indexAssistantResponse(userQuery: String, assistantResponse: String) {
        currentTurn += 1
        let cleanResponse = stripThinkBlocks(from: assistantResponse)
        guard !cleanResponse.isEmpty else { return }

        let baseUserQuery = stripFollowUpSuffix(from: userQuery)
        let queryNouns = extractNounsAndLemmas(from: baseUserQuery)
        let responseFirstSentence = cleanResponse.components(separatedBy: CharacterSet(charactersIn: ".!\n")).first ?? ""
        let rootCandidateTitle = extractPrimaryTopicTitle(from: baseUserQuery, fallbackSentence: responseFirstSentence)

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

        let extractedBranches = extractMarkdownHeadingBranches(from: cleanResponse)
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

    public func resolveQuery(_ query: String, activeDocumentNames: [String] = []) -> SemanticResolutionResult {
        guard !roots.isEmpty else { return .independentTopic }

        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .independentTopic }

        let normalizedQuery = stripFollowUpSuffix(from: trimmed)
        let queryLemmas = extractAllLemmas(from: normalizedQuery)
        let queryNouns = extractNounsAndLemmas(from: normalizedQuery)
        let isElliptical = isFollowUpOrEllipticalQuery(normalizedQuery, nouns: queryNouns)

        let candidateRoots = roots.filter { !$0.isDocument || activeDocumentNames.contains($0.entityName) }
        guard !candidateRoots.isEmpty else { return .independentTopic }

        let activeEmbedding = selectEmbedding(for: normalizedQuery)
        var scoredPaths: [(root: SemanticRootNode, branch: SemanticBranch?, score: Double)] = []

        for root in candidateRoots {
            let rootOverlap = dampedOverlapScore(query: queryLemmas, target: root.entityLemmas)
            let recencyBonus = (!root.isDocument && root.lastActivatedTurn == currentTurn) ? 0.14 : 0.0

            if root.branches.isEmpty {
                let total = rootOverlap + (isElliptical ? recencyBonus : 0.0)
                if total > 0.28 {
                    scoredPaths.append((root, nil, total))
                }
                continue
            }

            for branch in root.branches {
                let branchOverlap = dampedOverlapScore(query: queryLemmas, target: branch.keywords)
                let semanticBonus = root.isDocument
                    ? computeBranchSemanticBonus(query: normalizedQuery, branch: branch, embedding: activeEmbedding)
                    : 0.0
                let contextLinkBonus = (isElliptical && !root.isDocument && root.lastActivatedTurn == currentTurn) ? 0.18 : 0.0
                let clauseNumberBonus: Double
                if let cNum = branch.clauseNumber, containsExactClauseNumber(cNum, in: normalizedQuery) {
                    clauseNumberBonus = 0.50
                } else {
                    clauseNumberBonus = 0.0
                }

                let score = (branchOverlap * 1.25) + (rootOverlap * 0.55) + semanticBonus + contextLinkBonus + recencyBonus + clauseNumberBonus
                if score >= 0.36 {
                    scoredPaths.append((root, branch, min(1.0, score)))
                }
            }
        }

        scoredPaths.sort { $0.score > $1.score }
        guard let best = scoredPaths.first else {
            return .independentTopic
        }

        var altBranch: SemanticBranch? = nil
        if best.root.isDocument && scoredPaths.count >= 2 {
            let second = scoredPaths[1]
            let isDifferentBranch = best.branch?.id != second.branch?.id
            let isCloseScore = abs(best.score - second.score) <= 0.05
            let secondHasDirectMatch = !(second.branch?.keywords.isDisjoint(with: queryLemmas) ?? true)

            if isDifferentBranch && isCloseScore && secondHasDirectMatch {
                altBranch = second.branch
            }
        }

        return .resolved(root: best.root, branch: best.branch, alternativeBranch: altBranch, confidence: best.score)
    }

    public func formatContextHint(for resolution: SemanticResolutionResult) -> String? {
        switch resolution {
        case .resolved(let root, let branch, let altBranch, _):
            guard root.isDocument else { return nil }

            if let branch {
                let page = branch.pageHint.map { " [\($0)]" } ?? ""
                let chapter = branch.chapterTitle.map { " | \($0)" } ?? ""
                let altInfo = altBranch.map { " | АЛЬТЕРНАТИВА: \($0.title)" } ?? ""
                return "[КАРТА КОНТЕКСТА: \(root.entityName)\(chapter) → \(branch.title)\(page)\(altInfo)]"
            } else {
                return "[КАРТА КОНТЕКСТА: \(root.entityName)]"
            }
        case .independentTopic:
            return nil
        }
    }

    // MARK: - Вспомогательные методы анализа

    private func selectEmbedding(for text: String) -> NLEmbedding? {
        nlpLock.lock()
        languageRecognizer.reset()
        languageRecognizer.processString(text)
        let dominant = languageRecognizer.dominantLanguage
        nlpLock.unlock()

        if dominant == .english {
            return enSentenceEmbedding ?? ruSentenceEmbedding
        }
        return ruSentenceEmbedding ?? enSentenceEmbedding
    }

    private func computeBranchSemanticBonus(query: String, branch: SemanticBranch, embedding: NLEmbedding?) -> Double {
        guard let emb = embedding else { return 0.0 }
        let candidateText = "\(branch.title). \(branch.summary)"
        let dist = emb.distance(between: query, and: candidateText)
        guard dist.isFinite else { return 0.0 }
        let sim = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
        return sim > 0.55 ? (sim - 0.55) * 0.55 : 0.0
    }

    /// Аппаратно-ускоренный (Accelerate vDSP + NLEmbedding + точное совпадение пунктов/чисел) реранкер
    /// для пересортировки чанков документа перед подачей в LLM с единой шкалой [0, 1].
    public func rerankCandidateTexts(
        query: String,
        candidates: [(text: String, score: Float)],
        topK: Int
    ) -> [(text: String, score: Float)] {
        guard candidates.count > 1 else { return candidates }
        let queryLemmas = extractAllLemmas(from: query)
        let embedding = selectEmbedding(for: query)

        let baseScores = candidates.map { max(0.0, Double($0.score)) }
        var maxScore: Double = 1.0
        if !baseScores.isEmpty {
            var computedMax: Double = 0.0
            vDSP_maxvD(baseScores, 1, &computedMax, vDSP_Length(baseScores.count))
            if computedMax > 0.0001 {
                maxScore = computedMax
            }
        }

        var rescored: [(text: String, score: Float, combined: Double)] = []
        for (idx, item) in candidates.enumerated() {
            let chunkLemmas = extractAllLemmas(from: item.text)
            let lexicalScore = dampedOverlapScore(query: queryLemmas, target: chunkLemmas)

            var semanticSim = 0.0
            if let emb = embedding {
                let sample = String(item.text.prefix(450))
                let dist = emb.distance(between: query, and: sample)
                if dist.isFinite {
                    semanticSim = max(0.0, min(1.0, 1.0 - (dist / 2.0)))
                }
            }

            let normalizedVectorScore = max(0.0, min(1.0, baseScores[idx] / maxScore))
            let combined = (normalizedVectorScore * 0.45) + (lexicalScore * 0.35) + (semanticSim * 0.20)
            rescored.append((text: item.text, score: item.score, combined: combined))
        }

        return rescored
            .sorted { $0.combined > $1.combined }
            .prefix(max(1, topK))
            .map { (text: $0.text, score: Float($0.combined)) }
    }

    private func containsExactClauseNumber(_ cNum: String, in text: String) -> Bool {
        let escaped = NSRegularExpression.escapedPattern(for: cNum)
        let pattern = "(?<![0-9.])\(escaped)(?![0-9.])"
        return text.range(of: pattern, options: .regularExpression) != nil
    }

    private func stripFollowUpSuffix(from text: String) -> String {
        guard text.hasSuffix(")"),
              let openParen = text.range(of: " (", options: .backwards) else {
            return text
        }
        let base = String(text[..<openParen.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        let suffixStart = openParen.upperBound
        let suffixEnd = text.index(before: text.endIndex)
        let followUp = suffixStart < suffixEnd ? String(text[suffixStart..<suffixEnd]) : ""
        return followUp.isEmpty ? base : "\(base) \(followUp)"
    }

    private func isFollowUpOrEllipticalQuery(_ query: String, nouns: Set<String>) -> Bool {
        let lower = query.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let words = lower.split(separator: " ")
        let pronouns: Set<String> = [
            "он", "она", "оно", "они", "его", "её", "ее", "их",
            "это", "этого", "этому", "этим", "этом", "том", "там",
            "ещё", "еще", "подробнее"
        ]
        if words.count <= 2 && nouns.isEmpty {
            return true
        }
        if words.contains(where: { pronouns.contains(String($0)) }) && nouns.count <= 1 {
            return true
        }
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

    private func extractMarkdownHeadingBranches(from text: String) -> [SemanticBranch] {
        var result: [SemanticBranch] = []
        let lines = text.components(separatedBy: .newlines)

        var currentTitle = "Общие сведения"
        var currentBuffer: [String] = []

        func flushBranch() {
            let body = currentBuffer.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            guard body.count >= 20 else {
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
            } else {
                currentBuffer.append(line)
            }
        }
        flushBranch()
        return result
    }

    private func extractAllLemmas(from text: String) -> Set<String> {
        guard !text.isEmpty else { return [] }
        nlpLock.lock()
        defer { nlpLock.unlock() }

        var result = Set<String>()
        lemmaTagger.string = text
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace, .omitOther]

        lemmaTagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lemma, options: options) { tag, range in
            let rawWord = String(text[range])
            let lemma = (tag?.rawValue ?? rawWord).lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            if lemma.count >= 3 {
                result.insert(lemma)
            }
            return true
        }
        return result
    }

    private func extractNounsAndLemmas(from text: String) -> Set<String> {
        guard !text.isEmpty else { return [] }
        nlpLock.lock()
        defer { nlpLock.unlock() }

        var result = Set<String>()
        lexicalLemmaTagger.string = text
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        lexicalLemmaTagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = lexicalLemmaTagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(text[range])).lowercased()
                if val.count >= 3 {
                    result.insert(val)
                }
            }
            return true
        }
        return result
    }

    private func extractOrderedNouns(from text: String) -> [String] {
        guard !text.isEmpty else { return [] }
        nlpLock.lock()
        defer { nlpLock.unlock() }

        let genericStopNouns: Set<String> = [
            "процесс", "процес", "вопрос", "тема", "вещь", "дело", "случай",
            "момент", "этап", "часть", "вид", "тип", "способ", "метод",
            "пример", "ответ", "слово", "год", "время", "день", "раз",
            "функция", "код", "скрипт", "ошибка", "баг", "план", "список",
            "расчёт", "расчет", "задача", "формула", "разница", "отличие", "падение",
            "цепочка", "шаг", "итог", "величина", "параметр", "значение", "данные"
        ]
        var result: [String] = []
        lexicalLemmaTagger.string = text
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        lexicalLemmaTagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            if tag == .noun {
                let (lemmaTag, _) = lexicalLemmaTagger.tag(at: range.lowerBound, unit: .word, scheme: .lemma)
                let val = (lemmaTag?.rawValue ?? String(text[range])).lowercased()
                if val.count >= 3 && !genericStopNouns.contains(val) && !result.contains(val) {
                    result.append(val)
                }
            }
            return true
        }
        return result
    }

    private func dampedOverlapScore(query: Set<String>, target: Set<String>) -> Double {
        guard !query.isEmpty && !target.isEmpty else { return 0.0 }
        let intersection = query.intersection(target).count
        if intersection == 0 { return 0.0 }

        let queryCoverage = Double(intersection) / Double(max(query.count, 2))
        let jaccard = Double(intersection) / Double(query.union(target).count)
        return (queryCoverage * 0.7) + (jaccard * 0.3)
    }

    private func stripThinkBlocks(from text: String) -> String {
        if let endRange = text.range(of: "</think>") {
            return String(text[endRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if text.hasPrefix("<think>") { return "" }
        return text
    }
}
