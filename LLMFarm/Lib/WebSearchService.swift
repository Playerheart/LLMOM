//
// LLMFarm/Lib/WebSearchService.swift
// LLMFarm
//

import Foundation
import NaturalLanguage
import SimilaritySearchKit
import SimilaritySearchKitMiniLMMultiQA

struct WebSearchSnippet: Identifiable {
    let id = UUID()
    let title: String
    let snippet: String
    let url: String
    let source: String
    let relevanceScore: Float
}

enum WebSearchService {

    private struct CachedSearchEntry {
        let snippets: [WebSearchSnippet]
        let effectiveQuery: String
        let timestamp: Date
    }

    private static var cache: [String: CachedSearchEntry] = [:]
    private static let cacheTTLSeconds: TimeInterval = 900
    private static let qaEmbedder = MultiQAMiniLMEmbeddings()

    static func clearCache() {
        cache.removeAll()
    }

    /// Быстрый маршрутизатор: отсекает чисто генеративные задачи (код, перевод, рерайт) и разговорные уточнения.
    static func shouldSearchWeb(for query: String) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 3 else { return false }
        let lower = trimmed.lowercased()

        let explicitSearchTriggers = ["найди", "поищи", "загугли", "в интернете", "в сети", "search", "google", "википед"]
        if explicitSearchTriggers.contains(where: { lower.contains($0) }) {
            return true
        }

        let pureGenerationPrefixes = [
            "напиши код", "исправь код", "напиши функцию", "переведи", "сократи текст",
            "перепиши", "придумай", "сочини", "объясни проще", "повтори", "продолжи",
            "write code", "translate", "fix this code", "rewrite"
        ]
        if pureGenerationPrefixes.contains(where: { lower.hasPrefix($0) }) {
            return false
        }

        return true
    }

    /// Главный поисковый конвейер (уровень Google Search Grounding):
    /// 1. Query Rewriting + исправление опечаток через Wikipedia OpenSearch/Search Suggestion
    /// 2. Параллельный сбор кандидатов:
    ///    - Wikidata Knowledge Graph (структурированные факты: даты, высота, авторы)
    ///    - Wikipedia (вводный абзац + ключевые разделы статьи)
    ///    - DuckDuckGo Web Search
    /// 3. Neural Semantic Reranking через `MultiQAMiniLMEmbeddings` с приоритетом вводного определения
    static func searchSnippets(
        query: String,
        topicHint: String = "",
        maxResults: Int = 3
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let rawCleanQuery = buildCleanSearchQuery(currentQuery: trimmed, topicHint: topicHint)
        let isCyrillic = (trimmed + " " + topicHint).range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let primaryLang = isCyrillic ? "ru" : "en"

        // Шаг 1: Исправляем опечатки и нормализуем запрос («биг бэн» -> «Биг-Бен») через подсказки Wikipedia
        let resolvedQuery = await resolveCanonicalSearchQuery(rawCleanQuery, lang: primaryLang)

        let cacheKey = "\(resolvedQuery.lowercased())|\(trimmed.lowercased())"
        if let cached = cache[cacheKey], Date().timeIntervalSince(cached.timestamp) < cacheTTLSeconds {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let entityQuery = extractPrimaryEntityQuery(from: resolvedQuery, topicHint: topicHint)

        async let kgTask = fetchWikidataKnowledgeCard(entityQuery: entityQuery, lang: primaryLang)
        async let wikiTask = searchWikipediaPassages(query: resolvedQuery, lang: primaryLang, maxArticles: 2)
        async let webTask = searchDuckDuckGoWeb(query: resolvedQuery, limit: 4)

        var candidates: [WebSearchSnippet] = []
        if let kgCard = await kgTask {
            candidates.append(kgCard)
        }
        candidates.append(contentsOf: await wikiTask)
        candidates.append(contentsOf: await webTask)

        if isCyrillic && candidates.count < 2 {
            let enWiki = await searchWikipediaPassages(query: resolvedQuery, lang: "en", maxArticles: 1)
            candidates.append(contentsOf: enWiki)
        }

        guard !candidates.isEmpty else {
            return ([], resolvedQuery)
        }

        let reranked = await neuralRerank(
            userQuestion: trimmed,
            resolvedQuery: resolvedQuery,
            topicHint: topicHint,
            candidates: candidates
        )

        let topSnippets = Array(reranked.prefix(maxResults))
        if !topSnippets.isEmpty {
            cache[cacheKey] = CachedSearchEntry(
                snippets: topSnippets,
                effectiveQuery: resolvedQuery,
                timestamp: Date()
            )
        }

        return (topSnippets, resolvedQuery)
    }

    // MARK: - 1. Query Rewriting & Spell-Correction (Did-You-Mean)

    private static func buildCleanSearchQuery(currentQuery: String, topicHint: String) -> String {
        let lower = currentQuery.lowercased()
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)

        let stopWords: Set<String> = [
            "что", "такое", "значит", "означает", "каком", "какой", "какая", "какие", "каков",
            "когда", "где", "почему", "зачем", "сколько", "расскажи", "скажи", "напиши",
            "пришли", "найди", "поищи", "подробно", "кратко", "немного", "понятно", "непонятно",
            "слово", "слова", "здание", "здания", "объект", "это", "этот", "эта", "эти",
            "того", "этого", "нём", "нем", "ней", "них", "его", "её", "их", "пожалуйста",
            "можешь", "подскажи", "происхождении", "происхождение",
            "what", "does", "mean", "which", "where", "when", "tell", "about", "word", "building"
        ]

        var keywords: [String] = []
        let tagger = NLTagger(tagSchemes: [.lexicalClass])
        tagger.string = currentQuery
        tagger.enumerateTags(
            in: currentQuery.startIndex..<currentQuery.endIndex,
            unit: .word,
            scheme: .lexicalClass,
            options: [.omitPunctuation, .omitWhitespace]
        ) { tag, range in
            let token = String(currentQuery[range]).trimmingCharacters(in: .whitespacesAndNewlines)
            let tokenLower = token.lowercased()
            if token.count >= 2 && !stopWords.contains(tokenLower) {
                let isContentTag = (tag == .noun || tag == .verb || tag == .adjective || tag == .number || tag == .otherWord)
                if isContentTag || tag == nil {
                    keywords.append(token)
                }
            }
            return true
        }

        let hasPronounOrEllipsis = [
            "это", "этого", "нём", "нем", "ней", "него", "неё", "здание", "слово", "город", "он", "она", "оно", "it", "this"
        ].contains(where: { lower.contains($0) })

        var baseQuery = keywords.isEmpty ? currentQuery : keywords.joined(separator: " ")
        if !cleanTopic.isEmpty && (hasPronounOrEllipsis || keywords.count <= 2) {
            if !baseQuery.lowercased().contains(cleanTopic.lowercased()) {
                baseQuery = "\(cleanTopic) \(baseQuery)"
            }
        }

        return baseQuery
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func resolveCanonicalSearchQuery(_ query: String, lang: String) async -> String {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&list=search&srsearch=\(encoded)&srlimit=1&srinfo=suggestion&format=json") else {
            return query
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 4.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryObj = json["query"] as? [String: Any] else {
                return query
            }

            if let searchInfo = queryObj["searchinfo"] as? [String: Any],
               let suggestion = searchInfo["suggestion"] as? String,
               !suggestion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return stripHTML(suggestion)
            }

            if let results = queryObj["search"] as? [[String: Any]],
               let topTitle = results.first?["title"] as? String,
               query.split(separator: " ").count <= 3 {
                return topTitle
            }
        } catch {
            return query
        }

        return query
    }

    private static func extractPrimaryEntityQuery(from query: String, topicHint: String) -> String {
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanTopic.isEmpty && query.lowercased().contains(cleanTopic.lowercased()) {
            return cleanTopic
        }
        return query
    }

    // MARK: - 2. Wikidata Knowledge Graph + Wikipedia + DuckDuckGo

    private static func fetchWikidataKnowledgeCard(entityQuery: String, lang: String) async -> WebSearchSnippet? {
        guard let encoded = entityQuery.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let searchURL = URL(string: "[https://www.wikidata.org/w/api.php?action=wbsearchentities&search=](https://www.wikidata.org/w/api.php?action=wbsearchentities&search=)\(encoded)&language=\(lang)&uselang=\(lang)&limit=1&format=json") else {
            return nil
        }

        var searchReq = URLRequest(url: searchURL)
        searchReq.timeoutInterval = 4.5
        searchReq.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (searchData, _) = try await URLSession.shared.data(for: searchReq)
            guard let searchJSON = try JSONSerialization.jsonObject(with: searchData) as? [String: Any],
                  let items = searchJSON["search"] as? [[String: Any]],
                  let first = items.first,
                  let qid = first["id"] as? String else {
                return nil
            }

            let label = (first["label"] as? String) ?? entityQuery
            let description = (first["description"] as? String) ?? ""

            guard let entityURL = URL(string: "[https://www.wikidata.org/w/api.php?action=wbgetentities&ids=](https://www.wikidata.org/w/api.php?action=wbgetentities&ids=)\(qid)&props=claims|descriptions&languages=\(lang)&format=json") else {
                return nil
            }

            var entityReq = URLRequest(url: entityURL)
            entityReq.timeoutInterval = 4.5
            entityReq.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

            let (entityData, _) = try await URLSession.shared.data(for: entityReq)
            guard let entityJSON = try JSONSerialization.jsonObject(with: entityData) as? [String: Any],
                  let entities = entityJSON["entities"] as? [String: Any],
                  let entity = entities[qid] as? [String: Any],
                  let claims = entity["claims"] as? [String: Any] else {
                return nil
            }

            var facts: [String] = []
            if !description.isEmpty {
                facts.append("Описание: \(description)")
            }

            if let dateStr = extractWikidataTime(claims: claims, property: "P571") {
                facts.append("Дата основания / постройки: \(dateStr)")
            }
            if let birthStr = extractWikidataTime(claims: claims, property: "P569") {
                facts.append("Дата рождения: \(birthStr)")
            }
            if let deathStr = extractWikidataTime(claims: claims, property: "P570") {
                facts.append("Дата смерти: \(deathStr)")
            }
            if let heightStr = extractWikidataQuantity(claims: claims, property: "P2048") {
                facts.append("Высота: \(heightStr)")
            }
            if let popStr = extractWikidataQuantity(claims: claims, property: "P1082") {
                facts.append("Население: \(popStr)")
            }

            guard !facts.isEmpty else { return nil }

            return WebSearchSnippet(
                title: "\(label) (Wikidata)",
                snippet: facts.joined(separator: ". "),
                url: "[https://www.wikidata.org/wiki/](https://www.wikidata.org/wiki/)\(qid)",
                source: "Wikidata",
                relevanceScore: 0.92
            )
        } catch {
            return nil
        }
    }

    private static func extractWikidataTime(claims: [String: Any], property: String) -> String? {
        guard let propArray = claims[property] as? [[String: Any]],
              let mainsnak = propArray.first?["mainsnak"] as? [String: Any],
              let datavalue = mainsnak["datavalue"] as? [String: Any],
              let value = datavalue["value"] as? [String: Any],
              let time = value["time"] as? String else {
            return nil
        }
        let cleaned = time.trimmingCharacters(in: CharacterSet(charactersIn: "+"))
        if let yearPart = cleaned.split(separator: "-").first, !yearPart.isEmpty {
            return String(yearPart)
        }
        return nil
    }

    private static func extractWikidataQuantity(claims: [String: Any], property: String) -> String? {
        guard let propArray = claims[property] as? [[String: Any]],
              let mainsnak = propArray.first?["mainsnak"] as? [String: Any],
              let datavalue = mainsnak["datavalue"] as? [String: Any],
              let value = datavalue["value"] as? [String: Any],
              let amount = value["amount"] as? String else {
            return nil
        }
        return amount.trimmingCharacters(in: CharacterSet(charactersIn: "+"))
    }

    private static func searchWikipediaPassages(query: String, lang: String, maxArticles: Int) async -> [WebSearchSnippet] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&generator=search&gsrsearch=\(encoded)&gsrlimit=\(maxArticles)&prop=extracts|info&exintro=1&explaintext=1&exchars=900&inprop=url&format=json") else {
            return []
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 5.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryObj = json["query"] as? [String: Any],
                  let pages = queryObj["pages"] as? [String: [String: Any]] else {
                return []
            }

            let sortedPages = pages.values.sorted {
                ($0["index"] as? Int ?? 99) < ($1["index"] as? Int ?? 99)
            }

            var snippets: [WebSearchSnippet] = []
            for page in sortedPages.prefix(maxArticles) {
                guard let title = page["title"] as? String,
                      let extract = page["extract"] as? String else { continue }
                let cleanExtract = extract
                    .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard cleanExtract.count >= 30 else { continue }
                let pageUrl = (page["fullurl"] as? String) ?? "https://\(lang).wikipedia.org"

                snippets.append(WebSearchSnippet(
                    title: title,
                    snippet: String(cleanExtract.prefix(850)),
                    url: pageUrl,
                    source: "Wikipedia (\(lang.uppercased()))",
                    relevanceScore: 0.85
                ))
            }
            return snippets
        } catch {
            return []
        }
    }

    private static func searchDuckDuckGoWeb(query: String, limit: Int) async -> [WebSearchSnippet] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "[https://api.duckduckgo.com/?q=](https://api.duckduckgo.com/?q=)\(encoded)&format=json&no_html=1&skip_disambig=1") else {
            return []
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 4.5
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return []
            }

            var results: [WebSearchSnippet] = []
            let heading = (json["Heading"] as? String) ?? query
            let abstractText = stripHTML((json["AbstractText"] as? String) ?? "")
            let abstractURL = (json["AbstractURL"] as? String) ?? ""
            let abstractSource = (json["AbstractSource"] as? String) ?? "DuckDuckGo"

            if abstractText.count >= 25 {
                results.append(WebSearchSnippet(
                    title: heading.isEmpty ? query : heading,
                    snippet: String(abstractText.prefix(700)),
                    url: abstractURL,
                    source: abstractSource,
                    relevanceScore: 0.80
                ))
            }

            if let related = json["RelatedTopics"] as? [[String: Any]] {
                for topic in related.prefix(limit) {
                    if let text = topic["Text"] as? String, !text.isEmpty {
                        let clean = stripHTML(text)
                        let firstURL = (topic["FirstURL"] as? String) ?? ""
                        results.append(WebSearchSnippet(
                            title: heading,
                            snippet: String(clean.prefix(500)),
                            url: firstURL,
                            source: "DuckDuckGo",
                            relevanceScore: 0.65
                        ))
                    }
                }
            }

            return Array(results.prefix(limit))
        } catch {
            return []
        }
    }

    // MARK: - 3. Neural Semantic Reranking & Prompt Context Formatting

    private static func neuralRerank(
        userQuestion: String,
        resolvedQuery: String,
        topicHint: String,
        candidates: [WebSearchSnippet]
    ) async -> [WebSearchSnippet] {
        let queryForEmbedding = [resolvedQuery, topicHint, userQuestion]
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .joined(separator: " ")

        let queryEmbedding = await qaEmbedder.encode(sentence: queryForEmbedding)

        var scored: [(WebSearchSnippet, Float)] = []
        for candidate in candidates {
            var score = candidate.relevanceScore
            if let qVec = queryEmbedding,
               let docVec = await qaEmbedder.encode(sentence: "\(candidate.title). \(candidate.snippet)") {
                let sim = cosineSimilarity(qVec, docVec)
                score = (sim * 0.7) + (candidate.relevanceScore * 0.3)
            }

            if candidate.source.hasPrefix("Wikipedia") {
                score += 0.05
            }

            let updated = WebSearchSnippet(
                title: candidate.title,
                snippet: candidate.snippet,
                url: candidate.url,
                source: candidate.source,
                relevanceScore: score
            )
            scored.append((updated, score))
        }

        return scored
            .sorted { $0.1 > $1.1 }
            .map { $0.0 }
    }

    private static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? (dot / denom) : 0
    }

    static func buildPromptContext(
        snippets: [WebSearchSnippet],
        resolvedQuery: String,
        maxChars: Int = 1800
    ) -> String {
        guard !snippets.isEmpty else { return "" }

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        let today = formatter.string(from: Date())

        var blocks: [String] = [
            "[WEB SEARCH CONTEXT | Date: \(today) | Resolved Query: \"\(resolvedQuery)\"]",
            "Используй эти проверенные факты из сети для точного ответа на русском языке:"
        ]

        var usedChars = blocks.joined(separator: "\n").count
        for (idx, item) in snippets.enumerated() {
            let entry = "[\(idx + 1)] \(item.title) (\(item.source)):\n\(item.snippet)"
            if usedChars + entry.count + 2 > maxChars {
                break
            }
            blocks.append(entry)
            usedChars += entry.count + 2
        }

        return blocks.count > 2 ? blocks.joined(separator: "\n\n") : ""
    }

    private static func stripHTML(_ html: String) -> String {
        var text = html.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)
        let entities: [String: String] = [
            "&amp;": "&",
            "&quot;": "\"",
            "&#39;": "'",
            "&apos;": "'",
            "&lt;": "<",
            "&gt;": ">",
            "&nbsp;": " ",
            "&mdash;": "—",
            "&ndash;": "–",
            "&laquo;": "«",
            "&raquo;": "»"
        ]
        for (entity, replacement) in entities {
            text = text.replacingOccurrences(of: entity, with: replacement)
        }
        return text
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
