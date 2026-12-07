//
//  LLMFarm/Lib/WebSearchService.swift
//  LLMFarm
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

    /// Ленивый экземпляр нейросетевой QA-модели эмбеддингов (уже встроена в приложение)
    /// для семантического переранжирования найденных веб-абзацев.
    private static let qaEmbedder = MultiQAMiniLMEmbeddings()

    static func clearCache() {
        cache.removeAll()
    }

    /// Проверяет, нужен ли для данного запроса выход в интернет (быстрый Intent Router).
    static func shouldSearchWeb(for query: String) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 3 else { return false }
        let lower = trimmed.lowercased()

        // Явные команды пользователя
        let explicitSearchTriggers = ["найди", "поищи", "загугли", "в интернете", "в сети", "search", "google", "википед"]
        if explicitSearchTriggers.contains(where: { lower.contains($0) }) {
            return true
        }

        // Задачи, которые решаются самой моделью без интернета (код, перевод, стилистика, простая математика)
        let pureGenerationPrefixes = [
            "напиши код", "исправь код", "напиши функцию", "переведи", "сократи текст",
            "перепиши", "придумай", "сочини", "write code", "translate", "fix this code"
        ]
        if pureGenerationPrefixes.contains(where: { lower.hasPrefix($0) }) {
            return false
        }

        return true
    }

    /// Главный поисковый конвейер (уровень Google Search Grounding):
    /// 1. Query Rewriting с учётом темы диалога (`topicHint`)
    /// 2. Параллельный сбор кандидатов:
    ///    - Wikidata Knowledge Graph (структурированные факты: даты, высота, авторы, локации)
    ///    - Wikipedia (полные статьи + нарезка на смысловые чанки)
    ///    - DuckDuckGo Web Search
    /// 3. Neural Semantic Reranking через `MultiQAMiniLMEmbeddings` (вопрос <-> абзац)
    static func searchSnippets(
        query: String,
        topicHint: String = "",
        maxResults: Int = 3
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let effectiveQuery = buildCleanSearchQuery(currentQuery: trimmed, topicHint: topicHint)
        let cacheKey = "\(effectiveQuery.lowercased())|\(trimmed.lowercased())"
        if let cached = cache[cacheKey], Date().timeIntervalSince(cached.timestamp) < cacheTTLSeconds {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let isCyrillic = (trimmed + " " + topicHint).range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let primaryLang = isCyrillic ? "ru" : "en"

        // Выделяем главную сущность для Wikidata Knowledge Graph (например, "Биг-Бен")
        let entityQuery = extractPrimaryEntityQuery(from: effectiveQuery, topicHint: topicHint)

        async let kgTask = fetchWikidataKnowledgeCard(entityQuery: entityQuery, lang: primaryLang)
        async let wikiTask = searchWikipediaPassages(query: effectiveQuery, lang: primaryLang, maxArticles: 2)
        async let webTask = searchDuckDuckGoWeb(query: effectiveQuery, limit: 4)

        var candidates: [WebSearchSnippet] = []
        if let kgCard = await kgTask {
            candidates.append(kgCard)
        }
        candidates.append(contentsOf: await wikiTask)
        candidates.append(contentsOf: await webTask)

        // Если на русском языке кандидатов мало или они слабые, делаем кросс-языковой запрос в EN Wikipedia
        if isCyrillic && candidates.count < 2 {
            let enWiki = await searchWikipediaPassages(query: effectiveQuery, lang: "en", maxArticles: 1)
            candidates.append(contentsOf: enWiki)
        }

        guard !candidates.isEmpty else {
            return ([], effectiveQuery)
        }

        // Нейросетевое семантическое переранжирование: сравниваем исходный вопрос пользователя
        // с каждым найденным абзацем через MultiQAMiniLMEmbeddings
        let reranked = await neuralRerank(
            userQuestion: trimmed,
            topicHint: topicHint,
            candidates: candidates
        )

        let topSnippets = Array(reranked.prefix(maxResults))
        if !topSnippets.isEmpty {
            cache[cacheKey] = CachedSearchEntry(
                snippets: topSnippets,
                effectiveQuery: effectiveQuery,
                timestamp: Date()
            )
        }

        return (topSnippets, effectiveQuery)
    }

    // MARK: - 1. Query Rewriting & Entity Resolution

    private static func buildCleanSearchQuery(currentQuery: String, topicHint: String) -> String {
        let lower = currentQuery.lowercased()
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)

        let stopWords: Set<String> = [
            "что", "такое", "значит", "означает", "каком", "какой", "какая", "какие", "каков",
            "когда", "где", "почему", "зачем", "сколько", "расскажи", "скажи", "напиши",
            "пришли", "найди", "поищи", "подробно", "кратко", "слово", "слова", "здание",
            "здания", "объект", "это", "этот", "эта", "эти", "того", "этого", "нём", "нем",
            "ней", "них", "его", "её", "их", "пожалуйста", "можешь", "подскажи",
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
            guard token.count >= 2, !stopWords.contains(tokenLower) else { return true }

            let keep: Bool
            switch tag {
            case .noun, .otherWord, .number:
                keep = true
            case .adjective:
                keep = token.first?.isUppercase == true || token.count >= 5
            case .verb, .participle:
                // Сохраняем смысловые глаголы действия («построено», «основан», «изобрел»), отсекая «расскажи», «скажи»
                keep = token.count >= 6
            default:
                keep = token.first?.isUppercase == true || token.contains("-")
            }

            if keep && !keywords.contains(where: { $0.lowercased() == tokenLower }) {
                keywords.append(token)
            }
            return true
        }

        let anaphoraMarkers = [
            "это слово", "этого слова", "о нем", "о нём", "о ней", "о них",
            "его ", "её ", "их ", "это здание", "эта башня", "этот город", "эта страна",
            "в каком году", "когда оно", "когда он", "когда она", "какая высота",
            "this word", "about it", "this building", "what year was it"
        ]
        let needsTopicContext = anaphoraMarkers.contains { lower.contains($0) }
            || !keywords.contains(where: { $0.first?.isUppercase == true || $0.contains("-") })

        if needsTopicContext && !cleanTopic.isEmpty {
            let topicLower = cleanTopic.lowercased()
            let filteredKeywords = keywords.filter { !topicLower.contains($0.lowercased()) }
            return filteredKeywords.isEmpty
                ? cleanTopic
                : "\(cleanTopic) \(filteredKeywords.prefix(3).joined(separator: " "))"
        }

        return keywords.isEmpty ? currentQuery : keywords.prefix(5).joined(separator: " ")
    }

    private static func extractPrimaryEntityQuery(from effectiveQuery: String, topicHint: String) -> String {
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanTopic.isEmpty {
            return cleanTopic
        }
        // Берём слова с заглавной буквы или первые 2–3 ключевых слова
        let words = effectiveQuery.split(separator: " ").map(String.init)
        let capitalized = words.filter { $0.first?.isUppercase == true || $0.contains("-") }
        if !capitalized.isEmpty {
            return capitalized.prefix(3).joined(separator: " ")
        }
        return words.prefix(3).joined(separator: " ")
    }

    // MARK: - 2. Wikidata Knowledge Graph (структурированные факты: даты, размеры, авторы)

    private static func fetchWikidataKnowledgeCard(entityQuery: String, lang: String) async -> WebSearchSnippet? {
        let trimmed = entityQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 2 else { return nil }

        var searchComps = URLComponents(string: "https://www.wikidata.org/w/api.php")
        searchComps?.queryItems = [
            URLQueryItem(name: "action", value: "wbsearchentities"),
            URLQueryItem(name: "search", value: trimmed),
            URLQueryItem(name: "language", value: lang),
            URLQueryItem(name: "uselang", value: lang),
            URLQueryItem(name: "limit", value: "1"),
            URLQueryItem(name: "format", value: "json")
        ]

        guard let searchURL = searchComps?.url else { return nil }
        var req = URLRequest(url: searchURL)
        req.timeoutInterval = 5.0
        req.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: req)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let results = json["search"] as? [[String: Any]],
                  let top = results.first,
                  let qid = top["id"] as? String else {
                return nil
            }

            let label = (top["label"] as? String) ?? trimmed
            let desc = (top["description"] as? String) ?? ""

            var entityComps = URLComponents(string: "https://www.wikidata.org/w/api.php")
            entityComps?.queryItems = [
                URLQueryItem(name: "action", value: "wbgetentities"),
                URLQueryItem(name: "ids", value: qid),
                URLQueryItem(name: "props", value: "claims"),
                URLQueryItem(name: "format", value: "json")
            ]
            guard let entityURL = entityComps?.url else { return nil }
            var eReq = URLRequest(url: entityURL)
            eReq.timeoutInterval = 5.0
            eReq.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

            let (eData, _) = try await URLSession.shared.data(for: eReq)
            guard let eJson = try JSONSerialization.jsonObject(with: eData) as? [String: Any],
                  let entities = eJson["entities"] as? [String: Any],
                  let entityObj = entities[qid] as? [String: Any],
                  let claims = entityObj["claims"] as? [String: Any] else {
                return nil
            }

            var factLines: [String] = []
            if !desc.isEmpty {
                factLines.append("Описание: \(desc).")
            }

            // Ключевые свойства Knowledge Graph:
            // P571 = дата основания/постройки, P580 = начало, P582 = окончание, P1619 = официальное открытие
            // P2048 = высота, P2043 = длина, P2046 = площадь, P1082 = население, P569 = дата рождения, P570 = дата смерти
            let trackedProps: [(pid: String, title: String)] = [
                ("P571", "Дата создания / постройки"),
                ("P1619", "Официальное открытие"),
                ("P580", "Дата начала"),
                ("P582", "Дата окончания"),
                ("P2048", "Высота"),
                ("P2043", "Длина"),
                ("P2046", "Площадь"),
                ("P1082", "Население"),
                ("P569", "Дата рождения"),
                ("P570", "Дата смерти")
            ]

            for prop in trackedProps {
                if let val = extractClaimDisplayValue(claims[prop.pid]) {
                    factLines.append("\(prop.title): \(val)")
                }
            }

            guard factLines.count >= 2 else { return nil }

            return WebSearchSnippet(
                title: "\(label) (Карточка фактов)",
                snippet: factLines.joined(separator: "\n"),
                url: "https://www.wikidata.org/wiki/\(qid)",
                source: "Wikidata KG",
                relevanceScore: 0.92
            )
        } catch {
            return nil
        }
    }

    private static func extractClaimDisplayValue(_ rawClaim: Any?) -> String? {
        guard let statements = rawClaim as? [[String: Any]],
              let first = statements.first,
              let mainsnak = first["mainsnak"] as? [String: Any],
              let datavalue = mainsnak["datavalue"] as? [String: Any],
              let type = datavalue["type"] as? String else {
            return nil
        }

        if type == "time", let valDict = datavalue["value"] as? [String: Any], let timeStr = valDict["time"] as? String {
            // Формат Wikidata: "+1859-05-31T00:00:00Z"
            let cleaned = timeStr.trimmingCharacters(in: CharacterSet(charactersIn: "+"))
            if let tIdx = cleaned.firstIndex(of: "T") {
                let datePart = String(cleaned[..<tIdx])
                let parts = datePart.split(separator: "-")
                if parts.count == 3 {
                    let year = String(parts[0])
                    let month = String(parts[1])
                    let day = String(parts[2])
                    if month == "00" { return "\(year) год" }
                    if day == "00" { return "\(month).\(year)" }
                    return "\(day).\(month).\(year)"
                }
                return datePart
            }
        } else if type == "quantity", let valDict = datavalue["value"] as? [String: Any], let amount = valDict["amount"] as? String {
            let num = amount.trimmingCharacters(in: CharacterSet(charactersIn: "+"))
            let unit = (valDict["unit"] as? String) ?? ""
            if unit.hasSuffix("Q11573") { return "\(num) м" }
            if unit.hasSuffix("Q828224") { return "\(num) км" }
            if unit.hasSuffix("Q11570") { return "\(num) кг" }
            return num
        }
        return nil
    }

    // MARK: - 3. Wikipedia Full-Text Chunking (все абзацы статьи идут на нейросетевой отбор)

    private static func searchWikipediaPassages(query: String, lang: String, maxArticles: Int) async -> [WebSearchSnippet] {
        var components = URLComponents(string: "https://\(lang).wikipedia.org/w/api.php")
        components?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "list", value: "search"),
            URLQueryItem(name: "srsearch", value: query),
            URLQueryItem(name: "srlimit", value: String(maxArticles)),
            URLQueryItem(name: "utf8", value: "1"),
            URLQueryItem(name: "format", value: "json")
        ]

        guard let url = components?.url else { return [] }
        var request = URLRequest(url: url)
        request.timeoutInterval = 7.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryDict = json["query"] as? [String: Any],
                  let searchArray = queryDict["search"] as? [[String: Any]] else {
                return []
            }

            var candidates: [WebSearchSnippet] = []
            for item in searchArray.prefix(maxArticles) {
                guard let title = item["title"] as? String else { continue }
                let encodedTitle = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
                let articleURL = "https://\(lang).wikipedia.org/wiki/\(encodedTitle)"

                if let fullText = await fetchWikipediaFullPlainText(lang: lang, title: title), !fullText.isEmpty {
                    let paragraphs = fullText
                        .components(separatedBy: "\n")
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { $0.count >= 50 && !$0.hasPrefix("=") }

                    // Берём вводный абзац + до 14 ключевых абзацев статьи, чтобы нейросеть сама выбрала лучший
                    for p in paragraphs.prefix(15) {
                        let clipped = p.count > 550 ? String(p.prefix(550)) + "…" : p
                        candidates.append(WebSearchSnippet(
                            title: title,
                            snippet: clipped,
                            url: articleURL,
                            source: "Wikipedia (\(lang.uppercased()))",
                            relevanceScore: 0.0
                        ))
                    }
                } else {
                    let cleanSnippet = stripHTML((item["snippet"] as? String) ?? "")
                    if !cleanSnippet.isEmpty {
                        candidates.append(WebSearchSnippet(
                            title: title,
                            snippet: cleanSnippet,
                            url: articleURL,
                            source: "Wikipedia (\(lang.uppercased()))",
                            relevanceScore: 0.0
                        ))
                    }
                }
            }
            return candidates
        } catch {
            return []
        }
    }

    private static func fetchWikipediaFullPlainText(lang: String, title: String) async -> String? {
        var components = URLComponents(string: "https://\(lang).wikipedia.org/w/api.php")
        components?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "prop", value: "extracts"),
            URLQueryItem(name: "explaintext", value: "1"),
            URLQueryItem(name: "exchars", value: "12000"),
            URLQueryItem(name: "titles", value: title),
            URLQueryItem(name: "format", value: "json")
        ]
        guard let url = components?.url else { return nil }
        var request = URLRequest(url: url)
        request.timeoutInterval = 6.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryDict = json["query"] as? [String: Any],
                  let pages = queryDict["pages"] as? [String: Any] else {
                return nil
            }
            for (_, pageVal) in pages {
                if let pageDict = pageVal as? [String: Any],
                   let extract = pageDict["extract"] as? String,
                   !extract.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return extract
                }
            }
            return nil
        } catch {
            return nil
        }
    }

    // MARK: - 4. DuckDuckGo Web Search

    private static func searchDuckDuckGoWeb(query: String, limit: Int) async -> [WebSearchSnippet] {
        guard let url = URL(string: "https://html.duckduckgo.com/html/") else { return [] }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 6.0
        request.setValue("application/x-www-form-urlencoded; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.setValue("Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1", forHTTPHeaderField: "User-Agent")

        let encodedQuery = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? query
        request.httpBody = "q=\(encodedQuery)".data(using: .utf8)

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let html = String(data: data, encoding: .utf8), !html.isEmpty else {
                return []
            }
            return parseDuckDuckGoLiteHTML(html, limit: limit)
        } catch {
            return []
        }
    }

    private static func parseDuckDuckGoLiteHTML(_ html: String, limit: Int) -> [WebSearchSnippet] {
        var results: [WebSearchSnippet] = []
        let nsHTML = html as NSString

        let titlePattern = "<a[^>]*class=\"result__a\"[^>]*href=\"([^\"]+)\"[^>]*>([\\s\\S]*?)</a>"
        let snippetPattern = "<a[^>]*class=\"result__snippet\"[^>]*>([\\s\\S]*?)</a>|<div[^>]*class=\"result__snippet\"[^>]*>([\\s\\S]*?)</div>"

        guard let titleRegex = try? NSRegularExpression(pattern: titlePattern, options: .caseInsensitive),
              let snippetRegex = try? NSRegularExpression(pattern: snippetPattern, options: .caseInsensitive) else {
            return []
        }

        let titleMatches = titleRegex.matches(in: html, range: NSRange(location: 0, length: nsHTML.length))
        let snippetMatches = snippetRegex.matches(in: html, range: NSRange(location: 0, length: nsHTML.length))

        let count = min(titleMatches.count, limit)
        for i in 0..<count {
            let tMatch = titleMatches[i]
            guard tMatch.numberOfRanges >= 3 else { continue }
            let rawHref = nsHTML.substring(with: tMatch.range(at: 1))
            let rawTitle = nsHTML.substring(with: tMatch.range(at: 2))

            let cleanTitle = stripHTML(rawTitle)
            let resolvedURL = resolveDuckDuckGoRedirect(rawHref)
            let host = URL(string: resolvedURL)?.host?.replacingOccurrences(of: "^www\\.", with: "", options: .regularExpression) ?? "Web"

            var cleanSnippet = ""
            if i < snippetMatches.count {
                let sMatch = snippetMatches[i]
                for groupIdx in 1..<sMatch.numberOfRanges {
                    let r = sMatch.range(at: groupIdx)
                    if r.location != NSNotFound {
                        cleanSnippet = stripHTML(nsHTML.substring(with: r))
                        if !cleanSnippet.isEmpty { break }
                    }
                }
            }

            if !cleanTitle.isEmpty && !cleanSnippet.isEmpty {
                results.append(WebSearchSnippet(
                    title: cleanTitle,
                    snippet: cleanSnippet,
                    url: resolvedURL,
                    source: host,
                    relevanceScore: 0.0
                ))
            }
        }

        return results
    }

    private static func resolveDuckDuckGoRedirect(_ href: String) -> String {
        var link = href.replacingOccurrences(of: "&amp;", with: "&")
        if link.hasPrefix("//") {
            link = "https:" + link
        }
        if let comps = URLComponents(string: link),
           let uddg = comps.queryItems?.first(where: { $0.name == "uddg" })?.value,
           !uddg.isEmpty {
            return uddg
        }
        return link
    }

    // MARK: - 5. Neural Semantic Reranker (MultiQAMiniLMEmbeddings + Cosine Similarity)

    private static func neuralRerank(
        userQuestion: String,
        topicHint: String,
        candidates: [WebSearchSnippet]
    ) async -> [WebSearchSnippet] {
        let contextualQuestion = topicHint.isEmpty
            ? userQuestion
            : "\(topicHint): \(userQuestion)"

        let questionEmbedding = await qaEmbedder.encode(sentence: contextualQuestion)

        var scored: [WebSearchSnippet] = []
        var seenTexts: Set<String> = []

        for item in candidates {
            let dedupKey = String(item.snippet.prefix(120)).lowercased()
            if seenTexts.contains(dedupKey) { continue }
            seenTexts.insert(dedupKey)

            let passageText = "\(item.title). \(item.snippet)"
            var simScore: Float = item.relevanceScore

            if let qEmb = questionEmbedding,
               let pEmb = await qaEmbedder.encode(sentence: passageText) {
                let cosine = cosineSimilarity(qEmb, pEmb)
                // Wikidata Knowledge Card сохраняет базовый приоритет + семантический вклад
                simScore = item.source == "Wikidata KG"
                    ? max(cosine + 0.15, 0.72)
                    : cosine
            }

            // Отсекаем явный шум, не имеющий смысловой связи с вопросом
            if simScore >= 0.34 {
                scored.append(WebSearchSnippet(
                    title: item.title,
                    snippet: item.snippet,
                    url: item.url,
                    source: item.source,
                    relevanceScore: simScore
                ))
            }
        }

        // Сортируем по семантической близости, но стараемся не брать 3 куска только из одной статьи, если есть другие хорошие
        let sorted = scored.sorted { $0.relevanceScore > $1.relevanceScore }
        var finalSelection: [WebSearchSnippet] = []
        var perTitleCount: [String: Int] = [:]

        for item in sorted {
            let count = perTitleCount[item.title, default: 0]
            if count < 2 {
                finalSelection.append(item)
                perTitleCount[item.title] = count + 1
            }
            if finalSelection.count >= 4 { break }
        }

        return finalSelection
    }

    private static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        let len = min(a.count, b.count)
        guard len > 0 else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<len {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? (dot / denom) : 0
    }

    private static func stripHTML(_ html: String) -> String {
        var text = html.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        text = text.replacingOccurrences(of: "&quot;", with: "\"")
        text = text.replacingOccurrences(of: "&amp;", with: "&")
        text = text.replacingOccurrences(of: "&lt;", with: "<")
        text = text.replacingOccurrences(of: "&gt;", with: ">")
        text = text.replacingOccurrences(of: "&#039;", with: "'")
        text = text.replacingOccurrences(of: "&#x27;", with: "'")
        text = text.replacingOccurrences(of: "&nbsp;", with: " ")
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
