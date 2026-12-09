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

    /// Определяет, требуется ли МГНОВЕННЫЙ поиск до запуска модели (явная команда пользователя, погода, курсы, свежие новости).
    /// Для остальных вопросов (общие знания, наука, кулинария, диалог) модель сначала отвечает сама и при необходимости вызывает `[SEARCH: ...]`.
    static func requiresImmediateSearch(for query: String) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 4 else { return false }
        let lower = trimmed.lowercased()

        // Исключаем мета-реплики и запрет поиска («не ищи в интернете», «я не шутила» и т.д.)
        let negativeSearchPhrases = [
            "не ищи", "не надо искать", "без интернета", "сам ответь", "своими словами"
        ]
        if negativeSearchPhrases.contains(where: { lower.contains($0) }) {
            return false
        }

        let explicitOrRealtimeTriggers = [
            "найди ", "поищи ", "загугли", "в интернете", "в сети", "search ", "google ",
            "новости", "сегодня", "вчера", "сейчас", "курс доллар", "курс евро", "курс тенге", "курс рубл",
            "погода", "прогноз погоды", "сколько стоит", "цена на", "когда вышел", "расписание"
        ]
        return explicitOrRealtimeTriggers.contains(where: { lower.contains($0) })
    }

    /// Обратная совместимость
    static func shouldSearchWeb(for query: String) -> Bool {
        return requiresImmediateSearch(for: query)
    }

    /// Главный поисковый конвейер:
    /// 1. Если запрос сгенерирован самой моделью (`isModelGeneratedQuery == true`), используем его напрямую без искажения `NLTagger`
    /// 2. Параллельный сбор кандидатов:
    ///    - Реальный веб-поиск по страницам интернета (DuckDuckGo HTML SERP)
    ///    - Wikidata Knowledge Graph (структурированные факты: даты, высота, авторы)
    ///    - Wikipedia (вводный абзац + ключевые разделы статьи)
    ///    - DuckDuckGo Instant Answer API
    /// 3. Гибридный реранкинг (русские леммы NLTagger + точные совпадения + эмбеддинги)
    static func searchSnippets(
        query: String,
        topicHint: String = "",
        maxResults: Int = 4,
        isModelGeneratedQuery: Bool = false
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let rawCleanQuery = isModelGeneratedQuery
            ? trimmed
            : buildCleanSearchQuery(currentQuery: trimmed, topicHint: topicHint)
        let isCyrillic = (trimmed + " " + topicHint).range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let primaryLang = isCyrillic ? "ru" : "en"

        let resolvedQuery = isModelGeneratedQuery
            ? rawCleanQuery
            : await resolveCanonicalSearchQuery(rawCleanQuery, lang: primaryLang)

        let cacheKey = "\(resolvedQuery.lowercased())|\(trimmed.lowercased())"
        if let cached = cache[cacheKey], Date().timeIntervalSince(cached.timestamp) < cacheTTLSeconds {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let entityQuery = extractPrimaryEntityQuery(from: resolvedQuery, topicHint: topicHint)
        let serpQuery = isModelGeneratedQuery
            ? rawCleanQuery
            : buildSerpQuery(currentQuery: rawCleanQuery, resolvedQuery: resolvedQuery, topicHint: topicHint)

        async let liveWebTask = searchLiveWebPages(query: serpQuery, isCyrillic: isCyrillic, limit: 5)
        async let kgTask = fetchWikidataKnowledgeCard(entityQuery: entityQuery, lang: primaryLang)
        async let wikiTask = searchWikipediaPassages(query: resolvedQuery, lang: primaryLang, maxArticles: 2)
        async let ddgApiTask = searchDuckDuckGoInstant(query: resolvedQuery, limit: 3)

        var candidates: [WebSearchSnippet] = []
        candidates.append(contentsOf: await liveWebTask)
        if let kgCard = await kgTask {
            candidates.append(kgCard)
        }
        candidates.append(contentsOf: await wikiTask)
        candidates.append(contentsOf: await ddgApiTask)

        if isCyrillic && candidates.count < 2 {
            let enWiki = await searchWikipediaPassages(query: resolvedQuery, lang: "en", maxArticles: 1)
            candidates.append(contentsOf: enWiki)
        }

        let deduplicated = deduplicateSnippets(candidates)
        guard !deduplicated.isEmpty else {
            return ([], resolvedQuery)
        }

        let reranked = await hybridRerank(
            userQuestion: trimmed,
            resolvedQuery: resolvedQuery,
            topicHint: topicHint,
            candidates: deduplicated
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

    // MARK: - 1. Query Rewriting & Spell-Correction

    private static func buildSerpQuery(currentQuery: String, resolvedQuery: String, topicHint: String) -> String {
        let cleanCurrent = currentQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanTopic.isEmpty && cleanCurrent.split(separator: " ").count <= 3 &&
            !cleanCurrent.lowercased().contains(cleanTopic.lowercased()) {
            return "\(cleanTopic) \(cleanCurrent)"
        }
        return cleanCurrent.count >= 4 ? cleanCurrent : resolvedQuery
    }

    private static func buildCleanSearchQuery(currentQuery: String, topicHint: String) -> String {
        let lower = currentQuery.lowercased()
        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)

        let stopWords: Set<String> = [
            "что", "такое", "значит", "означает", "каком", "какой", "какая", "какие", "каков",
            "когда", "где", "почему", "зачем", "сколько", "расскажи", "скажи", "напиши",
            "пришли", "найди", "поищи", "подробно", "кратко", "немного", "понятно", "непонятно",
            "слово", "слова", "здание", "здания", "объект", "это", "этот", "эта", "эти",
            "того", "этого", "нём", "нем", "ней", "них", "его", "её", "их", "пожалуйста",
            "можешь", "подскажи", "происхождении", "происхождение", "выше", "были", "было", "был",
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

        let trimmedKeywords = Array(keywords.prefix(6))
        var baseQuery = trimmedKeywords.isEmpty ? currentQuery : trimmedKeywords.joined(separator: " ")
        if !cleanTopic.isEmpty && (hasPronounOrEllipsis || trimmedKeywords.count <= 2) {
            if !baseQuery.lowercased().contains(cleanTopic.lowercased()) {
                baseQuery = "\(cleanTopic) \(baseQuery)"
            }
        }

        return baseQuery
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func resolveCanonicalSearchQuery(_ query: String, lang: String) async -> String {
        let lower = query.lowercased()
        let timeSensitiveMarkers = ["сегодня", "вчера", "сейчас", "курс", "погода", "новости", "цена", "2025", "2026", "today", "news", "price", "weather"]
        if timeSensitiveMarkers.contains(where: { lower.contains($0) }) {
            return query
        }

        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&list=search&srsearch=\(encoded)&srlimit=1&srinfo=suggestion&format=json") else {
            return query
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 3.5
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

    // MARK: - 2. Реальный веб-поиск (DuckDuckGo HTML SERP)

    private static func searchLiveWebPages(query: String, isCyrillic: Bool, limit: Int) async -> [WebSearchSnippet] {
        guard let url = URL(string: "https://html.duckduckgo.com/html/") else {
            return []
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 6.5
        request.setValue("application/x-www-form-urlencoded; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.setValue(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1",
            forHTTPHeaderField: "User-Agent"
        )
        request.setValue(isCyrillic ? "ru-RU,ru;q=0.9,en;q=0.8" : "en-US,en;q=0.9", forHTTPHeaderField: "Accept-Language")

        let region = isCyrillic ? "ru-ru" : "wt-wt"
        let encodedQ = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? query
        let bodyString = "q=\(encodedQ)&kl=\(region)"
        request.httpBody = bodyString.data(using: .utf8)

        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                return []
            }
            guard let html = String(data: data, encoding: .utf8), !html.isEmpty else {
                return []
            }

            return parseDuckDuckGoHTML(html, limit: limit)
        } catch {
            return []
        }
    }

    private static func parseDuckDuckGoHTML(_ html: String, limit: Int) -> [WebSearchSnippet] {
        var snippets: [WebSearchSnippet] = []

        let titlePattern = #"<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#
        let snippetPattern = #"<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>"#

        guard let titleRegex = try? NSRegularExpression(pattern: titlePattern, options: [.caseInsensitive, .dotMatchesLineSeparators]),
              let snippetRegex = try? NSRegularExpression(pattern: snippetPattern, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return []
        }

        let nsHTML = html as NSString
        let fullRange = NSRange(location: 0, length: nsHTML.length)
        let titleMatches = titleRegex.matches(in: html, options: [], range: fullRange)
        let snippetMatches = snippetRegex.matches(in: html, options: [], range: fullRange)

        let count = min(titleMatches.count, limit)
        for i in 0..<count {
            let tMatch = titleMatches[i]
            guard tMatch.numberOfRanges >= 3 else { continue }
            let rawHref = nsHTML.substring(with: tMatch.range(at: 1))
            let rawTitle = nsHTML.substring(with: tMatch.range(at: 2))
            let cleanTitle = stripHTML(rawTitle)
            guard !cleanTitle.isEmpty else { continue }

            let resolvedURL = decodeDuckDuckGoRedirectURL(rawHref)
            let domain = extractDomainName(from: resolvedURL)

            var cleanSnippet = ""
            if i < snippetMatches.count {
                let sMatch = snippetMatches[i]
                for groupIdx in 1..<sMatch.numberOfRanges {
                    let r = sMatch.range(at: groupIdx)
                    if r.location != NSNotFound {
                        cleanSnippet = stripHTML(nsHTML.substring(with: r))
                        break
                    }
                }
            }

            guard cleanSnippet.count >= 20 else { continue }

            snippets.append(WebSearchSnippet(
                title: cleanTitle,
                snippet: String(cleanSnippet.prefix(650)),
                url: resolvedURL,
                source: domain.isEmpty ? "Web" : domain,
                relevanceScore: 0.88
            ))
        }

        return snippets
    }

    private static func decodeDuckDuckGoRedirectURL(_ href: String) -> String {
        var cleanHref = href.replacingOccurrences(of: "&amp;", with: "&")
        if cleanHref.hasPrefix("//") {
            cleanHref = "https:" + cleanHref
        }
        if let components = URLComponents(string: cleanHref),
           let uddg = components.queryItems?.first(where: { $0.name == "uddg" })?.value,
           !uddg.isEmpty {
            return uddg
        }
        return cleanHref
    }

    private static func extractDomainName(from urlString: String) -> String {
        guard let url = URL(string: urlString), let host = url.host else { return "" }
        return host.replacingOccurrences(of: "^www\\.", with: "", options: .regularExpression)
    }

    // MARK: - 3. Wikidata Knowledge Graph + Wikipedia + DuckDuckGo Instant

    private static func fetchWikidataKnowledgeCard(entityQuery: String, lang: String) async -> WebSearchSnippet? {
        guard let encoded = entityQuery.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let searchURL = URL(string: "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=\(encoded)&language=\(lang)&uselang=\(lang)&limit=1&format=json") else {
            return nil
        }

        var searchReq = URLRequest(url: searchURL)
        searchReq.timeoutInterval = 4.0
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

            guard let entityURL = URL(string: "https://www.wikidata.org/w/api.php?action=wbgetentities&ids=\(qid)&props=claims|descriptions&languages=\(lang)&format=json") else {
                return nil
            }

            var entityReq = URLRequest(url: entityURL)
            entityReq.timeoutInterval = 4.0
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
                url: "https://www.wikidata.org/wiki/\(qid)",
                source: "Wikidata",
                relevanceScore: 0.90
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
              let url = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&generator=search&gsrsearch=\(encoded)&gsrlimit=\(maxArticles)&prop=extracts|info&explaintext=1&exchars=2200&inprop=url&format=json") else {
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
                    .replacingOccurrences(of: "==+\\s*([^=]+?)\\s*==+", with: " [$1] ", options: .regularExpression)
                    .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard cleanExtract.count >= 30 else { continue }
                let pageUrl = (page["fullurl"] as? String) ?? "https://\(lang).wikipedia.org"

                snippets.append(WebSearchSnippet(
                    title: title,
                    snippet: String(cleanExtract.prefix(1100)),
                    url: pageUrl,
                    source: "Wikipedia (\(lang.uppercased()))",
                    relevanceScore: 0.84
                ))
            }
            return snippets
        } catch {
            return []
        }
    }

    private static func searchDuckDuckGoInstant(query: String, limit: Int) async -> [WebSearchSnippet] {
        guard let encoded = query.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed),
              let url = URL(string: "https://api.duckduckgo.com/?q=\(encoded)&format=json&no_html=1&skip_disambig=1") else {
            return []
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 4.0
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
                    relevanceScore: 0.78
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

    private static func deduplicateSnippets(_ items: [WebSearchSnippet]) -> [WebSearchSnippet] {
        var seenKeys = Set<String>()
        var result: [WebSearchSnippet] = []
        for item in items {
            let key = item.url.isEmpty
                ? String(item.snippet.prefix(80)).lowercased()
                : item.url.lowercased()
            if !seenKeys.contains(key) {
                seenKeys.insert(key)
                result.append(item)
            }
        }
        return result
    }

    // MARK: - 4. Hybrid Lexical + Neural Semantic Reranking

    private static func extractLemmas(from text: String) -> Set<String> {
        var lemmas = Set<String>()
        let tagger = NLTagger(tagSchemes: [.lemma])
        tagger.string = text.lowercased()
        tagger.enumerateTags(
            in: tagger.string!.startIndex..<tagger.string!.endIndex,
            unit: .word,
            scheme: .lemma,
            options: [.omitPunctuation, .omitWhitespace]
        ) { tag, range in
            let raw = String(tagger.string![range])
            let val = (tag?.rawValue ?? raw).lowercased()
            if val.count >= 2 {
                lemmas.insert(val)
            }
            return true
        }
        return lemmas
    }

    private static func hybridRerank(
        userQuestion: String,
        resolvedQuery: String,
        topicHint: String,
        candidates: [WebSearchSnippet]
    ) async -> [WebSearchSnippet] {
        let queryForEmbedding = [resolvedQuery, topicHint, userQuestion]
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .joined(separator: " ")

        let queryLemmas = extractLemmas(from: queryForEmbedding)
        let queryEmbedding = await qaEmbedder.encode(sentence: queryForEmbedding)

        var scored: [(WebSearchSnippet, Float)] = []
        for candidate in candidates {
            let docText = "\(candidate.title). \(candidate.snippet)"
            let docLemmas = extractLemmas(from: docText)

            var lexicalScore: Float = 0
            if !queryLemmas.isEmpty {
                let overlap = queryLemmas.intersection(docLemmas).count
                lexicalScore = Float(overlap) / Float(queryLemmas.count)
            }

            var semanticScore: Float = candidate.relevanceScore
            if let qVec = queryEmbedding,
               let docVec = await qaEmbedder.encode(sentence: docText) {
                semanticScore = max(0, cosineSimilarity(qVec, docVec))
            }

            let combinedScore = (lexicalScore * 0.45) + (semanticScore * 0.30) + (candidate.relevanceScore * 0.25)

            let updated = WebSearchSnippet(
                title: candidate.title,
                snippet: candidate.snippet,
                url: candidate.url,
                source: candidate.source,
                relevanceScore: combinedScore
            )
            scored.append((updated, combinedScore))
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

    /// Knowledge Fusion (слияние знаний по принципу Gemini): модель использует свои базовые знания и дополняет их проверенными фактами из поиска.
    static func buildPromptContext(
        snippets: [WebSearchSnippet],
        resolvedQuery: String,
        maxChars: Int = 2200
    ) -> String {
        guard !snippets.isEmpty else { return "" }

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        let today = formatter.string(from: Date())

        var blocks: [String] = [
            "[РЕЗУЛЬТАТЫ ПОИСКА В ИНТЕРНЕТЕ | Дата: \(today) | Запрос: \"\(resolvedQuery)\"]",
            "ПРАВИЛА СИНТЕЗА ОТВЕТА:\n1. Объедини свои собственные знания с найденными ниже фактами, чтобы дать точный, связный ответ на русском языке.\n2. Если в источниках есть актуальные цифры, даты или свежие события — опирайся на них.\n3. Если найденные результаты оказались нерелевантными вопросу пользователя — проигнорируй их и ответь на основе своих проверенных знаний, не упоминая неудачный поиск."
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
