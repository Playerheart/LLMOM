//
// LLMFarm/Lib/WebSearchService.swift
// LLMFarm
//

import Foundation
import Accelerate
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
    private static let cacheLock = NSLock()
    private static let maxCacheEntries: Int = 40
    private static let cacheTTLSeconds: TimeInterval = 900
    private static let qaEmbedder = MultiQAMiniLMEmbeddings()

    static func clearCache() {
        cacheLock.lock()
        cache.removeAll()
        cacheLock.unlock()
    }

    /// Быстрый маршрутизатор: отсекает чисто генеративные задачи (код, перевод, рерайт).
    static func shouldSearchWeb(for query: String) -> Bool {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 3 else { return false }
        let lower = trimmed.lowercased()

        let explicitSearchTriggers = [
            "найди", "поищи", "загугли", "в интернете", "в сети", "search", "google", "википед",
            "новости", "сегодня", "вчера", "курс", "погода", "цена", "сколько стоит", "когда вышел"
        ]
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

    /// Главный поисковый конвейер:
    /// 1. Очистка запроса от стоп-слов без потери предметных уточнений
    /// 2. Исправление только явных опечаток через Wikipedia suggestion (для коротких запросов)
    /// 3. Параллельный сбор кандидатов:
    ///    - DuckDuckGo HTML + DuckDuckGo Lite fallback
    ///    - Wikipedia Full-Text Search
    ///    - Wikidata Knowledge Graph (только для однословных / сущностных запросов)
    ///    - DuckDuckGo Instant Answer API
    /// 4. Гибридный реранкинг (леммы NLTagger + точные совпадения + Accelerate vDSP эмбеддинги)
    static func searchSnippets(
        query: String,
        topicHint: String = "",
        maxResults: Int = 4
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let rawCleanQuery = buildCleanSearchQuery(currentQuery: trimmed, topicHint: topicHint)
        let isCyrillic = (trimmed + " " + topicHint).range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let primaryLang = isCyrillic ? "ru" : "en"

        let resolvedQuery = await resolveCanonicalSearchQuery(rawCleanQuery, lang: primaryLang)

        let cacheKey = "\(resolvedQuery.lowercased())|\(trimmed.lowercased())"
        if let cached = readFromCache(key: cacheKey) {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let serpQuery = buildSerpQuery(currentQuery: rawCleanQuery, resolvedQuery: resolvedQuery, topicHint: topicHint)
        let wordCount = resolvedQuery.split(separator: " ").count
        let entityQuery = extractPrimaryEntityQuery(from: resolvedQuery, topicHint: topicHint)

        async let liveWebTask = searchLiveWebPages(query: serpQuery, isCyrillic: isCyrillic, limit: 5)
        async let wikiPassagesTask = searchWikipediaRelevantPassages(query: resolvedQuery, lang: primaryLang, maxArticles: 3)
        async let ddgApiTask = searchDuckDuckGoInstant(query: resolvedQuery, limit: 3)
        async let kgTask: WebSearchSnippet? = (wordCount <= 2)
            ? fetchWikidataKnowledgeCard(entityQuery: entityQuery, lang: primaryLang)
            : nil

        var candidates: [WebSearchSnippet] = []
        candidates.append(contentsOf: await liveWebTask)
        candidates.append(contentsOf: await wikiPassagesTask)
        if let kgCard = await kgTask {
            candidates.append(kgCard)
        }
        candidates.append(contentsOf: await ddgApiTask)

        if isCyrillic && candidates.count < 2 {
            let enWiki = await searchWikipediaRelevantPassages(query: resolvedQuery, lang: "en", maxArticles: 2)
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
            storeInCache(key: cacheKey, snippets: topSnippets, effectiveQuery: resolvedQuery)
        }

        return (topSnippets, resolvedQuery)
    }

    private static func readFromCache(key: String) -> CachedSearchEntry? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard let entry = cache[key] else { return nil }
        if Date().timeIntervalSince(entry.timestamp) >= cacheTTLSeconds {
            cache.removeValue(forKey: key)
            return nil
        }
        return entry
    }

    private static func storeInCache(key: String, snippets: [WebSearchSnippet], effectiveQuery: String) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if cache.count >= maxCacheEntries,
           let oldestKey = cache.min(by: { $0.value.timestamp < $1.value.timestamp })?.key {
            cache.removeValue(forKey: oldestKey)
        }
        cache[key] = CachedSearchEntry(
            snippets: snippets,
            effectiveQuery: effectiveQuery,
            timestamp: Date()
        )
    }

    // MARK: - 1. Query Rewriting & Spell-Correction (без сужения многословного запроса!)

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
            "слово", "слова", "здание", "здания", "объект", "процесс", "процес",
            "это", "этот", "эта", "эти", "того", "этого", "нём", "нем", "ней", "них",
            "его", "её", "их", "пожалуйста", "можешь", "подскажи", "выше", "были", "было", "был",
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

        let wordTokens = Set(
            lower.components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }
        )
        let pronounTokens: Set<String> = [
            "это", "этого", "нём", "нем", "ней", "него", "неё", "он", "она", "оно", "it", "this"
        ]
        let hasPronounOrEllipsis = !wordTokens.isDisjoint(with: pronounTokens)

        let trimmedKeywords = Array(keywords.prefix(7))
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

    /// Исправляет ТОЛЬКО явные опечатки (srinfo=suggestion) на коротких запросах (<= 3 слов),
    /// НИКОГДА не подменяя многословный запрос заголовком общей статьи.
    private static func resolveCanonicalSearchQuery(_ query: String, lang: String) async -> String {
        guard query.split(separator: " ").count <= 3 else {
            return query
        }

        let lower = query.lowercased()
        let timeSensitiveMarkers = ["сегодня", "вчера", "сейчас", "курс", "погода", "новости", "цена", "2025", "2026", "today", "news", "price", "weather"]
        if timeSensitiveMarkers.contains(where: { lower.contains($0) }) {
            return query
        }

        guard let encoded = encodeQueryParameter(query),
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

    private static func encodeQueryParameter(_ value: String) -> String? {
        var allowed = CharacterSet.urlQueryAllowed
        allowed.remove(charactersIn: "+&=")
        return value.addingPercentEncoding(withAllowedCharacters: allowed)
    }

    // MARK: - 2. Реальный веб-поиск (DuckDuckGo HTML + Lite fallback)

    private static func formURLEncode(_ value: String) -> String {
        var allowed = CharacterSet.alphanumerics
        allowed.insert(charactersIn: "-._~ ")
        let encoded = value.addingPercentEncoding(withAllowedCharacters: allowed) ?? value
        return encoded.replacingOccurrences(of: " ", with: "+")
    }

    private static func searchLiveWebPages(query: String, isCyrillic: Bool, limit: Int) async -> [WebSearchSnippet] {
        let primaryResults = await fetchDuckDuckGoSERP(
            endpoint: "https://html.duckduckgo.com/html/",
            query: query,
            isCyrillic: isCyrillic,
            limit: limit
        )
        if !primaryResults.isEmpty {
            return primaryResults
        }
        return await fetchDuckDuckGoLite(query: query, isCyrillic: isCyrillic, limit: limit)
    }

    private static func fetchDuckDuckGoSERP(
        endpoint: String,
        query: String,
        isCyrillic: Bool,
        limit: Int
    ) async -> [WebSearchSnippet] {
        guard let url = URL(string: endpoint) else { return [] }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 6.0
        request.setValue("application/x-www-form-urlencoded; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.setValue(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
            forHTTPHeaderField: "User-Agent"
        )
        request.setValue(isCyrillic ? "ru-RU,ru;q=0.9,en;q=0.8" : "en-US,en;q=0.9", forHTTPHeaderField: "Accept-Language")

        let region = isCyrillic ? "ru-ru" : "wt-wt"
        let encodedQ = formURLEncode(query)
        request.httpBody = "q=\(encodedQ)&kl=\(region)".data(using: .utf8)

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

    private static func fetchDuckDuckGoLite(query: String, isCyrillic: Bool, limit: Int) async -> [WebSearchSnippet] {
        guard let url = URL(string: "https://lite.duckduckgo.com/lite/") else { return [] }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 6.0
        request.setValue("application/x-www-form-urlencoded; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.setValue(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1",
            forHTTPHeaderField: "User-Agent"
        )

        let region = isCyrillic ? "ru-ru" : "wt-wt"
        let encodedQ = formURLEncode(query)
        request.httpBody = "q=\(encodedQ)&kl=\(region)".data(using: .utf8)

        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                return []
            }
            guard let html = String(data: data, encoding: .utf8), !html.isEmpty else {
                return []
            }

            return parseDuckDuckGoLiteHTML(html, limit: limit)
        } catch {
            return []
        }
    }

    private static func parseDuckDuckGoLiteHTML(_ html: String, limit: Int) -> [WebSearchSnippet] {
        // Независимый от порядка атрибутов поиск <a ... class="...result-link..." ...>
        let linkPattern = #"<a\b(?=[^>]*\bclass\s*=\s*['"][^'"]*\bresult-link\b[^'"]*['"])[^>]*>(.*?)</a>"#
        let snippetPattern = #"<td\b(?=[^>]*\bclass\s*=\s*['"][^'"]*\bresult-snippet\b[^'"]*['"])[^>]*>(.*?)</td>"#

        guard let linkRegex = try? NSRegularExpression(pattern: linkPattern, options: [.caseInsensitive, .dotMatchesLineSeparators]),
              let snipRegex = try? NSRegularExpression(pattern: snippetPattern, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return []
        }

        let nsHTML = html as NSString
        let fullRange = NSRange(location: 0, length: nsHTML.length)
        let linkMatches = linkRegex.matches(in: html, options: [], range: fullRange)

        var results: [WebSearchSnippet] = []
        for i in 0..<linkMatches.count {
            if results.count >= limit { break }
            let lm = linkMatches[i]
            guard lm.numberOfRanges >= 2 else { continue }

            let fullAnchorTag = nsHTML.substring(with: lm.range(at: 0))
            guard let rawHref = extractHrefAttribute(from: fullAnchorTag) else { continue }
            let href = decodeDuckDuckGoRedirectURL(rawHref)
            let title = stripHTML(nsHTML.substring(with: lm.range(at: 1)))
            guard !title.isEmpty else { continue }

            // Ищем сниппет строго в окне между текущей ссылкой и следующей ссылкой результата
            let searchStart = lm.range.location + lm.range.length
            let searchEnd = (i + 1 < linkMatches.count) ? linkMatches[i + 1].range.location : nsHTML.length
            var snippet = ""
            if searchEnd > searchStart {
                let windowRange = NSRange(location: searchStart, length: searchEnd - searchStart)
                if let sm = snipRegex.firstMatch(in: html, options: [], range: windowRange),
                   sm.numberOfRanges >= 2 {
                    snippet = stripHTML(nsHTML.substring(with: sm.range(at: 1)))
                }
            }

            guard snippet.count >= 20 else { continue }
            let domain = extractDomainName(from: href)
            results.append(WebSearchSnippet(
                title: title,
                snippet: String(snippet.prefix(700)),
                url: href,
                source: domain.isEmpty ? "Web" : domain,
                relevanceScore: 0.90
            ))
        }
        return results
    }

    private static func parseDuckDuckGoHTML(_ html: String, limit: Int) -> [WebSearchSnippet] {
        var snippets: [WebSearchSnippet] = []

        // Независимый от порядка атрибутов href и class поиск заголовков и сниппетов внутри контейнера результата
        let titlePattern = #"<a\b(?=[^>]*\bclass\s*=\s*['"][^'"]*\bresult__a\b[^'"]*['"])[^>]*>(.*?)</a>"#
        let snippetPattern = #"<(?:a|div|span)\b(?=[^>]*\bclass\s*=\s*['"][^'"]*\bresult__snippet\b[^'"]*['"])[^>]*>(.*?)</(?:a|div|span)>"#

        guard let titleRegex = try? NSRegularExpression(pattern: titlePattern, options: [.caseInsensitive, .dotMatchesLineSeparators]),
              let snippetRegex = try? NSRegularExpression(pattern: snippetPattern, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return []
        }

        let nsHTML = html as NSString
        let fullRange = NSRange(location: 0, length: nsHTML.length)
        let titleMatches = titleRegex.matches(in: html, options: [], range: fullRange)

        for i in 0..<titleMatches.count {
            if snippets.count >= limit { break }
            let tMatch = titleMatches[i]
            guard tMatch.numberOfRanges >= 2 else { continue }

            let fullAnchorTag = nsHTML.substring(with: tMatch.range(at: 0))
            guard let rawHref = extractHrefAttribute(from: fullAnchorTag) else { continue }
            let rawTitle = nsHTML.substring(with: tMatch.range(at: 1))
            let cleanTitle = stripHTML(rawTitle)
            guard !cleanTitle.isEmpty else { continue }

            let resolvedURL = decodeDuckDuckGoRedirectURL(rawHref)
            let domain = extractDomainName(from: resolvedURL)

            // Привязываем поиск сниппета к контейнеру текущего результата (до следующего result__a)
            let containerStart = tMatch.range.location + tMatch.range.length
            let containerEnd = (i + 1 < titleMatches.count) ? titleMatches[i + 1].range.location : nsHTML.length
            var cleanSnippet = ""
            if containerEnd > containerStart {
                let containerRange = NSRange(location: containerStart, length: containerEnd - containerStart)
                if let sMatch = snippetRegex.firstMatch(in: html, options: [], range: containerRange),
                   sMatch.numberOfRanges >= 2 {
                    cleanSnippet = stripHTML(nsHTML.substring(with: sMatch.range(at: 1)))
                }
            }

            guard cleanSnippet.count >= 20 else { continue }

            snippets.append(WebSearchSnippet(
                title: cleanTitle,
                snippet: String(cleanSnippet.prefix(700)),
                url: resolvedURL,
                source: domain.isEmpty ? "Web" : domain,
                relevanceScore: 0.90
            ))
        }

        return snippets
    }

    private static func extractHrefAttribute(from tagHTML: String) -> String? {
        let pattern = #"\bhref\s*=\s*(['"])(.*?)\1"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return nil
        }
        let nsTag = tagHTML as NSString
        guard let match = regex.firstMatch(in: tagHTML, options: [], range: NSRange(location: 0, length: nsTag.length)),
              match.numberOfRanges >= 3 else {
            return nil
        }
        let href = nsTag.substring(with: match.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)
        return href.isEmpty ? nil : href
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

    // MARK: - 3. Wikipedia Relevant Passages

    private static func searchWikipediaRelevantPassages(
        query: String,
        lang: String,
        maxArticles: Int
    ) async -> [WebSearchSnippet] {
        guard let encoded = encodeQueryParameter(query),
              let searchURL = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&list=search&srsearch=\(encoded)&srlimit=\(maxArticles)&srprop=snippet|sectiontitle&format=json") else {
            return []
        }

        var request = URLRequest(url: searchURL)
        request.timeoutInterval = 5.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryObj = json["query"] as? [String: Any],
                  let results = queryObj["search"] as? [[String: Any]] else {
                return []
            }

            var snippets: [WebSearchSnippet] = []
            let queryLemmas = extractLemmas(from: query)

            for item in results.prefix(maxArticles) {
                guard let title = item["title"] as? String else { continue }
                let rawSearchSnippet = stripHTML((item["snippet"] as? String) ?? "")
                let pageEncoded = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
                let pageURL = "https://\(lang).wikipedia.org/wiki/\(pageEncoded)"

                if let fullExtract = await fetchWikipediaFullText(title: title, lang: lang) {
                    let bestWindow = extractMostRelevantWindow(
                        from: fullExtract,
                        queryLemmas: queryLemmas,
                        windowSize: 1200
                    )
                    if bestWindow.count >= 40 {
                        snippets.append(WebSearchSnippet(
                            title: title,
                            snippet: bestWindow,
                            url: pageURL,
                            source: "Wikipedia (\(lang.uppercased()))",
                            relevanceScore: 0.88
                        ))
                        continue
                    }
                }

                if rawSearchSnippet.count >= 25 {
                    snippets.append(WebSearchSnippet(
                        title: title,
                        snippet: rawSearchSnippet,
                        url: pageURL,
                        source: "Wikipedia (\(lang.uppercased()))",
                        relevanceScore: 0.82
                    ))
                }
            }
            return snippets
        } catch {
            return []
        }
    }

    private static func fetchWikipediaFullText(title: String, lang: String) async -> String? {
        guard let encoded = encodeQueryParameter(title),
              let url = URL(string: "https://\(lang).wikipedia.org/w/api.php?action=query&titles=\(encoded)&prop=extracts&explaintext=1&exchars=16000&format=json") else {
            return nil
        }

        var request = URLRequest(url: url)
        request.timeoutInterval = 4.5
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryObj = json["query"] as? [String: Any],
                  let pages = queryObj["pages"] as? [String: [String: Any]],
                  let firstPage = pages.values.first,
                  let extract = firstPage["extract"] as? String else {
                return nil
            }
            return extract
                .replacingOccurrences(of: "==+\\s*([^=]+?)\\s*==+", with: "\n[$1] ", options: .regularExpression)
                .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } catch {
            return nil
        }
    }

    /// Находит в длинной статье Википедии участок (~1200 символов) с максимальной плотностью ключевых слов вопроса
    private static func extractMostRelevantWindow(
        from text: String,
        queryLemmas: Set<String>,
        windowSize: Int
    ) -> String {
        guard text.count > windowSize else { return text }
        let tokenizer = NLTokenizer(unit: .sentence)
        tokenizer.string = text
        var sentences: [String] = []
        tokenizer.enumerateTokens(in: text.startIndex..<text.endIndex) { range, _ in
            let s = text[range].trimmingCharacters(in: .whitespacesAndNewlines)
            if !s.isEmpty { sentences.append(s) }
            return true
        }
        guard !sentences.isEmpty else { return String(text.prefix(windowSize)) }

        var bestScore = -1
        var bestChunk = String(text.prefix(windowSize))

        for startIdx in 0..<sentences.count {
            var chunk = ""
            var idx = startIdx
            while idx < sentences.count && chunk.count < windowSize {
                chunk += (chunk.isEmpty ? "" : " ") + sentences[idx]
                idx += 1
            }
            let chunkLemmas = extractLemmas(from: chunk)
            let overlap = queryLemmas.intersection(chunkLemmas).count
            let hasNumericFacts = chunk.range(of: #"\d+(?:[.,]\d+)?\s*(?:%|мг|г|ккал|мл)"#, options: .regularExpression) != nil
            let totalScore = overlap * 10 + (hasNumericFacts ? 4 : 0)

            if totalScore > bestScore {
                bestScore = totalScore
                bestChunk = chunk
            }
        }
        return String(bestChunk.prefix(windowSize))
    }

    private static func fetchWikidataKnowledgeCard(entityQuery: String, lang: String) async -> WebSearchSnippet? {
        guard let encoded = encodeQueryParameter(entityQuery),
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
                relevanceScore: 0.72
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

    private static func searchDuckDuckGoInstant(query: String, limit: Int) async -> [WebSearchSnippet] {
        guard let encoded = encodeQueryParameter(query),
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
                : "\(item.url.lowercased())|\(String(item.snippet.prefix(40)).lowercased())"
            if !seenKeys.contains(key) {
                seenKeys.insert(key)
                result.append(item)
            }
        }
        return result
    }

    // MARK: - 4. Hybrid Lexical + Neural Semantic Reranking (Accelerate vDSP)

    private static func extractLemmas(from text: String) -> Set<String> {
        var lemmas = Set<String>()
        let lower = text.lowercased()
        let tagger = NLTagger(tagSchemes: [.lemma])
        tagger.string = lower
        tagger.enumerateTags(
            in: lower.startIndex..<lower.endIndex,
            unit: .word,
            scheme: .lemma,
            options: [.omitPunctuation, .omitWhitespace]
        ) { tag, range in
            let raw = String(lower[range])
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

            let combinedScore = (lexicalScore * 0.55) + (semanticScore * 0.25) + (candidate.relevanceScore * 0.20)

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
        var normSqA: Float = 0
        var normSqB: Float = 0
        let count = vDSP_Length(a.count)
        vDSP_dotpr(a, 1, b, 1, &dot, count)
        vDSP_svesq(a, 1, &normSqA, count)
        vDSP_svesq(b, 1, &normSqB, count)
        let denom = sqrt(normSqA) * sqrt(normSqB)
        return denom > 0 ? (dot / denom) : 0
    }

    static func buildPromptContext(
        snippets: [WebSearchSnippet],
        resolvedQuery: String,
        maxChars: Int = 2400
    ) -> String {
        guard !snippets.isEmpty else { return "" }

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        let today = formatter.string(from: Date())

        var blocks: [String] = [
            "[WEB SEARCH CONTEXT | Date: \(today) | Query: \"\(resolvedQuery)\"]",
            "ПРАВИЛА ИСПОЛЬЗОВАНИЯ РЕЗУЛЬТАТОВ ПОИСКА:\n1. Используй факты, цифры и данные из приведённых источников для точного ответа на вопрос пользователя.\n2. Если найденные фрагменты содержат только общую справку и не раскрывают конкретный аспект вопроса (например, подробный химический состав или формулы), обязательно дополни ответ своими проверенными научными знаниями.\n3. Не выдумывай несуществующие свежие события или ссылки."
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
