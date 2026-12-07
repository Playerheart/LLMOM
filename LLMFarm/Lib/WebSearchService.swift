//
//  LLMFarm/Lib/WebSearchService.swift
//  LLMFarm
//

import Foundation

struct WebSearchSnippet: Identifiable {
    let id = UUID()
    let title: String
    let snippet: String
    let url: String
    let source: String
}

enum WebSearchService {

    private struct CachedSearchEntry {
        let snippets: [WebSearchSnippet]
        let effectiveQuery: String
        let timestamp: Date
    }

    private static var cache: [String: CachedSearchEntry] = [:]
    private static let cacheTTLSeconds: TimeInterval = 900 // 15 минут

    static func clearCache() {
        cache.removeAll()
    }

    /// Выполняет поиск в интернете (Wikisource + Wikipedia API + DuckDuckGo) с учётом контекста диалога,
    /// фильтрацией нерелевантных статей и сессионным кэшированием.
    static func searchSnippets(
        query: String,
        recentDialogueContext: String = "",
        maxResults: Int = 3
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let effectiveSearchQuery = buildContextualSearchQuery(
            currentQuery: trimmed,
            recentDialogueContext: recentDialogueContext
        )

        let cacheKey = effectiveSearchQuery.lowercased()
        if let cached = cache[cacheKey], Date().timeIntervalSince(cached.timestamp) < cacheTTLSeconds {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let combinedLangCheck = trimmed + " " + recentDialogueContext
        let isCyrillic = combinedLangCheck.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let wikiLang = isCyrillic ? "ru" : "en"

        async let wikisourceResults = searchWikisource(query: effectiveSearchQuery, lang: wikiLang, limit: 2)
        async let wikiResults = searchWikipedia(query: effectiveSearchQuery, lang: wikiLang, limit: maxResults)
        async let ddgResults = searchDuckDuckGo(query: effectiveSearchQuery, limit: 2)

        var combined: [WebSearchSnippet] = []
        let ws = await wikisourceResults
        let w = await wikiResults
        let d = await ddgResults

        combined.append(contentsOf: ws)
        for item in w where combined.count < maxResults + 2 {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }
        for item in d where combined.count < maxResults + 2 {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }

        // Фильтр релевантности: оставляем только статьи, где встречается хотя бы одно значимое слово запроса
        let filtered = filterRelevantSnippets(combined, query: effectiveSearchQuery)
        let topSnippets = Array(filtered.prefix(maxResults))

        if !topSnippets.isEmpty {
            cache[cacheKey] = CachedSearchEntry(
                snippets: topSnippets,
                effectiveQuery: effectiveSearchQuery,
                timestamp: Date()
            )
        }

        return (topSnippets, effectiveSearchQuery)
    }

    /// Обратная совместимость: поиск и сборка промпта в одном вызове.
    static func searchAndBuildPrompt(
        query: String,
        recentDialogueContext: String = "",
        maxResults: Int = 3
    ) async -> (prompt: String, hasResults: Bool) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let (topSnippets, effectiveSearchQuery) = await searchSnippets(
            query: trimmed,
            recentDialogueContext: recentDialogueContext,
            maxResults: maxResults
        )
        guard !topSnippets.isEmpty else {
            return (query, false)
        }

        let contextBlocks = topSnippets.enumerated().map { idx, item in
            """
            [\(idx + 1)] \(item.title) (\(item.source))
            URL: \(item.url)
            \(item.snippet)
            """
        }

        let groundedPrompt = """
        Учитывай историю нашего текущего диалога и приведённые ниже материалы из интернета (поисковый запрос: «\(effectiveSearchQuery)»).
        Правила:
        1. Связывай текущий запрос пользователя с предыдущими сообщениями в диалоге.
        2. Опирайся на факты и тексты из источников ниже, не выдумывая цитат или дат.
        3. Отвечай на языке пользователя.

        Материалы из интернета:
        \(contextBlocks.joined(separator: "\n\n---\n\n"))

        Сообщение пользователя: \(trimmed)
        """

        return (groundedPrompt, true)
    }

    /// Отсеивает «мусорные» статьи из выдачи, в которых нет ни одного значимого термина из поискового запроса.
    private static func filterRelevantSnippets(_ snippets: [WebSearchSnippet], query: String) -> [WebSearchSnippet] {
        let keywords = query
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .map { $0.lowercased() }
            .filter { $0.count >= 3 }

        guard !keywords.isEmpty else { return snippets }

        // Для русского языка сравниваем по основе (первые 4-5 символов), чтобы учитывать падежи («Пушкин» / «Пушкина»)
        let stems = keywords.map { word -> String in
            if word.count >= 6 { return String(word.prefix(5)) }
            if word.count >= 4 { return String(word.prefix(4)) }
            return word
        }

        let relevant = snippets.filter { item in
            let haystack = "\(item.title) \(item.snippet)".lowercased()
            return stems.contains { stem in haystack.contains(stem) }
        }

        return relevant
    }

    /// Очищает запрос от командных и разговорных слов и при необходимости добавляет
    /// ключевые слова из недавнего контекста диалога для точного веб-поиска.
    private static func buildContextualSearchQuery(currentQuery: String, recentDialogueContext: String) -> String {
        let commandStopWords: Set<String> = [
            "привет", "здравствуйте", "спасибо", "пожалуйста", "скажи", "расскажи",
            "напиши", "покажи", "найди", "пришли", "полностью", "сделай", "это",
            "да", "нет", "его", "её", "их", "мне", "нам", "про", "об", "о",
            "какой", "какая", "какие", "любое", "любой", "текст", "стих", "стихи",
            "источниках", "интернета", "вопрос", "пользователя", "правила", "информацию",
            "уточните", "помочь", "вариантах", "сборнике", "стихотворения", "стихотворение",
            "перечисли", "названия", "самые", "популярные", "написано",
            "hello", "please", "tell", "about", "what", "which", "would", "could", "send", "full", "yes", "do", "it"
        ]

        let rawWords = currentQuery
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }

        let cleanCurrentWords = rawWords.filter { word in
            let lower = word.lowercased()
            return lower.count >= 2 && !commandStopWords.contains(lower)
        }

        let coreCurrentQuery = cleanCurrentWords.isEmpty ? currentQuery : cleanCurrentWords.joined(separator: " ")

        guard cleanCurrentWords.count <= 3, !recentDialogueContext.isEmpty else {
            return coreCurrentQuery
        }

        let contextWords = recentDialogueContext
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { word in
                let lower = word.lowercased()
                return lower.count >= 4
                    && !commandStopWords.contains(lower)
                    && !cleanCurrentWords.contains(where: { $0.lowercased() == lower })
            }

        var uniqueKeywords: [String] = []
        for w in contextWords {
            if !uniqueKeywords.contains(where: { $0.lowercased() == w.lowercased() }) {
                uniqueKeywords.append(w)
            }
            if uniqueKeywords.count >= 3 {
                break
            }
        }

        guard !uniqueKeywords.isEmpty else {
            return coreCurrentQuery
        }

        if cleanCurrentWords.isEmpty {
            return uniqueKeywords.joined(separator: " ")
        }

        return "\(uniqueKeywords.joined(separator: " ")) \(coreCurrentQuery)"
    }

    // MARK: - Wikisource API (полные тексты стихов, книг и первоисточников)

    private static func searchWikisource(query: String, lang: String, limit: Int) async -> [WebSearchSnippet] {
        var components = URLComponents(string: "https://\(lang).wikisource.org/w/api.php")
        components?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "list", value: "search"),
            URLQueryItem(name: "srsearch", value: query),
            URLQueryItem(name: "srlimit", value: String(limit)),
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

            var results: [WebSearchSnippet] = []
            for item in searchArray.prefix(limit) {
                guard let title = item["title"] as? String else { continue }
                let encodedTitle = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
                let pageURL = "https://\(lang).wikisource.org/wiki/\(encodedTitle)"

                if results.isEmpty, let fullText = await fetchMediaWikiPlainExtract(host: "\(lang).wikisource.org", title: title, maxChars: 1800), !fullText.isEmpty {
                    results.append(WebSearchSnippet(
                        title: title,
                        snippet: fullText,
                        url: pageURL,
                        source: "Wikisource (\(lang.uppercased()))"
                    ))
                } else {
                    let cleanSnippet = stripHTML((item["snippet"] as? String) ?? "")
                    if !cleanSnippet.isEmpty {
                        results.append(WebSearchSnippet(
                            title: title,
                            snippet: cleanSnippet,
                            url: pageURL,
                            source: "Wikisource (\(lang.uppercased()))"
                        ))
                    }
                }
            }
            return results
        } catch {
            return []
        }
    }

    // MARK: - Wikipedia OpenSearch + Summary API

    private static func searchWikipedia(query: String, lang: String, limit: Int) async -> [WebSearchSnippet] {
        var components = URLComponents(string: "https://\(lang).wikipedia.org/w/api.php")
        components?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "list", value: "search"),
            URLQueryItem(name: "srsearch", value: query),
            URLQueryItem(name: "srlimit", value: String(limit)),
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

            var results: [WebSearchSnippet] = []
            for item in searchArray.prefix(limit) {
                guard let title = item["title"] as? String else { continue }
                let rawSnippet = (item["snippet"] as? String) ?? ""
                let cleanSnippet = stripHTML(rawSnippet)
                let encodedTitle = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
                let articleURL = "https://\(lang).wikipedia.org/wiki/\(encodedTitle)"

                if results.isEmpty, let summary = await fetchWikipediaExtract(title: title, lang: lang), !summary.isEmpty {
                    results.append(WebSearchSnippet(
                        title: title,
                        snippet: summary,
                        url: articleURL,
                        source: "Wikipedia (\(lang.uppercased()))"
                    ))
                } else if !cleanSnippet.isEmpty {
                    results.append(WebSearchSnippet(
                        title: title,
                        snippet: cleanSnippet,
                        url: articleURL,
                        source: "Wikipedia (\(lang.uppercased()))"
                    ))
                }
            }
            return results
        } catch {
            return []
        }
    }

    private static func fetchMediaWikiPlainExtract(host: String, title: String, maxChars: Int) async -> String? {
        var components = URLComponents(string: "https://\(host)/w/api.php")
        components?.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "prop", value: "extracts"),
            URLQueryItem(name: "explaintext", value: "1"),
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
                   let extract = pageDict["extract"] as? String {
                    let trimmed = extract.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty {
                        return trimmed.count > maxChars ? String(trimmed.prefix(maxChars)) + "…" : trimmed
                    }
                }
            }
            return nil
        } catch {
            return nil
        }
    }

    private static func fetchWikipediaExtract(title: String, lang: String) async -> String? {
        let encodedTitle = title.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? title
        guard let url = URL(string: "https://\(lang).wikipedia.org/api/rest_v1/page/summary/\(encodedTitle)") else {
            return nil
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 6.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let extract = json["extract"] as? String else {
                return nil
            }
            let trimmed = extract.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.count > 850 ? String(trimmed.prefix(850)) + "…" : trimmed
        } catch {
            return nil
        }
    }

    // MARK: - DuckDuckGo Instant Answer API

    private static func searchDuckDuckGo(query: String, limit: Int) async -> [WebSearchSnippet] {
        var components = URLComponents(string: "https://api.duckduckgo.com/")
        components?.queryItems = [
            URLQueryItem(name: "q", value: query),
            URLQueryItem(name: "format", value: "json"),
            URLQueryItem(name: "no_html", value: "1"),
            URLQueryItem(name: "skip_disambig", value: "1")
        ]

        guard let url = components?.url else { return [] }
        var request = URLRequest(url: url)
        request.timeoutInterval = 7.0
        request.setValue("LLMFarm-iOS/1.0", forHTTPHeaderField: "User-Agent")

        do {
            let (data, _) = try await URLSession.shared.data(for: request)
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return []
            }

            var results: [WebSearchSnippet] = []
            if let abstractText = json["AbstractText"] as? String, !abstractText.isEmpty {
                let heading = (json["Heading"] as? String) ?? query
                let abstractURL = (json["AbstractURL"] as? String) ?? ""
                let source = (json["AbstractSource"] as? String) ?? "DuckDuckGo"
                results.append(WebSearchSnippet(
                    title: heading,
                    snippet: abstractText,
                    url: abstractURL,
                    source: source
                ))
            }

            if let related = json["RelatedTopics"] as? [[String: Any]] {
                for topic in related where results.count < limit {
                    if let text = topic["Text"] as? String, !text.isEmpty {
                        let firstURL = (topic["FirstURL"] as? String) ?? ""
                        results.append(WebSearchSnippet(
                            title: String(text.prefix(60)),
                            snippet: text,
                            url: firstURL,
                            source: "DuckDuckGo"
                        ))
                    }
                }
            }
            return results
        } catch {
            return []
        }
    }

    private static func stripHTML(_ html: String) -> String {
        var text = html.replacingOccurrences(of: "<[^>]+>", with: "", options: .regularExpression)
        text = text.replacingOccurrences(of: "&quot;", with: "\"")
        text = text.replacingOccurrences(of: "&amp;", with: "&")
        text = text.replacingOccurrences(of: "&lt;", with: "<")
        text = text.replacingOccurrences(of: "&gt;", with: ">")
        text = text.replacingOccurrences(of: "&#039;", with: "'")
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
