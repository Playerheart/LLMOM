//
//  LLMFarm/Lib/WebSearchService.swift
//  LLMFarm
//

import Foundation
import NaturalLanguage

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

    /// Выполняет поиск в интернете (Wikipedia + Wikisource + DuckDuckGo) с разрешением анафор/местоимений
    /// через главную сущность диалога и ранжированием по совпадению заголовка статьи.
    static func searchSnippets(
        query: String,
        topicHint: String = "",
        maxResults: Int = 3
    ) async -> (snippets: [WebSearchSnippet], effectiveQuery: String) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ([], query)
        }

        let effectiveSearchQuery = buildSearchQuery(currentQuery: trimmed, topicHint: topicHint)

        let cacheKey = effectiveSearchQuery.lowercased()
        if let cached = cache[cacheKey], Date().timeIntervalSince(cached.timestamp) < cacheTTLSeconds {
            return (Array(cached.snippets.prefix(maxResults)), cached.effectiveQuery)
        }

        let combinedLangCheck = trimmed + " " + topicHint
        let isCyrillic = combinedLangCheck.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let wikiLang = isCyrillic ? "ru" : "en"

        // Приоритет отдаём Wikipedia (энциклопедические факты и определения), затем Wikisource (первоисточники) и DuckDuckGo
        async let wikiResults = searchWikipedia(query: effectiveSearchQuery, lang: wikiLang, limit: maxResults)
        async let wikisourceResults = searchWikisource(query: effectiveSearchQuery, lang: wikiLang, limit: 2)
        async let ddgResults = searchDuckDuckGo(query: effectiveSearchQuery, limit: 2)

        let w = await wikiResults
        let ws = await wikisourceResults
        let d = await ddgResults

        var combined: [WebSearchSnippet] = []
        for item in w {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }
        for item in ws {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }
        for item in d {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }

        let ranked = rankAndFilterSnippets(combined, query: effectiveSearchQuery)
        let topSnippets = Array(ranked.prefix(maxResults))

        if !topSnippets.isEmpty {
            cache[cacheKey] = CachedSearchEntry(
                snippets: topSnippets,
                effectiveQuery: effectiveSearchQuery,
                timestamp: Date()
            )
        }

        return (topSnippets, effectiveSearchQuery)
    }

    /// Строит чистый поисковый запрос:
    /// 1. Удаляет вопросительные и служебные слова с помощью NLTagger (части речи) и стоп-списка.
    /// 2. Если в вопросе есть местоимения («это слово», «о нем», «его») или не указан субъект («В каком году построено здание?»),
    ///    добавляет главную сущность текущей темы диалога (`topicHint`, например «Биг-Бен» или «вендетта»).
    private static func buildSearchQuery(currentQuery: String, topicHint: String) -> String {
        let lower = currentQuery.lowercased()

        let anaphoraMarkers = [
            "это слово", "этого слова", "о нем", "о нём", "о ней", "о них",
            "его ", "её ", "их ", "это здание", "эта башня", "этот фильм",
            "this word", "about him", "about her", "about it", "this building"
        ]
        let hasAnaphora = anaphoraMarkers.contains { lower.contains($0) }

        let extraStopWords: Set<String> = [
            "что", "такое", "значит", "означает", "каком", "какой", "какая", "какие",
            "когда", "где", "почему", "зачем", "сколько", "расскажи", "скажи", "напиши",
            "пришли", "найди", "поищи", "полностью", "слово", "слова", "здание", "здания",
            "мнение", "можно", "составить", "образом", "впервые", "проявил", "себя",
            "what", "does", "mean", "which", "where", "when", "tell", "about", "word"
        ]

        // Извлекаем значимые слова (существительные, имена собственные, числительные, дефисные слова)
        var meaningfulWords: [String] = []
        let tagger = NLTagger(tagSchemes: [.lexicalClass])
        tagger.string = currentQuery
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace]

        tagger.enumerateTags(in: currentQuery.startIndex..<currentQuery.endIndex, unit: .word, scheme: .lexicalClass, options: options) { tag, range in
            let token = String(currentQuery[range]).trimmingCharacters(in: .whitespacesAndNewlines)
            let tokenLower = token.lowercased()
            guard token.count >= 2, !extraStopWords.contains(tokenLower) else { return true }

            let keepTag: Bool
            switch tag {
            case .noun, .otherWord, .number:
                keepTag = true
            case .adjective:
                keepTag = token.first?.isUppercase == true || token.count >= 6
            default:
                keepTag = token.first?.isUppercase == true || token.contains("-")
            }

            if keepTag && !meaningfulWords.contains(where: { $0.lowercased() == tokenLower }) {
                meaningfulWords.append(token)
            }
            return true
        }

        let cleanTopic = topicHint.trimmingCharacters(in: .whitespacesAndNewlines)

        // Если вопрос ссылается на предыдущую реплику («Что означает это слово?»)
        if hasAnaphora && !cleanTopic.isEmpty {
            if meaningfulWords.isEmpty {
                return cleanTopic
            }
            return "\(cleanTopic) \(meaningfulWords.prefix(2).joined(separator: " "))"
        }

        // Если в вопросе нет ни одного имени собственного / сущности (например: «В каком году построено здание?»),
        // подставляем тему диалога («Биг-Бен»)
        let hasNamedEntityInQuery = meaningfulWords.contains { $0.first?.isUppercase == true || $0.contains("-") }
        if !hasNamedEntityInQuery && !cleanTopic.isEmpty {
            if meaningfulWords.isEmpty {
                return cleanTopic
            }
            return "\(cleanTopic) \(meaningfulWords.prefix(3).joined(separator: " "))"
        }

        if !meaningfulWords.isEmpty {
            return meaningfulWords.prefix(5).joined(separator: " ")
        }

        return cleanTopic.isEmpty ? currentQuery : cleanTopic
    }

    /// Фильтрует и ранжирует результаты: статьи, у которых заголовок совпадает с запросом, идут первыми.
    private static func rankAndFilterSnippets(_ snippets: [WebSearchSnippet], query: String) -> [WebSearchSnippet] {
        let keywords = query
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .map { $0.lowercased() }
            .filter { $0.count >= 3 }

        guard !keywords.isEmpty else { return snippets }

        let stems = keywords.map { word -> String in
            if word.count >= 6 { return String(word.prefix(5)) }
            if word.count >= 4 { return String(word.prefix(4)) }
            return word
        }

        let scored: [(snippet: WebSearchSnippet, score: Int)] = snippets.compactMap { item in
            let titleLower = item.title.lowercased()
            let bodyLower = item.snippet.lowercased()

            var score = 0
            for stem in stems {
                if titleLower.contains(stem) {
                    score += 5
                } else if bodyLower.contains(stem) {
                    score += 1
                }
            }

            // Штрафуем словарные указатели и общие сборники
            if titleLower.contains("словник") || titleLower.contains("эсбе/") {
                score -= 2
            }

            return score > 0 ? (item, score) : nil
        }

        return scored
            .sorted { $0.score > $1.score }
            .map { $0.snippet }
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
            return trimmed.count > 1000 ? String(trimmed.prefix(1000)) + "…" : trimmed
        } catch {
            return nil
        }
    }

    // MARK: - Wikisource API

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

                if results.isEmpty, let fullText = await fetchMediaWikiPlainExtract(host: "\(lang).wikisource.org", title: title, maxChars: 1400), !fullText.isEmpty {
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
