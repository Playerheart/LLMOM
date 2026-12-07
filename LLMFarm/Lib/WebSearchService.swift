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

    /// Выполняет поиск в интернете (Wikipedia API + DuckDuckGo) без необходимости API-ключей
    /// и формирует структурированный контекст для локальной LLM.
    static func searchAndBuildPrompt(query: String, maxResults: Int = 3) async -> (prompt: String, hasResults: Bool) {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return (query, false)
        }

        let isCyrillic = trimmed.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let wikiLang = isCyrillic ? "ru" : "en"

        async let wikiResults = searchWikipedia(query: trimmed, lang: wikiLang, limit: maxResults)
        async let ddgResults = searchDuckDuckGo(query: trimmed, limit: maxResults)

        var combined: [WebSearchSnippet] = []
        let w = await wikiResults
        let d = await ddgResults

        combined.append(contentsOf: w)
        for item in d where combined.count < maxResults + 1 {
            if !combined.contains(where: { $0.title.lowercased() == item.title.lowercased() }) {
                combined.append(item)
            }
        }

        let topSnippets = Array(combined.prefix(maxResults))
        guard !topSnippets.isEmpty else {
            return (query, false)
        }

        var contextBlocks: [String] = []
        for (idx, item) in topSnippets.enumerated() {
            var block = "[\(idx + 1)] \(item.title) (\(item.source))"
            if !item.url.isEmpty {
                block += "\nURL: \(item.url)"
            }
            block += "\n\(item.snippet)"
            contextBlocks.append(block)
        }

        let sourcesText = contextBlocks.joined(separator: "\n\n---\n\n")
        let groundedPrompt = """
        Используй приведённые ниже актуальные сведения из интернета для точного ответа на вопрос пользователя.
        Правила:
        1. Опирайся строго на факты, цитаты и даты из источников ниже.
        2. Ничего не выдумывай от себя. Если в источниках нет точного ответа, честно сообщи об этом.
        3. Отвечай на языке вопроса пользователя.

        Источники из интернета:
        \(sourcesText)

        Вопрос пользователя: \(trimmed)
        """

        return (groundedPrompt, true)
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
        request.timeoutInterval = 8.0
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

                // Подтягиваем краткую выжимку первой статьи для большей полноты фактов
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
            return trimmed.count > 900 ? String(trimmed.prefix(900)) + "…" : trimmed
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
        request.timeoutInterval = 8.0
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
