//
//  WebSearchService.swift
//  LLMFarm
//

import Foundation

struct WebSearchResult: Identifiable, Hashable {
    let id = UUID()
    let title: String
    let url: String
    let snippet: String
    let pageExcerpt: String
    let domain: String

    var bestContent: String {
        let excerpt = pageExcerpt.trimmingCharacters(in: .whitespacesAndNewlines)
        if excerpt.count >= 120 {
            return excerpt
        }
        return [snippet, excerpt]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }
}

struct WebSearchResponse {
    let originalQuery: String
    let resolvedQuery: String
    let results: [WebSearchResult]
    let formattedPromptContext: String
}

final class WebSearchService {
    static let shared = WebSearchService()

    private let session: URLSession
    private let userAgent = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"

    private let blockedDomains: Set<String> = [
        "pinterest.com", "pinterest.ru", "facebook.com", "instagram.com",
        "tiktok.com", "twitter.com", "x.com", "vk.com", "ok.ru",
        "aliexpress.com", "aliexpress.ru", "ozon.ru", "wildberries.ru",
        "avito.ru", "amazon.com", "ebay.com"
    ]

    private init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 8.0
        config.timeoutIntervalForResource = 14.0
        config.httpAdditionalHeaders = [
            "User-Agent": userAgent,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7"
        ]
        self.session = URLSession(configuration: config)
    }

    // MARK: - Основной вход поиска

    func search(
        query: String,
        conversationHistory: [Message] = [],
        chatId: String? = nil,
        maxResults: Int = 4,
        maxCharsPerSource: Int = 950
    ) async -> WebSearchResponse {
        let resolvedQuery = ChatMemoryManager.shared.buildContextualSearchQuery(
            for: query,
            messages: conversationHistory,
            chatId: chatId
        )

        async let ddgTask = searchDuckDuckGo(query: resolvedQuery, limit: maxResults + 2)
        async let wikiTask = searchWikipedia(query: resolvedQuery, limit: 2, maxChars: maxCharsPerSource)

        let (ddgCandidates, wikiResults) = await (ddgTask, wikiTask)

        var mergedCandidates: [RawSearchCandidate] = []
        var seenURLs = Set<String>()

        for item in wikiResults {
            let norm = normalizeURLKey(item.url)
            if seenURLs.insert(norm).inserted {
                mergedCandidates.append(item)
            }
        }

        for item in ddgCandidates {
            let norm = normalizeURLKey(item.url)
            if !isBlockedDomain(item.domain), seenURLs.insert(norm).inserted {
                mergedCandidates.append(item)
            }
        }

        let topCandidates = Array(mergedCandidates.prefix(maxResults))
        let queryKeywords = extractQueryKeywords(from: resolvedQuery + " " + query)
        let enriched = await enrichCandidatesWithPageContent(
            topCandidates,
            queryKeywords: queryKeywords,
            maxCharsPerSource: maxCharsPerSource
        )
        let validResults = enriched.filter { !$0.bestContent.isEmpty || !$0.title.isEmpty }

        let promptBlock = formatSearchContext(
            originalQuery: query,
            resolvedQuery: resolvedQuery,
            results: validResults
        )

        return WebSearchResponse(
            originalQuery: query,
            resolvedQuery: resolvedQuery,
            results: validResults,
            formattedPromptContext: promptBlock
        )
    }

    // MARK: - DuckDuckGo HTML поиск

    private struct RawSearchCandidate {
        let title: String
        let url: String
        let snippet: String
        let domain: String
        let preloadedExcerpt: String?
    }

    private func searchDuckDuckGo(query: String, limit: Int) async -> [RawSearchCandidate] {
        guard var components = URLComponents(string: "https://html.duckduckgo.com/html/") else {
            return []
        }
        components.queryItems = [
            URLQueryItem(name: "q", value: query),
            URLQueryItem(name: "kl", value: detectPreferredRegion(for: query))
        ]
        guard let url = components.url else { return [] }

        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 7.0

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode),
                  let html = String(data: data, encoding: .utf8) else {
                return []
            }
            return parseDuckDuckGoHTML(html, limit: limit)
        } catch {
            return []
        }
    }

    private func parseDuckDuckGoHTML(_ html: String, limit: Int) -> [RawSearchCandidate] {
        var results: [RawSearchCandidate] = []

        let blockPattern = #"<div class="result results_links[^"]*"[\s\S]*?</div>\s*</div>"#
        let linkPattern = #"<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>"#
        let snippetPattern = #"<a[^>]*class="result__snippet"[^>]*>([\s\S]*?)</a>"#

        guard let blockRegex = try? NSRegularExpression(pattern: blockPattern, options: [.caseInsensitive]),
              let linkRegex = try? NSRegularExpression(pattern: linkPattern, options: [.caseInsensitive]),
              let snippetRegex = try? NSRegularExpression(pattern: snippetPattern, options: [.caseInsensitive]) else {
            return []
        }

        let nsHTML = html as NSString
        let matches = blockRegex.matches(in: html, range: NSRange(location: 0, length: nsHTML.length))

        for match in matches {
            if results.count >= limit { break }
            let block = nsHTML.substring(with: match.range)
            let nsBlock = block as NSString
            let blockRange = NSRange(location: 0, length: nsBlock.length)

            guard let linkMatch = linkRegex.firstMatch(in: block, range: blockRange),
                  linkMatch.numberOfRanges >= 3 else {
                continue
            }

            let rawHref = nsBlock.substring(with: linkMatch.range(at: 1))
            let rawTitle = nsBlock.substring(with: linkMatch.range(at: 2))

            guard let resolvedURL = decodeDuckDuckGoRedirectURL(rawHref),
                  let urlObj = URL(string: resolvedURL),
                  let host = urlObj.host?.lowercased(),
                  !host.contains("duckduckgo.com") else {
                continue
            }

            let title = cleanHTMLText(rawTitle)
            var snippet = ""
            if let snipMatch = snippetRegex.firstMatch(in: block, range: blockRange),
               snipMatch.numberOfRanges >= 2 {
                snippet = cleanHTMLText(nsBlock.substring(with: snipMatch.range(at: 1)))
            }

            guard !title.isEmpty else { continue }
            let domain = host.hasPrefix("www.") ? String(host.dropFirst(4)) : host

            results.append(
                RawSearchCandidate(
                    title: title,
                    url: resolvedURL,
                    snippet: snippet,
                    domain: domain,
                    preloadedExcerpt: nil
                )
            )
        }

        return results
    }

    private func decodeDuckDuckGoRedirectURL(_ href: String) -> String? {
        let unescaped = decodeHTMLEntities(href)
        if unescaped.hasPrefix("http://") || unescaped.hasPrefix("https://") {
            if let comps = URLComponents(string: unescaped),
               let uddg = comps.queryItems?.first(where: { $0.name == "uddg" })?.value {
                return uddg
            }
            return unescaped
        }
        if unescaped.hasPrefix("//") {
            let full = "https:" + unescaped
            if let comps = URLComponents(string: full),
               let uddg = comps.queryItems?.first(where: { $0.name == "uddg" })?.value {
                return uddg
            }
            return full
        }
        return nil
    }

    // MARK: - Wikipedia API

    private func searchWikipedia(query: String, limit: Int, maxChars: Int) async -> [RawSearchCandidate] {
        let lang = containsCyrillic(query) ? "ru" : "en"
        guard var components = URLComponents(string: "https://\(lang).wikipedia.org/w/api.php") else {
            return []
        }
        components.queryItems = [
            URLQueryItem(name: "action", value: "query"),
            URLQueryItem(name: "generator", value: "search"),
            URLQueryItem(name: "gsrsearch", value: query),
            URLQueryItem(name: "gsrlimit", value: "\(limit)"),
            URLQueryItem(name: "prop", value: "extracts|info"),
            URLQueryItem(name: "exintro", value: "1"),
            URLQueryItem(name: "explaintext", value: "1"),
            URLQueryItem(name: "exchars", value: "\(maxChars)"),
            URLQueryItem(name: "inprop", value: "url"),
            URLQueryItem(name: "format", value: "json")
        ]

        guard let url = components.url else { return [] }
        var request = URLRequest(url: url)
        request.timeoutInterval = 5.0

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode),
                  let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let queryDict = json["query"] as? [String: Any],
                  let pages = queryDict["pages"] as? [String: [String: Any]] else {
                return []
            }

            let sortedPages = pages.values.sorted {
                ($0["index"] as? Int ?? 99) < ($1["index"] as? Int ?? 99)
            }

            var out: [RawSearchCandidate] = []
            for page in sortedPages.prefix(limit) {
                guard let title = page["title"] as? String,
                      let fullURL = page["fullurl"] as? String else {
                    continue
                }
                let extract = (page["extract"] as? String ?? "")
                    .replacingOccurrences(of: "\s+", with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespacesAndNewlines)

                guard !extract.isEmpty else { continue }
                out.append(
                    RawSearchCandidate(
                        title: title,
                        url: fullURL,
                        snippet: String(extract.prefix(240)),
                        domain: "\(lang).wikipedia.org",
                        preloadedExcerpt: String(extract.prefix(maxChars))
                    )
                )
            }
            return out
        } catch {
            return []
        }
    }

    // MARK: - Параллельная загрузка и релевантный скоринг абзацев

    private func enrichCandidatesWithPageContent(
        _ candidates: [RawSearchCandidate],
        queryKeywords: [String],
        maxCharsPerSource: Int
    ) async -> [WebSearchResult] {
        await withTaskGroup(of: (Int, WebSearchResult).self) { group in
            for (idx, candidate) in candidates.enumerated() {
                group.addTask {
                    if let preloaded = candidate.preloadedExcerpt, !preloaded.isEmpty {
                        return (
                            idx,
                            WebSearchResult(
                                title: candidate.title,
                                url: candidate.url,
                                snippet: candidate.snippet,
                                pageExcerpt: String(preloaded.prefix(maxCharsPerSource)),
                                domain: candidate.domain
                            )
                        )
                    }

                    let fetchedText = await self.fetchRelevantPageText(
                        from: candidate.url,
                        queryKeywords: queryKeywords,
                        maxChars: maxCharsPerSource
                    )
                    return (
                        idx,
                        WebSearchResult(
                            title: candidate.title,
                            url: candidate.url,
                            snippet: candidate.snippet,
                            pageExcerpt: fetchedText,
                            domain: candidate.domain
                        )
                    )
                }
            }

            var ordered: [(Int, WebSearchResult)] = []
            for await pair in group {
                ordered.append(pair)
            }
            return ordered.sorted { $0.0 < $1.0 }.map { $0.1 }
        }
    }

    private func fetchRelevantPageText(
        from urlString: String,
        queryKeywords: [String],
        maxChars: Int
    ) async -> String {
        guard let url = URL(string: urlString) else { return "" }
        var request = URLRequest(url: url)
        request.timeoutInterval = 4.5

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse,
                  (200...299).contains(http.statusCode),
                  let contentType = http.value(forHTTPHeaderField: "Content-Type")?.lowercased(),
                  contentType.contains("text/html") || contentType.contains("text/plain") || contentType.contains("xhtml") else {
                return ""
            }

            let limitedData = data.prefix(350_000)
            let html = String(data: limitedData, encoding: .utf8)
                ?? String(data: limitedData, encoding: .windowsCP1251)
                ?? String(data: limitedData, encoding: .isoLatin1)
                ?? ""

            guard !html.isEmpty else { return "" }
            return extractScoredTextFromHTML(html, queryKeywords: queryKeywords, maxChars: maxChars)
        } catch {
            return ""
        }
    }

    private func extractScoredTextFromHTML(
        _ html: String,
        queryKeywords: [String],
        maxChars: Int
    ) -> String {
        var cleaned = html

        let stripPatterns = [
            #"<script[\s\S]*?</script>"#,
            #"<style[\s\S]*?</style>"#,
            #"<noscript[\s\S]*?</noscript>"#,
            #"<nav[\s\S]*?</nav>"#,
            #"<header[\s\S]*?</header>"#,
            #"<footer[\s\S]*?</footer>"#,
            #"<aside[\s\S]*?</aside>"#,
            #"<form[\s\S]*?</form>"#,
            #"<svg[\s\S]*?</svg>"#,
            #"<!--[\s\S]*?-->"#
        ]

        for pattern in stripPatterns {
            cleaned = cleaned.replacingOccurrences(of: pattern, with: " ", options: [.regularExpression, .caseInsensitive])
        }

        let paragraphPattern = #"<(?:p|article|li|blockquote|td|h2|h3)[^>]*>([\s\S]*?)</(?:p|article|li|blockquote|td|h2|h3)>"#
        guard let regex = try? NSRegularExpression(pattern: paragraphPattern, options: [.caseInsensitive]) else {
            return String(cleanHTMLText(cleaned).prefix(maxChars))
        }

        let ns = cleaned as NSString
        let matches = regex.matches(in: cleaned, range: NSRange(location: 0, length: ns.length))

        struct ScoredChunk {
            let order: Int
            let score: Int
            let text: String
        }

        let boilerplateMarkers = [
            "cookie", "куки", "политика конфиденциальности", "пользовательское соглашение",
            "все права защищены", "all rights reserved", "подписаться", "читать также",
            "поделиться в", "войти в аккаунт", "регистрация", "реклама на сайте"
        ]

        var scoredChunks: [ScoredChunk] = []
        var seenNormalized = Set<String>()

        for (order, match) in matches.enumerated() where match.numberOfRanges >= 2 {
            let rawSegment = ns.substring(with: match.range(at: 1))
            let text = cleanHTMLText(rawSegment)
            guard text.count >= 45 && text.count <= 900 else { continue }

            let lower = text.lowercased()
            if boilerplateMarkers.contains(where: { lower.contains($0) }) {
                continue
            }

            let dedupKey = String(lower.prefix(80))
            guard seenNormalized.insert(dedupKey).inserted else { continue }

            var score = 0
            for kw in queryKeywords where lower.contains(kw) {
                score += (kw.count >= 5 ? 4 : 2)
            }
            // Бонус за конкретику (числа, единицы измерения, даты)
            if text.rangeOfCharacter(from: .decimalDigits) != nil {
                score += 2
            }
            // Небольшой приоритет верхним содержательным абзацам статьи при равном скоре
            if order < 12 {
                score += 1
            }

            scoredChunks.append(ScoredChunk(order: order, score: score, text: text))
        }

        guard !scoredChunks.isEmpty else {
            return String(cleanHTMLText(cleaned).prefix(maxChars))
        }

        // Выбираем наиболее релевантные абзацы, затем восстанавливаем их естественный порядок чтения
        let topByRelevance = scoredChunks.sorted {
            if $0.score == $1.score { return $0.order < $1.order }
            return $0.score > $1.score
        }

        var selected: [ScoredChunk] = []
        var totalLen = 0
        for item in topByRelevance {
            if totalLen + item.text.count + 1 > maxChars && !selected.isEmpty {
                continue
            }
            selected.append(item)
            totalLen += item.text.count + 1
            if totalLen >= maxChars {
                break
            }
        }

        let orderedText = selected
            .sorted { $0.order < $1.order }
            .map { $0.text }
            .joined(separator: "
")

        return String(orderedText.prefix(maxChars))
    }

    // MARK: - Формирование контекста для LLM

    private func formatSearchContext(
        originalQuery: String,
        resolvedQuery: String,
        results: [WebSearchResult]
    ) -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        let today = formatter.string(from: Date())

        guard !results.isEmpty else {
            return """
            [WEB SEARCH CONTEXT | Date: \(today) | Query: "\(resolvedQuery)"]
            No verified web results were retrieved. Do NOT invent facts, URLs, prices, or dates. Tell the user directly that search returned no verified data.
            """
        }

        var blocks: [String] = [
            "[WEB SEARCH CONTEXT | Date: \(today) | Resolved Query: "\(resolvedQuery)"]",
            "ANSWER RULES:",
            "- Answer the user's exact question directly in the first 1–2 sentences without filler.",
            "- Rely ONLY on facts explicitly present in the sources below; never guess missing details.",
            "- Cite source numbers like [1], [2] and respond in the user's language.",
            ""
        ]

        for (index, item) in results.enumerated() {
            let num = index + 1
            let body = item.bestContent.isEmpty ? item.title : item.bestContent
            blocks.append("[\(num)] \(item.title) (\(item.domain))")
            blocks.append("Excerpt: \(body)")
            blocks.append("")
        }

        return blocks.joined(separator: "
")
    }

    // MARK: - Текстовые утилиты

    private func extractQueryKeywords(from text: String) -> [String] {
        let stop: Set<String> = [
            "как", "что", "где", "когда", "почему", "какой", "какая", "какие", "сколько",
            "про", "для", "без", "или", "если", "чтобы", "можно", "нужно", "надо",
            "the", "and", "for", "with", "what", "how", "when", "where", "why", "which"
        ]
        return text.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 3 && !stop.contains($0) }
    }

    private func cleanHTMLText(_ raw: String) -> String {
        let withoutTags = raw.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)
        let unescaped = decodeHTMLEntities(withoutTags)
        return unescaped
            .replacingOccurrences(of: "\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func decodeHTMLEntities(_ text: String) -> String {
        var s = text
        let entities: [String: String] = [
            "&amp;": "&", "&quot;": """, "&#39;": "'", "&apos;": "'",
            "&lt;": "<", "&gt;": ">", "&nbsp;": " ", "&mdash;": "—",
            "&ndash;": "–", "&laquo;": "«", "&raquo;": "»", "&hellip;": "…"
        ]
        for (entity, replacement) in entities {
            s = s.replacingOccurrences(of: entity, with: replacement)
        }
        return s
    }

    private func normalizeURLKey(_ url: String) -> String {
        url.lowercased()
            .replacingOccurrences(of: "https://", with: "")
            .replacingOccurrences(of: "http://", with: "")
            .replacingOccurrences(of: "www.", with: "")
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    }

    private func isBlockedDomain(_ domain: String) -> Bool {
        blockedDomains.contains { domain == $0 || domain.hasSuffix(".\($0)") }
    }

    private func containsCyrillic(_ text: String) -> Bool {
        text.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
    }

    private func detectPreferredRegion(for query: String) -> String {
        containsCyrillic(query) ? "ru-ru" : "wt-wt"
    }
}
