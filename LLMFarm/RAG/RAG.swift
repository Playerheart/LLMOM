//
//  RAG.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import PDFKit
import NaturalLanguage
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

/// Максимальное количество RAG-документов в одном чате (1 документ для анализа или 2 для сравнения).
public let maxRagFilesPerChat: Int = 2

private var defaultSmartChunkSize: Int = 900
private var defaultSmartChunkOverlap: Int = 160
private var scannedTargetURL: URL?
private var folderContents: [DiskItem]?
private var folderTextIds: [String]?
private var folderTextChunks: [String]?
private var folderTextMetadata: [[String: String]]?

var files = Files()

/// Единый список разрешённых UTTypes для выбора документов, логов и исходников в iOS/macOS.
public let ragAllowedContentTypes: [UTType] = [
    .item,
    .data,
    .content,
    .pdf,
    .plainText,
    .text
]

// MARK: - Структуры Манифеста, Паспорта документа и Swift Diff

public struct RAGClauseEntry: Codable, Hashable {
    public let clauseId: String
    public let page: Int
    public let sectionTitle: String
    public let text: String
}

public struct RAGDocumentRecord: Codable, Identifiable, Hashable {
    public var id: String { fileName }
    public let fileName: String
    public let pageCount: Int
    public let charCount: Int
    public let fileSizeBytes: Int64
    public var isSelected: Bool
    public let passportSummary: String
    public let clauses: [RAGClauseEntry]
}

public struct RAGChatManifest: Codable {
    public var documents: [RAGDocumentRecord]
}

public struct RAGHybridSearchHit {
    public let text: String
    public let source: String
    public let page: String
    public let section: String
    public let score: Float
}

// MARK: - Управление манифестом и выбором файлов

private func manifestFileURL(in ragURL: URL) -> URL {
    ragURL.appendingPathComponent("RAG_manifest.json")
}

public func loadRAGManifest(ragURL: URL) -> RAGChatManifest {
    let url = manifestFileURL(in: ragURL)
    guard let data = try? Data(contentsOf: url),
          let manifest = try? JSONDecoder().decode(RAGChatManifest.self, from: data) else {
        return RAGChatManifest(documents: [])
    }
    return manifest
}

public func saveRAGManifest(_ manifest: RAGChatManifest, ragURL: URL) {
    try? FileManager.default.createDirectory(at: ragURL, withIntermediateDirectories: true)
    let url = manifestFileURL(in: ragURL)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted]
    if let data = try? encoder.encode(manifest) {
        try? data.write(to: url, options: .atomic)
    }
}

/// Переключает активность (галочку) конкретного файла. Минимум один файл всегда остаётся выбранным.
public func setRAGDocumentSelected(
    fileName: String,
    isSelected: Bool,
    ragURL: URL,
    semanticMap: SemanticContextMapManager? = nil
) -> [RAGDocumentRecord] {
    var manifest = loadRAGManifest(ragURL: ragURL)
    guard let targetIdx = manifest.documents.firstIndex(where: { $0.fileName == fileName }) else {
        return manifest.documents
    }

    if !isSelected {
        let otherSelectedCount = manifest.documents.enumerated().filter { $0.offset != targetIdx && $0.element.isSelected }.count
        if otherSelectedCount == 0 {
            return manifest.documents
        }
    }

    manifest.documents[targetIdx].isSelected = isSelected
    saveRAGManifest(manifest, ragURL: ragURL)

    if let semanticMap {
        let updatedDoc = manifest.documents[targetIdx]
        if isSelected {
            let parsedClauses = updatedDoc.clauses.map { entry in
                ParsedDocumentClause(
                    chapter: entry.sectionTitle,
                    clauseNumber: entry.clauseId == "Преамбула" ? nil : entry.clauseId,
                    title: DocumentClauseParser.truncateAtWordBoundary(entry.text, maxChars: 80),
                    content: entry.text,
                    pageNumber: entry.page
                )
            }
            semanticMap.indexDocumentClauses(fileName: updatedDoc.fileName, clauses: parsedClauses)
        } else {
            semanticMap.removeDocument(fileName: updatedDoc.fileName)
        }
    }

    return manifest.documents
}

/// Синхронизирует манифест с реальными файлами в папке `docs` чата.
public func syncRAGManifestWithDocs(
    docsRelDir: String,
    ragURL: URL,
    semanticMap: SemanticContextMapManager? = nil
) async -> [RAGDocumentRecord] {
    semanticMap?.bindStorageDirectory(ragURL)
    var manifest = loadRAGManifest(ragURL: ragURL)
    let targetExts = [".pdf", ".txt", ".md", ".log", ".csv", ".json", ".swift", ".py", ".yml", ".yaml"]
    let diskList = getFileListByExts(dir: docsRelDir, exts: targetExts) ?? []
    let diskNames = Set(diskList.compactMap { $0["file_name"] })

    var changed = false
    let beforeCount = manifest.documents.count
    let removedNames = manifest.documents.filter { !diskNames.contains($0.fileName) }.map { $0.fileName }
    manifest.documents.removeAll { !diskNames.contains($0.fileName) }
    if manifest.documents.count != beforeCount {
        changed = true
        for name in removedNames {
            semanticMap?.removeDocument(fileName: name)
        }
    }

    if let docsBase = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(docsRelDir) {
        for item in diskList {
            guard let fName = item["file_name"] else { continue }
            if !manifest.documents.contains(where: { $0.fileName == fName }) && manifest.documents.count < maxRagFilesPerChat {
                let fileURL = docsBase.appendingPathComponent(fName)
                if let record = buildDocumentRecord(from: fileURL, isSelected: true, semanticMap: semanticMap) {
                    manifest.documents.append(record)
                    changed = true
                }
            }
        }
    }

    if !manifest.documents.isEmpty && !manifest.documents.contains(where: { $0.isSelected }) {
        manifest.documents[0].isSelected = true
        changed = true
    }

    if changed {
        saveRAGManifest(manifest, ragURL: ragURL)
    }

    if let semanticMap {
        for doc in manifest.documents {
            if doc.isSelected {
                let alreadyIndexed = semanticMap.roots.contains { $0.isDocument && $0.entityName == doc.fileName }
                if !alreadyIndexed {
                    let parsedClauses = doc.clauses.map { entry in
                        ParsedDocumentClause(
                            chapter: entry.sectionTitle,
                            clauseNumber: entry.clauseId == "Преамбула" ? nil : entry.clauseId,
                            title: DocumentClauseParser.truncateAtWordBoundary(entry.text, maxChars: 80),
                            content: entry.text,
                            pageNumber: entry.page
                        )
                    }
                    semanticMap.indexDocumentClauses(fileName: doc.fileName, clauses: parsedClauses)
                }
            } else {
                semanticMap.removeDocument(fileName: doc.fileName)
            }
        }
    }

    return manifest.documents
}

/// Гарантирует, что все документы из манифеста действительно присутствуют в `similarityIndex` текущего чата.
public func ensureDocumentsIndexed(ragURL: URL, chunkSize: Int = 900, chunkOverlap: Int = 160) async {
    let manifest = loadRAGManifest(ragURL: ragURL)
    guard !manifest.documents.isEmpty else { return }

    if loadedIndexDirectoryPath != ragURL.path {
        similarityIndex = nil
        loadedIndexDirectoryPath = nil
    }

    if similarityIndex == nil {
        await loadExistingIndex(url: ragURL, name: "RAG_index")
    }
    if similarityIndex == nil {
        similarityIndex = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
        loadedIndexDirectoryPath = ragURL.path
    }
    guard let index = similarityIndex else { return }

    let indexedSources = Set(index.indexItems.compactMap { $0.metadata["source"] })
    var didAddAny = false

    for record in manifest.documents where !indexedSources.contains(record.fileName) {
        let builtChunks = buildSmartChunksForDocument(
            record: record,
            chunkSize: max(chunkSize, defaultSmartChunkSize),
            chunkOverlap: max(chunkOverlap, defaultSmartChunkOverlap)
        )
        if !builtChunks.isEmpty {
            await index.addItems(
                ids: builtChunks.map { $0.id },
                texts: builtChunks.map { $0.text },
                metadata: builtChunks.map { $0.metadata }
            )
            didAddAny = true
        }
    }

    if didAddAny {
        similarityIndex = index
        loadedIndexDirectoryPath = ragURL.path
        saveIndex(url: ragURL, name: "RAG_index")
    }
}

// MARK: - Безопасное копирование файла

public func copyDocumentForRAG(from selectedFile: URL, toRelativeDir relDir: String) -> URL? {
    let hasAccess = selectedFile.startAccessingSecurityScopedResource()
    defer {
        if hasAccess {
            selectedFile.stopAccessingSecurityScopedResource()
        }
    }

    guard let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
        return nil
    }

    let destinationDir = documentsPath.appendingPathComponent(relDir)
    try? FileManager.default.createDirectory(at: destinationDir, withIntermediateDirectories: true)

    let nativeReaderExts: Set<String> = ["pdf", "txt", "md", "json", "csv", "swift", "py", "js", "ts", "html", "xml", "yml", "yaml", "log"]
    var targetName = selectedFile.lastPathComponent
    let ext = selectedFile.pathExtension.lowercased()
    if ext.isEmpty || !nativeReaderExts.contains(ext) {
        targetName += ".txt"
    }

    let destinationFile = destinationDir.appendingPathComponent(targetName)

    var coordinatedError: NSError?
    var copiedURL: URL?
    let coordinator = NSFileCoordinator()
    coordinator.coordinate(readingItemAt: selectedFile, options: [.withoutChanges], error: &coordinatedError) { actualURL in
        do {
            if FileManager.default.fileExists(atPath: destinationFile.path) {
                try FileManager.default.removeItem(at: destinationFile)
            }
            try FileManager.default.copyItem(at: actualURL, to: destinationFile)
            copiedURL = destinationFile
        } catch {
            print("RAG copyDocument coordinated error: \(error.localizedDescription)")
        }
    }

    if let result = copiedURL {
        return result
    }

    do {
        if FileManager.default.fileExists(atPath: destinationFile.path) {
            try FileManager.default.removeItem(at: destinationFile)
        }
        try FileManager.default.copyItem(at: selectedFile, to: destinationFile)
        return destinationFile
    } catch {
        print("RAG copyDocument fallback error: \(error.localizedDescription)")
        return nil
    }
}

// MARK: - Постраничный парсинг PDF, склейка таблиц и Паспорт документа

private struct ParsedPageContent {
    let pageNumber: Int
    let cleanedText: String
    let sectionHeading: String
}

private func extractPagesFromDocument(at fileURL: URL) -> [ParsedPageContent] {
    let ext = fileURL.pathExtension.lowercased()
    if ext == "pdf", let pdfDoc = PDFDocument(url: fileURL) {
        var rawPages: [(Int, String)] = []
        for idx in 0..<pdfDoc.pageCount {
            let pageText = pdfDoc.page(at: idx)?.string ?? ""
            rawPages.append((idx + 1, pageText))
        }
        return normalizeAndCleanPages(rawPages)
    }

    if let rawText = try? String(contentsOf: fileURL, encoding: .utf8), !rawText.isEmpty {
        let lines = rawText.components(separatedBy: .newlines)
        let targetPageLines = 45
        let maxPageLines = 65
        var pages: [(Int, String)] = []
        var pageNum = 1
        var idx = 0
        while idx < lines.count {
            var end = min(idx + targetPageLines, lines.count)
            // Ищем ближайшую пустую строку (границу абзаца/пункта), чтобы не разрывать пункт посередине
            if end < lines.count {
                let searchLimit = min(idx + maxPageLines, lines.count)
                if let blankIdx = (end..<searchLimit).first(where: { lines[$0].trimmingCharacters(in: .whitespaces).isEmpty }) {
                    end = blankIdx + 1
                }
            }
            let chunk = lines[idx..<end].joined(separator: "\n")
            pages.append((pageNum, chunk))
            pageNum += 1
            idx = end
        }
        return normalizeAndCleanPages(pages)
    }

    return []
}

private func normalizeAndCleanPages(_ rawPages: [(Int, String)]) -> [ParsedPageContent] {
    var lineFrequency: [String: Int] = [:]
    for (_, text) in rawPages {
        let uniqueLines = Set(
            text.components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { $0.count >= 12 }
        )
        for line in uniqueLines {
            lineFrequency[line, default: 0] += 1
        }
    }
    let repeatedBoilerplate = Set(lineFrequency.filter { $0.value >= 3 }.keys)

    let tableHeaderKeywords = [
        "наименование", "фамилия", "страховая сумма", "код услуги", "номер телефона",
        "параметр", "единица", "количество", "стоимость", "итого", "характеристика",
        "мощность", "напряжение", "сечение", "марка", "parameter", "description", "amount", "price"
    ]

    var result: [ParsedPageContent] = []
    var currentSection = "Общие положения"

    for (pageNum, rawText) in rawPages {
        let rawLines = rawText.components(separatedBy: .newlines)
        var cleanedLines: [String] = []
        var activeTableHeaders: [String] = []

        for rawLine in rawLines {
            let line = rawLine
                .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { continue }

            if pageNum > 6 && repeatedBoilerplate.contains(line) {
                continue
            }

            if isSectionHeaderLine(line) {
                currentSection = DocumentClauseParser.truncateAtWordBoundary(line, maxChars: 90)
                activeTableHeaders = []
            }

            if line.contains("|") {
                let cells = line
                    .split(separator: "|", omittingEmptySubsequences: false)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }

                if cells.count >= 2 {
                    let isHeaderRow = cells.contains { cell in
                        let l = cell.lowercased()
                        return tableHeaderKeywords.contains(where: { l.contains($0) })
                    }
                    if isHeaderRow {
                        activeTableHeaders = cells
                        cleanedLines.append("Таблица [\(cells.joined(separator: " | "))]:")
                        continue
                    } else if !activeTableHeaders.isEmpty && activeTableHeaders.count == cells.count {
                        var paired: [String] = []
                        for i in 0..<cells.count {
                            paired.append("\(activeTableHeaders[i]): \(cells[i])")
                        }
                        cleanedLines.append("• " + paired.joined(separator: "; "))
                        continue
                    }
                }
            }

            cleanedLines.append(line)
        }

        let joined = cleanedLines.joined(separator: "\n")
        if !joined.isEmpty {
            result.append(ParsedPageContent(
                pageNumber: pageNum,
                cleanedText: joined,
                sectionHeading: currentSection
            ))
        }
    }

    return result
}

private func isSectionHeaderLine(_ line: String) -> Bool {
    let lower = line.lowercased()
    if lower.hasPrefix("глава ") || lower.hasPrefix("раздел ") || lower.hasPrefix("приложение ") || lower.hasPrefix("статья ") {
        return true
    }
    if line.range(of: "^(Глава|Раздел|Приложение|Статья|Бөлім|Тарау|Қосымша)\\s+[0-9№IVX]+", options: [.regularExpression, .caseInsensitive]) != nil {
        return true
    }
    return false
}

private func extractClauses(from pages: [ParsedPageContent]) -> (entries: [RAGClauseEntry], parsed: [ParsedDocumentClause]) {
    let pageTuples = pages.map { (pageNumber: $0.pageNumber, text: $0.cleanedText) }
    let parsedClauses = DocumentClauseParser.parseClauses(from: pageTuples)

    let entries = parsedClauses.map { clause in
        RAGClauseEntry(
            clauseId: clause.clauseNumber ?? "Преамбула",
            page: clause.pageNumber,
            sectionTitle: clause.chapter ?? "Документ",
            text: clause.content
        )
    }
    return (entries, parsedClauses)
}

private func buildDocumentRecord(
    from fileURL: URL,
    isSelected: Bool,
    semanticMap: SemanticContextMapManager? = nil
) -> RAGDocumentRecord? {
    let pages = extractPagesFromDocument(at: fileURL)
    guard !pages.isEmpty else { return nil }

    let fullText = pages.map { $0.cleanedText }.joined(separator: "\n")
    let extracted = extractClauses(from: pages)
    if isSelected {
        semanticMap?.indexDocumentClauses(fileName: fileURL.lastPathComponent, clauses: extracted.parsed)
    }

    let fileSize = Int64(fileSize(fromPath: fileURL.path) ?? 0)
    let passport = generateDocumentPassport(
        fileName: fileURL.lastPathComponent,
        pages: pages,
        clauses: extracted.parsed,
        fullText: fullText
    )

    return RAGDocumentRecord(
        fileName: fileURL.lastPathComponent,
        pageCount: pages.count,
        charCount: fullText.count,
        fileSizeBytes: fileSize,
        isSelected: isSelected,
        passportSummary: passport,
        clauses: extracted.entries
    )
}

private func generateDocumentPassport(
    fileName: String,
    pages: [ParsedPageContent],
    clauses: [ParsedDocumentClause],
    fullText: String
) -> String {
    var lines: [String] = []
    lines.append("ПАСПОРТ ДОКУМЕНТА «\(fileName)» (Страниц: \(pages.count), пунктов: \(clauses.count)):")

    if let firstPage = pages.first {
        let headerSnippet = firstPage.cleanedText
            .components(separatedBy: .newlines)
            .prefix(8)
            .joined(separator: " ")
        lines.append("• Вводная часть: \(DocumentClauseParser.truncateAtWordBoundary(headerSnippet, maxChars: 340))")
    }

    let numbersSummary = extractKeyEntitiesSummary(from: fullText)
    if !numbersSummary.isEmpty {
        lines.append("• Реквизиты, суммы и даты: \(numbersSummary)")
    }

    var structureMap: [String] = []
    var seenChapters = Set<String>()
    for clause in clauses {
        if let chapter = clause.chapter, !seenChapters.contains(chapter) {
            seenChapters.insert(chapter)
            structureMap.append("Стр.\(clause.pageNumber) — \(chapter)")
        } else if let num = clause.clauseNumber, structureMap.count < 14 {
            structureMap.append("Стр.\(clause.pageNumber) [п.\(num)]: \(DocumentClauseParser.truncateAtWordBoundary(clause.title, maxChars: 55))")
        }
        if structureMap.count >= 16 { break }
    }

    if !structureMap.isEmpty {
        lines.append("• Карта разделов и пунктов:\n  " + structureMap.joined(separator: "\n  "))
    }

    let rawPassport = lines.joined(separator: "\n")
    return DocumentClauseParser.truncateAtWordBoundary(rawPassport, maxChars: 1400)
}

private func extractKeyEntitiesSummary(from text: String) -> String {
    var found: [String] = []

    let patterns: [(String, String)] = [
        ("Даты", "\\b\\d{2}\\.\\d{2}\\.\\d{4}\\b"),
        ("Суммы", "\\b\\d{1,3}(?:[\\s\\u00A0]\\d{3})+(?:[.,]\\d+)?\\s*(?:тенге|₸|руб|₽|USD|\\$|EUR|€)?"),
        ("ИИН/БИН", "(?:ИИН|БИН)[:\\s№]*\\d{12}")
    ]

    let nsText = text as NSString
    let fullRange = NSRange(location: 0, length: nsText.length)

    for (label, pattern) in patterns {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { continue }
        let matches = regex.matches(in: text, options: [], range: fullRange)
        var uniqueVals: [String] = []
        for m in matches {
            let val = nsText.substring(with: m.range)
                .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if val.count >= 4 && !uniqueVals.contains(val) {
                uniqueVals.append(val)
            }
            if uniqueVals.count >= 5 { break }
        }
        if !uniqueVals.isEmpty {
            found.append("\(label): \(uniqueVals.joined(separator: ", "))")
        }
    }

    return found.joined(separator: "; ")
}

// MARK: - Нарезка чанков и векторный индекс

private var embeddingModel: any EmbeddingsProtocol = MultiQAMiniLMEmbeddings()
private var distanceMetric: any DistanceMetricProtocol = DotProduct()
private var currentTokenizer: any TokenizerProtocol = BertTokenizer()
private var currentSplitter: any TextSplitterProtocol = RecursiveTokenSplitter(withTokenizer: BertTokenizer())
private var similarityIndex: SimilarityIndex?
private var loadedIndexDirectoryPath: String?

public func updateIndexComponents(currentModel: EmbeddingModelType,
                                   comparisonAlgorithm: SimilarityMetricType,
                                   chunkMethod: TextSplitterType) {
    switch currentModel {
    case .distilbert:
        embeddingModel = DistilbertEmbeddings()
        currentTokenizer = BertTokenizer()
    case .minilmAll:
        embeddingModel = MiniLMEmbeddings()
        currentTokenizer = BertTokenizer()
    case .minilmMultiQA:
        embeddingModel = MultiQAMiniLMEmbeddings()
        currentTokenizer = BertTokenizer()
    case .native:
        embeddingModel = DistilbertEmbeddings()
        currentTokenizer = NativeTokenizer()
    }

    switch comparisonAlgorithm {
    case .dotproduct:
        distanceMetric = DotProduct()
    case .cosine:
        distanceMetric = CosineSimilarity()
    case .euclidian:
        distanceMetric = EuclideanDistance()
    }

    switch chunkMethod {
    case .token:
        currentSplitter = TokenSplitter(withTokenizer: currentTokenizer)
    case .character:
        currentSplitter = CharacterSplitter(withSeparator: " ")
    case .recursive:
        currentSplitter = RecursiveTokenSplitter(withTokenizer: currentTokenizer)
    }
}

func getTokenLength(_ text: String) -> Int {
    return BertTokenizer().tokenize(text: text).count
}

private func buildSmartChunksForDocument(record: RAGDocumentRecord, chunkSize: Int, chunkOverlap: Int) -> [(id: String, text: String, metadata: [String: String])] {
    let targetSize = max(chunkSize, defaultSmartChunkSize)

    var chunks: [(id: String, text: String, metadata: [String: String])] = []
    var currentBuffer = ""
    var currentPage = record.clauses.first?.page ?? 1
    var currentSection = record.clauses.first?.sectionTitle ?? "Документ"
    var currentClauseIds: [String] = []

    func commitBuffer() {
        let clean = currentBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        let clauseLabel = currentClauseIds.isEmpty ? "" : " | п. \(currentClauseIds.joined(separator: ", "))"
        let taggedText = "[\(record.fileName) | Стр. \(currentPage) | \(currentSection)\(clauseLabel)]\n\(clean)"
        chunks.append((
            id: UUID().uuidString,
            text: taggedText,
            metadata: [
                "source": record.fileName,
                "page": "\(currentPage)",
                "section": currentSection,
                "clauses": currentClauseIds.joined(separator: ",")
            ]
        ))
        currentClauseIds.removeAll(keepingCapacity: true)
    }

    for clause in record.clauses {
        let clauseTag = clause.clauseId != "Преамбула" ? clause.clauseId : nil

        if clause.text.count > targetSize {
            commitBuffer()
            let subParts = splitOversizedClauseSafely(clause.text, maxChars: targetSize)
            for part in subParts {
                let cLabel = clauseTag != nil ? " | п. \(clauseTag!)" : ""
                let taggedText = "[\(record.fileName) | Стр. \(clause.page) | \(clause.sectionTitle)\(cLabel)]\n\(part)"
                chunks.append((
                    id: UUID().uuidString,
                    text: taggedText,
                    metadata: [
                        "source": record.fileName,
                        "page": "\(clause.page)",
                        "section": clause.sectionTitle,
                        "clauses": clauseTag ?? ""
                    ]
                ))
            }
            currentBuffer = ""
            continue
        }

        if currentBuffer.isEmpty {
            currentPage = clause.page
            currentSection = clause.sectionTitle
            currentBuffer = clause.text
            if let tag = clauseTag { currentClauseIds.append(tag) }
        } else if currentBuffer.count + clause.text.count + 1 <= targetSize && clause.page == currentPage && clause.sectionTitle == currentSection {
            currentBuffer += "\n" + clause.text
            if let tag = clauseTag, !currentClauseIds.contains(tag) {
                currentClauseIds.append(tag)
            }
        } else {
            commitBuffer()
            currentPage = clause.page
            currentSection = clause.sectionTitle
            currentBuffer = clause.text
            if let tag = clauseTag { currentClauseIds.append(tag) }
        }
    }
    commitBuffer()

    return chunks
}

private func splitOversizedClauseSafely(_ text: String, maxChars: Int) -> [String] {
    let tokenizer = NLTokenizer(unit: .sentence)
    tokenizer.string = text
    var sentences: [String] = []
    tokenizer.enumerateTokens(in: text.startIndex..<text.endIndex) { range, _ in
        let s = text[range].trimmingCharacters(in: .whitespacesAndNewlines)
        if !s.isEmpty { sentences.append(s) }
        return true
    }

    guard !sentences.isEmpty else {
        return [DocumentClauseParser.truncateAtWordBoundary(text, maxChars: maxChars)]
    }

    var blocks: [String] = []
    var buf = ""
    for s in sentences {
        if !buf.isEmpty && buf.count + s.count + 1 > maxChars {
            blocks.append(buf)
            buf = s
        } else {
            buf = buf.isEmpty ? s : (buf + " " + s)
        }
    }
    if !buf.isEmpty { blocks.append(buf) }
    return blocks
}

public func removeFileFromIndex(fileName: String?, ragURL: URL?, onlyCheck: Bool = false) async -> Bool {
    guard let fName = fileName, let ragURL = ragURL else { return false }

    var manifest = loadRAGManifest(ragURL: ragURL)
    let existsInManifest = manifest.documents.contains { $0.fileName == fName }
    if onlyCheck && existsInManifest {
        return true
    }

    if !onlyCheck && existsInManifest {
        manifest.documents.removeAll { $0.fileName == fName }
        if !manifest.documents.isEmpty && !manifest.documents.contains(where: { $0.isSelected }) {
            manifest.documents[0].isSelected = true
        }
        saveRAGManifest(manifest, ragURL: ragURL)
    }

    if loadedIndexDirectoryPath != ragURL.path {
        similarityIndex = nil
        loadedIndexDirectoryPath = nil
    }
    await loadExistingIndex(url: ragURL, name: "RAG_index")
    guard let currentIndex = similarityIndex else { return existsInManifest }

    var exist = existsInManifest
    for element in currentIndex.indexItems where element.metadata["source"] == fName {
        exist = true
        if onlyCheck {
            return true
        }
        similarityIndex?.removeItem(id: element.id)
    }

    if !onlyCheck {
        saveIndex(url: ragURL, name: "RAG_index")
    }
    return exist
}

public func addFileToIndex(fileURL: URL?, ragURL: URL?,
                           currentModel: EmbeddingModelType,
                           comparisonAlgorithm: SimilarityMetricType,
                           chunkMethod: TextSplitterType,
                           customChunkSize: Int? = nil,
                           customChunkOverlap: Int? = nil,
                           semanticMap: SemanticContextMapManager? = nil) async {
    guard let fileURL = fileURL, let ragURL = ragURL, !ragURL.path.isEmpty else { return }

    semanticMap?.bindStorageDirectory(ragURL)

    var manifest = loadRAGManifest(ragURL: ragURL)
    if manifest.documents.contains(where: { $0.fileName == fileURL.lastPathComponent }) {
        return
    }
    if manifest.documents.count >= maxRagFilesPerChat {
        return
    }

    guard let record = buildDocumentRecord(from: fileURL, isSelected: true, semanticMap: semanticMap) else {
        return
    }

    manifest.documents.append(record)
    saveRAGManifest(manifest, ragURL: ragURL)

    let effectiveChunkSize = max(customChunkSize ?? defaultSmartChunkSize, defaultSmartChunkSize)
    let effectiveChunkOverlap = max(customChunkOverlap ?? defaultSmartChunkOverlap, defaultSmartChunkOverlap)

    updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
    if loadedIndexDirectoryPath != ragURL.path {
        similarityIndex = nil
        loadedIndexDirectoryPath = nil
    }
    await loadExistingIndex(url: ragURL, name: "RAG_index")

    if similarityIndex == nil {
        similarityIndex = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
        loadedIndexDirectoryPath = ragURL.path
    }

    let builtChunks = buildSmartChunksForDocument(
        record: record,
        chunkSize: effectiveChunkSize,
        chunkOverlap: effectiveChunkOverlap
    )

    guard !builtChunks.isEmpty, let index = similarityIndex else { return }

    await index.addItems(
        ids: builtChunks.map { $0.id },
        texts: builtChunks.map { $0.text },
        metadata: builtChunks.map { $0.metadata }
    )
    similarityIndex = index
    loadedIndexDirectoryPath = ragURL.path
    saveIndex(url: ragURL, name: "RAG_index")
}

// MARK: - Гибридный поиск + приоритет ключевых разделов/предмета договора

public func searchIndexWithQuery(query: String, top: Int) async -> [SimilarityIndex.SearchResult]? {
    return await similarityIndex?.search(query, top: top, metric: distanceMetric)
}

private func isSubjectOrOverviewQuery(_ query: String) -> Bool {
    let lower = query.lowercased()
    let markers = [
        "о чём договор", "о чем договор", "предмет договора", "предмет соглашения",
        "суть договора", "о чём документ", "о чем документ", "в чём суть", "в чем суть",
        "кто стороны", "стороны договора", "страхователь", "страховщик", "основные условия"
    ]
    return markers.contains { lower.contains($0) }
}

public func hybridSearchDocuments(
    query: String,
    ragURL: URL,
    top: Int = 5,
    preferredPageHint: String? = nil
) async -> [RAGHybridSearchHit] {
    let manifest = loadRAGManifest(ragURL: ragURL)
    let activeDocs = manifest.documents.filter { $0.isSelected }
    let activeFileNames = Set(activeDocs.map { $0.fileName })
    guard !activeFileNames.isEmpty else { return [] }

    await ensureDocumentsIndexed(ragURL: ragURL)

    guard let index = similarityIndex else { return [] }

    let candidateItems = index.indexItems.filter { item in
        if let src = item.metadata["source"] {
            return activeFileNames.contains(src)
        }
        return false
    }
    guard !candidateItems.isEmpty else { return [] }

    let rawVectorResults = await index.search(query, top: max(top * 4, 16), metric: distanceMetric)
    let isEuclidean = distanceMetric is EuclideanDistance
    var vectorScoresById: [String: Float] = [:]
    for res in rawVectorResults {
        if isEuclidean {
            let dist = max(0, res.score)
            vectorScoresById[res.id] = 1.0 / (1.0 + dist)
        } else {
            vectorScoresById[res.id] = max(0, res.score)
        }
    }

    let queryLemmas = extractRussianLemmas(from: query)
    let queryNumbers = extractExactNumbers(from: query)
    let preferredPageDigits = preferredPageHint?.components(separatedBy: CharacterSet.decimalDigits.inverted).joined()
    let isOverview = isSubjectOrOverviewQuery(query)

    var scoredHits: [RAGHybridSearchHit] = []
    for item in candidateItems {
        let docLemmas = extractRussianLemmas(from: item.text)
        let docNumbers = extractExactNumbers(from: item.text)
        let lowerText = item.text.lowercased()
        let sectionLower = (item.metadata["section"] ?? "").lowercased()

        var lemmaScore: Float = 0
        if !queryLemmas.isEmpty {
            let matches = queryLemmas.intersection(docLemmas).count
            lemmaScore = Float(matches) / Float(queryLemmas.count)
        }

        var exactNumberBonus: Float = 0
        if !queryNumbers.isEmpty {
            let numMatches = queryNumbers.intersection(docNumbers).count
            exactNumberBonus = Float(numMatches) / Float(queryNumbers.count) * 0.35
        }

        var mapPageBonus: Float = 0
        if let prefPage = preferredPageDigits, !prefPage.isEmpty, item.metadata["page"] == prefPage {
            mapPageBonus = 0.22
        }

        var overviewBonus: Float = 0
        if isOverview {
            if sectionLower.contains("предмет") || lowerText.contains("глава 2. предмет договора") || lowerText.contains("2.1.") {
                overviewBonus = 0.45
            } else if item.metadata["page"] == "1" || item.metadata["page"] == "2" || item.metadata["page"] == "3" {
                overviewBonus = 0.15
            }
        }

        let vecScore = vectorScoresById[item.id] ?? 0
        let totalScore = (lemmaScore * 0.48) + (vecScore * 0.30) + exactNumberBonus + mapPageBonus + overviewBonus

        scoredHits.append(RAGHybridSearchHit(
            text: item.text,
            source: item.metadata["source"] ?? "Документ",
            page: item.metadata["page"] ?? "?",
            section: item.metadata["section"] ?? "",
            score: totalScore
        ))
    }

    let sorted = scoredHits.sorted { $0.score > $1.score }
    let targetLimit = max(1, min(top, sorted.count))

    if activeFileNames.count >= 2 {
        var balanced: [RAGHybridSearchHit] = []
        let perDocQuota = max(1, targetLimit / activeFileNames.count)
        for fileName in activeFileNames.sorted() {
            let docHits = sorted.filter { $0.source == fileName }.prefix(perDocQuota)
            balanced.append(contentsOf: docHits)
        }
        let usedTexts = Set(balanced.map { $0.text })
        for hit in sorted where balanced.count < targetLimit {
            if !usedTexts.contains(hit.text) {
                balanced.append(hit)
            }
        }
        return Array(balanced.prefix(targetLimit))
    }

    return Array(sorted.prefix(targetLimit))
}

private func extractRussianLemmas(from text: String) -> Set<String> {
    var result = Set<String>()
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
        let lemma = (tag?.rawValue ?? raw).lowercased()
        if lemma.count >= 2 {
            result.insert(lemma)
        }
        return true
    }
    return result
}

private func extractExactNumbers(from text: String) -> Set<String> {
    var numbers = Set<String>()
    let pattern = "\\b\\d+(?:[.,]\\d+)?\\b"
    guard let regex = try? NSRegularExpression(pattern: pattern) else { return numbers }
    let ns = text as NSString
    let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
    for m in matches {
        let val = ns.substring(with: m.range)
        if val.count >= 2 {
            numbers.insert(val)
        }
    }
    return numbers
}

// MARK: - Пословный Swift Diff для сравнения двух редакций договора («до» и «после»)

public func isComparisonQuery(_ query: String) -> Bool {
    let lower = query.lowercased()
    let triggers = [
        "сравни", "сравнен", "отлич", "измен", "правк", "редакц", "разниц", "что нового",
        "поменял", "добавил", "удалил", "исключил", "до и после", "diff", "compare", "difference", "change"
    ]
    return triggers.contains { lower.contains($0) }
}

public func buildActiveDocumentsDiffReport(ragURL: URL, maxChars: Int = 2600) -> String {
    let manifest = loadRAGManifest(ragURL: ragURL)
    let activeDocs = manifest.documents.filter { $0.isSelected }
    guard activeDocs.count == 2 else { return "" }

    let docA = activeDocs[0]
    let docB = activeDocs[1]

    var diffBlocks: [String] = []
    var matchedBIndices = Set<Int>()

    for clauseA in docA.clauses {
        if let idxB = docB.clauses.enumerated().first(where: { idx, cB in
            !matchedBIndices.contains(idx) && cB.clauseId == clauseA.clauseId && clauseA.clauseId != "Преамбула"
        })?.offset {
            matchedBIndices.insert(idxB)
            let clauseB = docB.clauses[idxB]
            if normalizeForDiff(clauseA.text) != normalizeForDiff(clauseB.text) {
                let wordDiff = highlightWordLevelDiff(oldText: clauseA.text, newText: clauseB.text)
                diffBlocks.append("• [Пункт \(clauseA.clauseId) | Стр. \(clauseA.page) -> Стр. \(clauseB.page) — ИЗМЕНЁН]:\n  \(wordDiff)")
            }
        } else {
            if let bestMatch = findBestMatchingClause(for: clauseA, in: docB.clauses, excluding: matchedBIndices) {
                matchedBIndices.insert(bestMatch.index)
                let clauseB = docB.clauses[bestMatch.index]
                if normalizeForDiff(clauseA.text) != normalizeForDiff(clauseB.text) {
                    let wordDiff = highlightWordLevelDiff(oldText: clauseA.text, newText: clauseB.text)
                    diffBlocks.append("• [Пункт \(clauseA.clauseId) / \(clauseB.clauseId) — ИЗМЕНЁН]:\n  \(wordDiff)")
                }
            } else {
                diffBlocks.append("• [Пункт \(clauseA.clauseId) | Стр. \(clauseA.page) — УДАЛЁН из «\(docB.fileName)»]:\n  [- \(DocumentClauseParser.truncateAtWordBoundary(clauseA.text, maxChars: 260)) -]")
            }
        }
    }

    for (idxB, clauseB) in docB.clauses.enumerated() where !matchedBIndices.contains(idxB) {
        diffBlocks.append("• [Пункт \(clauseB.clauseId) | Стр. \(clauseB.page) — ДОБАВЛЕН в «\(docB.fileName)»]:\n  [+ \(DocumentClauseParser.truncateAtWordBoundary(clauseB.text, maxChars: 260)) +]")
    }

    if diffBlocks.isEmpty {
        return "[СРАВНЕНИЕ ДОКУМЕНТОВ: «\(docA.fileName)» и «\(docB.fileName)»]\nТексты обоих документов полностью идентичны, различий не обнаружено."
    }

    var header = "[СРАВНЕНИЕ РЕДАКЦИЙ: «\(docA.fileName)» (БЫЛО) vs «\(docB.fileName)» (СТАЛО)]\nНайдено отличий: \(diffBlocks.count). Внимание на выделенные слова [-было-] и [+стало+]:"
    var used = header.count
    for block in diffBlocks {
        if used + block.count + 2 > maxChars {
            header += "\n... (показаны основные отличия в пределах лимита контекста)"
            break
        }
        header += "\n\n" + block
        used += block.count + 2
    }

    return header
}

private func normalizeForDiff(_ text: String) -> String {
    return text
        .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
        .trimmingCharacters(in: .whitespacesAndNewlines)
}

private func findBestMatchingClause(
    for target: RAGClauseEntry,
    in candidates: [RAGClauseEntry],
    excluding used: Set<Int>
) -> (index: Int, score: Float)? {
    let targetLemmas = extractRussianLemmas(from: target.text)
    guard !targetLemmas.isEmpty else { return nil }

    var bestIdx: Int?
    var bestScore: Float = 0

    for (idx, cand) in candidates.enumerated() where !used.contains(idx) {
        let candLemmas = extractRussianLemmas(from: cand.text)
        let inter = targetLemmas.intersection(candLemmas).count
        let union = targetLemmas.union(candLemmas).count
        let jaccard = union > 0 ? Float(inter) / Float(union) : 0
        if jaccard > bestScore {
            bestScore = jaccard
            bestIdx = idx
        }
    }

    if let idx = bestIdx, bestScore >= 0.45 {
        return (idx, bestScore)
    }
    return nil
}

private func highlightWordLevelDiff(oldText: String, newText: String) -> String {
    let oldTokens = oldText.split(separator: " ").map(String.init)
    let newTokens = newText.split(separator: " ").map(String.init)

    let diff = newTokens.difference(from: oldTokens)
    if diff.isEmpty {
        return DocumentClauseParser.truncateAtWordBoundary(newText, maxChars: 320)
    }

    var removedIndices = Set<Int>()
    var insertedMap: [Int: [String]] = [:]

    for change in diff {
        switch change {
        case .remove(let offset, _, _):
            removedIndices.insert(offset)
        case .insert(let offset, let element, _):
            insertedMap[offset, default: []].append(element)
        }
    }

    var resultTokens: [String] = []
    var oldIdx = 0
    var newIdx = 0

    while oldIdx < oldTokens.count || newIdx < newTokens.count {
        if let inserted = insertedMap[newIdx], !inserted.isEmpty {
            resultTokens.append("[+\(inserted.joined(separator: " "))+]")
            newIdx += inserted.count
            continue
        }
        if oldIdx < oldTokens.count && removedIndices.contains(oldIdx) {
            resultTokens.append("[-\(oldTokens[oldIdx])-]")
            oldIdx += 1
            continue
        }
        if oldIdx < oldTokens.count && newIdx < newTokens.count {
            resultTokens.append(newTokens[newIdx])
            oldIdx += 1
            newIdx += 1
        } else if newIdx < newTokens.count {
            resultTokens.append("[+\(newTokens[newIdx])+]")
            newIdx += 1
        } else {
            resultTokens.append("[-\(oldTokens[oldIdx])-]")
            oldIdx += 1
        }
    }

    let joined = resultTokens.joined(separator: " ")
    return DocumentClauseParser.truncateAtWordBoundary(joined, maxChars: 460)
}

// MARK: - Сохранение / загрузка индекса

func saveIndex(url: URL, name: String) {
    guard let index = similarityIndex else { return }
    _ = try? index.saveIndex(toDirectory: url, name: name)
}

func BuildNewIndex(searchUrl: URL?, chunkSize: Int, chunkOverlap: Int) async {
    guard let searchUrl = searchUrl else { return }
    let ragURL = searchUrl.deletingLastPathComponent()
    let docsRelDir = GetRagDirRelPath(chat_name: ragURL.lastPathComponent) + "/docs"
    let records = await syncRAGManifestWithDocs(docsRelDir: docsRelDir, ragURL: ragURL)

    let index = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
    for record in records {
        let builtChunks = buildSmartChunksForDocument(
            record: record,
            chunkSize: max(chunkSize, defaultSmartChunkSize),
            chunkOverlap: max(chunkOverlap, defaultSmartChunkOverlap)
        )
        if !builtChunks.isEmpty {
            await index.addItems(
                ids: builtChunks.map { $0.id },
                texts: builtChunks.map { $0.text },
                metadata: builtChunks.map { $0.metadata }
            )
        }
    }
    similarityIndex = index
    loadedIndexDirectoryPath = ragURL.path
    saveIndex(url: ragURL, name: "RAG_index")
}

func loadExistingIndex(url: URL, name: String) async {
    let index = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
    if (try? index.loadIndex(fromDirectory: url, name: name)) != nil {
        similarityIndex = index
        loadedIndexDirectoryPath = url.path
    }
}

#if os(iOS)
public struct RAGDocumentPickerView: UIViewControllerRepresentable {
    public var allowedContentTypes: [UTType]
    public var allowsMultipleSelection: Bool
    public var onPickURLs: ([URL]) -> Void
    public var onCancel: (() -> Void)?

    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onPickURLs: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onPickURLs
        self.onCancel = onCancel
    }

    @_disfavoredOverload
    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onPick: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onPick
        self.onCancel = onCancel
    }

    @_disfavoredOverload
    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onDocumentsPicked: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onDocumentsPicked
        self.onCancel = onCancel
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(onPickURLs: onPickURLs, onCancel: onCancel)
    }

    public func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(
            forOpeningContentTypes: allowedContentTypes,
            asCopy: true
        )
        picker.allowsMultipleSelection = allowsMultipleSelection
        picker.delegate = context.coordinator
        return picker
    }

    public func updateUIViewController(_ uiViewController: UIDocumentPickerViewController, context: Context) {}

    public final class Coordinator: NSObject, UIDocumentPickerDelegate {
        let onPickURLs: ([URL]) -> Void
        let onCancel: (() -> Void)?

        init(onPickURLs: @escaping ([URL]) -> Void, onCancel: (() -> Void)?) {
            self.onPickURLs = onPickURLs
            self.onCancel = onCancel
        }

        public func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            onPickURLs(urls)
        }

        public func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
            onCancel?()
        }
    }
}
#elseif os(macOS)
public struct RAGDocumentPickerView: View {
    @Environment(\.dismiss) private var dismiss
    public var allowedContentTypes: [UTType]
    public var allowsMultipleSelection: Bool
    public var onPickURLs: ([URL]) -> Void
    public var onCancel: (() -> Void)?

    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onPickURLs: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onPickURLs
        self.onCancel = onCancel
    }

    @_disfavoredOverload
    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onPick: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onPick
        self.onCancel = onCancel
    }

    @_disfavoredOverload
    public init(
        allowedContentTypes: [UTType] = ragAllowedContentTypes,
        allowsMultipleSelection: Bool = true,
        onDocumentsPicked: @escaping ([URL]) -> Void,
        onCancel: (() -> Void)? = nil
    ) {
        self.allowedContentTypes = allowedContentTypes
        self.allowsMultipleSelection = allowsMultipleSelection
        self.onPickURLs = onDocumentsPicked
        self.onCancel = onCancel
    }

    public var body: some View {
        Color.clear
            .frame(width: 1, height: 1)
            .onAppear {
                let panel = NSOpenPanel()
                panel.allowedContentTypes = allowedContentTypes
                panel.allowsMultipleSelection = allowsMultipleSelection
                panel.canChooseDirectories = false
                panel.canChooseFiles = true
                if panel.runModal() == .OK {
                    onPickURLs(panel.urls)
                } else {
                    onCancel?()
                }
                dismiss()
            }
    }
}
#endif
