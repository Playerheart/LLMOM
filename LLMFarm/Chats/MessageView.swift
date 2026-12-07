//
//  RAG.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

#if os(iOS)
import UIKit

/// Нативный iOS-пикер документов (`UIDocumentPickerViewController`) с включённым множественным выбором
/// (`allowsMultipleSelection = true`) и системной кнопкой «Открыть» в правом верхнем углу.
/// Параметр `asCopy: true` автоматически загружает файлы из iCloud Drive и предоставляет готовые локальные копии.
public struct RAGDocumentPickerView: UIViewControllerRepresentable {
    public var onPickURLs: ([URL]) -> Void
    public var onCancel: (() -> Void)? = nil

    public init(onPickURLs: @escaping ([URL]) -> Void, onCancel: (() -> Void)? = nil) {
        self.onPickURLs = onPickURLs
        self.onCancel = onCancel
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    public func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.item], asCopy: true)
        picker.allowsMultipleSelection = true
        picker.shouldShowFileExtensions = true
        picker.delegate = context.coordinator
        return picker
    }

    public func updateUIViewController(_ uiViewController: UIDocumentPickerViewController, context: Context) {}

    public final class Coordinator: NSObject, UIDocumentPickerDelegate {
        let parent: RAGDocumentPickerView

        init(parent: RAGDocumentPickerView) {
            self.parent = parent
        }

        public func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
            parent.onPickURLs(urls)
        }

        public func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
            parent.onCancel?()
        }
    }
}
#endif

private var chunkSize: Int = 256
private var chunkOverlap: Int = 100
private var scannedTargetURL: URL?
private var folderContents: [DiskItem]?
private var folderTextIds: [String]?
private var folderTextChunks: [String]?
private var folderTextMetadata: [[String: String]]?

var files = Files()

public let ragAllowedContentTypes: [UTType] = [
    .item,
    .data,
    .content,
    .pdf,
    .plainText,
    .text
]

/// Безопасно копирует выбранный пользователем файл (включая временные копии из `asCopy: true` и iCloud Drive)
/// в песочницу документов чата.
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

    let nativeReaderExts: Set<String> = ["pdf", "txt", "md", "json", "csv", "swift", "py", "js", "ts", "html", "xml", "yml", "yaml"]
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

private var embeddingModel: any EmbeddingsProtocol = DistilbertEmbeddingsCPUandGPU()
private var distanceMetric: any DistanceMetricProtocol = CosineSimilarity()
private var currentTokenizer: any TokenizerProtocol = BertTokenizer()
private var currentSplitter: any TextSplitterProtocol = TokenSplitter(withTokenizer: BertTokenizer())
private var similarityIndex: SimilarityIndex?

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

private func fetchFolderContents(url: URL) async {
    scannedTargetURL = url
    var folderContentsToShow: [DiskItem] = []
    if Files.isDirectory(url: url) {
        if let folder = await files.scanDirectory(url: url) {
            folderContentsToShow.append(folder)
        }
    } else if let childItem = await files.scanFile(url: url) {
        folderContentsToShow.append(childItem)
    }
    folderContents = folderContentsToShow.sorted { $0.diskSize > $1.diskSize }
}

func getTokenLength(_ text: String) -> Int {
    return BertTokenizer().tokenize(text: text).count
}

private func collectFallbackTextFiles(at url: URL) -> [Files.FileTextContents] {
    var collected: [Files.FileTextContents] = []
    let fm = FileManager.default
    var fileURLs: [URL] = []

    if Files.isDirectory(url: url) {
        if let items = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            fileURLs = items.filter { !Files.isDirectory(url: $0) }
        }
    } else {
        fileURLs = [url]
    }

    for fileURL in fileURLs {
        if let rawText = try? String(contentsOf: fileURL, encoding: .utf8), !rawText.isEmpty {
            collected.append(Files.FileTextContents(id: UUID(), text: rawText, fileUrl: fileURL))
        }
    }
    return collected
}

private func splitTextFromFiles(chunkSize: Int, chunkOverlap: Int) {
    guard let folderContents = folderContents else { return }
    var fileInfoArray = Files.extractText(fromDiskItems: folderContents)

    if fileInfoArray.isEmpty, let targetURL = scannedTargetURL {
        fileInfoArray = collectFallbackTextFiles(at: targetURL)
    }

    var chunkTextArray: [String] = []
    var chunkTextIds: [String] = []
    var chunkTextMetadata: [[String: String]] = []

    for fileInfo in fileInfoArray {
        let (chunks, _) = currentSplitter.split(text: fileInfo.text, chunkSize: chunkSize, overlapSize: chunkOverlap)
        for chunk in chunks {
            chunkTextIds.append(UUID().uuidString)
            chunkTextArray.append(chunk)
            chunkTextMetadata.append(["source": fileInfo.fileUrl.lastPathComponent])
        }
    }

    folderTextIds = chunkTextIds
    folderTextChunks = chunkTextArray
    folderTextMetadata = chunkTextMetadata
}

private func generateIndexFromChunks() async {
    guard let folderTextIds = folderTextIds,
          let folderTextChunks = folderTextChunks,
          let folderTextMetadata = folderTextMetadata else { return }

    let index = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
    await index.addItems(ids: folderTextIds, texts: folderTextChunks, metadata: folderTextMetadata)
    similarityIndex = index
}

public func removeFileFromIndex(fileName: String?, ragURL: URL?, onlyCheck: Bool = false) async -> Bool {
    guard let fName = fileName, let ragURL = ragURL else { return false }
    await loadExistingIndex(url: ragURL, name: "RAG_index")

    guard let currentIndex = similarityIndex else { return false }
    var exist = false
    for element in currentIndex.indexItems where element.metadata["source"] == fName {
        exist = true
        if onlyCheck {
            return true
        }
        similarityIndex?.removeItem(id: element.id)
    }
    saveIndex(url: ragURL, name: "RAG_index")
    return exist
}

public func addFileToIndex(fileURL: URL?, ragURL: URL?,
                           currentModel: EmbeddingModelType,
                           comparisonAlgorithm: SimilarityMetricType,
                           chunkMethod: TextSplitterType,
                           customChunkSize: Int? = nil,
                           customChunkOverlap: Int? = nil) async {
    guard let fileURL = fileURL, let ragURL = ragURL else { return }
    let effectiveChunkSize = customChunkSize ?? chunkSize
    let effectiveChunkOverlap = customChunkOverlap ?? chunkOverlap

    let fileExist = await removeFileFromIndex(fileName: fileURL.lastPathComponent, ragURL: ragURL, onlyCheck: true)
    if fileExist { return }

    await fetchFolderContents(url: fileURL)
    splitTextFromFiles(chunkSize: effectiveChunkSize, chunkOverlap: effectiveChunkOverlap)
    updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
    await loadExistingIndex(url: ragURL, name: "RAG_index")

    if similarityIndex == nil {
        await BuildNewIndex(searchUrl: ragURL.appendingPathComponent("docs"),
                            chunkSize: effectiveChunkSize,
                            chunkOverlap: effectiveChunkOverlap)
        if similarityIndex == nil {
            similarityIndex = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
        }
    }

    guard let folderTextIds = folderTextIds,
          let folderTextChunks = folderTextChunks,
          let folderTextMetadata = folderTextMetadata,
          let index = similarityIndex else {
        return
    }

    await index.addItems(ids: folderTextIds, texts: folderTextChunks, metadata: folderTextMetadata)
    similarityIndex = index
    saveIndex(url: ragURL, name: "RAG_index")
}

public func searchIndexWithQuery(query: String, top: Int) async -> [SimilarityIndex.SearchResult]? {
    return await similarityIndex?.search(query, top: top, metric: distanceMetric)
}

func saveIndex(url: URL, name: String) {
    guard let index = similarityIndex else { return }
    _ = try? index.saveIndex(toDirectory: url, name: name)
}

func BuildNewIndex(searchUrl: URL?, chunkSize: Int, chunkOverlap: Int) async {
    guard let searchUrl = searchUrl else { return }
    await fetchFolderContents(url: searchUrl)
    splitTextFromFiles(chunkSize: chunkSize, chunkOverlap: chunkOverlap)
    await generateIndexFromChunks()
}

func loadExistingIndex(url: URL, name: String) async {
    let index = await SimilarityIndex(model: embeddingModel, metric: distanceMetric)
    if (try? index.loadIndex(fromDirectory: url, name: name)) != nil {
        similarityIndex = index
    }
}
