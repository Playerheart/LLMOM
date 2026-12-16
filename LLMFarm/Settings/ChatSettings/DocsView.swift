//
//  LLMFarm/Settings/ChatSettings/DocsView.swift
//  LLMFarm
//

import SwiftUI
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

struct indexUpdatePopoverContent: View {
    @Binding var importStatus: String
    var body: some View {
        VStack(spacing: 12) {
            Text(importStatus)
                .font(.subheadline)
                .multilineTextAlignment(.center)
                .padding()
            ThreeDots()
        }
    }
}

struct DocsView: View {

    @EnvironmentObject var aiChatModel: AIChatModel

    public var dir: String
    @State var searchText: String = ""
    @State var docsPreviews: [Dictionary<String, String>]
    @State var docSelection: String?
    @State private var isImporting: Bool = false
    @State private var addButtonIcon: String = "plus.circle.fill"
    @State private var isIndexUpdatePopoverPresented: Bool = false
    @State private var importStatus = ""

    var ragUrl: URL
    @State var ragDir: String
    @Binding private var chunkSize: Int
    @Binding private var chunkOverlap: Int
    @Binding private var currentModel: EmbeddingModelType
    @Binding private var comparisonAlgorithm: SimilarityMetricType
    @Binding private var chunkMethod: TextSplitterType

    var targetExts = [".pdf", ".txt", ".md", ".log", ".csv", ".json", ".swift", ".py", ".yml", ".yaml"]

    init(docsDir: String,
         ragDir: String,
         chunkSize: Binding<Int>,
         chunkOverlap: Binding<Int>,
         currentModel: Binding<EmbeddingModelType>,
         comparisonAlgorithm: Binding<SimilarityMetricType>,
         chunkMethod: Binding<TextSplitterType>) {
        self.dir = docsDir
        self._docsPreviews = State(initialValue: getFileListByExts(dir: docsDir, exts: targetExts) ?? [])
        self.ragDir = ragDir
        self.ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
        self._chunkSize = chunkSize
        self._chunkOverlap = chunkOverlap
        self._currentModel = currentModel
        self._comparisonAlgorithm = comparisonAlgorithm
        self._chunkMethod = chunkMethod
    }

    private var canAddMoreFiles: Bool {
        docsPreviews.count < maxRagFilesPerChat
    }

    func delete(at offsets: IndexSet) {
        let fileToDelete = offsets.map { self.docsPreviews[$0] }
        _ = removeFile(fileToDelete, dest: dir)
        docsPreviews = getFileListByExts(dir: dir, exts: targetExts) ?? []
        let fname = fileToDelete.first?["file_name"]
        Task {
            _ = await removeFileFromIndex(fileName: fname, ragURL: ragUrl)
            aiChatModel.ragIndexLoaded = false
            // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
            aiChatModel.refreshRAGDocumentsState()
        }
    }

    func delete(at elem: Dictionary<String, String>) {
        _ = removeFile([elem], dest: dir)
        self.docsPreviews.removeAll(where: { $0 == elem })
        let fname = elem["file_name"]
        docsPreviews = getFileListByExts(dir: dir, exts: targetExts) ?? []
        Task {
            _ = await removeFileFromIndex(fileName: fname, ragURL: ragUrl)
            aiChatModel.ragIndexLoaded = false
            // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
            aiChatModel.refreshRAGDocumentsState()
        }
    }

    private func delayIconChange() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            addButtonIcon = "plus.circle.fill"
        }
    }

    private func handlePickedFiles(_ selectedFiles: [URL]) {
        guard !selectedFiles.isEmpty else { return }
        let remainingSlots = max(0, maxRagFilesPerChat - docsPreviews.count)
        guard remainingSlots > 0 else { return }

        let allowedSelection = Array(selectedFiles.prefix(remainingSlots))
        Task {
            isIndexUpdatePopoverPresented = true
            for selectedFile in allowedSelection {
                importStatus = String(
                    format: NSLocalizedString("docs.import.copying", comment: ""),
                    selectedFile.lastPathComponent
                )

                guard let localSandboxURL = copyDocumentForRAG(from: selectedFile, toRelativeDir: dir) else {
                    continue
                }

                addButtonIcon = "checkmark.circle.fill"
                delayIconChange()
                importStatus = String(
                    format: NSLocalizedString("docs.import.addingToIndex", comment: ""),
                    localSandboxURL.lastPathComponent
                )
                docsPreviews = getFileListByExts(dir: dir, exts: targetExts) ?? []
                await addFileToIndex(
                    fileURL: localSandboxURL,
                    ragURL: ragUrl,
                    currentModel: currentModel,
                    comparisonAlgorithm: comparisonAlgorithm,
                    chunkMethod: chunkMethod,
                    customChunkSize: chunkSize,
                    customChunkOverlap: chunkOverlap
                )
                importStatus = String(
                    format: NSLocalizedString("docs.import.done", comment: ""),
                    localSandboxURL.lastPathComponent
                )
            }
            aiChatModel.ragIndexLoaded = false
            // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
            aiChatModel.refreshRAGDocumentsState()
            isIndexUpdatePopoverPresented = false
        }
    }

    var body: some View {
        GroupBox(label: Text("docs.section.title").lineLimit(2)) {
            VStack(spacing: 12) {
                if docsPreviews.isEmpty {
                    Spacer()
                    Button {
                        isImporting = true
                    } label: {
                        VStack(spacing: 10) {
                            Image(systemName: "doc.badge.plus")
                                .foregroundColor(.accentColor)
                                .font(.system(size: 42))
                            Text("docs.empty.addFile")
                                .font(.subheadline.weight(.medium))
                                .foregroundColor(.primary)
                                .multilineTextAlignment(.center)
                            Text("PDF, TXT, MD, LOG, JSON, Swift (\(maxRagFilesPerChat) max)")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                        }
                        .padding()
                    }
                    .buttonStyle(.plain)
                    .frame(maxWidth: .infinity, alignment: .center)
                    Spacer()
                } else {
                    HStack {
                        Text(String(format: NSLocalizedString("rag.banner.limitStatus", comment: ""), docsPreviews.count, maxRagFilesPerChat))
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Spacer()
                        Button {
                            isImporting = true
                        } label: {
                            Label(
                                canAddMoreFiles ? "rag.banner.addFile" : "rag.banner.maxFilesReached",
                                systemImage: canAddMoreFiles ? addButtonIcon : "checkmark.circle"
                            )
                            .font(.subheadline.weight(.medium))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.accentColor.opacity(canAddMoreFiles ? 0.14 : 0.08))
                            .cornerRadius(8)
                        }
                        .buttonStyle(.plain)
                        .disabled(!canAddMoreFiles)
                    }

                    List(selection: $docSelection) {
                        ForEach(docsPreviews, id: \.self) { model in
                            ModelInfoItem(
                                modelIcon: model["icon"] ?? "doc.text",
                                file_name: model["file_name"] ?? "",
                                orig_file_name: model["file_name"] ?? "",
                                description: model["description"] ?? ""
                            )
                            .contextMenu {
                                Button(role: .destructive) {
                                    delete(at: model)
                                } label: {
                                    Label("docs.contextMenu.delete", systemImage: "trash")
                                }
                            }
                        }
                        .onDelete(perform: delete)
                        .listRowBackground(Color.clear)
                    }
                    .scrollContentBackground(.hidden)
                    #if os(macOS)
                    .listStyle(.sidebar)
                    #else
                    .listStyle(.plain)
                    #endif
                }
            }
            .padding(6)
            .frame(maxHeight: .infinity)
            .onAppear {
                docsPreviews = getFileListByExts(dir: dir, exts: targetExts) ?? []
            }
#if os(iOS)
            .sheet(isPresented: $isImporting) {
                RAGDocumentPickerView(
                    allowsMultipleSelection: (maxRagFilesPerChat - docsPreviews.count) > 1,
                    onPickURLs: { urls in
                        isImporting = false
                        handlePickedFiles(urls)
                    },
                    onCancel: {
                        isImporting = false
                    }
                )
                .ignoresSafeArea()
            }
#else
            .fileImporter(
                isPresented: $isImporting,
                allowedContentTypes: ragAllowedContentTypes,
                allowsMultipleSelection: (maxRagFilesPerChat - docsPreviews.count) > 1
            ) { result in
                if case .success(let urls) = result {
                    handlePickedFiles(urls)
                }
            }
#endif
        }
        .padding(.bottom, 12)
        .sheet(isPresented: $isIndexUpdatePopoverPresented) {
            indexUpdatePopoverContent(importStatus: $importStatus)
                .presentationDetents([.height(200)])
        }
        .onChange(of: dir) { newDir in
            docsPreviews = getFileListByExts(dir: newDir, exts: targetExts) ?? []
        }
    }
}
