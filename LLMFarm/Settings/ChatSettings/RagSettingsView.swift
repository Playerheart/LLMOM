//
//  LLMFarm/Settings/ChatSettings/RagSettingsView.swift
//  LLMFarm
//

import SwiftUI
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

struct RagSettingsView: View {

    public var ragDir: String
    var ragUrl: URL

    @Binding var chunkSize: Int
    @Binding var chunkOverlap: Int
    @Binding var currentModel: EmbeddingModelType
    @Binding var comparisonAlgorithm: SimilarityMetricType
    @Binding var chunkMethod: TextSplitterType
    @Binding var ragTop: Int

    @State private var searchText: String = ""
    @State private var statusText: String = ""
    @State private var isWorking: Bool = false

    private let embeddingModels: [EmbeddingModelType] = [.minilmMultiQA, .minilmAll, .distilbert]
    private let similarityMetrics: [SimilarityMetricType] = [.dotproduct, .cosine, .euclidian]
    private let textSplitters: [TextSplitterType] = [.recursive, .token, .character]

    private let chunkSizePresets: [NumericPresetOption<Int>] = [
        NumericPresetOption(value: 128, title: "preset.rag.chunk.128"),
        NumericPresetOption(value: 256, title: "preset.rag.chunk.256"),
        NumericPresetOption(value: 512, title: "preset.rag.chunk.512"),
        NumericPresetOption(value: 1024, title: "preset.rag.chunk.1024")
    ]

    private let chunkOverlapPresets: [NumericPresetOption<Int>] = [
        NumericPresetOption(value: 50, title: "preset.rag.overlap.50"),
        NumericPresetOption(value: 100, title: "preset.rag.overlap.100"),
        NumericPresetOption(value: 200, title: "preset.rag.overlap.200")
    ]

    private let ragTopPresets: [NumericPresetOption<Int>] = [
        NumericPresetOption(value: 2, title: "preset.rag.top.2"),
        NumericPresetOption(value: 3, title: "preset.rag.top.3"),
        NumericPresetOption(value: 5, title: "preset.rag.top.5"),
        NumericPresetOption(value: 8, title: "preset.rag.top.8")
    ]

    init(ragDir: String,
         chunkSize: Binding<Int>,
         chunkOverlap: Binding<Int>,
         currentModel: Binding<EmbeddingModelType>,
         comparisonAlgorithm: Binding<SimilarityMetricType>,
         chunkMethod: Binding<TextSplitterType>,
         ragTop: Binding<Int>) {
        self.ragDir = ragDir
        self.ragUrl = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent(ragDir) ?? URL(fileURLWithPath: "")
        self._chunkSize = chunkSize
        self._chunkOverlap = chunkOverlap
        self._currentModel = currentModel
        self._comparisonAlgorithm = comparisonAlgorithm
        self._chunkMethod = chunkMethod
        self._ragTop = ragTop
    }

    private func dismissKeyboard() {
        #if os(iOS)
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        #endif
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                GroupBox(label: Text("rag.section.settings")) {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            Text("rag.chunkSize")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.chunkSize", descriptionKey: "rag.chunkSize.desc")
                            Spacer()
                            NumericPresetSelector(value: $chunkSize, options: chunkSizePresets)
                        }

                        HStack {
                            Text("rag.chunkOverlap")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.chunkOverlap", descriptionKey: "rag.chunkOverlap.desc")
                            Spacer()
                            NumericPresetSelector(value: $chunkOverlap, options: chunkOverlapPresets)
                        }

                        HStack {
                            Text("rag.embeddingModel")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.embeddingModel", descriptionKey: "rag.embeddingModel.desc")
                            Spacer()
                            Picker("", selection: $currentModel) {
                                ForEach(embeddingModels, id: \.self) { m in
                                    Text(String(describing: m)).tag(m)
                                }
                            }
                        }

                        HStack {
                            Text("rag.similarityMetric")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.similarityMetric", descriptionKey: "rag.similarityMetric.desc")
                            Spacer()
                            Picker("", selection: $comparisonAlgorithm) {
                                ForEach(similarityMetrics, id: \.self) { metric in
                                    Text(String(describing: metric)).tag(metric)
                                }
                            }
                        }

                        HStack {
                            Text("rag.textSplitter")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.textSplitter", descriptionKey: "rag.textSplitter.desc")
                            Spacer()
                            Picker("", selection: $chunkMethod) {
                                ForEach(textSplitters, id: \.self) { splitter in
                                    Text(String(describing: splitter)).tag(splitter)
                                }
                            }
                        }

                        HStack {
                            Text("rag.maxAnswers")
                                .fixedSize(horizontal: false, vertical: true)
                            SettingInfoButton(titleKey: "rag.maxAnswers", descriptionKey: "rag.maxAnswers.desc")
                            Spacer()
                            NumericPresetSelector(value: $ragTop, options: ragTopPresets)
                        }
                    }
                    .padding(.vertical, 4)
                }

                GroupBox(label: Text("rag.section.debug")) {
                    VStack(alignment: .leading, spacing: 10) {
                        Button {
                            dismissKeyboard()
                            Task {
                                isWorking = true
                                updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
                                await BuildNewIndex(searchUrl: ragUrl.appendingPathComponent("docs"), chunkSize: chunkSize, chunkOverlap: chunkOverlap)
                                saveIndex(url: ragUrl, name: "RAG_index")
                                statusText = NSLocalizedString("rag.debug.loaded", comment: "")
                                isWorking = false
                            }
                        } label: {
                            Label("rag.debug.rebuildIndex", systemImage: "arrow.triangle.2.circlepath")
                        }
                        .disabled(isWorking)

                        Button {
                            dismissKeyboard()
                            Task {
                                isWorking = true
                                updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
                                await loadExistingIndex(url: ragUrl, name: "RAG_index")
                                statusText = NSLocalizedString("rag.debug.loaded", comment: "")
                                isWorking = false
                            }
                        } label: {
                            Label("rag.debug.loadIndex", systemImage: "tray.and.arrow.down")
                        }
                        .disabled(isWorking)

                        HStack {
                            TextField("rag.debug.searchPlaceholder", text: $searchText)
                                .textFieldStyle(.roundedBorder)
                            Button {
                                dismissKeyboard()
                                Task {
                                    isWorking = true
                                    updateIndexComponents(currentModel: currentModel, comparisonAlgorithm: comparisonAlgorithm, chunkMethod: chunkMethod)
                                    await loadExistingIndex(url: ragUrl, name: "RAG_index")
                                    let results = await searchIndexWithQuery(query: searchText, top: ragTop) ?? []
                                    statusText = "\(results.count)"
                                    isWorking = false
                                }
                            } label: {
                                Image(systemName: "magnifyingglass")
                            }
                            .buttonStyle(.borderedProminent)
                            .disabled(isWorking || searchText.isEmpty)
                        }

                        if !statusText.isEmpty {
                            Text(statusText)
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                    }
                    .padding(.vertical, 4)
                }
            }
            .padding(.vertical, 4)
        }
        .scrollDismissesKeyboard(.interactively)
        .contentShape(Rectangle())
        .onTapGesture {
            dismissKeyboard()
        }
    }
}
