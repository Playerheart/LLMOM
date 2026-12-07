//
//  LLMTextInput.swift
//  LLMFarm
//

import SwiftUI
import PhotosUI
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

public struct MessageInputViewHeightKey: PreferenceKey {
    public static var defaultValue: CGFloat = 0

    public static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

extension View {
    func messageInputViewHeight(_ value: CGFloat) -> some View {
        self.preference(key: MessageInputViewHeightKey.self, value: value)
    }
}

#if os(macOS)
extension Image {
    @MainActor
    func getNSImage() -> NSImage? {
        let image = resizable()
            .scaledToFill()
            .clipped()
        return ImageRenderer(content: image).nsImage
    }
}
#elseif os(iOS)
extension Image {
    @MainActor
    func getUIImage() -> UIImage? {
        let image = resizable()
        return ImageRenderer(content: image).uiImage?.fixedOrientation
    }
}
#endif

public struct LLMTextInput: View {

    private let messagePlaceholder: String
    private let showAttachmentBtn: Bool
    var focusedField: FocusState<Field?>.Binding
    @EnvironmentObject var aiChatModel: AIChatModel
    @ObservedObject private var voiceManager = VoiceAssistantManager.shared

    @State public var input_text: String = ""
    @State private var messageViewHeight: CGFloat = 0
    @State private var selectedPhoto: PhotosPickerItem?
    @State private var selectedImageData: Data? = nil
    @State private var image: Image?
#if os(macOS)
    @State private var platformImage: NSImage?
#else
    @State private var platformImage: UIImage?
#endif
    @State public var imgCahcePath: String?
    @Binding private var autoScroll: Bool
    @Binding private var enableRAG: Bool
    @Binding private var enableWebSearch: Bool

    @State private var isAttachmentPopoverPresented: Bool = false
    @State private var isImportingRagDoc: Bool = false
    @State private var isIndexingRagDoc: Bool = false
    @State private var attachedRagFiles: [String] = []

    private let targetDocExts = [".pdf", ".txt", ".md", ".log", ".csv", ".json", ".swift", ".py", ".yml", ".yaml"]

    private func refreshRagFilesList() {
        let docsRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name) + "/docs"
        let list = getFileListByExts(dir: docsRelDir, exts: targetDocExts) ?? []
        attachedRagFiles = list.compactMap { $0["file_name"] }
    }

    private func quickImportRagDocuments(from selectedFiles: [URL]) {
        guard !selectedFiles.isEmpty else { return }
        isIndexingRagDoc = true
        Task {
            let docsRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name) + "/docs"
            aiChatModel.ResetRAGUrl()
            let info = getChatInfo(aiChatModel.chat_name)
            let cSize = info?["chunk_size"] as? Int ?? 256
            let cOverlap = info?["chunk_overlap"] as? Int ?? 100
            let embModel = getCurrentModelFromStr(info?["current_model"] as? String ?? "")
            let metric = getComparisonAlgorithmFromStr(info?["comparison_algorithm"] as? String ?? "")
            let splitter = getChunkMethodFromStr(info?["chunk_method"] as? String ?? "")

            for selectedFile in selectedFiles {
                guard let destinationFile = copyDocumentForRAG(
                    from: selectedFile,
                    toRelativeDir: docsRelDir
                ) else {
                    continue
                }

                await addFileToIndex(
                    fileURL: destinationFile,
                    ragURL: aiChatModel.ragUrl,
                    currentModel: embModel,
                    comparisonAlgorithm: metric,
                    chunkMethod: splitter,
                    customChunkSize: cSize,
                    customChunkOverlap: cOverlap
                )
            }
            aiChatModel.ragIndexLoaded = true
            refreshRagFilesList()
            isIndexingRagDoc = false
        }
    }

    @ViewBuilder
    private var activeToolsBanner: some View {
        if enableRAG || enableWebSearch {
            VStack(alignment: .leading, spacing: 6) {
                if enableWebSearch {
                    HStack(spacing: 8) {
                        Image(systemName: "globe")
                            .foregroundColor(.blue)
                            .font(.caption)
                        Text(NSLocalizedString("chat.webSearch.active", comment: ""))
                            .font(.caption)
                            .foregroundColor(.blue)
                            .lineLimit(1)
                        Spacer()
                        Button {
                            enableWebSearch = false
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.borderless)
                    }
                }

                if enableRAG {
                    HStack(spacing: 8) {
                        Image(systemName: attachedRagFiles.isEmpty ? "exclamationmark.triangle.fill" : "doc.text.fill")
                            .foregroundColor(attachedRagFiles.isEmpty ? .orange : .accentColor)
                            .font(.caption)

                        if isIndexingRagDoc {
                            ProgressView()
                                .scaleEffect(0.7)
                            Text("rag.banner.indexing")
                                .font(.caption)
                                .foregroundColor(.secondary)
                        } else if attachedRagFiles.isEmpty {
                            Text("rag.banner.noFiles")
                                .font(.caption)
                                .foregroundColor(.orange)
                        } else {
                            Text(String(
                                format: NSLocalizedString("rag.banner.filesCount", comment: ""),
                                attachedRagFiles.count,
                                attachedRagFiles.joined(separator: ", ")
                            ))
                            .font(.caption)
                            .foregroundColor(.secondary)
                            .lineLimit(1)
                        }

                        Spacer()

                        Button {
                            focusedField.wrappedValue = nil
                            isAttachmentPopoverPresented = false
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                                isImportingRagDoc = true
                            }
                        } label: {
                            Label("rag.banner.addFile", systemImage: "plus.circle.fill")
                                .font(.caption.weight(.medium))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(Color.accentColor.opacity(0.15))
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                        .disabled(isIndexingRagDoc)
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 12)
                    .fill((enableRAG && attachedRagFiles.isEmpty) ? Color.orange.opacity(0.12) : Color.accentColor.opacity(0.1))
            )
            .padding(.horizontal, 16)
            .padding(.top, 6)
            .transition(.opacity.combined(with: .move(edge: .bottom)))
        }
    }

    @ViewBuilder
    private var selectedImageThumbnail: some View {
        if imgCahcePath != nil, let currentPlatformImage = platformImage {
            HStack {
#if os(macOS)
                Image(nsImage: currentPlatformImage)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: 32, maxHeight: 40)
#else
                Image(uiImage: currentPlatformImage)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: 32, maxHeight: 40)
#endif
            }
            .cornerRadius(6)
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(.gray.opacity(0.5), lineWidth: 1)
            )
        }
    }

    private var textInputCapsule: some View {
        let strokeColor: Color = voiceManager.isRecording
            ? Color.red.opacity(0.6)
            : Color.secondary.opacity(0.25)

        return HStack(alignment: .bottom, spacing: 6) {
            TextField(messagePlaceholder, text: $input_text, axis: .vertical)
                .onSubmit {
                    sendMessageButtonPressed(img_path: imgCahcePath)
                }
                .textFieldStyle(.plain)
                .frame(maxWidth: .infinity)
                .focused(focusedField, equals: .msg)
                .lineLimit(1...5)

            Button {
                voiceManager.toggleRecording { transcript in
                    input_text = transcript
                }
            } label: {
                Image(systemName: voiceManager.isRecording ? "waveform.circle.fill" : "mic.fill")
                    .font(.system(size: 18))
                    .foregroundColor(voiceManager.isRecording ? .red : .secondary)
            }
            .buttonStyle(.borderless)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 20)
                .fill(Color.secondary.opacity(0.12))
                .overlay(
                    RoundedRectangle(cornerRadius: 20)
                        .stroke(strokeColor, lineWidth: 0.8)
                )
        )
    }

    public var body: some View {
        VStack(spacing: 4) {
            activeToolsBanner

            HStack(alignment: .bottom, spacing: 8) {
                selectedImageThumbnail

                attachButton
                    .padding(.bottom, 6)

                textInputCapsule

                sendButton
                    .disabled(disable_send())
                    .padding(.bottom, 6)
            }
            .padding(.horizontal, 14)
            .padding(.top, 6)
            .padding(.bottom, 10)
        }
        .background(.thinMaterial)
        .background {
            GeometryReader { proxy in
                Color.clear
                    .onAppear {
                        messageViewHeight = proxy.size.height
                    }
                    .onChange(of: input_text) { _ in
                        messageViewHeight = proxy.size.height
                    }
            }
        }
#if os(iOS)
        .sheet(isPresented: $isImportingRagDoc) {
            RAGDocumentPickerView(
                onPickURLs: { urls in
                    isImportingRagDoc = false
                    quickImportRagDocuments(from: urls)
                },
                onCancel: {
                    isImportingRagDoc = false
                }
            )
            .ignoresSafeArea()
        }
#else
        .fileImporter(
            isPresented: $isImportingRagDoc,
            allowedContentTypes: ragAllowedContentTypes,
            allowsMultipleSelection: true
        ) { result in
            switch result {
            case .success(let urls):
                quickImportRagDocuments(from: urls)
            case .failure(let error):
                print("RAG fileImporter error: \(error.localizedDescription)")
            }
        }
#endif
        .messageInputViewHeight(messageViewHeight)
        .onChange(of: enableRAG) { isEnabled in
            if isEnabled {
                refreshRagFilesList()
            }
        }
        .onChange(of: aiChatModel.chat_name) { _ in
            if enableRAG {
                refreshRagFilesList()
            }
        }
    }

    private func disable_send() -> Bool {
        if input_text.isEmpty &&
            !aiChatModel.predicting &&
            imgCahcePath == nil {
            return true
        }
        return false
    }

    private var popoverContent: some View {
        VStack(alignment: .leading, spacing: 14) {
            if showAttachmentBtn {
                PhotosPicker(
                    selection: $selectedPhoto,
                    matching: .images
                ) {
                    HStack(spacing: 10) {
                        Image(systemName: "photo.badge.plus")
                            .frame(width: 22, alignment: .center)
                        Text(NSLocalizedString("chat.attach.image", comment: ""))
                        Spacer()
                    }
                    .font(.subheadline)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                .task(id: selectedPhoto) {
                    if let data = try? await selectedPhoto?.loadTransferable(type: Data.self) {
                        isAttachmentPopoverPresented = false
                        selectedImageData = data
                        if let imgData = selectedImageData {
#if os(macOS)
                            platformImage = NSImage(data: imgData)
                            imgCahcePath = save_image_from_library_to_cache(platformImage)
#elseif os(iOS)
                            platformImage = UIImage(data: imgData)?.fixedOrientation
                            imgCahcePath = save_image_from_library_to_cache(platformImage)
#endif
                        }
                    }
                }

                Divider()
            }

            Toggle(isOn: $enableWebSearch) {
                HStack(spacing: 10) {
                    Image(systemName: "globe")
                        .foregroundColor(.accentColor)
                        .frame(width: 22, alignment: .center)
                    Text(NSLocalizedString("chat.webSearch.toggle", comment: ""))
                        .font(.subheadline)
                        .lineLimit(1)
                }
            }

            Toggle(isOn: $enableRAG) {
                HStack(spacing: 10) {
                    Image(systemName: "doc.text.magnifyingglass")
                        .foregroundColor(.accentColor)
                        .frame(width: 22, alignment: .center)
                    Text(NSLocalizedString("chat.rag.toggle", comment: ""))
                        .font(.subheadline)
                        .lineLimit(1)
                }
            }

            if enableRAG {
                Button {
                    focusedField.wrappedValue = nil
                    isAttachmentPopoverPresented = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                        isImportingRagDoc = true
                    }
                } label: {
                    HStack(spacing: 10) {
                        Image(systemName: "doc.badge.plus")
                            .foregroundColor(.accentColor)
                            .frame(width: 22, alignment: .center)
                        Text("rag.banner.addFile")
                            .font(.subheadline.weight(.medium))
                        Spacer()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
            }
        }
        .frame(minWidth: 265)
        .padding(16)
        .presentationCompactAdaptation(.popover)
    }

    private var sendButton: some View {
        Button(
            action: {
                sendMessageButtonPressed(img_path: imgCahcePath)
            },
            label: {
                Image(systemName: aiChatModel.action_button_icon)
                    .font(.title2)
                    .foregroundColor(disable_send() ? Color.secondary.opacity(0.4) : .accentColor)
            }
        )
        .buttonStyle(.borderless)
    }

    private var attachButton: some View {
        let isAnyToolActive = enableRAG || enableWebSearch
        return Button(action: {
            self.isAttachmentPopoverPresented = true
        }) {
            Image(systemName: isAnyToolActive ? "plus.circle.fill" : "plus.circle")
                .font(.title2)
                .foregroundColor(isAnyToolActive ? .accentColor : .secondary)
        }
        .buttonStyle(.borderless)
        #if os(macOS)
        .sheet(isPresented: $isAttachmentPopoverPresented) {
            popoverContent
        }
        #else
        .popover(isPresented: $isAttachmentPopoverPresented) {
            popoverContent
        }
        #endif
    }

    public init(
        messagePlaceholder: String? = nil,
        show_attachment_btn: Bool,
        focusedField: FocusState<Field?>.Binding,
        auto_scroll: Binding<Bool>,
        enableRAG: Binding<Bool>,
        enableWebSearch: Binding<Bool> = .constant(false)
    ) {
        self.messagePlaceholder = messagePlaceholder ?? NSLocalizedString(
            "chat.input.defaultPlaceholder",
            comment: "Fallback placeholder"
        )
        self.showAttachmentBtn = show_attachment_btn
        self.focusedField = focusedField
        self._autoScroll = auto_scroll
        self._enableRAG = enableRAG
        self._enableWebSearch = enableWebSearch
    }

    private func sendMessageButtonPressed(img_path: String?) {
        if voiceManager.isRecording {
            voiceManager.stopRecording()
        }
        Task {
            if aiChatModel.predicting {
                aiChatModel.stop_predict()
            } else {
                let textToSend = input_text
                input_text = ""
                imgCahcePath = nil
                image = nil
                selectedPhoto = nil
                autoScroll = true
                await aiChatModel.Send(
                    message: textToSend,
                    attachment: img_path,
                    attachment_type: img_path == nil ? nil : "img",
                    useRag: enableRAG,
                    useWebSearch: enableWebSearch
                )
            }
        }
    }
}
