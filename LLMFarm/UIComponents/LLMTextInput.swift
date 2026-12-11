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
    private var onActivateRAGNewChat: ((Dictionary<String, String>) -> Void)?

    @State private var isAttachmentPopoverPresented: Bool = false
    @State private var isImportingRagDoc: Bool = false
    @State private var isIndexingRagDoc: Bool = false
    @State private var isRagPanelExpanded: Bool = false
    @State private var isRagInfoPopoverPresented: Bool = false
    @State private var confirmingDeleteFileName: String? = nil
    @State private var isCreatingRagChat: Bool = false

    private let targetDocExts = [".pdf", ".txt", ".md", ".log", ".csv", ".json", ".swift", ".py", ".yml", ".yaml"]

    private var ragDocs: [RAGDocumentRecord] {
        aiChatModel.ragDocuments
    }

    private var activeRagDocs: [RAGDocumentRecord] {
        ragDocs.filter { $0.isSelected }
    }

    private var canAddMoreRagFiles: Bool {
        ragDocs.count < maxRagFilesPerChat
    }

    private func refreshRagFilesList() {
        Task {
            await aiChatModel.refreshRAGDocumentsState()
            if aiChatModel.ragDocuments.isEmpty {
                isRagPanelExpanded = false
                confirmingDeleteFileName = nil
            }
        }
    }

    private func openNewRagChatWithActiveModel() {
        guard !isCreatingRagChat else { return }
        if aiChatModel.Title.hasPrefix("RAG •") && aiChatModel.messages.isEmpty {
            refreshRagFilesList()
            return
        }
        isCreatingRagChat = true
        if let newChatSelection = aiChatModel.createNewChatSession(
            titlePrefix: "RAG",
            icon: "doc.text.magnifyingglass"
        ) {
            onActivateRAGNewChat?(newChatSelection)
        }
        refreshRagFilesList()
        isCreatingRagChat = false
    }

    private func deleteRagFile(named fileName: String) {
        let docsRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name) + "/docs"
        let itemToRemove: [[String: String]] = [["file_name": fileName]]
        _ = removeFile(itemToRemove, dest: docsRelDir)
        confirmingDeleteFileName = nil

        Task {
            aiChatModel.ResetRAGUrl()
            _ = await removeFileFromIndex(fileName: fileName, ragURL: aiChatModel.ragUrl)
            aiChatModel.ragIndexLoaded = false
            await aiChatModel.refreshRAGDocumentsState()
            if aiChatModel.ragDocuments.isEmpty {
                withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                    isRagPanelExpanded = false
                }
            }
        }
    }

    private func quickImportRagDocuments(from selectedFiles: [URL]) {
        guard !selectedFiles.isEmpty else { return }
        let remainingSlots = max(0, maxRagFilesPerChat - ragDocs.count)
        guard remainingSlots > 0 else { return }

        let allowedFiles = Array(selectedFiles.prefix(remainingSlots))
        isIndexingRagDoc = true
        Task {
            let docsRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name) + "/docs"
            aiChatModel.ResetRAGUrl()
            let info = getChatInfo(aiChatModel.chat_name)
            let cSize = max(info?["chunk_size"] as? Int ?? 900, 900)
            let cOverlap = max(info?["chunk_overlap"] as? Int ?? 160, 160)
            let embModel = getCurrentModelFromStr(info?["current_model"] as? String ?? "")
            let metric = getComparisonAlgorithmFromStr(info?["comparison_algorithm"] as? String ?? "")
            let splitter = getChunkMethodFromStr(info?["chunk_method"] as? String ?? "")

            for selectedFile in allowedFiles {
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
            await aiChatModel.refreshRAGDocumentsState()
            isIndexingRagDoc = false
        }
    }

    // MARK: - Справка «ⓘ» по возможностям RAG с учётом размера документов и ОЗУ устройства

    private var ragCapabilitiesInfoPopover: some View {
        let totalBytes = ragDocs.reduce(Int64(0)) { $0 + $1.fileSizeBytes }
        let totalChars = ragDocs.reduce(0) { $0 + $1.charCount }
        let totalPages = ragDocs.reduce(0) { $0 + $1.pageCount }
        let availRAM = MemoryMonitor.availableMemoryMB()

        let totalSizeKB = Double(totalBytes) / 1024.0
        let sizeFormatted = totalSizeKB >= 1024.0
            ? String(format: "%.2f МБ", totalSizeKB / 1024.0)
            : String(format: "%.0f КБ", max(totalSizeKB, totalChars > 0 ? 1 : 0))

        let recommendationKey: String = {
            if availRAM < 1400 {
                return "rag.info.ramLow"
            } else if totalChars > 120_000 {
                return "rag.info.docsLarge"
            } else {
                return "rag.info.ramOptimal"
            }
        }()

        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "info.circle.fill")
                    .foregroundColor(.accentColor)
                Text("rag.info.title")
                    .font(.subheadline.weight(.semibold))
            }

            Text("rag.info.description")
                .font(.caption)
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Divider()

            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("rag.info.currentDocs")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Spacer()
                    Text("\(ragDocs.count)/\(maxRagFilesPerChat) (\(sizeFormatted), \(totalPages) стр.)")
                        .font(.caption2.weight(.medium))
                        .monospacedDigit()
                }
                HStack {
                    Text("rag.info.availableRam")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Spacer()
                    Text("\(availRAM) МБ")
                        .font(.caption2.weight(.medium))
                        .monospacedDigit()
                }
            }

            Text(LocalizedStringKey(recommendationKey))
                .font(.caption2)
                .foregroundColor(.accentColor)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(width: 285)
        .padding(14)
        .presentationCompactAdaptation(.popover)
    }

    // MARK: - Кнопка «+ Добавить файл» (единая позиция в закрытом виде и на 3-й строке в раскрытом)

    private var addRagFileCapsuleButton: some View {
        Button {
            focusedField.wrappedValue = nil
            isAttachmentPopoverPresented = false
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                isImportingRagDoc = true
            }
        } label: {
            Label(
                canAddMoreRagFiles ? "rag.banner.addFile" : "rag.banner.maxFilesReached",
                systemImage: canAddMoreRagFiles ? "plus.circle.fill" : "checkmark.circle"
            )
            .font(.caption.weight(.medium))
            .lineLimit(1)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.accentColor.opacity(canAddMoreRagFiles ? 0.16 : 0.08))
            .foregroundColor(canAddMoreRagFiles ? .accentColor : .secondary)
            .clipShape(Capsule())
        }
        .buttonStyle(.plain)
        .disabled(isIndexingRagDoc || !canAddMoreRagFiles)
    }

    // MARK: - Строка управления конкретным RAG-файлом (круглый чекбокс + имя + Удалить / Да / Нет)

    @ViewBuilder
    private func ragExpandedFileRow(for doc: RAGDocumentRecord) -> some View {
        let isConfirming = (confirmingDeleteFileName == doc.fileName)

        HStack(spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.16)) {
                    aiChatModel.toggleRAGDocumentSelection(fileName: doc.fileName, isSelected: !doc.isSelected)
                }
            } label: {
                Image(systemName: doc.isSelected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 16))
                    .foregroundColor(doc.isSelected ? .accentColor : .secondary)
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)

            Text(doc.fileName)
                .font(.caption.weight(doc.isSelected ? .medium : .regular))
                .foregroundColor(doc.isSelected ? .primary : .secondary)
                .lineLimit(1)
                .truncationMode(.middle)

            Spacer(minLength: 6)

            ZStack {
                if isConfirming {
                    HStack(spacing: 4) {
                        Button {
                            deleteRagFile(named: doc.fileName)
                        } label: {
                            Text("rag.banner.confirmYes")
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(.white)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 5)
                                .background(Color.red)
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)

                        Button {
                            withAnimation(.easeInOut(duration: 0.18)) {
                                confirmingDeleteFileName = nil
                            }
                        } label: {
                            Text("rag.banner.confirmNo")
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(.white)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 5)
                                .background(Color.green)
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                    .transition(.opacity)
                } else {
                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            confirmingDeleteFileName = doc.fileName
                        }
                    } label: {
                        Text("rag.banner.deleteFile")
                            .font(.caption.weight(.medium))
                            .foregroundColor(.red)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 5)
                            .background(Color.red.opacity(0.14))
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .transition(.opacity)
                }
            }
            .frame(width: 114)
        }
        .frame(height: 26)
    }

    // MARK: - Верхняя выноска RAG и Web Search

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
                    if isRagPanelExpanded && !ragDocs.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            ragExpandedFileRow(for: ragDocs[0])

                            if ragDocs.count > 1 {
                                ragExpandedFileRow(for: ragDocs[1])
                            } else {
                                HStack(spacing: 8) {
                                    Image(systemName: "circle")
                                        .font(.system(size: 16))
                                        .foregroundColor(.secondary.opacity(0.35))
                                        .frame(width: 20, height: 20)
                                    Text("rag.banner.secondSlotHint")
                                        .font(.caption2)
                                        .foregroundColor(.secondary.opacity(0.75))
                                        .lineLimit(1)
                                    Spacer()
                                }
                                .frame(height: 26)
                            }

                            HStack(spacing: 8) {
                                Button {
                                    withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                                        isRagPanelExpanded = false
                                        confirmingDeleteFileName = nil
                                    }
                                } label: {
                                    HStack(spacing: 4) {
                                        Image(systemName: "chevron.down")
                                            .font(.caption2.weight(.semibold))
                                        Text("rag.banner.collapse")
                                            .font(.caption2.weight(.medium))
                                    }
                                    .foregroundColor(.secondary)
                                }
                                .buttonStyle(.plain)

                                Spacer()

                                addRagFileCapsuleButton
                            }
                            .frame(height: 26)
                        }
                    } else {
                        HStack(spacing: 7) {
                            Button {
                                isRagInfoPopoverPresented = true
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 16))
                                    .foregroundColor(.accentColor)
                                    .frame(width: 20, height: 20)
                            }
                            .buttonStyle(.plain)
                            #if os(macOS)
                            .sheet(isPresented: $isRagInfoPopoverPresented) {
                                ragCapabilitiesInfoPopover
                            }
                            #else
                            .popover(isPresented: $isRagInfoPopoverPresented) {
                                ragCapabilitiesInfoPopover
                            }
                            #endif

                            Button {
                                guard !ragDocs.isEmpty && !isIndexingRagDoc else { return }
                                withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                                    isRagPanelExpanded.toggle()
                                    confirmingDeleteFileName = nil
                                }
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: ragDocs.isEmpty ? "exclamationmark.triangle.fill" : "doc.text.fill")
                                        .foregroundColor(ragDocs.isEmpty ? .orange : .accentColor)
                                        .font(.caption)

                                    if isIndexingRagDoc {
                                        ProgressView()
                                            .scaleEffect(0.7)
                                        Text("rag.banner.indexing")
                                            .font(.caption)
                                            .foregroundColor(.secondary)
                                    } else if ragDocs.isEmpty {
                                        Text("rag.banner.noFiles")
                                            .font(.caption)
                                            .foregroundColor(.orange)
                                            .lineLimit(1)
                                    } else {
                                        let activeNames = activeRagDocs.map { $0.fileName }.joined(separator: ", ")
                                        Text(String(
                                            format: NSLocalizedString("rag.banner.activeFilesCount", comment: ""),
                                            activeRagDocs.count,
                                            ragDocs.count,
                                            activeNames
                                        ))
                                        .font(.caption)
                                        .foregroundColor(.primary)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    }
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            Spacer(minLength: 4)

                            addRagFileCapsuleButton
                        }
                        .frame(height: 26)
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 12)
                    .fill((enableRAG && ragDocs.isEmpty) ? Color.orange.opacity(0.12) : Color.accentColor.opacity(0.1))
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
                allowsMultipleSelection: (maxRagFilesPerChat - ragDocs.count) > 1,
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
            allowsMultipleSelection: (maxRagFilesPerChat - ragDocs.count) > 1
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
                isAttachmentPopoverPresented = false
                openNewRagChatWithActiveModel()
            } else {
                isRagPanelExpanded = false
                confirmingDeleteFileName = nil
            }
        }
        .onChange(of: aiChatModel.chat_name) { _ in
            isRagPanelExpanded = false
            confirmingDeleteFileName = nil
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

            if enableRAG && canAddMoreRagFiles {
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
        enableWebSearch: Binding<Bool> = .constant(false),
        onActivateRAGNewChat: ((Dictionary<String, String>) -> Void)? = nil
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
        self.onActivateRAGNewChat = onActivateRAGNewChat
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
