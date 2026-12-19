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
#if os(iOS)
import UIKit
#endif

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

private struct CameraImagePicker: UIViewControllerRepresentable {
    var onImagePicked: (UIImage?) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.allowsEditing = false
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UINavigationControllerDelegate, UIImagePickerControllerDelegate {
        let parent: CameraImagePicker

        init(parent: CameraImagePicker) {
            self.parent = parent
        }

        func imagePickerController(
            _ picker: UIImagePickerController,
            didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
        ) {
            let image = info[.originalImage] as? UIImage
            parent.onImagePicked(image)
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            parent.onImagePicked(nil)
            parent.dismiss()
        }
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
    @State private var isCameraPickerPresented: Bool = false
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

    private var isCurrentChatAlreadyRAG: Bool {
        if aiChatModel.Title.hasPrefix("RAG •") || aiChatModel.Title.hasPrefix("RAG ") {
            return true
        }
        if !aiChatModel.ragDocuments.isEmpty {
            return true
        }
        if let info = getChatInfo(aiChatModel.chat_name),
           let icon = info["icon"] as? String,
           icon == "doc.text.magnifyingglass" {
            return true
        }
        return false
    }

    private func clearSelectedAttachment() {
        imgCahcePath = nil
        platformImage = nil
        selectedImageData = nil
        image = nil
        selectedPhoto = nil
    }

    private func refreshRagFilesList() {
        // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
        aiChatModel.refreshRAGDocumentsState()
        if aiChatModel.ragDocuments.isEmpty {
            isRagPanelExpanded = false
            confirmingDeleteFileName = nil
        }
    }

    private func openNewRagChatWithActiveModel() {
        guard !isCreatingRagChat else { return }
        aiChatModel.useRag = true

        if isCurrentChatAlreadyRAG {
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
            let docsBase = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            let ragRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name)
            let currentRagURL = docsBase?.appendingPathComponent(ragRelDir) ?? aiChatModel.ragUrl
            _ = await removeFileFromIndex(fileName: fileName, ragURL: currentRagURL)
            aiChatModel.ragIndexLoaded = false
            // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
            aiChatModel.refreshRAGDocumentsState()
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
            let docsBase = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            let ragRelDir = GetRagDirRelPath(chat_name: aiChatModel.chat_name)
            let currentRagURL = docsBase?.appendingPathComponent(ragRelDir) ?? aiChatModel.ragUrl
            let docsRelDir = ragRelDir + "/docs"
            aiChatModel.ragUrl = currentRagURL

            let info = getChatInfo(aiChatModel.chat_name)
            let cSize = max(128, info?["chunk_size"] as? Int ?? 850)
            let cOverlap = min(max(0, info?["chunk_overlap"] as? Int ?? 160), cSize - 32)
            let embModel = getCurrentModelFromStr(info?["current_model"] as? String ?? "")
            let metric = getComparisonAlgorithmFromStr(info?["comparison_algorithm"] as? String ?? "")
            let splitter = getChunkMethodFromStr(info?["chunk_method"] as? String ?? "")

            var importedCount = 0
            for selectedFile in allowedFiles {
                guard let destinationFile = copyDocumentForRAG(
                    from: selectedFile,
                    toRelativeDir: docsRelDir
                ) else {
                    continue
                }

                await addFileToIndex(
                    fileURL: destinationFile,
                    ragURL: currentRagURL,
                    currentModel: embModel,
                    comparisonAlgorithm: metric,
                    chunkMethod: splitter,
                    customChunkSize: cSize,
                    customChunkOverlap: cOverlap,
                    semanticMap: aiChatModel.semanticMap
                )
                importedCount += 1
            }

            if importedCount > 0 {
                aiChatModel.ragIndexLoaded = true
                aiChatModel.useRag = true
            }
            // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
            aiChatModel.refreshRAGDocumentsState()
            isIndexingRagDoc = false
        }
    }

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
                            ForEach(ragDocs, id: \.fileName) { doc in
                                ragExpandedFileRow(for: doc)
                            }

                            if canAddMoreRagFiles {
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
            ZStack(alignment: .topTrailing) {
#if os(macOS)
                Image(nsImage: currentPlatformImage)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: 38, height: 42)
                    .clipped()
#else
                Image(uiImage: currentPlatformImage)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: 38, height: 42)
                    .clipped()
#endif
                Button {
                    withAnimation(.easeInOut(duration: 0.15)) {
                        clearSelectedAttachment()
                    }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 14))
                        .foregroundStyle(.white, Color.black.opacity(0.75))
                }
                .buttonStyle(.plain)
                .offset(x: 4, y: -4)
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
                    guard !disable_send() else { return }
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
                    .onChange(of: proxy.size.height) { newHeight in
                        messageViewHeight = newHeight
                    }
            }
        }
        .task(id: selectedPhoto) {
            guard let item = selectedPhoto,
                  let data = try? await item.loadTransferable(type: Data.self) else {
                return
            }
            isAttachmentPopoverPresented = false
            selectedImageData = data
#if os(macOS)
            let loadedImage = NSImage(data: data)
            platformImage = loadedImage
            imgCahcePath = save_image_from_library_to_cache(loadedImage)
#elseif os(iOS)
            let loadedImage = UIImage(data: data)?.fixedOrientation
            platformImage = loadedImage
            imgCahcePath = save_image_from_library_to_cache(loadedImage)
#endif
        }
#if os(iOS)
        .sheet(isPresented: $isCameraPickerPresented) {
            CameraImagePicker { capturedImage in
                guard let capturedImage else { return }
                let normalized = capturedImage.fixedOrientation
                platformImage = normalized
                selectedImageData = normalized.jpegData(compressionQuality: 0.9)
                imgCahcePath = save_image_from_library_to_cache(normalized)
            }
            .ignoresSafeArea()
        }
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
            aiChatModel.useRag = isEnabled
            if isEnabled {
                isAttachmentPopoverPresented = false
                openNewRagChatWithActiveModel()
            } else {
                isRagPanelExpanded = false
                confirmingDeleteFileName = nil
            }
        }
        .onChange(of: enableWebSearch) { isEnabled in
            aiChatModel.useWebSearch = isEnabled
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
        if input_text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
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

#if os(iOS)
                if UIImagePickerController.isSourceTypeAvailable(.camera) {
                    Button {
                        focusedField.wrappedValue = nil
                        isAttachmentPopoverPresented = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                            isCameraPickerPresented = true
                        }
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: "camera")
                                .frame(width: 22, alignment: .center)
                            Text(NSLocalizedString("chat.attach.camera", comment: ""))
                            Spacer()
                        }
                        .font(.subheadline)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                }
#endif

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
                clearSelectedAttachment()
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
