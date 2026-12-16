//
// LLMFarm/Chats/ChatView.swift
// LLMFarm
//

import SwiftUI

struct ChatView: View {

    @EnvironmentObject var aiChatModel: AIChatModel
    @EnvironmentObject var orientationInfo: OrientationInfo

    @State var placeholderString: String = NSLocalizedString("chat.input.placeholder", comment: "")

    @Binding var modelName: String
    @Binding var chatSelection: Dictionary<String, String>?
    @Binding var title: String
    var CloseChat: () -> Void
    @Binding var AfterChatEdit: () -> Void
    @Binding var addChatDialog: Bool
    @Binding var editChatDialog: Bool
    @State var chatStyle: String = "DocC"
    @State private var reloadButtonIcon: String = "arrow.counterclockwise.circle"
    @State private var clearChatButtonIcon: String = "eraser.line.dashed.fill"

    @State private var scrollProxy: ScrollViewProxy? = nil
    @State private var toggleEditChat = false
    @State private var clearChatAlert = false
    @State private var autoScroll = true
    @State private var enableRAG = false
    @State private var enableWebSearch = false
    @State private var didAutoRenameCurrentChat = false
    @State private var previousNonRagChatSelection: Dictionary<String, String>? = nil
    @State private var isSyncingRAGToggle = false

    @FocusState var focusedField: Field?

    private var isWorking: Bool {
        switch aiChatModel.state {
        case .loading, .ragIndexLoading, .ragSearch, .webSearch:
            return true
        default:
            return false
        }
    }

    private var statusText: String {
        switch aiChatModel.state {
        case .loading:
            return NSLocalizedString("chat.status.loadingModel", comment: "")
        case .ragIndexLoading:
            return NSLocalizedString("chat.status.ragIndexLoading", comment: "")
        case .ragSearch:
            return NSLocalizedString("chat.status.ragSearch", comment: "")
        case .webSearch:
            return NSLocalizedString("chat.status.webSearch", comment: "")
        default:
            return ""
        }
    }

    private var statusPercentText: String? {
        switch aiChatModel.state {
        case .loading, .ragIndexLoading:
            return "\(Int(aiChatModel.load_progress * 100))%"
        default:
            return nil
        }
    }

    private var showsDeterminateProgress: Bool {
        switch aiChatModel.state {
        case .loading, .ragIndexLoading:
            return true
        default:
            return false
        }
    }

    @ViewBuilder
    private var statusOverlay: some View {
        if isWorking {
            VStack(spacing: 6) {
                HStack(spacing: 10) {
                    ProgressView()
                        .progressViewStyle(.circular)
                        .scaleEffect(0.8)
                    Text(statusText)
                        .font(.footnote)
                        .foregroundColor(.accentColor)
                        .lineLimit(1)
                    if let pct = statusPercentText {
                        Text(pct)
                            .font(.footnote)
                            .foregroundColor(.accentColor)
                            .monospacedDigit()
                    }
                }
                if showsDeterminateProgress {
                    ProgressView(value: aiChatModel.load_progress)
                        .progressViewStyle(.linear)
                        .tint(.accentColor)
                        .frame(maxWidth: 280)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 12)
                    .fill(Color.accentColor.opacity(0.12))
            )
            .padding(.top, 4)
            .transition(.opacity.combined(with: .move(edge: .top)))
        }
    }

    private var visibleMessages: [Message] {
        aiChatModel.messages.filter { msg in
            if aiChatModel.isThinking && msg.state == .predicting && msg.text.isEmpty {
                return false
            }
            return true
        }
    }

    func scrollToBottom(with_animation: Bool = false) {
        guard autoScroll, !visibleMessages.isEmpty, let proxy = scrollProxy else { return }
        if with_animation {
            withAnimation(.easeOut(duration: 0.16)) {
                proxy.scrollTo("latest", anchor: .bottom)
            }
        } else {
            var tx = Transaction()
            tx.disablesAnimations = true
            withTransaction(tx) {
                proxy.scrollTo("latest", anchor: .bottom)
            }
        }
    }

    func reload() async {
        guard let selection = chatSelection else { return }
        let currentChatName = selection["chat"] ?? ""
        let isRagSession = currentChatName.hasPrefix("rag_")
            || (selection["title"] ?? "").hasPrefix("RAG •")
        if !isRagSession {
            previousNonRagChatSelection = selection
        }

        didAutoRenameCurrentChat = false
        autoScroll = true
        aiChatModel.reload_chat(selection)
        // ИСПРАВЛЕНО: refreshRAGDocumentsState() синхронный
        aiChatModel.refreshRAGDocumentsState()

        isSyncingRAGToggle = true
        if enableRAG != isRagSession {
            enableRAG = isRagSession
        }
        isSyncingRAGToggle = false

        autoUpdateTitleIfNeeded(from: aiChatModel.messages)
    }

    func hard_reload_chat() {
        self.aiChatModel.hard_reload_chat()
    }

    private func handleDisableRAG() {
        if !aiChatModel.chat_name.isEmpty, !aiChatModel.messages.isEmpty {
            save_chat_history(aiChatModel.messages, aiChatModel.chat_name + ".json")
        }

        let allChats = get_chats_list() ?? []
        if let savedPrev = previousNonRagChatSelection,
           let prevName = savedPrev["chat"],
           !prevName.hasPrefix("rag_"),
           let refreshedPrev = allChats.first(where: { $0["chat"] == prevName }) {
            chatSelection = refreshedPrev
            if let t = refreshedPrev["title"] { title = t }
            if let m = refreshedPrev["model"] { modelName = m }
            AfterChatEdit()
            return
        }

        if let fallbackNormalChat = allChats.first(where: { !($0["chat"] ?? "").hasPrefix("rag_") }) {
            chatSelection = fallbackNormalChat
            if let t = fallbackNormalChat["title"] { title = t }
            if let m = fallbackNormalChat["model"] { modelName = m }
            AfterChatEdit()
            return
        }

        AfterChatEdit()
    }

    @ViewBuilder
    private var scrollDownOverlay: some View {
        if !autoScroll && !visibleMessages.isEmpty {
            Button {
                autoScroll = true
                scrollToBottom(with_animation: true)
            } label: {
                Image(systemName: "arrow.down.circle.fill")
                    .font(.title2)
                    .foregroundColor(.secondary)
                    .padding([.bottom, .trailing], 14)
            }
            .buttonStyle(.borderless)
        }
    }

    private var thinkingIndicator: some View {
        HStack(spacing: 6) {
            ProgressView()
                .progressViewStyle(.circular)
                .scaleEffect(0.6)
                .frame(width: 14, height: 14)
                .tint(.secondary)
            Text("chat.status.thinking")
                .font(.caption)
                .foregroundColor(.secondary)
            Spacer()
        }
        .padding(.leading, 20)
        .padding(.vertical, 4)
        .id("thinkingIndicator")
    }

    private func autoUpdateTitleIfNeeded(from messages: [Message]) {
        guard !didAutoRenameCurrentChat else { return }
        let defaultTitles = ["Welcome Chat", "New Chat", "Новый чат", "Chat", ""]
        guard defaultTitles.contains(aiChatModel.Title),
              let firstUserMsg = messages.first(where: { $0.sender == .user && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            return
        }
        let cleaned = firstUserMsg.text
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let words = cleaned.split(separator: " ").prefix(3)
        guard !words.isEmpty else { return }
        var shortTitle = words.joined(separator: " ")
        if shortTitle.count > 28 {
            shortTitle = String(shortTitle.prefix(28)).trimmingCharacters(in: .whitespaces)
        }
        didAutoRenameCurrentChat = true
        aiChatModel.Title = shortTitle
        self.title = shortTitle
        if var info = getChatInfo(aiChatModel.chat_name) {
            info["title"] = shortTitle as AnyObject
            _ = CreateChat(info, edit_chat_dialog: true, chat_name: aiChatModel.chat_name)
            if !aiChatModel.predicting && !aiChatModel.model_loading {
                AfterChatEdit()
            }
        }
    }

    /// ИСПРАВЛЕНО: вынесено в отдельную функцию — устраняет
    /// "compiler is unable to type-check this expression in reasonable time".
    private func messageRow(for message: Message) -> some View {
        let displayModel = aiChatModel.model_name.isEmpty ? "LLM" : aiChatModel.model_name
        return MessageView(
            message: message,
            chatStyle: $chatStyle,
            status: nil,
            currentModel: displayModel
        )
        .id(message.id)
        .textSelection(.enabled)
    }

    var body: some View {
        VStack(spacing: 0) {
            statusOverlay

            ScrollViewReader { scrollView in
                List {
                    ForEach(visibleMessages, id: \.id) { message in
                        // ИСПРАВЛЕНО: вызов helper-функции
                        messageRow(for: message)
                    }
                    .listRowSeparator(.hidden)

                    if aiChatModel.isThinking {
                        thinkingIndicator
                            .listRowSeparator(.hidden)
                    }

                    Color.clear
                        .frame(height: 12)
                        .id("latest")
                        .listRowSeparator(.hidden)
                        .onAppear {
                            autoScroll = true
                        }
                        .onDisappear {
                            if !aiChatModel.predicting {
                                autoScroll = false
                            }
                        }
                }
                .listStyle(.plain)
                .scrollDismissesKeyboard(.interactively)
                .simultaneousGesture(
                    DragGesture(minimumDistance: 12)
                        .onChanged { value in
                            if value.translation.height > 12 {
                                autoScroll = false
                            }
                        }
                )
                .simultaneousGesture(
                    TapGesture().onEnded {
                        focusedField = nil
                    }
                )
                .overlay(scrollDownOverlay, alignment: .bottomTrailing)
                .onChange(of: aiChatModel.AI_typing) { _ in
                    scrollToBottom(with_animation: false)
                }
                .onChange(of: aiChatModel.messages.count) { _ in
                    autoUpdateTitleIfNeeded(from: aiChatModel.messages)
                    scrollToBottom(with_animation: true)
                }
                .disabled(chatSelection == nil)
                .onAppear {
                    scrollProxy = scrollView
                    chatStyle = chatSelection?["chat_style"] ?? "DocC"
                    if let sel = chatSelection, !(sel["chat"] ?? "").hasPrefix("rag_") {
                        previousNonRagChatSelection = sel
                    }
                    autoUpdateTitleIfNeeded(from: aiChatModel.messages)
                    scrollToBottom(with_animation: false)
                }
            }
            .frame(maxHeight: .infinity)
            .disabled(aiChatModel.state == .loading)
            .onChange(of: enableRAG) { newValue in
                guard !isSyncingRAGToggle else { return }
                if !newValue {
                    handleDisableRAG()
                }
            }
            .onChange(of: chatSelection) { selection in
                Task {
                    if selection == nil {
                        CloseChat()
                    } else {
                        chatStyle = selection?["chat_style"] ?? "DocC"
                        let nextChat = selection?["chat"] ?? ""
                        if nextChat == aiChatModel.chat_name {
                            if aiChatModel.predicting || aiChatModel.model_loading {
                                return
                            }
                            if aiChatModel.messages.isEmpty && (nextChat.hasPrefix("rag_") || aiChatModel.Title.hasPrefix("RAG •")) {
                                return
                            }
                        }
                        await self.reload()
                    }
                }
            }
            .toolbar {
                Button {
                    clearChatAlert = true
                } label: {
                    Image(systemName: clearChatButtonIcon)
                }
                .disabled(aiChatModel.chat_name.isEmpty)
                .alert("chat.clear.title", isPresented: $clearChatAlert) {
                    Button("chat.clear.button.cancel", role: .cancel) {}
                    Button("chat.clear.button.clear", role: .destructive) {
                        aiChatModel.messages = []
                        save_chat_history(aiChatModel.messages, aiChatModel.chat_name + ".json")
                        ChatMemoryManager.shared.clearMemory(for: aiChatModel.chat_name)
                        WebSearchService.clearCache()
                        didAutoRenameCurrentChat = false
                        autoScroll = true
                        clearChatButtonIcon = "checkmark"
                        hard_reload_chat()
                        run_after_delay(delay: 1200) { clearChatButtonIcon = "eraser.line.dashed.fill" }
                    }
                } message: {
                    Text("chat.clear.message")
                }

                Button {
                    hard_reload_chat()
                    reloadButtonIcon = "checkmark"
                    run_after_delay(delay: 1200) { reloadButtonIcon = "arrow.counterclockwise.circle" }
                } label: {
                    Image(systemName: reloadButtonIcon)
                }
                .disabled(aiChatModel.predicting || aiChatModel.chat_name.isEmpty)

                Button {
                    toggleEditChat = true
                    editChatDialog = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
                .disabled(aiChatModel.chat_name.isEmpty)
            }
            .navigationTitle(aiChatModel.Title)
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif

            LLMTextInput(
                messagePlaceholder: placeholderString,
                show_attachment_btn: true,
                focusedField: $focusedField,
                auto_scroll: $autoScroll,
                enableRAG: $enableRAG,
                enableWebSearch: $enableWebSearch,
                onActivateRAGNewChat: { newChat in
                    if let current = chatSelection, !(current["chat"] ?? "").hasPrefix("rag_") {
                        previousNonRagChatSelection = current
                    } else if previousNonRagChatSelection == nil, !aiChatModel.chat_name.hasPrefix("rag_") {
                        previousNonRagChatSelection = get_chats_list()?.first(where: { $0["chat"] == aiChatModel.chat_name })
                    }
                    didAutoRenameCurrentChat = false
                    autoScroll = true
                    chatSelection = newChat
                    if let newTitle = newChat["title"], !newTitle.isEmpty {
                        title = newTitle
                    }
                    if let newModel = newChat["model"], !newModel.isEmpty {
                        modelName = newModel
                    }
                    AfterChatEdit()
                }
            )
            .environmentObject(aiChatModel)
            .disabled(self.aiChatModel.chat_name.isEmpty)
        }
        .sheet(isPresented: $toggleEditChat) {
            ChatSettingsView(
                add_chat_dialog: $toggleEditChat,
                edit_chat_dialog: $editChatDialog,
                chat_name: aiChatModel.chat_name,
                after_chat_edit: $AfterChatEdit,
                toggleSettings: .constant(false)
            )
            .environmentObject(aiChatModel)
            #if os(macOS)
            .frame(minWidth: 420, minHeight: 620)
            #endif
        }
    }
}
