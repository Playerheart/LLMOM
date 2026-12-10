//
//  ChatView.swift
//  LLMFarm
//

import SwiftUI

struct ChatView: View {

    @EnvironmentObject var aiChatModel: AIChatModel
    @EnvironmentObject var orientationInfo: OrientationInfo

    @Binding var model_name: String
    @Binding var chat_selection: Dictionary<String, String>?
    @Binding var title: String
    var close_chat: () -> Void
    @Binding var add_chat_dialog: Bool
    @Binding var edit_chat_dialog: Bool
    @Binding var toggleSettings: Bool
    @Binding var AfterChatEdit: () -> Void

    @State private var clearChatAlert = false
    @State private var autoScroll = true
    @State private var scrollProxy: ScrollViewProxy? = nil
    @State private var chat_style: String = "DocC"
    @State private var enableRAG: Bool = false
    @State private var enableWebSearch: Bool = false
    @FocusState private var focusedField: Field?

    init(
        model_name: Binding<String>,
        chat_selection: Binding<Dictionary<String, String>?>,
        title: Binding<String>,
        close_chat: @escaping () -> Void,
        add_chat_dialog: Binding<Bool>,
        edit_chat_dialog: Binding<Bool>,
        toggleSettings: Binding<Bool>,
        AfterChatEdit: Binding<() -> Void>
    ) {
        self._model_name = model_name
        self._chat_selection = chat_selection
        self._title = title
        self.close_chat = close_chat
        self._add_chat_dialog = add_chat_dialog
        self._edit_chat_dialog = edit_chat_dialog
        self._toggleSettings = toggleSettings
        self._AfterChatEdit = AfterChatEdit
    }

    init(
        modelName: Binding<String>,
        chatSelection: Binding<Dictionary<String, String>?>,
        title: Binding<String>,
        CloseChat: @escaping () -> Void,
        AfterChatEdit: Binding<() -> Void>,
        addChatDialog: Binding<Bool>,
        editChatDialog: Binding<Bool>
    ) {
        self._model_name = modelName
        self._chat_selection = chatSelection
        self._title = title
        self.close_chat = CloseChat
        self._AfterChatEdit = AfterChatEdit
        self._add_chat_dialog = addChatDialog
        self._edit_chat_dialog = editChatDialog
        self._toggleSettings = .constant(false)
    }

    private var statusBadgeText: LocalizedStringKey? {
        if aiChatModel.model_loading {
            return "chat.status.loadingModel"
        }
        switch aiChatModel.state {
        case .ragIndexLoading:
            return "chat.status.ragIndexLoading"
        case .ragSearch:
            return "chat.status.ragSearch"
        case .webSearch:
            return "chat.status.webSearch"
        default:
            if aiChatModel.predicting {
                return aiChatModel.isThinking ? "chat.status.thinking" : "chat.status.generating"
            }
            return nil
        }
    }

    private func syncActiveChatSelection() {
        if let selection = chat_selection,
           let selectedChatFile = selection["chat"],
           !selectedChatFile.isEmpty {
            let cleanName = selectedChatFile.replacingOccurrences(of: ".json", with: "")
            if aiChatModel.chat_name != cleanName {
                aiChatModel.reload_chat(selection)
            }
            if let info = getChatInfo(cleanName),
               let style = info["chat_style"] as? String {
                chat_style = style
            }
            return
        }

        // Если chat_selection ещё nil, но в списке чатов уже есть созданный чат — подхватываем его
        if aiChatModel.chat_name.isEmpty || aiChatModel.chat_name == "Not selected",
           let firstChat = get_chats_list()?.first,
           let firstFile = firstChat["chat"], !firstFile.isEmpty {
            chat_selection = firstChat
            aiChatModel.reload_chat(firstChat)
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if let badge = statusBadgeText {
                HStack(spacing: 8) {
                    ProgressView()
                        .scaleEffect(0.8)
                    Text(badge)
                        .font(.caption.weight(.medium))
                        .foregroundColor(.secondary)
                    if aiChatModel.model_loading && aiChatModel.load_progress > 0 {
                        Text("\(Int(aiChatModel.load_progress * 100))%")
                            .font(.caption.monospacedDigit())
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 6)
                .background(Color.secondary.opacity(0.08))
            }

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(aiChatModel.messages) { message in
                            MessageView(
                                message: message,
                                chat_style: $chat_style,
                                status: nil
                            )
                            .id(message.id)
                        }
                        Color.clear
                            .frame(height: 6)
                            .id("bottom_anchor")
                    }
                    .padding(.vertical, 8)
                }
                .scrollDismissesKeyboard(.interactively)
                .onAppear {
                    scrollProxy = proxy
                    syncActiveChatSelection()
                    if let lastID = aiChatModel.messages.last?.id {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
                }
                .onChange(of: chat_selection?["chat"]) { _ in
                    syncActiveChatSelection()
                }
                .onChange(of: title) { _ in
                    syncActiveChatSelection()
                }
                .onChange(of: model_name) { _ in
                    syncActiveChatSelection()
                }
                .onChange(of: aiChatModel.AI_typing) { _ in
                    if autoScroll {
                        withAnimation(.easeOut(duration: 0.15)) {
                            proxy.scrollTo("bottom_anchor", anchor: .bottom)
                        }
                    }
                }
                .onChange(of: aiChatModel.messages.count) { _ in
                    withAnimation(.easeOut(duration: 0.2)) {
                        proxy.scrollTo("bottom_anchor", anchor: .bottom)
                    }
                }
            }

            LLMTextInput(
                messagePlaceholder: NSLocalizedString("chat.input.placeholder", comment: ""),
                show_attachment_btn: aiChatModel.is_mmodal,
                focusedField: $focusedField,
                auto_scroll: $autoScroll,
                enableRAG: $enableRAG,
                enableWebSearch: $enableWebSearch
            )
        }
        .navigationTitle(title.isEmpty ? NSLocalizedString("chat.defaultTitle", comment: "") : title)
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
        .toolbar {
            ToolbarItemGroup(placement: .automatic) {
                Button {
                    clearChatAlert = true
                } label: {
                    Image(systemName: "trash")
                }
                .disabled(aiChatModel.messages.isEmpty || aiChatModel.predicting)

                Button {
                    syncActiveChatSelection()
                    edit_chat_dialog = true
                    toggleSettings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
            }
        }
        .onChange(of: aiChatModel.openDiagnosticsRequested) { requested in
            if requested {
                syncActiveChatSelection()
                edit_chat_dialog = true
                toggleSettings = true
            }
        }
        .onChange(of: edit_chat_dialog) { isPresented in
            if !isPresented {
                aiChatModel.openDiagnosticsRequested = false
                syncActiveChatSelection()
            }
        }
        .sheet(isPresented: $edit_chat_dialog) {
            ChatSettingsView(
                add_chat_dialog: $add_chat_dialog,
                edit_chat_dialog: $edit_chat_dialog,
                chat_name: chat_selection?["chat"] ?? aiChatModel.chat_name,
                after_chat_edit: $AfterChatEdit,
                toggleSettings: $toggleSettings
            )
            .environmentObject(aiChatModel)
        }
        .alert("chat.clear.title", isPresented: $clearChatAlert) {
            Button("chat.clear.button.cancel", role: .cancel) {}
            Button("chat.clear.button.clear", role: .destructive) {
                aiChatModel.hard_reload_chat()
                aiChatModel.messages.removeAll()
                aiChatModel.save_chat_history_and_state()
            }
        } message: {
            Text("chat.clear.message")
        }
    }
}
