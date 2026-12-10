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

    private func reloadChatStyle() {
        if let chatName = chat_selection?["chat"],
           let info = getChatInfo(chatName),
           let style = info["chat_style"] as? String {
            chat_style = style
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
                    reloadChatStyle()
                    if let lastID = aiChatModel.messages.last?.id {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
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
                    edit_chat_dialog = true
                    toggleSettings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                }
            }
        }
        .onChange(of: aiChatModel.openDiagnosticsRequested) { requested in
            if requested {
                edit_chat_dialog = true
                toggleSettings = true
            }
        }
        .onChange(of: edit_chat_dialog) { isPresented in
            if !isPresented {
                aiChatModel.openDiagnosticsRequested = false
                reloadChatStyle()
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
