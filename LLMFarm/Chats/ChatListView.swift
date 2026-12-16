//
//  ChatListView.swift
//  ChatUI
//

import SwiftUI

struct ChatListView: View {
    @EnvironmentObject var fineTuneModel: FineTuneModel
    @EnvironmentObject var aiChatModel: AIChatModel

    @State var searchText: String = ""
    @Binding var tabSelection: Int
    @Binding var model_name: String
    @Binding var title: String
    @Binding var add_chat_dialog: Bool
    var close_chat: () -> Void
    @Binding var edit_chat_dialog: Bool
    @Binding var chat_selection: Dictionary<String, String>?
    @Binding var after_chat_edit: () -> Void
    @State var chats_previews: [Dictionary<String, String>] = []
    @State var current_detail_view_name: String? = "Models"
    @State private var toggleSettings = false
    @State private var toggleAddChat = false
    @State private var toggleSmartHome = false
    @State private var editingChatFile: String = ""

    private var filteredChats: [Dictionary<String, String>] {
        if searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return chats_previews
        }
        return chats_previews.filter { item in
            let title = item["title"] ?? ""
            let model = item["model"] ?? ""
            return title.localizedCaseInsensitiveContains(searchText) ||
                   model.localizedCaseInsensitiveContains(searchText)
        }
    }

    private var activeOrFirstChatFile: String? {
        if let selected = chat_selection?["chat"], !selected.isEmpty {
            return selected
        }
        if !aiChatModel.chat_name.isEmpty && aiChatModel.chat_name != "Not selected" {
            return aiChatModel.chat_name
        }
        return chats_previews.first?["chat"]
    }

    func refresh_chat_list() {
        if is_first_run() {
            create_demo_chat()
        }
        let previousEditingFile = editingChatFile
        let updatedList = get_chats_list() ?? []
        self.chats_previews = updatedList

        if !previousEditingFile.isEmpty,
           !updatedList.contains(where: { $0["chat"] == previousEditingFile }),
           let currentChat = chat_selection?["chat"],
           !currentChat.isEmpty,
           currentChat != previousEditingFile {
            ChatMemoryManager.shared.renameMemory(from: previousEditingFile, to: currentChat)
        }

        if let selectedChatFile = chat_selection?["chat"],
           let updatedSelected = updatedList.first(where: { $0["chat"] == selectedChatFile }) {
            self.chat_selection = updatedSelected
            if let updatedTitle = updatedSelected["title"], !updatedTitle.isEmpty {
                self.title = updatedTitle
            }
            if let updatedModel = updatedSelected["model"], !updatedModel.isEmpty {
                self.model_name = updatedModel
            }
            aiChatModel.updateChatTarget(chatName: selectedChatFile)
        }
    }

    private func cleanupDeletedChats(_ chats: [Dictionary<String, String>]) {
        var closedActiveChat = false
        for chat in chats {
            guard let chatFile = chat["chat"], !chatFile.isEmpty else { continue }
            ChatMemoryManager.shared.deleteMemory(for: chatFile)
            if chat_selection?["chat"] == chatFile || aiChatModel.chat_name == chatFile {
                chat_selection = nil
                closedActiveChat = true
            }
        }
        if closedActiveChat {
            close_chat()
        }
    }

    func Delete(at offsets: IndexSet) {
        let chatsToDelete = offsets.map { self.filteredChats[$0] }
        cleanupDeletedChats(chatsToDelete)
        _ = deleteChats(chatsToDelete)
        refresh_chat_list()
    }

    func Delete(at elem: Dictionary<String, String>) {
        cleanupDeletedChats([elem])
        _ = deleteChats([elem])
        self.chats_previews.removeAll(where: { $0 == elem })
        refresh_chat_list()
    }

    func Duplicate(at elem: Dictionary<String, String>) {
        _ = duplicateChat(elem)
        refresh_chat_list()
    }

    private func openChatSettings(for chatFile: String) {
        editingChatFile = chatFile
        add_chat_dialog = false
        edit_chat_dialog = true
        toggleAddChat = true
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            if chats_previews.isEmpty {
                Spacer()
                VStack(spacing: 12) {
                    Button {
                        editingChatFile = ""
                        toggleAddChat = true
                        add_chat_dialog = true
                        edit_chat_dialog = false
                    } label: {
                        Image(systemName: "plus.square.dashed")
                            .foregroundColor(.secondary)
                            .font(.system(size: 40))
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.large)
                    Text("chat.list.startNew")
                        .font(.title3)
                        .multilineTextAlignment(.center)
                }
                .opacity(0.6)
                .frame(maxWidth: .infinity, alignment: .center)
                .padding(.horizontal, 24)
                Spacer()
            } else {
                List(selection: $chat_selection) {
                    ForEach(filteredChats, id: \.self) { chat_preview in
                        NavigationLink(value: chat_preview) {
                            ChatItem(
                                chatImage: chat_preview["icon"] ?? "bubble.left.and.bubble.right.fill",
                                chatTitle: chat_preview["title"] ?? "",
                                message: chat_preview["message"] ?? "",
                                time: chat_preview["time"] ?? "",
                                model: chat_preview["model"] ?? "",
                                chat: chat_preview["chat"] ?? "",
                                model_size: chat_preview["model_size"] ?? "",
                                model_name: $model_name,
                                title: $title,
                                close_chat: close_chat
                            )
                            .contextMenu {
                                if let chatFile = chat_preview["chat"] {
                                    Button {
                                        openChatSettings(for: chatFile)
                                    } label: {
                                        Label("settingsHeader.title.edit", systemImage: "slider.horizontal.3")
                                    }
                                }
                                Button {
                                    Duplicate(at: chat_preview)
                                } label: {
                                    Label("chat.list.duplicate", systemImage: "doc.on.doc")
                                }
                                Button(role: .destructive) {
                                    Delete(at: chat_preview)
                                } label: {
                                    Label("chat.list.remove", systemImage: "trash")
                                }
                            }
                        }
                    }
                    .onDelete(perform: Delete)
                }
                .frame(maxHeight: .infinity)
                .searchable(text: $searchText)
#if os(macOS)
                .listStyle(.sidebar)
#else
                .listStyle(InsetListStyle())
#endif
            }
        }
        .onAppear {
            after_chat_edit = refresh_chat_list
            refresh_chat_list()
        }
        .onChange(of: chat_selection) { newSelection in
            guard let newChat = newSelection?["chat"], !newChat.isEmpty else { return }
            if aiChatModel.chat_name != newChat {
                aiChatModel.updateChatTarget(chatName: newChat)
            }
            if let matchedModel = newSelection?["model"], !matchedModel.isEmpty {
                self.model_name = matchedModel
            }
            if let matchedTitle = newSelection?["title"], !matchedTitle.isEmpty {
                self.title = matchedTitle
            }
        }
        .onChange(of: aiChatModel.chat_name) { newChatName in
            guard !newChatName.isEmpty, newChatName != "Not selected" else { return }
            let updatedList = get_chats_list() ?? []
            self.chats_previews = updatedList
            if let matched = updatedList.first(where: { $0["chat"] == newChatName }) {
                if self.chat_selection?["chat"] != matched["chat"] {
                    self.chat_selection = matched
                }
                if let matchedModel = matched["model"], !matchedModel.isEmpty {
                    self.model_name = matchedModel
                }
                if let matchedTitle = matched["title"] {
                    self.title = matchedTitle
                }
            }
        }
        .navigationTitle("chat.list.title")
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    toggleSmartHome = true
                } label: {
                    Image(systemName: "house")
                }
                .accessibilityLabel("Умный дом")

                if let targetChat = activeOrFirstChatFile {
                    Button {
                        openChatSettings(for: targetChat)
                    } label: {
                        Image(systemName: "slider.horizontal.3")
                    }
                }

                Button {
                    editingChatFile = ""
                    add_chat_dialog = true
                    edit_chat_dialog = false
                    toggleAddChat = true
                } label: {
                    Image(systemName: "plus")
                }
            }
        }
        .sheet(isPresented: $toggleSmartHome) {
            SmartHomeDashboardView()
                .environmentObject(aiChatModel)
#if os(macOS)
                .frame(minWidth: 460, minHeight: 640)
#endif
        }
        .sheet(isPresented: $toggleSettings) {
            SettingsView(current_detail_view_name: $current_detail_view_name)
                .environmentObject(fineTuneModel)
#if os(macOS)
                .frame(minWidth: 420, minHeight: 620)
#endif
        }
        .sheet(isPresented: $toggleAddChat, onDismiss: {
            editingChatFile = ""
        }) {
            if edit_chat_dialog {
                ChatSettingsView(
                    add_chat_dialog: $toggleAddChat,
                    edit_chat_dialog: $edit_chat_dialog,
                    chat_name: editingChatFile.isEmpty ? aiChatModel.chat_name : editingChatFile,
                    after_chat_edit: $after_chat_edit,
                    toggleSettings: $toggleSettings
                )
                .environmentObject(aiChatModel)
                .environmentObject(fineTuneModel)
#if os(macOS)
                .frame(minWidth: 420, minHeight: 620)
#endif
            } else {
                ChatSettingsView(
                    add_chat_dialog: $toggleAddChat,
                    edit_chat_dialog: $edit_chat_dialog,
                    after_chat_edit: $after_chat_edit,
                    toggleSettings: $toggleSettings
                )
                .environmentObject(aiChatModel)
                .environmentObject(fineTuneModel)
#if os(macOS)
                .frame(minWidth: 420, minHeight: 620)
#endif
            }
        }
    }
}
