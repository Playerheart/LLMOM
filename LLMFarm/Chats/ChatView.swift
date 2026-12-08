//
//  ChatView.swift
//  LLMFarm
//

import SwiftUI

struct ChatView: View {
    @EnvironmentObject var aiChatModel: AIChatModel
    @Binding var chat_selection: [String: Any]?
    @Binding var after_chat_edit: () -> Void

    @State private var inputText: String = ""
    @State private var showRAGPicker: Bool = false
    @State private var showClearAlert: Bool = false
    @State private var isAutoScrollPinned: Bool = true
    @State private var lastAutoScrollTime: TimeInterval = 0

    private let bottomAnchorID = "chat_bottom_anchor"

    var body: some View {
        VStack(spacing: 0) {
            topStatusBar

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 4) {
                        ForEach(aiChatModel.messages) { message in
                            let isLastAssistant = message.id == aiChatModel.messages.last?.id && message.sender == .system
                            MessageView(
                                message: message,
                                chatStyle: aiChatModel.chat_config["chat_style"] as? String ?? "Basic",
                                onRegenerate: isLastAssistant ? {
                                    isAutoScrollPinned = true
                                    aiChatModel.regenerateLastResponse()
                                } : nil
                            )
                            .id(message.id)
                        }

                        Color.clear
                            .frame(height: 8)
                            .id(bottomAnchorID)
                    }
                    .padding(.top, 8)
                }
                .scrollDismissesKeyboard(.interactively)
                .simultaneousGesture(
                    DragGesture(minimumDistance: 8)
                        .onChanged { value in
                            if value.translation.height > 12 {
                                isAutoScrollPinned = false
                            }
                        }
                )
                .onChange(of: aiChatModel.messages.count) { _ in
                    isAutoScrollPinned = true
                    scrollToBottom(proxy: proxy, animated: true, force: true)
                }
                .onChange(of: aiChatModel.messages.last?.text) { _ in
                    guard isAutoScrollPinned else { return }
                    scrollToBottom(proxy: proxy, animated: false, force: false)
                }
            }

            Divider()

            VStack(spacing: 0) {
                if aiChatModel.ragEnabled || !aiChatModel.ragFiles.isEmpty || aiChatModel.isIndexingRAG {
                    RAGBottomBarView(
                        files: aiChatModel.ragFiles,
                        isIndexing: aiChatModel.isIndexingRAG,
                        onAddFile: {
                            showRAGPicker = true
                        },
                        onDeleteFile: { fileName in
                            aiChatModel.removeRAGFile(fileName: fileName)
                        }
                    )
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                LLMTextInput(
                    text: $inputText,
                    isGenerating: aiChatModel.AI_typing > 0,
                    ragEnabled: $aiChatModel.ragEnabled,
                    webSearchEnabled: $aiChatModel.webSearchEnabled,
                    onSend: { messageText in
                        isAutoScrollPinned = true
                        aiChatModel.send(message: messageText)
                    },
                    onStop: {
                        aiChatModel.stop_predict()
                    },
                    onAttachRAG: {
                        showRAGPicker = true
                    }
                )
            }
            .background(Color(UIColor.systemBackground))
        }
        .navigationTitle(aiChatModel.chat_name)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .navigationBarTrailing) {
                Menu {
                    Toggle(isOn: $aiChatModel.webSearchEnabled) {
                        Label(NSLocalizedString("chat.webSearch.toggle", comment: ""), systemImage: "globe")
                    }

                    Toggle(isOn: $aiChatModel.ragEnabled) {
                        Label(NSLocalizedString("chat.rag.toggle", comment: ""), systemImage: "doc.text.magnifyingglass")
                    }

                    Button {
                        showRAGPicker = true
                    } label: {
                        Label(NSLocalizedString("rag.banner.addFile", comment: ""), systemImage: "doc.badge.plus")
                    }

                    Divider()

                    Button(role: .destructive) {
                        showClearAlert = true
                    } label: {
                        Label(NSLocalizedString("chat.clear.button.clear", comment: ""), systemImage: "trash")
                    }
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
            }
        }
        .sheet(isPresented: $showRAGPicker) {
            RAGDocumentPickerView(
                allowedContentTypes: ragAllowedContentTypes,
                allowsMultipleSelection: true,
                onPickURLs: { urls in
                    showRAGPicker = false
                    for url in urls {
                        aiChatModel.addRAGFile(from: url)
                    }
                },
                onCancel: {
                    showRAGPicker = false
                }
            )
        }
        .alert(NSLocalizedString("chat.clear.title", comment: ""), isPresented: $showClearAlert) {
            Button(NSLocalizedString("chat.clear.button.cancel", comment: ""), role: .cancel) {}
            Button(NSLocalizedString("chat.clear.button.clear", comment: ""), role: .destructive) {
                aiChatModel.stop_predict()
                aiChatModel.messages.removeAll()
                aiChatModel.save_chat_history()
                ChatMemoryManager.shared.clearMemory(for: aiChatModel.chat_name)
            }
        } message: {
            Text(NSLocalizedString("chat.clear.message", comment: ""))
        }
    }

    @ViewBuilder
    private var topStatusBar: some View {
        if !aiChatModel.statusText.isEmpty {
            HStack(spacing: 8) {
                ProgressView()
                    .scaleEffect(0.75)
                Text(aiChatModel.statusText)
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                Spacer()
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background(Color(UIColor.secondarySystemBackground))
        }
    }

    private func scrollToBottom(proxy: ScrollViewProxy, animated: Bool, force: Bool) {
        let now = CACurrentMediaTime()
        if !force && (now - lastAutoScrollTime < 0.14) {
            return
        }
        lastAutoScrollTime = now

        if animated {
            withAnimation(.easeOut(duration: 0.18)) {
                proxy.scrollTo(bottomAnchorID, anchor: .bottom)
            }
        } else {
            var transaction = Transaction()
            transaction.disablesAnimations = true
            withTransaction(transaction) {
                proxy.scrollTo(bottomAnchorID, anchor: .bottom)
            }
        }
    }
}
