//
//  ChatSettingsTabs.swift
//  LLMFarm
//

import SwiftUI

struct ChatSettingTabs: View {
    @Binding var index: Int
    @Binding var edit_chat_dialog: Bool
    @Namespace private var tabAnimation

    private struct TabItem: Identifiable {
        let id: Int
        let icon: String
        let titleKey: LocalizedStringKey
    }

    private var items: [TabItem] {
        var list: [TabItem] = [
            TabItem(id: 0, icon: "gear", titleKey: "chatSettings.tab.basic"),
            TabItem(id: 1, icon: "text.viewfinder", titleKey: "chatSettings.tab.prompt"),
            TabItem(id: 2, icon: "square.stack.3d.forward.dottedline.fill", titleKey: "chatSettings.tab.sampling"),
            TabItem(id: 4, icon: "doc.badge.gearshape", titleKey: "chatSettings.tab.rag")
        ]
        if edit_chat_dialog {
            list.append(TabItem(id: 5, icon: "doc.on.doc.fill", titleKey: "chatSettings.tab.docs"))
        }
        list.append(TabItem(id: 3, icon: "ellipsis.circle", titleKey: "chatSettings.tab.other"))
        return list
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(items) { item in
                        let isSelected = index == item.id
                        Button {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                                index = item.id
                            }
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: item.icon)
                                    .font(.subheadline.weight(.semibold))
                                Text(item.titleKey)
                                    .font(.subheadline.weight(isSelected ? .semibold : .regular))
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 8)
                            .foregroundColor(isSelected ? .white : .primary)
                            .background {
                                if isSelected {
                                    Capsule()
                                        .fill(Color.accentColor)
                                        .matchedGeometryEffect(id: "activeChatTab", in: tabAnimation)
                                } else {
                                    Capsule()
                                        .fill(Color.secondary.opacity(0.14))
                                }
                            }
                        }
                        .buttonStyle(.plain)
                        .id(item.id)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
            }
            .onChange(of: index) { newValue in
                withAnimation(.easeInOut(duration: 0.25)) {
                    proxy.scrollTo(newValue, anchor: .center)
                }
            }
        }
    }
}
