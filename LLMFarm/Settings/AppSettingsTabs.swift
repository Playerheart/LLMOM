//
//  AppSettingsTabs.swift
//  LLMFarm
//

import SwiftUI

struct AppSettingTabs: View {
    @Binding var index: Int
    @Namespace private var tabAnimation

    private struct TabItem: Identifiable {
        let id: Int
        let icon: String
        let titleKey: LocalizedStringKey
    }

    private let items: [TabItem] = [
        TabItem(id: 0, icon: "square.stack.3d.up.fill", titleKey: "appSettings.tab.models"),
        TabItem(id: 1, icon: "square.and.arrow.down.on.square.fill", titleKey: "appSettings.tab.download"),
        TabItem(id: 2, icon: "info.circle.fill", titleKey: "appSettings.tab.info")
    ]

    var body: some View {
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
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .padding(.horizontal, 10)
                    .foregroundColor(isSelected ? .white : .primary)
                    .background {
                        if isSelected {
                            Capsule()
                                .fill(Color.accentColor)
                                .matchedGeometryEffect(id: "activeAppTab", in: tabAnimation)
                        } else {
                            Capsule()
                                .fill(Color.secondary.opacity(0.14))
                        }
                    }
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }
}
