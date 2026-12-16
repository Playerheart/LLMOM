import SwiftUI
import Network
#if os(iOS)
import UIKit
#endif

// MARK: - Bonjour / mDNS автопоиск серверов Home Assistant в локальной сети

final class HomeAssistantDiscovery: NSObject, ObservableObject, NetServiceBrowserDelegate, NetServiceDelegate {
    @Published var discoveredURLs: [String] = []
    @Published var isSearching: Bool = false

    private let browser = NetServiceBrowser()
    private var resolvingServices: [NetService] = []

    func startScan() {
        discoveredURLs.removeAll()
        isSearching = true
        browser.delegate = self
        browser.searchForServices(ofType: "_home-assistant._tcp.", inDomain: "local.")

        Task {
            if let url = URL(string: "http://homeassistant.local:8123/api/"),
               let (_, resp) = try? await URLSession.shared.data(from: url),
               let http = resp as? HTTPURLResponse,
               (200...403).contains(http.statusCode) {
                await MainActor.run {
                    self.appendUnique("http://homeassistant.local:8123")
                }
            }
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 6.0) { [weak self] in
            self?.stopScan()
        }
    }

    func stopScan() {
        browser.stop()
        resolvingServices.removeAll()
        isSearching = false
    }

    func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
        resolvingServices.append(service)
        service.delegate = self
        service.resolve(withTimeout: 4.0)
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        if let host = sender.hostName?.trimmingCharacters(in: CharacterSet(charactersIn: ".")) {
            let port = sender.port > 0 ? sender.port : 8123
            let urlStr = "http://\(host):\(port)"
            DispatchQueue.main.async {
                self.appendUnique(urlStr)
            }
        }
    }

    private func appendUnique(_ url: String) {
        if !discoveredURLs.contains(url) {
            discoveredURLs.append(url)
        }
    }
}

// MARK: - Главный экран (Zero-UI в стиле Apple Home + кнопка гиковских настроек)

struct SmartHomeDashboardView: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject var aiChatModel: AIChatModel

    @AppStorage("ha_server_url") private var haServerURL: String = ""
    @AppStorage("ha_long_lived_token") private var haToken: String = ""
    @AppStorage("ha_enabled") private var haEnabled: Bool = false

    @AppStorage("wifi_direct_enabled") private var wifiDirectEnabled: Bool = true
    @AppStorage("homekit_enabled") private var homeKitEnabled: Bool = false

    // Интеграция с AI (по умолчанию ВЫКЛЮЧЕНА ради экономии заряда батареи)
    @AppStorage("ha_ai_enabled") private var haAIEnabled: Bool = false
    @AppStorage("ha_dedicated_model_path") private var haDedicatedModelPath: String = ""
    @AppStorage("ha_auto_unload_sec") private var haAutoUnloadSec: Int = 30

    // Гиковские параметры
    @AppStorage("ha_http_timeout") private var httpTimeout: Double = 6.0
    @AppStorage("ha_gbnf_strict") private var strictGBNFMode: Bool = true

    @StateObject private var discovery = HomeAssistantDiscovery()
    @StateObject private var microEngine = DedicatedSmartHomeEngine.shared

    @State private var devices: [SmartDevice] = []
    @State private var wifiDevices: [CustomWiFiDeviceConfig] = []
    @State private var selectedRoom: String = "Все"
    @State private var isSyncing: Bool = false
    @State private var activeDeviceIds: Set<String> = []

    @State private var quickCommandText: String = ""
    @State private var quickCommandStatus: String = ""

    @State private var showQuickSetupSheet: Bool = false
    @State private var showAddDeviceSheet: Bool = false
    @State private var showGeekSettingsSheet: Bool = false
    @State private var debugLogs: [String] = []

    private let gridColumns = [
        GridItem(.flexible(), spacing: 12),
        GridItem(.flexible(), spacing: 12)
    ]

    private var rooms: [String] {
        var unique = ["Все"]
        let extracted = Set(devices.map { $0.room }).sorted()
        unique.append(contentsOf: extracted)
        return unique
    }

    private var filteredDevices: [SmartDevice] {
        if selectedRoom == "Все" {
            return devices
        }
        return devices.filter { $0.room == selectedRoom }
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color(.systemGroupedBackground)
                    .ignoresSafeArea()

                ScrollView {
                    VStack(alignment: .leading, spacing: 18) {
                        // Компактная строка AI-команды появляется ТОЛЬКО если пользователь включил интеграцию с AI
                        if haAIEnabled {
                            aiQuickCommandBar
                        }

                        if devices.isEmpty && !isSyncing {
                            zeroConfigOnboardingCard
                        } else {
                            if rooms.count > 2 {
                                roomFilterPills
                            }

                            LazyVGrid(columns: gridColumns, spacing: 12) {
                                ForEach(filteredDevices) { device in
                                    SmartDeviceTile(
                                        device: device,
                                        isActive: isDeviceOn(device),
                                        onTap: { toggleDevice(device) }
                                    )
                                }
                            }
                            .padding(.horizontal, 16)
                        }
                    }
                    .padding(.top, 8)
                    .padding(.bottom, 28)
                }
                .refreshable {
                    await refreshAllDevices()
                }
            }
            .navigationTitle("Мой дом")
            .navigationBarTitleDisplayMode(.large)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Готово") {
                        dismiss()
                    }
                    .fontWeight(.medium)
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        showAddDeviceSheet = true
                    } label: {
                        Image(systemName: "plus")
                    }
                    .accessibilityLabel("Добавить устройство")

                    Button {
                        showGeekSettingsSheet = true
                    } label: {
                        Image(systemName: "terminal")
                    }
                    .accessibilityLabel("Инженерные настройки")

                    Button {
                        showQuickSetupSheet = true
                    } label: {
                        Image(systemName: "gearshape")
                    }
                    .accessibilityLabel("Подключения")
                }
            }
            .sheet(isPresented: $showQuickSetupSheet) {
                ZeroUIConnectionSheet(
                    haServerURL: $haServerURL,
                    haToken: $haToken,
                    haEnabled: $haEnabled,
                    wifiDirectEnabled: $wifiDirectEnabled,
                    homeKitEnabled: $homeKitEnabled,
                    haAIEnabled: $haAIEnabled,
                    haDedicatedModelPath: $haDedicatedModelPath,
                    haAutoUnloadSec: $haAutoUnloadSec,
                    discovery: discovery,
                    onApply: {
                        if !haAIEnabled {
                            microEngine.unloadDedicatedModel()
                        }
                        Task { await refreshAllDevices() }
                    }
                )
            }
            .sheet(isPresented: $showAddDeviceSheet) {
                ZeroUIAddDeviceSheet { newConfig in
                    let backend = DirectWiFiAndShortcutsBackend()
                    backend.addOrUpdateDevice(newConfig)
                    reloadStoredWiFiDevices()
                    Task { await refreshAllDevices() }
                }
            }
            .sheet(isPresented: $showGeekSettingsSheet) {
                GeekSmartHomeSettingsSheet(
                    haServerURL: $haServerURL,
                    haToken: $haToken,
                    haEnabled: $haEnabled,
                    wifiDirectEnabled: $wifiDirectEnabled,
                    homeKitEnabled: $homeKitEnabled,
                    haAIEnabled: $haAIEnabled,
                    haDedicatedModelPath: $haDedicatedModelPath,
                    haAutoUnloadSec: $haAutoUnloadSec,
                    httpTimeout: $httpTimeout,
                    strictGBNFMode: $strictGBNFMode,
                    devices: devices,
                    wifiDevices: $wifiDevices,
                    debugLogs: $debugLogs,
                    onReload: {
                        if !haAIEnabled {
                            microEngine.unloadDedicatedModel()
                        }
                        DirectWiFiAndShortcutsBackend().saveDevices(wifiDevices)
                        Task { await refreshAllDevices() }
                    },
                    onExecuteRawCommand: { cmd in
                        await executeCommandWithLogging(cmd)
                    }
                )
            }
            .onAppear {
                reloadStoredWiFiDevices()
                if devices.isEmpty {
                    discovery.startScan()
                }
                Task { await refreshAllDevices() }
            }
        }
    }

    // MARK: - Быстрая строка AI-управления (видна только при включённом AI)

    private var aiQuickCommandBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: microEngine.isModelLoaded ? "bolt.fill" : "sparkles")
                    .foregroundStyle(microEngine.isModelLoaded ? .green : .orange)
                    .font(.subheadline.weight(.semibold))

                TextField("Команда дому (напр. «включи свет»)", text: $quickCommandText)
                    .font(.subheadline)
                    .submitLabel(.send)
                    .onSubmit {
                        runQuickAICommand()
                    }

                if microEngine.isProcessing {
                    ProgressView()
                        .controlSize(.small)
                } else if !quickCommandText.trimmingCharacters(in: .whitespaces).isEmpty {
                    Button {
                        runQuickAICommand()
                    } label: {
                        Image(systemName: "arrow.up.circle.fill")
                            .font(.title3)
                            .foregroundStyle(Color.accentColor)
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(Color(.secondarySystemGroupedBackground))
            .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))

            if !quickCommandStatus.isEmpty {
                Text(quickCommandStatus)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 6)
            }
        }
        .padding(.horizontal, 16)
    }

    private func runQuickAICommand() {
        let query = quickCommandText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return }
        quickCommandText = ""
        quickCommandStatus = "Выполняю..."

        let resolvedModelPath = resolveEffectiveHAModelPath()
        let backend = buildActiveBackend()
        let sig = "\(haEnabled)|\(haServerURL)|\(wifiDevices.count)|\(homeKitEnabled)"

        if !resolvedModelPath.isEmpty {
            Task {
                let result = await microEngine.executeVoiceOrTextCommand(
                    query,
                    modelPath: resolvedModelPath,
                    backend: backend,
                    backendSignature: sig,
                    autoUnloadSeconds: haAutoUnloadSec
                )
                await MainActor.run {
                    quickCommandStatus = result.command.reply
                }
                if result.executed {
                    await refreshAllDevices()
                }
            }
        } else if let chatAI = aiChatModel.chat, chatAI.model != nil {
            let agent = HomeAssistantAgent(aiEngine: chatAI, backend: backend)
            agent.handleUserRequest(query) { cmd, ok in
                quickCommandStatus = cmd.reply
                if ok {
                    Task { await refreshAllDevices() }
                }
            }
        } else {
            quickCommandStatus = "Выберите лёгкую модель в настройках дома или загрузите модель в чате."
        }
    }

    private func resolveEffectiveHAModelPath() -> String {
        if !haDedicatedModelPath.isEmpty, FileManager.default.fileExists(atPath: haDedicatedModelPath) {
            return haDedicatedModelPath
        }
        return DedicatedSmartHomeEngine.availableCompactModels().first?.fullPath ?? ""
    }

    // MARK: - Zero-Config карточка при первом открытии

    private var zeroConfigOnboardingCard: some View {
        VStack(spacing: 18) {
            Image(systemName: "house.and.flag.fill")
                .font(.system(size: 44))
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(.orange)
                .padding(.top, 8)

            VStack(spacing: 6) {
                Text("Умный дом готов к работе")
                    .font(.title3.weight(.semibold))
                Text("Управляйте плитками без расхода батареи или включите AI-ассистента в настройках.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }

            if !discovery.discoveredURLs.isEmpty {
                VStack(spacing: 8) {
                    ForEach(discovery.discoveredURLs, id: \.self) { foundURL in
                        Button {
                            haServerURL = foundURL
                            haEnabled = true
                            showQuickSetupSheet = true
                        } label: {
                            HStack {
                                Image(systemName: "sparkle.magnifyingglass")
                                Text("Найден дом: \(foundURL.replacingOccurrences(of: "http://", with: ""))")
                                    .fontWeight(.medium)
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                            }
                            .padding(14)
                            .background(Color.accentColor.opacity(0.12))
                            .foregroundStyle(Color.accentColor)
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        }
                    }
                }
            } else if discovery.isSearching {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("Поиск устройств в локальной сети...")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 12) {
                Button {
                    showAddDeviceSheet = true
                } label: {
                    Label("Добавить прибор", systemImage: "plus")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(Color.accentColor)
                        .foregroundStyle(.white)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                }

                Button {
                    showQuickSetupSheet = true
                } label: {
                    Label("Настройки", systemImage: "slider.horizontal.3")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(Color(.tertiarySystemFill))
                        .foregroundStyle(.primary)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                }
            }
        }
        .padding(20)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .padding(.horizontal, 16)
    }

    private var roomFilterPills: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(rooms, id: \.self) { room in
                    let isSelected = (selectedRoom == room)
                    Button {
                        withAnimation(.spring(response: 0.3, dampingFraction: 0.8)) {
                            selectedRoom = room
                        }
                    } label: {
                        Text(room)
                            .font(.subheadline.weight(isSelected ? .semibold : .regular))
                            .padding(.horizontal, 14)
                            .padding(.vertical, 7)
                            .background(isSelected ? Color.primary : Color(.secondarySystemGroupedBackground))
                            .foregroundStyle(isSelected ? Color(.systemBackground) : Color.primary)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 16)
        }
    }

    private func isDeviceOn(_ device: SmartDevice) -> Bool {
        if activeDeviceIds.contains(device.id) { return true }
        let s = device.state.lowercased()
        return s == "on" || s == "open" || s == "heating" || s == "cooling"
    }

    private func toggleDevice(_ device: SmartDevice) {
        #if os(iOS)
        let generator = UIImpactFeedbackGenerator(style: .medium)
        generator.impactOccurred()
        #endif

        let currentlyOn = isDeviceOn(device)
        withAnimation(.spring(response: 0.25, dampingFraction: 0.75)) {
            if currentlyOn {
                activeDeviceIds.remove(device.id)
            } else {
                activeDeviceIds.insert(device.id)
            }
        }

        let action = currentlyOn ? "turn_off" : "turn_on"
        let cmd = SmartHomeCommand(action: action, entity_id: device.id, value: "none", reply: "")
        Task {
            await executeCommandWithLogging(cmd)
        }
    }

    private func executeCommandWithLogging(_ cmd: SmartHomeCommand) async {
        let composite = buildActiveBackend()
        let ts = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .medium)
        await MainActor.run {
            debugLogs.insert("[\(ts)] → \(cmd.action) | \(cmd.entity_id) (val=\(cmd.value))", at: 0)
        }
        do {
            let ok = try await composite.execute(command: cmd)
            await MainActor.run {
                debugLogs.insert("[\(ts)] ← \(ok ? "OK (200)" : "FAILED")", at: 0)
            }
            if ok {
                await refreshAllDevices()
            }
        } catch {
            await MainActor.run {
                debugLogs.insert("[\(ts)] ✕ ERROR: \(error.localizedDescription)", at: 0)
            }
        }
    }

    private func reloadStoredWiFiDevices() {
        if let data = UserDefaults.standard.data(forKey: "com.llmfarm.custom_wifi_devices_v1"),
           let decoded = try? JSONDecoder().decode([CustomWiFiDeviceConfig].self, from: data) {
            self.wifiDevices = decoded
        }
    }

    private func buildActiveBackend() -> CompositeSmartHomeBackend {
        var list: [SmartHomeBackend] = []
        if wifiDirectEnabled {
            list.append(DirectWiFiAndShortcutsBackend(initialDevices: wifiDevices))
        }
        if haEnabled,
           let url = URL(string: haServerURL.trimmingCharacters(in: .whitespacesAndNewlines)),
           !haToken.isEmpty {
            list.append(HomeAssistantRESTBackend(baseURL: url, longLivedToken: haToken, timeout: httpTimeout))
        }
        if homeKitEnabled {
            list.append(AppleHomeKitBackend())
        }
        return CompositeSmartHomeBackend(backends: list)
    }

    private func refreshAllDevices() async {
        isSyncing = true
        let composite = buildActiveBackend()
        if let fetched = try? await composite.fetchDevices() {
            await MainActor.run {
                self.devices = fetched
                self.activeDeviceIds = Set(fetched.filter {
                    let s = $0.state.lowercased()
                    return s == "on" || s == "open"
                }.map { $0.id })
                self.isSyncing = false
            }
        } else {
            await MainActor.run {
                self.isSyncing = false
            }
        }
    }
}

// MARK: - Плитка устройства в стиле Apple Home

private struct SmartDeviceTile: View {
    let device: SmartDevice
    let isActive: Bool
    let onTap: () -> Void

    private var accentColor: Color {
        switch device.domain {
        case "light": return .orange
        case "climate": return .cyan
        case "cover": return .indigo
        case "fan": return .mint
        default: return .yellow
        }
    }

    private var iconName: String {
        switch device.domain {
        case "light": return isActive ? "lightbulb.fill" : "lightbulb"
        case "switch": return isActive ? "powerplug.fill" : "powerplug"
        case "climate": return "thermometer.medium"
        case "cover": return isActive ? "blinds.vertical.open" : "blinds.vertical.closed"
        case "fan": return "fan.fill"
        default: return "sparkles"
        }
    }

    private var statusText: String {
        if device.state == "ready" {
            return isActive ? "Вкл." : "Готово"
        }
        switch device.state.lowercased() {
        case "on": return "Включено"
        case "off": return "Выключено"
        default: return device.state
        }
    }

    var body: some View {
        Button(action: onTap) {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    ZStack {
                        Circle()
                            .fill(isActive ? accentColor : Color(.tertiarySystemFill))
                            .frame(width: 38, height: 38)
                        Image(systemName: iconName)
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(isActive ? .white : .secondary)
                    }
                    Spacer()
                }

                VStack(alignment: .leading, spacing: 2) {
                    Text(device.room)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    Text(device.name)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    Text(statusText)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(isActive ? accentColor : .secondary)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(isActive ? Color(.systemBackground) : Color(.secondarySystemGroupedBackground))
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .shadow(color: isActive ? Color.black.opacity(0.06) : .clear, radius: 8, x: 0, y: 3)
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Простая шторка подключения (Zero-Config + тумблер AI)

private struct ZeroUIConnectionSheet: View {
    @Environment(\.dismiss) private var dismiss

    @Binding var haServerURL: String
    @Binding var haToken: String
    @Binding var haEnabled: Bool
    @Binding var wifiDirectEnabled: Bool
    @Binding var homeKitEnabled: Bool
    @Binding var haAIEnabled: Bool
    @Binding var haDedicatedModelPath: String
    @Binding var haAutoUnloadSec: Int

    @ObservedObject var discovery: HomeAssistantDiscovery
    let onApply: () -> Void

    @State private var compactModels: [(fileName: String, fullPath: String, sizeMB: Int)] = []

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle("Интеграция с AI-ассистентом", isOn: $haAIEnabled.animation())

                    if haAIEnabled {
                        Picker("Лёгкая модель для дома", selection: $haDedicatedModelPath) {
                            Text("Авто (самая компактная)").tag("")
                            ForEach(compactModels, id: \.fullPath) { item in
                                Text("\(item.fileName) (\(item.sizeMB) МБ)").tag(item.fullPath)
                            }
                        }

                        Picker("Выгружать модель из памяти", selection: $haAutoUnloadSec) {
                            Text("Сразу после команды").tag(0)
                            Text("Через 30 секунд").tag(30)
                            Text("Через 2 минуты").tag(120)
                        }
                    }
                } header: {
                    Text("Голосовое и текстовое управление")
                } footer: {
                    Text(haAIEnabled
                         ? "Компактная модель загружается только на момент команды и автоматически выгружается для экономии батареи."
                         : "Выключено: нейросеть не загружается, управление работает только через плитки с нулевым расходом GPU.")
                }

                Section {
                    Toggle("Home Assistant", isOn: $haEnabled.animation())
                    if haEnabled {
                        if !discovery.discoveredURLs.isEmpty {
                            ForEach(discovery.discoveredURLs, id: \.self) { url in
                                Button {
                                    haServerURL = url
                                } label: {
                                    HStack {
                                        Text(url)
                                            .foregroundStyle(.primary)
                                        Spacer()
                                        if haServerURL == url {
                                            Image(systemName: "checkmark")
                                                .foregroundStyle(Color.accentColor)
                                        }
                                    }
                                }
                            }
                        }

                        TextField("Адрес сервера (http://...)", text: $haServerURL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .keyboardType(.URL)

                        HStack {
                            SecureField("Токен доступа", text: $haToken)
                            #if os(iOS)
                            Button {
                                if let clip = UIPasteboard.general.string {
                                    haToken = clip.trimmingCharacters(in: .whitespacesAndNewlines)
                                }
                            } label: {
                                Image(systemName: "doc.on.clipboard")
                            }
                            .buttonStyle(.borderless)
                            #endif
                        }
                    }
                } header: {
                    Text("Домашний сервер")
                }

                Section {
                    Toggle("Прямой Wi-Fi и Команды", isOn: $wifiDirectEnabled)
                    Toggle("Apple HomeKit", isOn: $homeKitEnabled)
                } header: {
                    Text("Локальные протоколы")
                }
            }
            .navigationTitle("Настройки дома")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") {
                        onApply()
                        dismiss()
                    }
                }
            }
            .onAppear {
                compactModels = DedicatedSmartHomeEngine.availableCompactModels()
                if discovery.discoveredURLs.isEmpty {
                    discovery.startScan()
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

// MARK: - Гиковская шторка (иконка terminal: GBNF, JSON-консоль, микро-модель, логи)

private struct GeekSmartHomeSettingsSheet: View {
    @Environment(\.dismiss) private var dismiss

    @Binding var haServerURL: String
    @Binding var haToken: String
    @Binding var haEnabled: Bool
    @Binding var wifiDirectEnabled: Bool
    @Binding var homeKitEnabled: Bool
    @Binding var haAIEnabled: Bool
    @Binding var haDedicatedModelPath: String
    @Binding var haAutoUnloadSec: Int
    @Binding var httpTimeout: Double
    @Binding var strictGBNFMode: Bool

    let devices: [SmartDevice]
    @Binding var wifiDevices: [CustomWiFiDeviceConfig]
    @Binding var debugLogs: [String]

    let onReload: () -> Void
    let onExecuteRawCommand: (SmartHomeCommand) async -> Void

    @ObservedObject private var microEngine = DedicatedSmartHomeEngine.shared
    @State private var compactModels: [(fileName: String, fullPath: String, sizeMB: Int)] = []
    @State private var testEntityId: String = ""
    @State private var testAction: String = "toggle"
    @State private var testValue: String = "none"
    @State private var showGBNFPreview: Bool = false

    private var generatedGBNFPreview: String {
        let ids = (["\"\\\"none\\\"\""] + devices.map { "\"\\\"" + $0.id + "\\\"\"" }).joined(separator: " | ")
        return """
        root   ::= "{" ws "\\"action\\":" ws action "," ws "\\"entity_id\\":" ws entity "," ws "\\"value\\":" ws string "," ws "\\"reply\\":" ws string ws "}"
        action ::= "\\"turn_on\\"" | "\\"turn_off\\"" | "\\"toggle\\"" | "\\"set_brightness\\"" | "\\"set_temperature\\"" | "\\"chat_only\\""
        entity ::= \(ids)
        """
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("AI Микро-движок HA (Изолированный)") {
                    Toggle("Включить AI для умного дома", isOn: $haAIEnabled)
                    Picker("GGUF Модель", selection: $haDedicatedModelPath) {
                        Text("Авто (минимальный размер)").tag("")
                        ForEach(compactModels, id: \.fullPath) { item in
                            Text("\(item.fileName) (\(item.sizeMB) MB)").tag(item.fullPath)
                        }
                    }
                    Picker("Idle Unload", selection: $haAutoUnloadSec) {
                        Text("0 сек (сразу)").tag(0)
                        Text("30 сек").tag(30)
                        Text("120 сек").tag(120)
                        Text("Никогда (-1)").tag(-1)
                    }
                    HStack {
                        Text("Статус RAM/Metal:")
                        Spacer()
                        Text(microEngine.isModelLoaded ? "Загружена (\(microEngine.activeModelFileName))" : "Выгружена (0 MB)")
                            .font(.caption.monospaced())
                            .foregroundStyle(microEngine.isModelLoaded ? .green : .secondary)
                    }
                    if microEngine.isModelLoaded {
                        Button("Принудительно выгрузить из памяти", role: .destructive) {
                            microEngine.unloadDedicatedModel()
                        }
                    }
                }

                Section("Сеть и API Endpoint") {
                    TextField("Base URL (LAN / Tailscale)", text: $haServerURL)
                        .font(.system(.footnote, design: .monospaced))
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Bearer Long-Lived Token", text: $haToken)
                        .font(.system(.footnote, design: .monospaced))
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Stepper("HTTP Timeout: \(Int(httpTimeout)) сек.", value: $httpTimeout, in: 1...30)
                }

                Section("LLM Tool Calling & GBNF Grammar") {
                    Toggle("Строгая GBNF-грамматика сэмплера", isOn: $strictGBNFMode)
                    DisclosureGroup("Предпросмотр активной GBNF-схемы", isExpanded: $showGBNFPreview) {
                        Text(generatedGBNFPreview)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }

                Section("Ручной вызов JSON-команды (Debug)") {
                    Picker("Entity ID", selection: $testEntityId) {
                        Text("Выберите entity_id").tag("")
                        ForEach(devices) { dev in
                            Text("\(dev.id) (\(dev.name))").tag(dev.id)
                        }
                    }
                    Picker("Action", selection: $testAction) {
                        Text("turn_on").tag("turn_on")
                        Text("turn_off").tag("turn_off")
                        Text("toggle").tag("toggle")
                        Text("set_brightness").tag("set_brightness")
                        Text("set_temperature").tag("set_temperature")
                    }
                    TextField("Value (напр. 50 или 22.5)", text: $testValue)
                        .font(.system(.footnote, design: .monospaced))

                    Button {
                        let cmd = SmartHomeCommand(
                            action: testAction,
                            entity_id: testEntityId,
                            value: testValue.isEmpty ? "none" : testValue,
                            reply: "debug"
                        )
                        Task { await onExecuteRawCommand(cmd) }
                    } label: {
                        Label("Выполнить POST / HTTP запрос", systemImage: "play.fill")
                    }
                    .disabled(testEntityId.isEmpty)
                }

                Section("Реестр кастомных Wi-Fi / URL шаблонов (\(wifiDevices.count))") {
                    if wifiDevices.isEmpty {
                        Text("Нет кастомных устройств")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach($wifiDevices) { $dev in
                            VStack(alignment: .leading, spacing: 6) {
                                Text("\(dev.name) [wifi:\(dev.id)]")
                                    .font(.system(.caption, design: .monospaced).weight(.bold))
                                TextField("turn_on URL", text: Binding(
                                    get: { dev.turnOnURL ?? "" },
                                    set: { dev.turnOnURL = $0.isEmpty ? nil : $0 }
                                ))
                                .font(.system(size: 11, design: .monospaced))
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()

                                TextField("turn_off URL", text: Binding(
                                    get: { dev.turnOffURL ?? "" },
                                    set: { dev.turnOffURL = $0.isEmpty ? nil : $0 }
                                ))
                                .font(.system(size: 11, design: .monospaced))
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()

                                TextField("brightness URL ({value})", text: Binding(
                                    get: { dev.brightnessURLTemplate ?? "" },
                                    set: { dev.brightnessURLTemplate = $0.isEmpty ? nil : $0 }
                                ))
                                .font(.system(size: 11, design: .monospaced))
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                            }
                            .padding(.vertical, 4)
                        }
                        .onDelete { offsets in
                            wifiDevices.remove(atOffsets: offsets)
                        }
                    }
                }

                Section {
                    if debugLogs.isEmpty {
                        Text("Лог пуст. Отправьте любую команду устройству.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(debugLogs.prefix(20), id: \.self) { entry in
                            Text(entry)
                                .font(.system(size: 11, design: .monospaced))
                                .textSelection(.enabled)
                        }
                    }
                } header: {
                    HStack {
                        Text("Лог запросов API")
                        Spacer()
                        if !debugLogs.isEmpty {
                            Button("Очистить") {
                                debugLogs.removeAll()
                            }
                            .font(.caption)
                        }
                    }
                }
            }
            .navigationTitle("Инженерный режим")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Применить") {
                        onReload()
                        dismiss()
                    }
                }
            }
            .onAppear {
                compactModels = DedicatedSmartHomeEngine.availableCompactModels()
                if testEntityId.isEmpty, let first = devices.first {
                    testEntityId = first.id
                }
            }
        }
    }
}

// MARK: - Добавление прибора в 2 клика (Zero-UI пресеты)

private struct ZeroUIAddDeviceSheet: View {
    @Environment(\.dismiss) private var dismiss

    enum PresetType: String, CaseIterable, Identifiable {
        case shelly = "Shelly (Wi-Fi)"
        case tasmota = "Tasmota (Wi-Fi)"
        case wled = "WLED Лента"
        case shortcut = "Быстрая команда"
        var id: String { rawValue }
    }

    @State private var preset: PresetType = .shelly
    @State private var name: String = ""
    @State private var room: String = "Зал"
    @State private var ipAddress: String = "192.168.1."
    @State private var shortcutOnName: String = ""
    @State private var shortcutOffName: String = ""

    let onSave: (CustomWiFiDeviceConfig) -> Void

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Название (например, Торшер)", text: $name)
                    TextField("Комната (например, Спальня)", text: $room)
                }

                Section("Тип устройства") {
                    Picker("Тип", selection: $preset) {
                        ForEach(PresetType.allCases) { item in
                            Text(item.rawValue).tag(item)
                        }
                    }

                    if preset == .shortcut {
                        TextField("Команда «Включить» из приложения Команды", text: $shortcutOnName)
                        TextField("Команда «Выключить» (необязательно)", text: $shortcutOffName)
                    } else {
                        TextField("IP-адрес устройства (192.168.1.45)", text: $ipAddress)
                            .keyboardType(.decimalPad)
                    }
                }
            }
            .navigationTitle("Новый прибор")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Отмена") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Добавить") {
                        onSave(buildDeviceConfig())
                        dismiss()
                    }
                    .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
        .presentationDetents([.medium])
    }

    private func buildDeviceConfig() -> CustomWiFiDeviceConfig {
        let cleanIP = ipAddress.trimmingCharacters(in: .whitespacesAndNewlines)
        let slug = name.lowercased()
            .replacingOccurrences(of: " ", with: "_")
            .filter { $0.isLetter || $0.isNumber || $0 == "_" }
        let deviceId = slug.isEmpty ? UUID().uuidString : "\(slug)_\(Int.random(in: 10...99))"

        switch preset {
        case .shelly:
            return CustomWiFiDeviceConfig(
                id: deviceId,
                name: name,
                room: room,
                domain: "switch",
                turnOnURL: "http://\(cleanIP)/relay/0?turn=on",
                turnOffURL: "http://\(cleanIP)/relay/0?turn=off",
                toggleURL: "http://\(cleanIP)/relay/0?turn=toggle"
            )
        case .tasmota:
            return CustomWiFiDeviceConfig(
                id: deviceId,
                name: name,
                room: room,
                domain: "switch",
                turnOnURL: "http://\(cleanIP)/cm?cmnd=Power%20On",
                turnOffURL: "http://\(cleanIP)/cm?cmnd=Power%20Off",
                toggleURL: "http://\(cleanIP)/cm?cmnd=Power%20Toggle"
            )
        case .wled:
            return CustomWiFiDeviceConfig(
                id: deviceId,
                name: name,
                room: room,
                domain: "light",
                turnOnURL: "http://\(cleanIP)/win&T=1",
                turnOffURL: "http://\(cleanIP)/win&T=0",
                toggleURL: "http://\(cleanIP)/win&T=2",
                brightnessURLTemplate: "http://\(cleanIP)/win&A={value}"
            )
        case .shortcut:
            return CustomWiFiDeviceConfig(
                id: deviceId,
                name: name,
                room: room,
                domain: "switch",
                shortcutOnName: shortcutOnName,
                shortcutOffName: shortcutOffName.isEmpty ? nil : shortcutOffName
            )
        }
    }
}
