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

        // Быстрая параллельная проверка стандартного mDNS-имени homeassistant.local:8123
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
    @AppStorage("ha_inference_mode") private var haInferenceModeRaw: String = InferenceBackendKind.local.rawValue

    // Гиковские параметры
    @AppStorage("ha_http_timeout") private var httpTimeout: Double = 6.0
    @AppStorage("ha_gbnf_strict") private var strictGBNFMode: Bool = true

    @StateObject private var discovery = HomeAssistantDiscovery()
    @StateObject private var microEngine = DedicatedSmartHomeEngine.shared

    @State private var devices: [SmartDevice] = []
    @State private var wifiDevices: [CustomWiFiDeviceConfig] = []
    @State private var selectedRoom: String = ""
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

    private var allRoomsTag: String {
        NSLocalizedString("ha.room.all", comment: "")
    }

    private var rooms: [String] {
        var unique = [allRoomsTag]
        let extracted = Set(devices.map { $0.room }).sorted()
        unique.append(contentsOf: extracted)
        return unique
    }

    private var filteredDevices: [SmartDevice] {
        if selectedRoom.isEmpty || selectedRoom == allRoomsTag {
            return devices
        }
        return devices.filter { $0.room == selectedRoom }
    }

    private var activeInferenceBadge: String {
        switch InferenceBackendKind(rawValue: haInferenceModeRaw) ?? .local {
        case .local: return "📱"
        case .remote: return "🖥️"
        case .auto: return "⚡"
        }
    }

    var body: some View {
        NavigationStack {
            ZStack {
                Color(.systemGroupedBackground)
                    .ignoresSafeArea()

                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        // Строка быстрой AI-команды появляется ТОЛЬКО при включённом тумблере AI
                        if haAIEnabled {
                            aiQuickCommandBar
                        }

                        // Если ничего не подключено — мягкая Zero-Config карточка автопоиска
                        if devices.isEmpty && !isSyncing {
                            zeroConfigOnboardingCard
                        } else {
                            // Фильтр комнат в стиле Apple Home
                            if rooms.count > 2 {
                                roomFilterPills
                            }

                            // Сетка плиток устройств
                            LazyVGrid(columns: gridColumns, spacing: 12) {
                                ForEach(filteredDevices) { device in
                                    SmartDeviceTile(
                                        device: device,
                                        isActive: isDeviceOn(device),
                                        onTap: { toggleDevice(device) }
                                    )
                                    .contextMenu {
                                        if device.domain == "light" {
                                            Button {
                                                setDeviceBrightness(device, percent: 100)
                                            } label: {
                                                Label(NSLocalizedString("ha.context.brightness100", comment: ""), systemImage: "sun.max.fill")
                                            }
                                            Button {
                                                setDeviceBrightness(device, percent: 50)
                                            } label: {
                                                Label(NSLocalizedString("ha.context.brightness50", comment: ""), systemImage: "sun.min")
                                            }
                                            Button {
                                                setDeviceBrightness(device, percent: 20)
                                            } label: {
                                                Label(NSLocalizedString("ha.context.brightness20", comment: ""), systemImage: "moon.fill")
                                            }
                                        }

                                        if device.id.hasPrefix("wifi:") {
                                            Button(role: .destructive) {
                                                removeWiFiDevice(fullId: device.id)
                                            } label: {
                                                Label(NSLocalizedString("ha.context.deleteDevice", comment: ""), systemImage: "trash")
                                            }
                                        }
                                    }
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
            .navigationTitle(NSLocalizedString("ha.title", comment: ""))
            .navigationBarTitleDisplayMode(.large)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button(NSLocalizedString("common.done", comment: "")) {
                        dismiss()
                    }
                    .fontWeight(.medium)
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    // Кнопка быстрого добавления прибора (+)
                    Button {
                        showAddDeviceSheet = true
                    } label: {
                        Image(systemName: "plus")
                    }
                    .accessibilityLabel(NSLocalizedString("ha.toolbar.addDevice", comment: ""))

                    // Отдельная гиковская кнопка (инженерные настройки, GBNF, JSON-тест, логи)
                    Button {
                        showGeekSettingsSheet = true
                    } label: {
                        Image(systemName: "terminal")
                    }
                    .accessibilityLabel(NSLocalizedString("ha.toolbar.engineerSettings", comment: ""))

                    // Кнопка простых настроек подключения (шестерёнка)
                    Button {
                        showQuickSetupSheet = true
                    } label: {
                        Image(systemName: "gearshape")
                    }
                    .accessibilityLabel(NSLocalizedString("ha.toolbar.connections", comment: ""))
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
                    haInferenceModeRaw: $haInferenceModeRaw,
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
                if selectedRoom.isEmpty {
                    selectedRoom = allRoomsTag
                }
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
                Text(activeInferenceBadge)
                    .font(.caption)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(Color(.tertiarySystemFill))
                    .clipShape(Capsule())

                Image(systemName: microEngine.isModelLoaded ? "bolt.fill" : "sparkles")
                    .foregroundStyle(microEngine.isModelLoaded ? .green : .orange)
                    .font(.subheadline.weight(.semibold))

                TextField(NSLocalizedString("ha.quickCommand.placeholder", comment: ""), text: $quickCommandText)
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
        quickCommandStatus = NSLocalizedString("ha.quickCommand.executing", comment: "")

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
            quickCommandStatus = NSLocalizedString("ha.quickCommand.noModel", comment: "")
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
                Text(NSLocalizedString("ha.onboarding.title", comment: ""))
                    .font(.title3.weight(.semibold))
                Text(NSLocalizedString("ha.onboarding.subtitle", comment: ""))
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
                                Text(String(format: NSLocalizedString("ha.onboarding.foundServer", comment: ""), foundURL.replacingOccurrences(of: "http://", with: "")))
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
                    Text(NSLocalizedString("ha.onboarding.scanning", comment: ""))
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 12) {
                Button {
                    showAddDeviceSheet = true
                } label: {
                    Label(NSLocalizedString("ha.onboarding.addDevice", comment: ""), systemImage: "plus")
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
                    Label(NSLocalizedString("ha.onboarding.connectHA", comment: ""), systemImage: "link")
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

    // MARK: - Горизонтальные пилюли комнат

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

    // MARK: - Логика состояния и переключения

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
            reloadStoredWiFiDevices()
        }
    }

    private func setDeviceBrightness(_ device: SmartDevice, percent: Int) {
        let cmd = SmartHomeCommand(action: "set_brightness", entity_id: device.id, value: "\(percent)", reply: "")
        Task {
            await executeCommandWithLogging(cmd)
            reloadStoredWiFiDevices()
        }
    }

    private func removeWiFiDevice(fullId: String) {
        let rawId = String(fullId.dropFirst("wifi:".count))
        wifiDevices.removeAll { $0.id == rawId }
        DirectWiFiAndShortcutsBackend().saveDevices(wifiDevices)
        Task { await refreshAllDevices() }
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
            return isActive
                ? NSLocalizedString("ha.status.onShort", comment: "")
                : NSLocalizedString("ha.status.ready", comment: "")
        }
        switch device.state.lowercased() {
        case "on": return NSLocalizedString("ha.status.on", comment: "")
        case "off": return NSLocalizedString("ha.status.off", comment: "")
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

// MARK: - Компактный Zero-UI индикатор статуса и пинга удалённого сервера

private struct RemoteServerPingRow: View {
    @State private var isChecking = false
    @State private var isReachable: Bool? = nil
    @State private var latencyMs: Int? = nil

    var body: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(statusColor)
                .frame(width: 8, height: 8)

            Text(statusText)
                .font(.caption)
                .foregroundStyle(.secondary)

            Spacer()

            if isChecking {
                ProgressView()
                    .controlSize(.mini)
            } else {
                Button("Проверить") {
                    Task { await runPing() }
                }
                .font(.caption.weight(.medium))
            }
        }
        .task { await runPing() }
    }

    private var statusColor: Color {
        guard let ok = isReachable else { return .secondary }
        return ok ? .green : .orange
    }

    private var statusText: String {
        guard let ok = isReachable else { return "Проверка домашнего сервера..." }
        if ok {
            return latencyMs.map { "Сервер доступен (\($0) мс)" } ?? "Сервер доступен"
        }
        return "Недоступен — работает на iPhone"
    }

    private func runPing() async {
        isChecking = true
        let engine = RemoteLlamaServerEngine(config: RemoteLlamaServerConfig.load())
        let result = await engine.pingHealth(timeout: 2.0)
        isReachable = result.isReachable
        latencyMs = result.latencyMs
        isChecking = false
    }
}

// MARK: - Продвинутая секция Remote llama-server в инженерной панели (terminal)

private struct GeekRemoteLlamaServerSection: View {
    @State private var config: RemoteLlamaServerConfig = .load()
    @State private var availableModels: [String] = []
    @State private var isLoadingModels = false
    @State private var isBenchmarking = false
    @State private var benchmarkStatus: String = ""

    var body: some View {
        Section("Remote llama-server (LAN / Tailscale)") {
            TextField("Base URL (http://192.168.1.100:8080)", text: $config.baseURLString)
                .font(.system(.footnote, design: .monospaced))
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .onChange(of: config.baseURLString) { _ in config.save() }

            SecureField("Bearer API Key (необязательно)", text: $config.apiKey)
                .font(.system(.footnote, design: .monospaced))
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .onChange(of: config.apiKey) { _ in config.save() }

            Toggle("Доверять локальным HTTPS / Tailscale", isOn: $config.allowInsecureLocalHTTPS)
                .onChange(of: config.allowInsecureLocalHTTPS) { _ in config.save() }

            Toggle("Автофоллбэк на локальную модель", isOn: $config.autoFallbackToLocal)
                .onChange(of: config.autoFallbackToLocal) { _ in config.save() }

            Stepper("Таймаут: \(Int(config.requestTimeout)) с", value: $config.requestTimeout, in: 2...120)
                .onChange(of: config.requestTimeout) { _ in config.save() }

            if !availableModels.isEmpty {
                Picker("Модель (service mode)", selection: $config.modelName) {
                    Text("По умолчанию на сервере").tag("")
                    ForEach(availableModels, id: \.self) { modelId in
                        Text(modelId).tag(modelId)
                    }
                }
                .onChange(of: config.modelName) { _ in config.save() }
            }

            HStack(spacing: 12) {
                Button {
                    Task { await loadModels() }
                } label: {
                    if isLoadingModels {
                        ProgressView().controlSize(.small)
                    } else {
                        Label("Список моделей", systemImage: "arrow.triangle.2.circlepath")
                    }
                }
                .buttonStyle(.borderless)

                Spacer()

                Button {
                    Task { await runBenchmark() }
                } label: {
                    if isBenchmarking {
                        ProgressView().controlSize(.small)
                    } else {
                        Label("Проверить скорость", systemImage: "speedometer")
                    }
                }
                .buttonStyle(.borderless)
            }

            if !benchmarkStatus.isEmpty {
                Text(benchmarkStatus)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func loadModels() async {
        isLoadingModels = true
        config.save()
        let engine = RemoteLlamaServerEngine(config: config)
        let list = await engine.fetchAvailableModels()
        availableModels = list
        if config.modelName.isEmpty, let first = list.first {
            config.modelName = first
            config.save()
        }
        isLoadingModels = false
    }

    private func runBenchmark() async {
        isBenchmarking = true
        benchmarkStatus = "Тестирование..."
        config.save()
        let engine = RemoteLlamaServerEngine(config: config)
        let res = await engine.runQuickBenchmark()
        if res.ok {
            benchmarkStatus = String(format: "OK | TTFT: %d мс | Скорость: %.1f tok/s", res.ttftMs, res.tokensPerSec)
        } else {
            benchmarkStatus = "Ошибка: сервер недоступен или пустой ответ."
        }
        isBenchmarking = false
    }
}

// MARK: - Простая шторка подключения (Zero-Config + тумблер AI, по шестерёнке)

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
    @Binding var haInferenceModeRaw: String

    @ObservedObject var discovery: HomeAssistantDiscovery
    let onApply: () -> Void

    @ObservedObject private var localServer = LocalBrokerServer.shared
    @State private var localServerPort: String = "8080"
    @State private var compactModels: [(fileName: String, fullPath: String, sizeMB: Int)] = []

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle(NSLocalizedString("ha.conn.ai.toggle", comment: ""), isOn: $haAIEnabled.animation())

                    if haAIEnabled {
                        Picker("Где думать ассистенту", selection: $haInferenceModeRaw) {
                            Text("📱 На iPhone").tag(InferenceBackendKind.local.rawValue)
                            Text("🖥️ Домашний сервер").tag(InferenceBackendKind.remote.rawValue)
                            Text("⚡ Авто").tag(InferenceBackendKind.auto.rawValue)
                        }
                        .pickerStyle(.segmented)

                        if haInferenceModeRaw != InferenceBackendKind.local.rawValue {
                            RemoteServerPingRow()
                        }

                        if haInferenceModeRaw != InferenceBackendKind.remote.rawValue {
                            Picker(NSLocalizedString("ha.conn.ai.modelPicker", comment: ""), selection: $haDedicatedModelPath) {
                                Text(NSLocalizedString("ha.conn.ai.modelAuto", comment: "")).tag("")
                                ForEach(compactModels, id: \.fullPath) { item in
                                    Text("\(item.fileName) (\(item.sizeMB) MB)").tag(item.fullPath)
                                }
                            }

                            Picker(NSLocalizedString("ha.conn.ai.unloadPicker", comment: ""), selection: $haAutoUnloadSec) {
                                Text(NSLocalizedString("ha.conn.ai.unload8", comment: "")).tag(8)
                                Text(NSLocalizedString("ha.conn.ai.unload30", comment: "")).tag(30)
                                Text(NSLocalizedString("ha.conn.ai.unload120", comment: "")).tag(120)
                            }
                        }
                    }
                } header: {
                    Text(NSLocalizedString("ha.conn.ai.header", comment: ""))
                } footer: {
                    Text(haAIEnabled
                         ? NSLocalizedString("ha.conn.ai.footerOn", comment: "")
                         : NSLocalizedString("ha.conn.ai.footerOff", comment: ""))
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

                        TextField(NSLocalizedString("ha.conn.server.urlPlaceholder", comment: ""), text: $haServerURL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .keyboardType(.URL)

                        HStack {
                            SecureField(NSLocalizedString("ha.conn.server.tokenPlaceholder", comment: ""), text: $haToken)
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
                    Text(NSLocalizedString("ha.conn.server.header", comment: ""))
                }

                Section {
                    Toggle(NSLocalizedString("ha.conn.protocols.wifiDirect", comment: ""), isOn: $wifiDirectEnabled)
                    Toggle(NSLocalizedString("ha.conn.protocols.homeKit", comment: ""), isOn: $homeKitEnabled)
                } header: {
                    Text(NSLocalizedString("ha.conn.protocols.header", comment: ""))
                }

                Section {
                    Toggle(NSLocalizedString("ha.conn.localServer.toggle", comment: ""), isOn: Binding(
                        get: { localServer.isRunning },
                        set: { shouldRun in
                            if shouldRun {
                                let port = UInt16(localServerPort) ?? 8080
                                localServer.start(port: port)
                            } else {
                                localServer.stop()
                            }
                        }
                    ))

                    if !localServer.isRunning {
                        HStack {
                            Text(NSLocalizedString("ha.conn.localServer.port", comment: ""))
                            Spacer()
                            TextField("8080", text: $localServerPort)
                                .keyboardType(.numberPad)
                                .multilineTextAlignment(.trailing)
                                .font(.system(.footnote, design: .monospaced))
                                .frame(width: 80)
                        }
                    } else if !localServer.serverAddress.isEmpty {
                        HStack {
                            Text(NSLocalizedString("ha.conn.localServer.address", comment: ""))
                            Spacer()
                            Text(localServer.serverAddress)
                                .font(.system(.footnote, design: .monospaced))
                                .foregroundStyle(.green)
                                .textSelection(.enabled)
                        }
                    }

                    if let err = localServer.lastError {
                        Text(err)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                } header: {
                    Text(NSLocalizedString("ha.conn.localServer.header", comment: ""))
                } footer: {
                    Text(NSLocalizedString("ha.conn.localServer.footer", comment: ""))
                }
            }
            .navigationTitle(NSLocalizedString("ha.conn.title", comment: ""))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(NSLocalizedString("common.done", comment: "")) {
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

// MARK: - Гиковская шторка (иконка terminal: GBNF, JSON-консоль, шаблоны URL, логи)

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
                Section(NSLocalizedString("ha.geek.microEngine.section", comment: "")) {
                    Toggle(NSLocalizedString("ha.geek.microEngine.toggle", comment: ""), isOn: $haAIEnabled)
                    Picker(NSLocalizedString("ha.geek.microEngine.model", comment: ""), selection: $haDedicatedModelPath) {
                        Text(NSLocalizedString("ha.geek.microEngine.modelAuto", comment: "")).tag("")
                        ForEach(compactModels, id: \.fullPath) { item in
                            Text("\(item.fileName) (\(item.sizeMB) MB)").tag(item.fullPath)
                        }
                    }
                    Picker("Idle Unload", selection: $haAutoUnloadSec) {
                        Text(NSLocalizedString("ha.geek.microEngine.unload8", comment: "")).tag(8)
                        Text(NSLocalizedString("ha.geek.microEngine.unload30", comment: "")).tag(30)
                        Text(NSLocalizedString("ha.geek.microEngine.unload120", comment: "")).tag(120)
                        Text(NSLocalizedString("ha.geek.microEngine.unloadNever", comment: "")).tag(-1)
                    }
                    HStack {
                        Text(NSLocalizedString("ha.geek.microEngine.ramStatus", comment: ""))
                        Spacer()
                        Text(microEngine.isModelLoaded
                             ? String(format: NSLocalizedString("ha.geek.microEngine.loaded", comment: ""), microEngine.activeModelFileName)
                             : NSLocalizedString("ha.geek.microEngine.unloaded", comment: ""))
                            .font(.caption.monospaced())
                            .foregroundStyle(microEngine.isModelLoaded ? .green : .secondary)
                    }
                    if microEngine.isModelLoaded {
                        Button(NSLocalizedString("ha.geek.microEngine.forceUnload", comment: ""), role: .destructive) {
                            microEngine.unloadDedicatedModel()
                        }
                    }
                }

                GeekRemoteLlamaServerSection()

                Section(NSLocalizedString("ha.geek.network.section", comment: "")) {
                    TextField("Base URL (LAN / Tailscale)", text: $haServerURL)
                        .font(.system(.footnote, design: .monospaced))
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Bearer Long-Lived Token", text: $haToken)
                        .font(.system(.footnote, design: .monospaced))
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Stepper(String(format: NSLocalizedString("ha.geek.network.timeout", comment: ""), Int(httpTimeout)), value: $httpTimeout, in: 1...30)
                }

                Section(NSLocalizedString("ha.geek.gbnf.section", comment: "")) {
                    Toggle(NSLocalizedString("ha.geek.gbnf.strict", comment: ""), isOn: $strictGBNFMode)
                    DisclosureGroup(NSLocalizedString("ha.geek.gbnf.preview", comment: ""), isExpanded: $showGBNFPreview) {
                        Text(generatedGBNFPreview)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                    }
                }

                Section(NSLocalizedString("ha.geek.debug.section", comment: "")) {
                    Picker("Entity ID", selection: $testEntityId) {
                        Text(NSLocalizedString("ha.geek.debug.selectEntity", comment: "")).tag("")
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
                    TextField(NSLocalizedString("ha.geek.debug.valuePlaceholder", comment: ""), text: $testValue)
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
                        Label(NSLocalizedString("ha.geek.debug.run", comment: ""), systemImage: "play.fill")
                    }
                    .disabled(testEntityId.isEmpty)
                }

                Section(String(format: NSLocalizedString("ha.geek.registry.section", comment: ""), wifiDevices.count)) {
                    if wifiDevices.isEmpty {
                        Text(NSLocalizedString("ha.geek.registry.empty", comment: ""))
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

                                TextField("status URL", text: Binding(
                                    get: { dev.statusURL ?? "" },
                                    set: { dev.statusURL = $0.isEmpty ? nil : $0 }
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
                        Text(NSLocalizedString("ha.geek.logs.empty", comment: ""))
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
                        Text(NSLocalizedString("ha.geek.logs.header", comment: ""))
                        Spacer()
                        if !debugLogs.isEmpty {
                            Button(NSLocalizedString("ha.geek.logs.clear", comment: "")) {
                                debugLogs.removeAll()
                            }
                            .font(.caption)
                        }
                    }
                }
            }
            .navigationTitle(NSLocalizedString("ha.geek.title", comment: ""))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(NSLocalizedString("ha.geek.apply", comment: "")) {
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
        case shelly = "shelly"
        case tasmota = "tasmota"
        case wled = "wled"
        case shortcut = "shortcut"
        var id: String { rawValue }

        var localizedTitle: String {
            switch self {
            case .shelly: return "Shelly (Wi-Fi)"
            case .tasmota: return "Tasmota (Wi-Fi)"
            case .wled: return "WLED"
            case .shortcut: return NSLocalizedString("ha.add.preset.shortcut", comment: "")
            }
        }
    }

    @State private var preset: PresetType = .shelly
    @State private var name: String = ""
    @State private var room: String = NSLocalizedString("ha.room.livingRoom", comment: "")
    @State private var ipAddress: String = "192.168.1."
    @State private var shortcutOnName: String = ""
    @State private var shortcutOffName: String = ""

    let onSave: (CustomWiFiDeviceConfig) -> Void

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField(NSLocalizedString("ha.add.namePlaceholder", comment: ""), text: $name)
                    TextField(NSLocalizedString("ha.add.roomPlaceholder", comment: ""), text: $room)
                }

                Section(NSLocalizedString("ha.add.typeSection", comment: "")) {
                    Picker(NSLocalizedString("ha.add.typePicker", comment: ""), selection: $preset) {
                        ForEach(PresetType.allCases) { item in
                            Text(item.localizedTitle).tag(item)
                        }
                    }

                    if preset == .shortcut {
                        TextField(NSLocalizedString("ha.add.shortcutOnPlaceholder", comment: ""), text: $shortcutOnName)
                        TextField(NSLocalizedString("ha.add.shortcutOffPlaceholder", comment: ""), text: $shortcutOffName)
                    } else {
                        TextField(NSLocalizedString("ha.add.ipPlaceholder", comment: ""), text: $ipAddress)
                            .keyboardType(.decimalPad)
                    }
                }
            }
            .navigationTitle(NSLocalizedString("ha.add.title", comment: ""))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(NSLocalizedString("ha.add.cancel", comment: "")) { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(NSLocalizedString("ha.add.confirm", comment: "")) {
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
                toggleURL: "http://\(cleanIP)/relay/0?turn=toggle",
                statusURL: "http://\(cleanIP)/relay/0"
            )
        case .tasmota:
            return CustomWiFiDeviceConfig(
                id: deviceId,
                name: name,
                room: room,
                domain: "switch",
                turnOnURL: "http://\(cleanIP)/cm?cmnd=Power%20On",
                turnOffURL: "http://\(cleanIP)/cm?cmnd=Power%20Off",
                toggleURL: "http://\(cleanIP)/cm?cmnd=Power%20Toggle",
                statusURL: "http://\(cleanIP)/cm?cmnd=Power"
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
