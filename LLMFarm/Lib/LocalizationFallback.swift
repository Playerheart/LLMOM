//
//  LLMFarm/Lib/LocalizationFallback.swift
//  LLMFarm
//

import Foundation
import SwiftUI
import ObjectiveC
import llmfarm_core

final class LocalizationBundle: Bundle, @unchecked Sendable {

    private static var isActivated = false

    static func activate() {
        guard !isActivated else { return }
        isActivated = true
        object_setClass(Bundle.main, LocalizationBundle.self)
    }

    private func resolveTranslation(forKey key: String) -> String? {
        let isRussian = Locale.preferredLanguages.first?.lowercased().hasPrefix("ru") ?? true
        let table = isRussian ? Self.ruTable : Self.enTable
        if let translated = table[key] {
            return translated
        }
        if let enFallback = Self.enTable[key] {
            return enFallback
        }
        return nil
    }

    override func localizedString(forKey key: String, value: String?, table tableName: String?) -> String {
        let result = super.localizedString(forKey: key, value: value, table: tableName)
        if result != key && !result.isEmpty {
            return result
        }
        return resolveTranslation(forKey: key) ?? result
    }

    private static let ruTable: [String: String] = [
        "common.done": "Готово",
        "download.status.unknown": "Неизвестный статус",
        "download.qwen3.title": "Qwen3 — поддержка модели",
        "download.qwen3.message": "Для корректной работы рекомендуется 4 ГБ и более свободной памяти.\n\nПродолжить загрузку?",
        "download.qwen3.button.no": "Нет",
        "download.qwen3.button.continue": "Да, продолжить",
        "download.exit.title": "Не сворачивайте приложение",
        "download.exit.message": "Пока модель загружается, не закрывайте и не сворачивайте приложение, иначе загрузка начнётся заново.",
        "download.exit.button.cancel": "Отмена",
        "download.exit.button.start": "Начать загрузку",
        "download.error.title": "Ошибка загрузки",
        "download.error.button.ok": "ОК",
        "download.error.invalidURL": "Некорректная ссылка: %@",
        "download.error.corrupted": "Файл повреждён (размер %lld Б). Ответ сервера: %@",
        "chat.defaultTitle": "Новый чат",
        "chat.input.placeholder": "Введите сообщение...",
        "chat.input.defaultPlaceholder": "Сообщение",
        "chat.status.loadingModel": "Загрузка модели в память…",
        "chat.status.ragIndexLoading": "Загрузка индекса документов…",
        "chat.status.ragSearch": "Поиск по документам…",
        "chat.status.webSearch": "Поиск в интернете…",
        "chat.status.thinking": "Анализ запроса…",
        "chat.status.generating": "Генерация…",
        "chat.clear.title": "Очистить историю?",
        "chat.clear.button.cancel": "Отмена",
        "chat.clear.button.clear": "Очистить",
        "chat.clear.message": "Вся история сообщений в этом чате будет удалена.",
        "chat.rag.toggle": "Поиск по документам (RAG)",
        "chat.webSearch.toggle": "Поиск в сети (Web)",
        "chat.webSearch.active": "Поиск в интернете включён",
        "chat.attach.image": "Прикрепить фото",
        "rag.banner.indexing": "Индексация файла…",
        "rag.banner.noFiles": "Нет прикреплённых файлов для RAG",
        "rag.banner.filesCount": "Файлов (%d): %@",
        "rag.banner.activeFilesCount": "Активно (%d/%d): %@",
        "rag.banner.limitStatus": "Загружено %d из %d файлов",
        "rag.banner.addFile": "Добавить файл",
        "rag.banner.maxFilesReached": "Макс. 2 файла",
        "rag.banner.deleteFile": "Удалить",
        "rag.banner.confirmYes": "Да",
        "rag.banner.confirmNo": "Нет",
        "rag.banner.collapse": "Свернуть",
        "rag.banner.secondSlotHint": "Слот 2: можно добавить второй файл для сравнения",
        "rag.info.title": "Возможности анализа документов (RAG)",
        "rag.info.description": "В чат можно добавить до 2 файлов. Если выбран 1 файл — выполняется глубокий анализ его разделов и таблиц. Если выбраны 2 файла — автоматически включается пословное сравнение редакций (до и после).",
        "rag.info.currentDocs": "Загружено документов:",
        "rag.info.availableRam": "Свободная ОЗУ устройства:",
        "rag.info.ramOptimal": "Оперативной памяти достаточно для точного анализа и сравнения договоров объёмом до 30–50 страниц.",
        "rag.info.ramLow": "Мало свободной ОЗУ: рекомендуется работать с 1 документом до 10–15 страниц и контекстом 4096 токенов.",
        "rag.info.docsLarge": "Большой объём текста: для максимальной точности используйте поиск по конкретным пунктам и цифрам.",
        "voice.error.permissionDenied": "Нет разрешения на распознавание речи. Включите его в Настройках iOS.",
        "voice.error.micDenied": "Нет доступа к микрофону. Разрешите доступ в Настройках iOS.",
        "voice.error.unavailable": "Распознавание речи временно недоступно на этом устройстве.",
        "message.voice.speak": "Озвучить",
        "message.voice.stop": "Стоп",
        "voice.section.title": "Озвучивание ответов (TTS)",
        "voice.preset.label": "Голос озвучивания:",
        "voice.speed.label": "Скорость речи:",
        "voice.preset.auto": "Авто (лучший в iOS)",
        "voice.preset.alice": "Алиса (мягкий женский)",
        "voice.preset.siriFemale": "Сири / Катя (женский)",
        "voice.preset.milena": "Милена (классический)",
        "voice.preset.male": "Дмитрий (мужской)",
        "voice.autoStream.toggle": "Озвучивать сразу во время ответа",
        "voice.autoStream.desc": "Автоматически зачитывает предложения вслух по мере генерации ответа, не дожидаясь окончания всего текста.",
        "chat.list.title": "Чаты",
        "chat.list.duplicate": "Дублировать чат",
        "chat.list.remove": "Удалить чат",
        "chat.list.startNew": "Новый чат",
        "chat.list.settings": "Настройки",
        "chat.list.modelsAndDownloads": "Модели и загрузки",
        "chatSettings.section.basic": "Основные",
        "chatSettings.section.model": "Модель",
        "chatSettings.section.prediction": "Параметры генерации",
        "chatSettings.section.sampling": "Сэмплирование",
        "chatSettings.section.other": "Дополнительно",
        "chatSettings.section.appManage": "Управление приложением",
        "chatSettings.autoSummary.title": "Автоматическая конфигурация",
        "chatSettings.autoSummary.preset": "Профиль модели:",
        "chatSettings.autoSummary.precision": "Точность ответа:",
        "chatSettings.autoSummary.mtp": "Ускорение MTP (draft-mtp):",
        "chatSettings.autoSummary.mtpActive": "Активен",
        "chatSettings.autoSummary.mtpInactive": "Неактивен",
        "chatSettings.advanced.open": "Продвинутые настройки",
        "chatSettings.advanced.back": "Назад к основным",
        "chatSettings.advanced.backShort": "Назад",
        "chatSettings.thinking.section": "Режим рассуждений",
        "chatSettings.thinking.toggle": "Глубокое мышление (<think>)",
        "chatSettings.thinking.desc": "Включает внутренний пошаговый анализ перед ответом у моделей Qwen 3, Qwen 3.5 DeepThought и DeepSeek R1. Для быстрых ответов держите выключенным.",
        "chatSettings.thinking.slowWarning": "Внимание: генерация ответа станет значительно медленнее, так как модель сначала прописывает цепочку рассуждений.",
        "icon.name.chat": "Диалог",
        "icon.name.processor": "Процессор",
        "icon.name.ai": "ИИ / Искры",
        "icon.name.documents": "Документы",
        "icon.name.code": "Программирование",
        "icon.name.brain": "Интеллект",
        "icon.name.voice": "Голос",
        "icon.name.idea": "Идея",
        "settingsHeader.cancel": "Отмена",
        "settingsHeader.title.edit": "Настройки чата",
        "settingsHeader.title.add": "Новый чат",
        "settingsHeader.save": "Сохранить",
        "settingsHeader.add": "Создать",
        "settingsHeader.modelNotSelected.title": "Сначала выберите файл модели.",
        "settingsHeader.modelNotSelected.ok": "ОК",
        "chatSettings.tab.basic": "Движок",
        "chatSettings.tab.prompt": "Промпт",
        "chatSettings.tab.sampling": "Сэмплы",
        "chatSettings.tab.rag": "RAG",
        "chatSettings.tab.docs": "Файлы",
        "chatSettings.tab.other": "Прочее",
        "basicSettings.title.placeholder": "Название чата...",
        "basicSettings.settingsTemplate": "Шаблон настроек:",
        "basicSettings.autoPresetStatus": "Определённый тип модели:",
        "modelSettings.importFromFile": "Импортировать из файла...",
        "modelSettings.downloadModels": "Скачать модели...",
        "modelSettings.selectModel": "Выбрать модель...",
        "modelSettings.selectClipModel": "Выбрать CLIP-модель...",
        "modelSettings.selectAdapter": "Выбрать LoRA-адаптер...",
        "modelSettings.availableModels": "Доступные модели",
        "modelSettings.availableAdapters": "Доступные адаптеры",
        "modelSettings.scalePlaceholder": "Вес..",
        "modelSettings.clipToggle": "Зрение (CLIP)",
        "modelSettings.clipToggle.desc": "Включает поддержку изображений для мультимодальных моделей (Qwen2.5-VL, Gemma 3). Требует выбора дополнительного mmproj-файла.",
        "preset.customManual": "Задать вручную…",
        "preset.threads.auto": "0 — Авто (рекомендуется)",
        "preset.threads.4": "4 потока",
        "preset.threads.6": "6 потоков (все P-ядра)",
        "preset.threads.8": "8 потоков",
        "preset.context.2048": "2048 — Короткие диалоги",
        "preset.context.4096": "4096 — Стандарт (8 ГБ ОЗУ)",
        "preset.context.8192": "8192 — Расширенный (12 ГБ ОЗУ)",
        "preset.context.16384": "16384 — Длинные документы",
        "preset.batch.256": "256 — Экономия памяти",
        "preset.batch.512": "512 — Оптимально (рекомендуется)",
        "preset.batch.1024": "1024 — Быстрое чтение промпта",
        "preset.predict.unlimited": "0 — Без ограничения",
        "preset.predict.512": "512 — Краткий ответ",
        "preset.predict.1024": "1024 — Средний ответ",
        "preset.predict.2048": "2048 — Подробный ответ",
        "preset.rag.chunk.128": "128 — Точный поиск (логи, код)",
        "preset.rag.chunk.256": "256 — Оптимально (рекомендуется)",
        "preset.rag.chunk.512": "512 — Статьи и заметки",
        "preset.rag.chunk.1024": "1024 — Книги и длинные абзацы",
        "preset.rag.overlap.50": "50 — Минимальное перекрытие",
        "preset.rag.overlap.100": "100 — Оптимально (рекомендуется)",
        "preset.rag.overlap.200": "200 — Широкий захват контекста",
        "preset.rag.top.2": "2 — Максимальная скорость",
        "preset.rag.top.3": "3 — Баланс скорости и точности",
        "preset.rag.top.5": "5 — Подробный анализ",
        "preset.rag.top.8": "8 — Глубокий поиск (медленнее)",
        "prediction.threads": "Потоки CPU:",
        "prediction.threads.desc": "Количество потоков процессора. Значение 0 автоматически использует только быстрые производительные ядра Apple Silicon.",
        "prediction.metal": "Ускорение Metal GPU",
        "prediction.metal.desc": "Выполнение вычислений на графическом процессоре Apple Metal. Максимально ускоряет генерацию.",
        "prediction.clipMetal": "Metal для CLIP",
        "prediction.clipMetal.desc": "Аппаратное ускорение обработки изображений для мультимодальных моделей.",
        "prediction.flashAttn": "Flash Attention",
        "prediction.flashAttn.desc": "Оптимизированный алгоритм внимания. Ускоряет длинные диалоги и экономит оперативную память.",
        "prediction.mlock": "Блокировка в RAM (MLock)",
        "prediction.mlock.desc": "Запрещает выгрузку весов из памяти. На iOS автоматически отключено во избежание закрытия системой.",
        "prediction.mmap": "Потоковое чтение (MMap)",
        "prediction.mmap.desc": "Отображение файла модели в память напрямую с накопителя. Экономит RAM и ускоряет запуск.",
        "prediction.context": "Длина контекста:",
        "prediction.context.desc": "Объём памяти диалога в токенах. Увеличение позволяет помнить больше текста, но требует больше RAM и замедляет обработку.",
        "prediction.batchSize": "Размер батча:",
        "prediction.batchSize.desc": "Количество токенов, обрабатываемых за один шаг при чтении вопроса или документов. Рекомендуется 512.",
        "prediction.predictCount": "Лимит токенов ответа:",
        "prediction.predictCount.desc": "Максимальная длина одного ответа. 0 — без искусственного ограничения до заполнения контекста.",
        "prediction.kvCache": "Точность KV-кэша:",
        "prediction.kvCache.desc": "Сжатие памяти контекста. Q8_0 сохраняет качество F16, но экономит до 40% оперативной памяти.",
        "sampling.mode.temperature": "Температура",
        "sampling.mode.greedy": "Строгий (Greedy)",
        "sampling.mode.mirostat": "Mirostat",
        "sampling.mode.mirostat_v2": "Mirostat v2",
        "sampling.mode": "Метод сэмплирования:",
        "sampling.mode.desc": "Алгоритм выбора следующего слова. «Температура» с низким значением (0.45) и Min-P даёт наиболее точные ответы без выдумывания.",
        "sampling.repeatLastN" : "Окно повторов:",
        "sampling.repeatLastN.desc": "Количество последних токенов, проверяемых на повторение слов. По умолчанию 64.",
        "sampling.repeatPenalty": "Штраф за повторы:",
        "sampling.repeatPenalty.desc": "Подавляет зацикливание фраз. Оптимально 1.05–1.10.",
        "sampling.temp": "Температура:",
        "sampling.temp.desc": "Контролирует случайность. Низкие значения (0.3–0.5) повышают фактическую точность и снижают галлюцинации.",
        "sampling.topK": "Top-K:",
        "sampling.topK.desc": "Ограничивает выбор K наиболее вероятными токенами. Значение 20–30 отсекает маловероятные выдумки.",
        "sampling.topP": "Top-P:",
        "sampling.topP.desc": "Порог совокупной вероятности (Nucleus). 0.85 отбирает только самые достоверные продолжения.",
        "sampling.minP": "Min-P:",
        "sampling.minP.desc": "Отсекает токены, чья вероятность ниже доли от лучшего кандидата. 0.08 надёжно защищает от бессвязного текста.",
        "sampling.mirostatEta": "Mirostat Eta:",
        "sampling.mirostatEta.desc": "Скорость адаптации алгоритма Mirostat. По умолчанию 0.1.",
        "sampling.mirostatTau": "Mirostat Tau:",
        "sampling.mirostatTau.desc": "Целевая энтропия текста в режиме Mirostat. По умолчанию 5.0.",
        "sampling.grammar": "Грамматика (GBNF):",
        "sampling.grammar.desc": "Строгое ограничение формата ответа по правилам GBNF (например, только валидный JSON).",
        "promptSettings.autoTemplate.title": "Шаблон из метаданных GGUF",
        "promptSettings.autoTemplate.desc": "Автоматически извлекает встроенный шаблон диалога из самого файла модели GGUF.",
        "promptSettings.autoTemplate.toggle": "Автоопределение шаблона GGUF",
        "promptSettings.section.format": "Формат промпта",
        "promptSettings.section.format.desc": "Шаблон разметки диалога (например, ChatML или Llama 3). Используйте {{prompt}} для подстановки текста пользователя.",
        "promptSettings.section.options": "Служебные токены",
        "promptSettings.reversePrompts": "Стоп-последовательность:",
        "promptSettings.reversePrompts.desc": "Токен завершения ответа модели (например, <|im_end|> или <|eot_id|>), по которому генерация останавливается.",
        "promptSettings.skipTokens": "Скрываемые токены:",
        "promptSettings.skipTokens.desc": "Служебные теги, которые не будут отображаться в тексте ответа.",
        "promptSettings.parseSpecial": "Разбор спецтокенов",
        "promptSettings.parseSpecial.desc": "Интерпретировать управляющие теги разметки как команды модели, а не обычный текст.",
        "promptSettings.bos": "Добавлять BOS-токен",
        "promptSettings.bos.desc": "Добавлять токен начала последовательности в начало запроса.",
        "promptSettings.eos": "Добавлять EOS-токен",
        "promptSettings.eos.desc": "Добавлять токен конца последовательности в конец запроса.",
        "additional.saveAsTemplate": "Сохранить как шаблон:",
        "additional.saveAsTemplate.desc": "Сохраняет текущую конфигурацию в список пользовательских шаблонов.",
        "additional.newTemplatePlaceholder": "Название шаблона...",
        "additional.saveLoadState": "Сохранять кэш диалога",
        "additional.saveLoadState.desc": "Сохраняет состояние контекста на диск для мгновенного продолжения переписки после перезапуска.",
        "additional.chatStyle": "Оформление текста:",
        "additional.chatStyle.desc": "Стиль отображения Markdown и блоков кода в сообщениях.",
        "additional.chatStyle.none": "Обычный текст",
        "additional.chatStyle.docc": "DocC",
        "additional.chatStyle.basic": "Базовый Markdown",
        "additional.chatStyle.github": "GitHub",
        "rag.section.settings": "Настройки поиска по документам (RAG)",
        "rag.chunkSize": "Размер фрагмента:",
        "rag.chunkSize.desc": "Длина одного кусочка текста при нарезке файла. Меньше (128–256) — точнее поиск строк и логов; больше (512–1024) — шире контекст абзаца, но медленнее ответ.",
        "rag.chunkOverlap": "Перекрытие фрагментов:",
        "rag.chunkOverlap.desc": "Сколько символов соседние кусочки захлёстывают друг друга, чтобы фраза на стыке не разорвалась пополам.",
        "rag.embeddingModel": "Модель эмбеддингов:",
        "rag.embeddingModel.desc": "Локальная мини-нейросеть для смыслового поиска по загруженным файлам. minilm-MultiQA оптимальна для вопросов и ответов.",
        "rag.similarityMetric": "Метрика сходства:",
        "rag.similarityMetric.desc": "Математическая формула сравнения векторов текста. dotproduct работает быстрее и точнее всего.",
        "rag.textSplitter": "Разбиение текста:",
        "rag.textSplitter.desc": "Алгоритм нарезки документа. recursive аккуратно делит текст по абзацам и предложениям.",
        "rag.maxAnswers": "Количество фрагментов:",
        "rag.maxAnswers.desc": "Сколько самых подходящих цитат из файла подмешивать в вопрос. 3 фрагмента — лучший баланс скорости и правдивости ответа.",
        "rag.section.debug": "Управление индексом",
        "rag.debug.rebuildIndex": "Пересобрать индекс",
        "rag.debug.loadIndex": "Загрузить индекс",
        "rag.debug.searchAndGenerate": "Тестовый поиск",
        "rag.debug.searchPlaceholder": "Поисковый запрос",
        "rag.debug.loaded": "Загружено",
        "rag.debug.sec": "сек",
        "docs.section.title": "Документы и логи для RAG",
        "docs.contextMenu.delete": "Удалить",
        "docs.empty.addFile": "Добавить документ или лог",
        "docs.import.copying": "Копирование %@…",
        "docs.import.addingToIndex": "Индексация %@…",
        "docs.import.done": "Файл %@ добавлен.",
        "appSettings.title": "Настройки",
        "appSettings.tab.models": "Модели",
        "appSettings.tab.download": "Загрузки",
        "appSettings.tab.info": "О программе",
        "models.section.local": "Локальные модели",
        "models.contextMenu.delete": "Удалить",
        "models.empty.addModel": "Добавить модель",
        "downloadModels.title": "Каталог моделей",
        "modelDownloadItem.undefined": "Не указано",
        "modelDownloadItem.quantization": "Квантование",
        "about.section.about": "О приложении",
        "about.credits": "LLMFarm v%@\nАвтор: Artem Savkin\nРазвитие: Ilnar Nabiullin\n2024–2026",
        "about.section.help": "Справка",
        "about.link.documentation": "Документация LLMFarm",
        "message.sender.you": "Вы",
        "message.hide": "Скрыть",
        "message.showText": "Показать фрагменты",
        "message.stats.timeAndSpeed": "%.2f с, %.2f ток/с",
        "message.stats.tokensTimeSpeed": "%i ток, %.2f с, %.2f ток/с",
        "message.copy.all": "Копировать",
        "message.copied.all": "Скопировано",
        "message.copy.code": "Копировать код",
        "message.copied.code": "Код скопирован"
    ]

    private static let enTable: [String: String] = [
        "common.done": "Done",
        "download.status.unknown": "Unknown status",
        "download.qwen3.title": "Qwen3 — model notice",
        "download.qwen3.message": "At least 4 GB of available memory is recommended for optimal performance.\n\nContinue downloading?",
        "download.qwen3.button.no": "No",
        "download.qwen3.button.continue": "Yes, continue",
        "download.exit.title": "Don't leave the app",
        "download.exit.message": "While the model is downloading, do not leave or minimize the app. If you exit, the download will be interrupted and start over.",
        "download.exit.button.cancel": "Cancel",
        "download.exit.button.start": "Start download",
        "download.error.title": "Download error",
        "download.error.button.ok": "OK",
        "download.error.invalidURL": "Invalid URL: %@",
        "download.error.corrupted": "File is corrupted (size %lld B). Server response: %@",
        "chat.defaultTitle": "New Chat",
        "chat.input.placeholder": "Type your message...",
        "chat.input.defaultPlaceholder": "Message",
        "chat.status.loadingModel": "Loading model into memory…",
        "chat.status.ragIndexLoading": "Loading RAG index…",
        "chat.status.ragSearch" : "Searching documents…",
        "chat.status.webSearch": "Searching the web…",
        "chat.status.thinking": "Thinking…",
        "chat.status.generating": "Generating…",
        "chat.clear.title": "Clear history?",
        "chat.clear.button.cancel": "Cancel",
        "chat.clear.button.clear": "Clear",
        "chat.clear.message": "The message history will be cleared.",
        "chat.rag.toggle": "Document Search (RAG)",
        "chat.webSearch.toggle": "Web Search",
        "chat.webSearch.active": "Web Search enabled",
        "chat.attach.image": "Attach photo",
        "rag.banner.indexing": "Indexing document…",
        "rag.banner.noFiles": "No documents attached for RAG",
        "rag.banner.filesCount": "Files (%d): %@",
        "rag.banner.activeFilesCount": "Active (%d/%d): %@",
        "rag.banner.limitStatus": "%d of %d files attached",
        "rag.banner.addFile": "Add file",
        "rag.banner.maxFilesReached": "Max 2 files",
        "rag.banner.deleteFile": "Delete",
        "rag.banner.confirmYes": "Yes",
        "rag.banner.confirmNo": "No",
        "rag.banner.collapse": "Collapse",
        "rag.banner.secondSlotHint": "Slot 2: add a second file to compare revisions",
        "rag.info.title": "Document Analysis Capabilities (RAG)",
        "rag.info.description": "Up to 2 files can be attached per chat. With 1 file selected, deep clause and table analysis is used. With 2 files selected, word-level revision comparison (before/after) is enabled automatically.",
        "rag.info.currentDocs": "Attached documents:",
        "rag.info.availableRam": "Available device RAM:",
        "rag.info.ramOptimal": "Available RAM is optimal for accurate analysis and comparison of contracts up to 30–50 pages.",
        "rag.info.ramLow": "Low free RAM: working with 1 document up to 10–15 pages and 4096 context length is recommended.",
        "rag.info.docsLarge": "Large document size: ask specific questions mentioning clause numbers or figures for highest accuracy.",
        "voice.error.permissionDenied": "Speech recognition permission denied. Enable it in iOS Settings.",
        "voice.error.micDenied": "Microphone access denied. Enable it in iOS Settings.",
        "voice.error.unavailable": "Speech recognition is currently unavailable on this device.",
        "message.voice.speak": "Read aloud",
        "message.voice.stop": "Stop",
        "voice.section.title": "Text-to-Speech (TTS)",
        "voice.preset.label": "Voice profile:",
        "voice.speed.label": "Speech speed:",
        "voice.preset.auto": "Auto (Best iOS Voice)",
        "voice.preset.alice": "Alice (Soft Female)",
        "voice.preset.siriFemale": "Siri / Katya (Female)",
        "voice.preset.milena": "Milena (Classic)",
        "voice.preset.male": "Dmitry / Daniel (Male)",
        "voice.autoStream.toggle": "Speak live while generating",
        "voice.autoStream.desc": "Automatically reads sentences aloud as they appear during generation without waiting for the full response.",
        "chat.list.title": "Chats",
        "chat.list.duplicate": "Duplicate chat",
        "chat.list.remove": "Remove chat",
        "chat.list.startNew": "Start new chat",
        "chat.list.settings": "Settings",
        "chat.list.modelsAndDownloads": "Models & Downloads",
        "chatSettings.section.basic": "Basic Settings",
        "chatSettings.section.model": "Model",
        "chatSettings.section.prediction": "Prediction Settings",
        "chatSettings.section.sampling": "Sampling Settings",
        "chatSettings.section.other": "Other Settings",
        "chatSettings.section.appManage": "App & Models",
        "chatSettings.autoSummary.title": "Automatic Configuration",
        "chatSettings.autoSummary.preset": "Detected family:",
        "chatSettings.autoSummary.precision": "Accuracy profile:",
        "chatSettings.autoSummary.mtp": "MTP Acceleration (draft-mtp):",
        "chatSettings.autoSummary.mtpActive": "Active",
        "chatSettings.autoSummary.mtpInactive": "Inactive",
        "chatSettings.advanced.open": "Advanced Settings",
        "chatSettings.advanced.back": "Back to Basic",
        "chatSettings.advanced.backShort": "Back",
        "chatSettings.thinking.section": "Reasoning Mode",
        "chatSettings.thinking.toggle": "Deep Thinking (<think>)",
        "chatSettings.thinking.desc": "Enables internal step-by-step reasoning before answering for Qwen 3, Qwen 3.5 DeepThought, and DeepSeek R1 models. Keep off for fast responses.",
        "chatSettings.thinking.slowWarning": "Warning: response generation will be significantly slower because the model writes an internal chain of thought first.",
        "icon.name.chat": "Conversation",
        "icon.name.processor": "Processor",
        "icon.name.ai": "AI / Sparkles",
        "icon.name.documents": "Documents",
        "icon.name.code": "Coding",
        "icon.name.brain": "Intelligence",
        "icon.name.voice": "Voice",
        "icon.name.idea": "Idea",
        "settingsHeader.cancel": "Cancel",
        "settingsHeader.title.edit": "Edit Chat",
        "settingsHeader.title.add": "Add Chat",
        "settingsHeader.save": "Save",
        "settingsHeader.add": "Add",
        "settingsHeader.modelNotSelected.title": "To create a chat, first select a model.",
        "settingsHeader.modelNotSelected.ok": "OK",
        "chatSettings.tab.basic": "Engine",
        "chatSettings.tab.prompt": "Prompt",
        "chatSettings.tab.sampling": "Sampling",
        "chatSettings.tab.rag": "RAG",
        "chatSettings.tab.docs": "Docs",
        "chatSettings.tab.other": "Other",
        "basicSettings.title.placeholder": "Title...",
        "basicSettings.settingsTemplate": "Settings template:",
        "basicSettings.autoPresetStatus": "Detected model profile:",
        "modelSettings.importFromFile": "Import from file...",
        "modelSettings.downloadModels": "Download models...",
        "modelSettings.selectModel": "Select Model...",
        "modelSettings.selectClipModel": "Select Clip Model...",
        "modelSettings.selectAdapter": "Select Adapter...",
        "modelSettings.availableModels": "Available models",
        "modelSettings.availableAdapters": "Available adapters",
        "modelSettings.scalePlaceholder": "Scale..",
        "modelSettings.clipToggle": "Vision (CLIP)",
        "modelSettings.clipToggle.desc": "Enables image understanding for multimodal models (Qwen2.5-VL, Gemma 3). Requires selecting a companion mmproj file.",
        "preset.customManual": "Set manually…",
        "preset.threads.auto": "0 — Auto (Recommended)",
        "preset.threads.4": "4 threads",
        "preset.threads.6": "6 threads (All P-cores)",
        "preset.threads.8": "8 threads",
        "preset.context.2048": "2048 — Short chats",
        "preset.context.4096": "4096 — Standard (8 GB RAM)",
        "preset.context.8192": "8192 — Extended (12 GB RAM)",
        "preset.context.16384": "16384 — Long documents",
        "preset.batch.256": "256 — Low memory",
        "preset.batch.512": "512 — Optimal (Recommended)",
        "preset.batch.1024": "1024 — Fast prompt eval",
        "preset.predict.unlimited": "0 — Unlimited",
        "preset.predict.512": "512 — Short answer",
        "preset.predict.1024": "1024 — Medium answer",
        "preset.predict.2048": "2048 — Detailed answer",
        "preset.rag.chunk.128": "128 — Precise search (logs, code)",
        "preset.rag.chunk.256": "256 — Optimal (Recommended)",
        "preset.rag.chunk.512": "512 — Articles & notes",
        "preset.rag.chunk.1024": "1024 — Books & long paragraphs",
        "preset.rag.overlap.50": "50 — Minimal overlap",
        "preset.rag.overlap.100": "100 — Optimal (Recommended)",
        "preset.rag.overlap.200": "200 — Wide context overlap",
        "preset.rag.top.2": "2 — Fastest response",
        "preset.rag.top.3": "3 — Speed & accuracy balance",
        "preset.rag.top.5": "5 — Detailed analysis",
        "preset.rag.top.8": "8 — Deep search (slower)",
        "prediction.threads": "Threads:",
        "prediction.threads.desc": "Number of CPU threads used for inference. 0 automatically selects performance cores on Apple Silicon.",
        "prediction.metal": "Metal GPU",
        "prediction.metal.desc": "Use GPU acceleration through Apple Metal. Significantly speeds up inference.",
        "prediction.clipMetal": "Clip Metal",
        "prediction.clipMetal.desc": "Use Metal for the CLIP vision encoder on multimodal models.",
        "prediction.flashAttn": "Flash Attention",
        "prediction.flashAttn.desc": "Optimized attention algorithm. Uses less memory and speeds up long contexts.",
        "prediction.mlock": "MLock",
        "prediction.mlock.desc": "Lock the model in RAM. Automatically disabled on iOS to prevent Jetsam termination.",
        "prediction.mmap": "MMap",
        "prediction.mmap.desc": "Memory-map the model file directly from storage to save RAM and speed up startup.",
        "prediction.context": "Context length:",
        "prediction.context.desc": "Maximum dialogue window in tokens. Larger values remember more text but consume more RAM and slow down prompt processing.",
        "prediction.batchSize": "Batch size:",
        "prediction.batchSize.desc": "Number of tokens processed per step during prompt evaluation. Recommended: 512.",
        "prediction.predictCount": "Predict count:",
        "prediction.predictCount.desc": "Maximum number of tokens generated per response. 0 means unlimited until context is full.",
        "prediction.kvCache": "KV-Cache Precision:",
        "prediction.kvCache.desc": "Quantization of context memory. Q8_0 preserves F16 accuracy while saving up to 40% RAM.",
        "sampling.mode.temperature": "Temperature",
        "sampling.mode.greedy": "Greedy",
        "sampling.mode.mirostat": "Mirostat",
        "sampling.mode.mirostat_v2": "Mirostat v2",
        "sampling.mode": "Sampling:",
        "sampling.mode.desc": "Token selection strategy. Low temperature (0.45) with Min-P yields accurate, grounded answers without hallucinations.",
        "sampling.repeatLastN": "Repeat last N:",
        "sampling.repeatLastN.desc": "Number of recent tokens checked for repetition. Default is 64.",
        "sampling.repeatPenalty": "Repeat Penalty:",
        "sampling.repeatPenalty.desc": "Penalty for repeating phrases. Optimal range: 1.05–1.10.",
        "sampling.temp": "Temperature:",
        "sampling.temp.desc": "Controls randomness. Lower values (0.3–0.5) improve factual accuracy and reduce hallucinations.",
        "sampling.topK": "Top-K:",
        "sampling.topK.desc": "Keeps only the top K most likely tokens. 20–30 filters out low-probability noise.",
        "sampling.topP": "Top-P:",
        "sampling.topP.desc": "Nucleus sampling threshold. 0.85 selects only the most reliable continuations.",
        "sampling.minP": "Min-P:",
        "sampling.minP.desc": "Discards tokens below a fraction of the top token probability. 0.08 prevents incoherent output.",
        "sampling.mirostatEta": "Mirostat Eta:",
        "sampling.mirostatEta.desc": "Mirostat learning rate. Default 0.1.",
        "sampling.mirostatTau": "Mirostat Tau:",
        "sampling.mirostatTau.desc": "Target perplexity for Mirostat. Default 5.0.",
        "sampling.grammar": "Grammar (GBNF):",
        "sampling.grammar.desc": "Restrict output to a GBNF grammar such as strict JSON.",
        "promptSettings.autoTemplate.title": "GGUF Metadata Template",
        "promptSettings.autoTemplate.desc": "Automatically uses the built-in chat template embedded in the GGUF model file.",
        "promptSettings.autoTemplate.toggle": "Auto-detect GGUF Chat Template",
        "promptSettings.section.format": "Prompt Format",
        "promptSettings.section.format.desc": "Template combining system prompt and user input via {{prompt}}.",
        "promptSettings.section.options": "Token Options",
        "promptSettings.reversePrompts": "Reverse prompts:",
        "promptSettings.reversePrompts.desc": "Stop sequences that halt generation (e.g. <|im_end|> or <|eot_id|>).",
        "promptSettings.skipTokens": "Skip tokens:",
        "promptSettings.skipTokens.desc": "Service tokens stripped from visible output.",
        "promptSettings.parseSpecial": "Parse special tokens",
        "promptSettings.parseSpecial.desc": "Interpret control tags as special tokens rather than plain text.",
        "promptSettings.bos": "Add BOS token",
        "promptSettings.bos.desc": "Prepend Beginning-Of-Sequence token to the prompt.",
        "promptSettings.eos": "Add EOS token",
        "promptSettings.eos.desc": "Append End-Of-Sequence token to the prompt.",
        "additional.saveAsTemplate": "Save as new template:",
        "additional.saveAsTemplate.desc": "Save current settings as a reusable template.",
        "additional.newTemplatePlaceholder": "New template name...",
        "additional.saveLoadState": "Save/Load State",
        "additional.saveLoadState.desc": "Persist KV cache to disk for instant chat resumption.",
        "additional.chatStyle": "Chat Style:",
        "additional.chatStyle.desc": "Markdown rendering theme for assistant responses.",
        "additional.chatStyle.none": "None",
        "additional.chatStyle.docc": "DocC",
        "additional.chatStyle.basic": "Basic",
        "additional.chatStyle.github": "GitHub",
        "rag.section.settings": "RAG Settings",
        "rag.chunkSize": "Chunk Size:",
        "rag.chunkSize.desc": "Length of each text chunk when indexing files. Smaller (128–256) finds exact log lines; larger (512–1024) preserves paragraph context but slows down prompt processing.",
        "rag.chunkOverlap": "Chunk Overlap:",
        "rag.chunkOverlap.desc": "Overlapping characters between consecutive chunks so sentences are not split in half.",
        "rag.embeddingModel": "Embedding Model:",
        "rag.embeddingModel.desc": "On-device neural network used to vectorize text chunks. minilm-MultiQA is optimal for Q&A.",
        "rag.similarityMetric": "Similarity Metric:",
        "rag.similarityMetric.desc": "Vector similarity formula used during retrieval. dotproduct is fastest and most accurate.",
        "rag.textSplitter": "Text Splitter:",
        "rag.textSplitter.desc": "Algorithm for splitting text into chunks. Recursive splits cleanly by paragraphs and sentences.",
        "rag.maxAnswers": "Max RAG answers count:",
        "rag.maxAnswers.desc": "Number of top document chunks inserted into the prompt. 3 chunks gives the best balance of speed and accuracy.",
        "rag.section.debug": "RAG Debug",
        "rag.debug.rebuildIndex": "Rebuild index",
        "rag.debug.loadIndex": "Load index",
        "rag.debug.searchAndGenerate": "Search and Generate Prompt",
        "rag.debug.searchPlaceholder": "Search text",
        "rag.debug.loaded": "Loaded",
        "rag.debug.sec": "sec",
        "docs.section.title": "Documents & Logs for RAG",
        "docs.contextMenu.delete": "Delete",
        "docs.empty.addFile": "Add document or log file",
        "docs.import.copying": "Copying %@…",
        "docs.import.addingToIndex": "Indexing %@…",
        "docs.import.done": "Imported %@.",
        "appSettings.title": "Settings",
        "appSettings.tab.models": "Models",
        "appSettings.tab.download": "Download",
        "appSettings.tab.info": "Info",
        "models.section.local": "Local models",
        "models.contextMenu.delete": "Delete",
        "models.empty.addModel": "Add model",
        "downloadModels.title": "Download models",
        "modelDownloadItem.undefined": "Undefined",
        "modelDownloadItem.quantization": "Quantization",
        "about.section.about": "About",
        "about.credits": "LLMFarm v%@\nAuthor: Artem Savkin\nContinued by: Ilnar Nabiullin\n2024–2026",
        "about.section.help": "Help",
        "about.link.documentation": "Visit LLM Farm documentation site",
        "message.sender.you": "You",
        "message.hide": "Hide",
        "message.showText": "Show text",
        "message.stats.timeAndSpeed": "%.2f s, %.2f t/s",
        "message.stats.tokensTimeSpeed": "%i t, %.2f s, %.2f t/s",
        "message.copy.all": "Copy all",
        "message.copied.all": "Copied",
        "message.copy.code": "Copy code",
        "message.copied.code": "Code copied"
    ]
}

// MARK: - Inference Diagnostics & Loop Detection Manager

struct InferenceDiagnosticRecord: Identifiable, Codable {
    let id: UUID
    let timestamp: Date
    let chatName: String
    let modelName: String
    let mtpActive: Bool
    let mtpStatus: String
    let contextLength: Int32
    let temperature: Float
    let minP: Float
    let topP: Float
    let topK: Int32
    let repeatPenalty: Float
    let promptLengthChars: Int
    let systemPromptPreview: String
    let userPromptPreview: String
    let generatedTokensCount: Int
    let tokensPerSecond: Double
    let durationSeconds: Double
    let terminationReason: String
    let isError: Bool
    let errorMessage: String
    let loopDetected: Bool
    let loopPattern: String
    let firstTokensPreview: String
    let lastTokensPreview: String

    // Псевдонимы для совместимости с UI диагностики в `AdditionalSettingsView`
    var totalTokens: Int { generatedTokensCount }
    var tokensPerSec: Double { tokensPerSecond }
    var stopReason: String { terminationReason }
}

final class InferenceDiagnosticsManager: ObservableObject {
    static let shared = InferenceDiagnosticsManager()

    @Published private(set) var records: [InferenceDiagnosticRecord] = []
    @Published var autoSaveToDocuments: Bool = true
    @Published var autoStopOnLoop: Bool = true

    /// Псевдоним для совместимости с `AdditionalSettingsView`.
    var sessions: [InferenceDiagnosticRecord] {
        records
    }

    private let lock = NSLock()
    private var activeStartTime: Date?
    private var activeChatName: String = ""
    private var activeModelName: String = ""
    private var activeMTPState: Bool = false
    private var activeMTPStatus: String = ""
    private var activeContextLen: Int32 = 0
    private var activeTemp: Float = 0.0
    private var activeMinP: Float = 0.0
    private var activeTopP: Float = 0.0
    private var activeTopK: Int32 = 0
    private var activeRepeatPenalty: Float = 1.0
    private var activePromptChars: Int = 0
    private var activeSystemPreview: String = ""
    private var activeUserPreview: String = ""
    private var generatedChunks: [String] = []
    private var recentNGrams: [String: Int] = [:]
    private var loopTriggered: Bool = false
    private var detectedLoopPattern: String = ""

    private init() {}

    func beginSession(
        chatName: String,
        modelName: String,
        promptText: String,
        systemPrompt: String?,
        contextParams: ModelAndContextParams,
        sampleParams: ModelSampleParams
    ) {
        lock.lock()
        defer { lock.unlock() }

        let mtpDetected = ModelPresetDetector.hasMTPSupport(fileName: modelName)

        activeStartTime = Date()
        activeChatName = chatName
        activeModelName = modelName
        activeMTPState = mtpDetected
        activeMTPStatus = mtpDetected ? "nextn_predict_layers verified" : "Standard decode"
        activeContextLen = contextParams.context
        activeTemp = sampleParams.temp
        activeMinP = sampleParams.min_p
        activeTopP = sampleParams.top_p
        activeTopK = sampleParams.top_k
        activeRepeatPenalty = sampleParams.repeat_penalty
        activePromptChars = promptText.count
        activeSystemPreview = String((systemPrompt ?? "").prefix(300))
        activeUserPreview = String(promptText.prefix(500))
        generatedChunks.removeAll(keepingCapacity: true)
        recentNGrams.removeAll(keepingCapacity: true)
        loopTriggered = false
        detectedLoopPattern = ""
    }

    func recordToken(_ token: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }

        generatedChunks.append(token)
        if generatedChunks.count >= 24 {
            let tailWindow = generatedChunks.suffix(12).joined()
            if tailWindow.trimmingCharacters(in: .whitespacesAndNewlines).count >= 12 {
                let count = (recentNGrams[tailWindow] ?? 0) + 1
                recentNGrams[tailWindow] = count
                if count >= 4 {
                    loopTriggered = true
                    detectedLoopPattern = tailWindow.trimmingCharacters(in: .whitespacesAndNewlines)
                    return autoStopOnLoop
                }
            }
        }
        return false
    }

    /// Немедленно записывает ошибку (ошибка загрузки модели, нехватка ОЗУ, сбой llama.cpp и т.д.) в основной лог.
    func recordErrorEvent(
        chatName: String,
        modelName: String,
        promptText: String,
        errorDetail: String,
        contextParams: ModelAndContextParams = .default,
        sampleParams: ModelSampleParams = .default
    ) {
        lock.lock()
        activeStartTime = nil
        let mtpDetected = ModelPresetDetector.hasMTPSupport(fileName: modelName)
        let record = InferenceDiagnosticRecord(
            id: UUID(),
            timestamp: Date(),
            chatName: chatName,
            modelName: modelName.isEmpty ? "Не выбрана" : modelName,
            mtpActive: mtpDetected,
            mtpStatus: mtpDetected ? "nextn_predict_layers verified" : "Standard decode",
            contextLength: contextParams.context,
            temperature: sampleParams.temp,
            minP: sampleParams.min_p,
            topP: sampleParams.top_p,
            topK: sampleParams.top_k,
            repeatPenalty: sampleParams.repeat_penalty,
            promptLengthChars: promptText.count,
            systemPromptPreview: String(contextParams.system_prompt.prefix(300)),
            userPromptPreview: String(promptText.prefix(500)),
            generatedTokensCount: 0,
            tokensPerSecond: 0.0,
            durationSeconds: 0.0,
            terminationReason: errorDetail,
            isError: true,
            errorMessage: errorDetail,
            loopDetected: false,
            loopPattern: "",
            firstTokensPreview: "",
            lastTokensPreview: ""
        )
        lock.unlock()

        DispatchQueue.main.async {
            self.records.insert(record, at: 0)
            if self.records.count > 100 {
                self.records.removeLast(self.records.count - 100)
            }
            if self.autoSaveToDocuments {
                self.persistJSONToDocuments()
            }
        }
    }

    func finishSession(reason: String, durationSec: Double, isError: Bool = false) {
        lock.lock()
        guard let start = activeStartTime else {
            lock.unlock()
            return
        }
        activeStartTime = nil

        let totalTokens = generatedChunks.count
        let safeDuration = max(durationSec, 0.001)
        let tps = Double(totalTokens) / safeDuration
        let fullOutput = generatedChunks.joined()
        let firstPreview = String(fullOutput.prefix(160))
        let lastPreview = String(fullOutput.suffix(160))
        let finalReason = loopTriggered ? "LoopGuard: \(reason)" : reason
        let resolvedError = isError || reason.lowercased().contains("error")

        let record = InferenceDiagnosticRecord(
            id: UUID(),
            timestamp: start,
            chatName: activeChatName,
            modelName: activeModelName,
            mtpActive: activeMTPState,
            mtpStatus: activeMTPStatus,
            contextLength: activeContextLen,
            temperature: activeTemp,
            minP: activeMinP,
            topP: activeTopP,
            topK: activeTopK,
            repeatPenalty: activeRepeatPenalty,
            promptLengthChars: activePromptChars,
            systemPromptPreview: activeSystemPreview,
            userPromptPreview: activeUserPreview,
            generatedTokensCount: totalTokens,
            tokensPerSecond: tps,
            durationSeconds: safeDuration,
            terminationReason: finalReason,
            isError: resolvedError,
            errorMessage: resolvedError ? finalReason : "",
            loopDetected: loopTriggered,
            loopPattern: detectedLoopPattern,
            firstTokensPreview: firstPreview,
            lastTokensPreview: lastPreview
        )
        lock.unlock()

        DispatchQueue.main.async {
            self.records.insert(record, at: 0)
            if self.records.count > 100 {
                self.records.removeLast(self.records.count - 100)
            }
            if self.autoSaveToDocuments {
                self.persistJSONToDocuments()
            }
        }
    }

    func clear() {
        DispatchQueue.main.async {
            self.records.removeAll()
        }
    }

    /// Псевдоним для совместимости с `AdditionalSettingsView`.
    func clearLogs() {
        clear()
    }

    func exportJSONString() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(records),
              let str = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return str
    }

    /// Экспортирует отчёт диагностики в файл в `Documents` и возвращает его URL.
    func exportReportFileURL() -> URL? {
        return persistJSONToDocuments()
    }

    @discardableResult
    func persistJSONToDocuments() -> URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        let fileName = "LLMFarm_Diagnostics_\(formatter.string(from: Date())).json"
        let fileURL = docs.appendingPathComponent(fileName)
        let json = exportJSONString()
        try? json.write(to: fileURL, atomically: true, encoding: .utf8)
        return fileURL
    }
}
