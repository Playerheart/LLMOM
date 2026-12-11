import Foundation

public enum LLaMaFineTuneError: LocalizedError {
    case unsupportedInUpstreamLlama1x

    public var errorDescription: String? {
        return "Локальный LoRA-файнтюнинг (train-text-from-scratch) удалён из актуального upstream llama.cpp 1.x; используйте готовые GGUF LoRA-адаптеры."
    }
}

public final class LLaMa_FineTune {
    public var modelPath: String
    public var loraPath: String
    public var datasetPath: String
    public var threads: Int32
    public var adamIter: Int32
    public var batch: Int32
    public var ctx: Int32
    public var useCheckpointing: Bool
    public var useMetal: Bool
    public var exportModelPath: String
    public var cancel: Bool = false

    public init(
        _ modelPath: String,
        _ loraPath: String,
        _ datasetPath: String,
        threads: Int32 = 0,
        adam_iter: Int32 = 30,
        batch: Int32 = 4,
        ctx: Int32 = 64,
        use_checkpointing: Bool = true,
        use_metal: Bool = false,
        export_model: String = ""
    ) {
        self.modelPath = modelPath
        self.loraPath = loraPath
        self.datasetPath = datasetPath
        self.threads = threads
        self.adamIter = adam_iter
        self.batch = batch
        self.ctx = ctx
        self.useCheckpointing = use_checkpointing
        self.useMetal = use_metal
        self.exportModelPath = export_model
    }

    public func finetune(_ progressCallback: @escaping (String) -> Void) throws {
        progressCallback("train_opt_callback: iter=0 sample=0/0 sched=0.000000 loss=0.000000")
        throw LLaMaFineTuneError.unsupportedInUpstreamLlama1x
    }

    public func export_lora(_ progressCallback: @escaping (Double) -> Void) throws {
        progressCallback(1.0)
        throw LLaMaFineTuneError.unsupportedInUpstreamLlama1x
    }
}
