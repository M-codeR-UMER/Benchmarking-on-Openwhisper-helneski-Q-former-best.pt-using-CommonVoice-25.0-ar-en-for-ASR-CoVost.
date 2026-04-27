import torch
import pynvml

def get_gpu_usage():
    if not torch.cuda.is_available():
        return {"gpu_memory_mb": 0}
    
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "gpu_memory_mb": info.used // 1024 // 1024,
            "gpu_name": torch.cuda.get_device_name(0)
        }
    except:
        return {"gpu_memory_mb": 0}

def clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
