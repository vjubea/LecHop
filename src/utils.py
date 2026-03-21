import torch

def check_gpu():
    print(f"PyTorch Version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"Is CUDA available? {cuda_available}")
    
    if cuda_available:
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        # FIX: Get memory from device properties
        props = torch.cuda.get_device_properties(0)
        print(f"Total Memory: {props.total_memory / 1e9:.2f} GB")
        print(f"CUDA Capability: {props.major}.{props.minor}")
    else:
        print("Note: If you have an NVIDIA card, ensure CUDA Toolkit and drivers are installed.")

check_gpu()