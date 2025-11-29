# check_gpu.py

import torch

def check_pytorch_gpu():
    """
    Checks for PyTorch and GPU availability and prints relevant information.
    """
    print(f"PyTorch Version: {torch.__version__}")
    print("-" * 40)
    
    # Check if CUDA is available
    is_available = torch.cuda.is_available()
    print(f"Is CUDA available? -> {is_available}")

    if not is_available:
        print("\nPyTorch cannot find a CUDA-enabled GPU.")
        print("Please ensure you have installed the correct PyTorch version for your CUDA driver.")
        print("Your NVIDIA driver seems to support CUDA, so this is likely an installation issue.")
        return

    print("-" * 40)
    
    # Get the number of GPUs
    gpu_count = torch.cuda.device_count()
    print(f"Number of GPUs available: {gpu_count}")
    
    # Get details for each GPU
    for i in range(gpu_count):
        print(f"\n--- GPU {i} ---")
        gpu_name = torch.cuda.get_device_name(i)
        print(f"Device Name: {gpu_name}")
        
        # Test a simple tensor operation on the GPU
        try:
            print("Testing tensor creation on GPU...")
            # Create a tensor and move it to the GPU
            tensor = torch.tensor([1.0, 2.0, 3.0]).to(f"cuda:{i}")
            print(f"Successfully created a tensor on cuda:{i}")
            print(tensor)
            print(f"Tensor device: {tensor.device}")
        except Exception as e:
            print(f"!!! FAILED to create tensor on cuda:{i}. Error: {e}")

if __name__ == "__main__":
    check_pytorch_gpu()