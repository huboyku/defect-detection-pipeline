import time
import statistics 
import torch 
from torch.utils.data import DataLoader
from torchvision import datasets,transforms 
from model import SimpleCNN, ImprovedCNN
from utils import  get_process_id, get_memory_usage_mb, get_cpu_percent

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(
    "src/data/real/raw/NEU-DET/validation/images",
    transform=transform
)

print(f"Process ID: {get_process_id()}")
print(f"PyTorch num threads: {torch.get_num_threads()}")

def run_once( model, batch_size: int) -> tuple[float, float, float, float]:    
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_images = 0
    
    # Warm-up CPU percent measurement
    _ = get_cpu_percent()
    
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            _ = outputs.argmax(dim=1)
            total_images += images.size(0)
            
    elapsed = time.perf_counter() - start_time
    
    latency_per_image_ms = elapsed / total_images * 1000
    
    throughput = total_images / elapsed

    memory_mb = get_memory_usage_mb()
    cpu_percent = get_cpu_percent()

    return latency_per_image_ms, throughput, memory_mb, cpu_percent
    

def benchmark(model_name, model, batch_size:int, repeats: int =5) -> None:
    latencies = []
    throughputs = []
    memories = []
    cpus = []
    
    for _ in range(repeats):
        latency_per_image_ms, throughput, memory_mb, cpu_percent = run_once(model, batch_size)

        latencies.append(latency_per_image_ms)
        throughputs.append(throughput)
        memories.append(memory_mb)
        cpus.append(cpu_percent)

    print(
        f"Model name: {model_name} | "
        f"Batch size: {batch_size} | "
        f"Latency/image: {statistics.mean(latencies):.2f} ms "
        f"(std: {statistics.stdev(latencies):.2f}) | "
        f"Throughput: {statistics.mean(throughputs):.2f} images/sec | "
        f"Memory: {statistics.mean(memories):.2f} MB | "
        f"CPU: {statistics.mean(cpus):.2f}%"
    )
    
    
    
if __name__ == "__main__":
    
    models_to_benchmark = [
    {
        "name": "SimpleCNN",
        "model": SimpleCNN(),
        "weights": "models/simple_cnn.pth",
    },
    {
        "name": "ImprovedCNN",
        "model": ImprovedCNN(),
        "weights": "models/improved_cnn_neu.pth",
    },
    ]
    
    for model_info in models_to_benchmark:
        
        model_name = model_info["name"]
        model = model_info["model"]
        model.load_state_dict(torch.load(model_info["weights"]))
        model.eval()
        
        for batch_size in [1, 8, 16, 32]:
            benchmark(model_name, model, batch_size, repeats =5)        