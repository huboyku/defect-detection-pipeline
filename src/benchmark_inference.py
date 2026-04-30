import time
import statistics 
import torch 
from torch.utils.data import DataLoader
from torchvision import datasets,transforms 
from model import SimpleCNN
from utils import  get_process_id, get_memory_usage_mb, get_cpu_percent

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128,128)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder("src/data/raw", transform=transform)

model = SimpleCNN()
model.load_state_dict(torch.load("models/simple_cnn.pth"))

print(f"Process ID: {get_process_id()}")
print(f"PyTorch num threads: {torch.get_num_threads()}")

model.eval()

def run_once(batch_size: int) -> tuple[float, float, float, float]:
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
    

def benchmark(batch_size:int, repeats: int =5) -> None:
    latencies = []
    throughputs = []
    memories = []
    cpus = []
    
    for _ in range(repeats):
        latency_per_image_ms, throughput, memory_mb, cpu_percent = run_once(batch_size)

        latencies.append(latency_per_image_ms)
        throughputs.append(throughput)
        memories.append(memory_mb)
        cpus.append(cpu_percent)

    print(
        f"Batch size: {batch_size} | "
        f"Latency/image: {statistics.mean(latencies):.2f} ms "
        f"(std: {statistics.stdev(latencies):.2f}) | "
        f"Throughput: {statistics.mean(throughputs):.2f} images/sec | "
        f"Memory: {statistics.mean(memories):.2f} MB | "
        f"CPU: {statistics.mean(cpus):.2f}%"
    )
    
    
    


if __name__ == "__main__":
    for batch_size in [1, 8, 16, 32]:
        benchmark(batch_size, repeats =5)        