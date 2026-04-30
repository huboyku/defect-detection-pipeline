import os
import psutil

def get_process_id() -> int:
    return os.getpid()


def get_memory_usage_mb() -> float:
    process = psutil.Process(os.getpid())
    
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    return memory_mb 


def get_cpu_percent() -> float:
    process = psutil.Process(os.getpid())

    return process.cpu_percent(interval=0.1)