import yaml
import argparse
import pprint
import torch
import time
import numpy as np

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy


def load_config(path):
    with open(path, 'r') as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="从 YAML 加载配置并进行模型基准测试")
    parser.add_argument('--model_size', type=str, help='(small, medium, large)')

    args = parser.parse_args()
    config = config[args.model_size]

    return config



def benchmark_model(model, num_warmup, num_steps, device, config):
    vocab_size = config["vocab_size"]
    context_length = config["context_length"]
    batch_size = 32
    
    inputs = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, context_length), device=device)

    forward_timings = []
    backward_timings = []
    # 总共运行 warm-up + measurement 步
    for i in range(num_warmup + num_steps):
        # 确保之前所有的 CUDA 操作都已完成
        torch.cuda.synchronize(device)
        
        start_time = time.perf_counter()
        logits = model(inputs)
        loss = cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        torch.cuda.synchronize(device)
        middle_time = time.perf_counter()
        

        loss.backward()
        torch.cuda.synchronize(device)
        
        end_time = time.perf_counter()

        # 只记录 measurement 阶段的时间
        if i >= num_warmup:
            # Corrected: Use the correct variables and append to the correct lists
            forward_timings.append(middle_time - start_time)
            backward_timings.append(end_time - middle_time)

    forward_avg_time = np.mean(forward_timings)
    backward_avg_time = np.mean(backward_timings)
    
    print("forward pass time: ", forward_avg_time)
    print("Backward pass time: ", backward_avg_time)




def main():
    if not torch.cuda.is_available():
        print("No GPU available")
        return
    
    config = load_config("./config.yaml")
    
    device = "cuda:0"
    model = BasicsTransformerLM(config["vocab_size"], config["context_length"], config["d_model"], \
                config["num_layers"], config["num_heads"], \
                config["d_ff"], config["rope_theta"]).to(device)
    
    benchmark_model(model, 10, 10, device, config)
    




if __name__ == "__main__":
    main() 