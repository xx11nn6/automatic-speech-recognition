import torch
import os
import glob
import argparse

def average_checkpoints(output_path, checkpoint_dir, num_last=5):
    # 找到所有checkpoint
    ckpts = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch*.pt"))
    # 按epoch排序
    # 假设文件名格式 checkpoint_epoch{N}.pt
    ckpts = sorted(ckpts, key=lambda x: int(x.split("epoch")[-1].split(".")[0]))
    
    if len(ckpts) < num_last:
        print(f"警告: 只有 {len(ckpts)} 个checkpoints，少于请求的 {num_last} 个。将全部平均。")
        use_ckpts = ckpts
    else:
        use_ckpts = ckpts[-num_last:]
    
    print(f"正在平均以下模型: {[os.path.basename(c) for c in use_ckpts]}")
    
    avg_state_dict = {}
    cnt = 0
    
    for path in use_ckpts:
        print(f"Loading {path}...")
        checkpoint = torch.load(path, map_location='cpu')
        state_dict = checkpoint['model_state_dict']
        
        if cnt == 0:
            for k, v in state_dict.items():
                avg_state_dict[k] = v.clone().to(torch.float64) # 使用双精度累加避免误差
        else:
            for k, v in state_dict.items():
                avg_state_dict[k] += v.to(torch.float64)
        cnt += 1
        
    # 计算平均值
    for k in avg_state_dict.keys():
        if avg_state_dict[k].is_floating_point():
            avg_state_dict[k] /= cnt
            avg_state_dict[k] = avg_state_dict[k].to(torch.float32) # 转回单精度
        else:
            # 对于非浮点数(如LongTensor buffer), 取最后一个模型的值 (通常不应该是参数)
            pass

    # 保存
    torch.save({'model_state_dict': avg_state_dict, 'epoch': 'averaged'}, output_path)
    print(f"平均模型已保存至: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Average last N checkpoints')
    parser.add_argument('--dir', type=str, default='./ckpts', help='Checkpoint directory')
    parser.add_argument('--last', type=int, default=10, help='Number of last checkpoints to average')
    parser.add_argument('--out', type=str, default='./ckpts/avg_model.pt', help='Output path')
    args = parser.parse_args()
    
    average_checkpoints(args.out, args.dir, args.last)
