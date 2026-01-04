import json
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from pathlib import Path
import numpy as np
import platform


def get_chinese_font_prop():
    """
    获取中文字体属性对象，不修改全局配置
    """
    system_name = platform.system()
    font_path = None

    if system_name == 'Windows':
        font_candidates = [
            r'C:\Windows\Fonts\msyh.ttc',
            r'C:\Windows\Fonts\simhei.ttf',
            r'C:\Windows\Fonts\simsun.ttc',
        ]
    else:  # Linux / MacOS
        font_candidates = [
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/truetype/arphic/uming.ttc',
            os.path.expanduser('~/.local/share/fonts/simhei.ttf'),
            os.path.expanduser('~/.local/share/fonts/msyh.ttc'),
        ]

    for path in font_candidates:
        if os.path.exists(path):
            font_path = path
            break

    if font_path:
        print(f"检测到中文字体: {font_path}")
        return fm.FontProperties(fname=font_path)
    else:
        print("未检测到常用中文字体文件，中文显示可能异常。")
        return None


# 获取字体属性对象
zh_font = get_chinese_font_prop()

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False


def plot_loss_comparison(loss_files, labels, save_path="./loss_comparison.png"):
    """
    绘制多个loss文件的对比图
    """
    plt.figure(figsize=(15, 10))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']

    for i, (loss_file, label) in enumerate(zip(loss_files, labels)):
        if os.path.exists(loss_file):
            with open(loss_file, 'r') as f:
                data = json.load(f)

            train_loss = data.get('train_loss', [])
            val_loss = data.get('val_loss', [])
            lr = data.get('lr', [])
            epochs = range(1, len(train_loss) + 1)
            color = colors[i % len(colors)]

            # 标签改为全角符号，确保中文字体能渲染
            ax1.plot(epochs, train_loss, color=color,
                     linestyle='-', label=f'{label}（训练）', alpha=0.8)
            ax1.plot(epochs, val_loss, color=color, linestyle='--',
                     label=f'{label}（验证）', alpha=0.8)
            ax2.plot(epochs, lr, color=color, label=label, alpha=0.8)
        else:
            print(f"文件不存在: {loss_file}")

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss Comparison')
    ax1.legend(prop=zh_font)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('Learning Rate Schedule Comparison')
    ax2.legend(prop=zh_font)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"对比图已保存到: {save_path}")


def plot_single_loss(loss_file, save_path=None):
    """
    绘制单个loss文件
    """
    if not os.path.exists(loss_file):
        print(f"文件不存在: {loss_file}")
        return

    with open(loss_file, 'r') as f:
        data = json.load(f)

    train_loss = data.get('train_loss', [])
    val_loss = data.get('val_loss', [])
    val_cer = data.get('val_cer', [])
    lr = data.get('lr', [])
    epochs = range(1, len(train_loss) + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))

    # 1. Loss 曲线
    ax1.plot(epochs, train_loss, 'b-', label='训练损失', linewidth=2)
    ax1.plot(epochs, val_loss, 'r--', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('损失', fontproperties=zh_font)
    ax1.set_title('训练与验证损失', fontproperties=zh_font)
    ax1.legend(prop=zh_font)
    ax1.grid(True, alpha=0.3)

    # 2. Accuracy 曲线
    if val_cer:
        val_acc = [(1 - c) * 100 for c in val_cer]
        ax2.plot(epochs, val_acc, 'm-', label='验证集准确率', linewidth=2)
        ax2.set_xlabel('Epoch')
        # 使用全角括号和全角百分号
        ax2.set_ylabel('准确率（％）', fontproperties=zh_font)
        ax2.set_title('验证集准确率', fontproperties=zh_font)
        ax2.legend(prop=zh_font)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(top=100)  # 设置纵轴最大值为 90
    else:
        ax2.text(0.5, 0.5, '暂无验证集 CER 数据', horizontalalignment='center',
                 verticalalignment='center', transform=ax2.transAxes, fontproperties=zh_font)
        ax2.set_title('验证集准确率', fontproperties=zh_font)

    # 3. Learning Rate 曲线
    ax3.plot(epochs, lr, 'g-', label='学习率', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('学习率', fontproperties=zh_font)
    ax3.set_title('学习率曲线', fontproperties=zh_font)
    ax3.legend(prop=zh_font)
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")

    plt.show()


def analyze_training_results(loss_file):
    """
    分析训练结果

    Args:
        loss_file: loss历史文件路径
    """
    if not os.path.exists(loss_file):
        print(f"文件不存在: {loss_file}")
        return

    with open(loss_file, 'r') as f:
        data = json.load(f)

    train_loss = data.get('train_loss', [])
    val_loss = data.get('val_loss', [])
    val_cer = data.get('val_cer', [])
    lr = data.get('lr', [])

    if not train_loss:
        print("没有找到loss数据")
        return

    print("=" * 50)
    print("训练结果分析")
    print("=" * 50)

    # 基本统计
    print(f"总训练轮数: {len(train_loss)}")
    print(f"最终训练loss: {train_loss[-1]:.4f}")
    print(f"最终验证loss: {val_loss[-1]:.4f}")

    if val_cer:
        final_cer = val_cer[-1]
        final_acc = (1 - final_cer) * 100
        best_cer = min(val_cer)
        best_acc = (1 - best_cer) * 100
        best_epoch = val_cer.index(best_cer) + 1

        print(f"最终验证CER: {final_cer:.4f} (Accuracy: {final_acc:.2f}%)")
        print(
            f"最佳验证CER: {best_cer:.4f} (Accuracy: {best_acc:.2f}%) [第 {best_epoch} 轮]")

    print(
        f"最佳验证loss: {min(val_loss):.4f} (第{val_loss.index(min(val_loss))+1}轮)")

    # 收敛分析
    if len(train_loss) > 10:
        recent_train = train_loss[-10:]
        recent_val = val_loss[-10:]

        train_trend = "下降" if recent_train[-1] < recent_train[0] else "上升"
        val_trend = "下降" if recent_val[-1] < recent_val[0] else "上升"

        print(f"最近10轮训练loss趋势: {train_trend}")
        print(f"最近10轮验证loss趋势: {val_trend}")

    # 过拟合检测
    if len(train_loss) > 5:
        train_val_gap = [t - v for t, v in zip(train_loss, val_loss)]
        avg_gap = np.mean(train_val_gap)
        print(f"训练验证loss平均差距: {avg_gap:.4f}")

        if avg_gap > 0.5:
            print("⚠️  可能存在过拟合现象")
        elif avg_gap < -0.1:
            print("⚠️  可能存在欠拟合现象")
        else:
            print("✅ 训练验证loss差距正常")

    print("=" * 50)


if __name__ == "__main__":
    # 示例用法

    # 1. 绘制单个loss文件
    loss_file = "./ckpts/loss_history.json"
    if os.path.exists(loss_file):
        plot_single_loss(loss_file, "./ckpts/loss_plot.png")
        analyze_training_results(loss_file)

    # 2. 比较多个不同学习率的训练结果
    # 假设您有多个不同学习率的训练结果
    loss_files = [
        "./ckpts/loss_history_lr1e-2.json",
        "./ckpts/loss_history_lr3e-3.json",
        "./ckpts/loss_history_lr5e-2.json"
    ]
    labels = ["LR=1e-2", "LR=3e-3", "LR=5e-2"]

    # 检查哪些文件存在
    existing_files = []
    existing_labels = []
    for f, l in zip(loss_files, labels):
        if os.path.exists(f):
            existing_files.append(f)
            existing_labels.append(l)

    if len(existing_files) > 1:
        plot_loss_comparison(existing_files, existing_labels,
                             "./ckpts/loss_comparison.png")
    else:
        print("需要至少两个loss文件才能进行对比")
