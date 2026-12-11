import time
from torch import nn
import torch
import matplotlib.pyplot as plt
from data_generation0409 import mmf_rebuilt_image_relative_phase
import numpy as np
from corr_coeff import corr2_torch
from config import device
threshold = 0.99
from torchvision import models
criterion = nn.MSELoss()

class MTNet(nn.Module):
    def __init__(self, num_modes, image_size):
        super(MTNet, self).__init__()
        self.image_size = image_size
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.predictor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (image_size // 4) ** 2, 512),
            nn.ReLU(),
            nn.Linear(512, num_modes * 2 - 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.predictor(x)
        return x

def infer_model_single(model, dataloader):
    model.eval()
    all_preds = []
    total_time = 0.0

    with torch.no_grad():
        for inputs, _ in dataloader:
            inputs = inputs.to(device)  # [1, C, H, W]，单张
            start_time = time.time()
            outputs = model(inputs)
            elapsed_time = time.time() - start_time

            total_time += elapsed_time
            all_preds.append(outputs.cpu())

    all_preds = torch.cat(all_preds, dim=0)  # [num_samples, num_classes]
    avg_time_per_image = total_time / len(dataloader)

    print(f"Total inference time: {total_time:.4f} seconds")
    print(f"Average inference time per image: {avg_time_per_image:.6f} seconds")
    return all_preds, avg_time_per_image

def infer_model(model, data_loader):
    model.eval()  # 设为评估模式
    all_outputs = []

    start_time = time.time()  # 记录推理开始时间

    with torch.no_grad():
        for inputs in data_loader:
            # 如果 data_loader 返回的是 (inputs, labels)，我们只取 inputs
            if isinstance(inputs, (list, tuple)):
                inputs = inputs[0]
            inputs = inputs.to(device)
            print(inputs.shape)

            outputs = model(inputs)
            all_outputs.append(outputs.cpu())  # 统一放到CPU上

    end_time = time.time()
    total_time = end_time - start_time

    # 合并所有批次
    all_outputs = torch.cat(all_outputs, dim=0)

    print(f"Total inference time: {total_time:.4f} seconds")
    print(f"Inference speed: {total_time / len(all_outputs):.6f} seconds per sample")

    return all_outputs, total_time

def train_model_i_to_i(model, train_loader, criterion, optimizer, scheduler, image_data_train,
                       number_of_modes, mmf_modes, image_size, num_epochs, model_type):
    total_epochs_start_time = time.time()  # 记录整个训练开始的时间
    train_losses = []
    val_losses = []
    threshold_reached = False  # 更新标记以避免重复打印
    epoch_details = []

    for epoch in range(num_epochs):
        epoch_start_time = time.time()  # 记录每个epoch开始的时间
        # 训练阶段
        model.train()
        train_loss = 0.0
        correlations = []
        for inputs, _ in train_loader:
            inputs = inputs.to(device)
            optimizer.zero_grad()
            predicted_weights = model(inputs)  # 预测MMF权重
            _, reconstructed_imgs, _, _, _ = mmf_rebuilt_image_relative_phase(predicted_weights, image_data_train,
                                                                                 number_of_modes, mmf_modes, device,
                                                                                 image_size, model_type)  # 使用预测的权重重建图像
            loss = criterion(reconstructed_imgs, inputs)  # 计算重建图像与原图之间的损失
            # if model_type != "MTNet_i_to_i_original":
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

            # 计算当前批次的图像相关系数
            correlation = corr2_torch(reconstructed_imgs, inputs)
            correlations.append(correlation.item())
            print(f'Epoch {epoch + 1}, Batch: Current Correlation: {correlation:.4f}. Loss{loss:.4f}.')

            # 检查是否达到阈值
            if correlation >= threshold and not threshold_reached:
                print(f"------------Correlation threshold of {threshold} reached at epoch {epoch + 1}.------------")
                threshold_reached = True  # 更新标记以避免重复打印

        # 计算平均损失
        train_loss = train_loss / len(train_loader.dataset)
        train_losses.append(train_loss)
        average_correlation = sum(correlations) / len(correlations)
        # val_losses.append(val_loss)
        scheduler.step()

        if (epoch + 1) % 100 == 0 or epoch == 0:
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            total_time_elapsed = epoch_end_time - total_epochs_start_time
            average_epoch_duration = total_time_elapsed / (epoch + 1)
            estimated_remaining_time = average_epoch_duration * (num_epochs - epoch - 1)

            print(
                f"Epoch {epoch + 1}/{num_epochs} 完成，用时: {epoch_duration / 60:.2f}分钟。预计还需: {estimated_remaining_time / 60:.2f}分钟")
            print(f'Epoch {epoch + 1} \t Training Loss: {train_loss:.6f} \t ')

        # 保存epoch的详细信息
        epoch_details.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "average_correlation": average_correlation,
            "epoch_duration_minutes": epoch_duration / 60,
            "estimated_remaining_minutes": estimated_remaining_time / 60
        })
    return train_losses, val_losses, epoch_details


def plot_losses(train_losses, val_losses, model_name):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Training and Validation Losses for {model_name}')
    plt.ylim(0, 0.2)

    # 保存图像到文件，文件名基于模型名称
    plt.savefig(f'{model_name}_losses.png')
    plt.close()  # 关闭图形，防止在后台占用资源
    # plt.show()

