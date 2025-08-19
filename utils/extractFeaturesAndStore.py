import pandas as pd
import cv2
import torch
from transformers import AutoTokenizer
import numpy as np
import os
from tqdm import tqdm




#1. 视觉特征提取
from torchvision.models import resnet50
from torchvision import transforms

# 加载预训练ResNet
visual_model = resnet50(pretrained=True)
visual_model = torch.nn.Sequential(*(list(visual_model.children())[:-1]))  # 移除最后一层
visual_model.eval()

# 图像预处理
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_visual_features(frames):
    features = []
    for frame in frames:
        frame_tensor = preprocess(frame).unsqueeze(0)
        with torch.no_grad():
            feature = visual_model(frame_tensor)
        features.append(feature.squeeze())
    return torch.stack(features)  # [num_frames, feature_dim]


def extract_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=np.int32)

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()
    return np.array(frames)

def extract_visual_features(frames):
    features = []
    for frame in frames:
        frame_tensor = preprocess(frame).unsqueeze(0)
        with torch.no_grad():
            feature = visual_model(frame_tensor)
        features.append(feature.squeeze())
    return torch.stack(features)  # [num_frames, feature_dim]

def save_video_features(video_path, save_dir="video_features"):
    """提取单个视频特征并存储"""
    os.makedirs(save_dir, exist_ok=True)
    video_id_recorded = []

    # 1. 提取视频帧
    frames = extract_frames(video_path)  # 使用你原有的extract_frames函数

    # 2. 提取视觉特征
    features = extract_visual_features(frames)  # 使用你原有的extract_visual_features

    # 3. 存储特征（以视频文件名作为ID）
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    torch.save(features, os.path.join(save_dir, f"{video_id}.pt"))

    print(f"Saved features for {video_id} at {save_dir}/{video_id}.pt")
    video_id_recorded.append(video_id)

    return features

if __name__=="__main__":
    # 示例视频路径
    import os
    directory="youtube_videos"
    for filename in os.listdir(directory):
        if filename.endswith(".mp4"):
            video_path = os.path.join(directory, filename)
            features = save_video_features(video_path)
            print(f"Features for {filename} extracted and saved.")
            # 打印特征形状
            print(f"Extracted features shape: {features.shape}")
