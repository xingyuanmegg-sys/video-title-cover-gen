import pandas as pd
import cv2
import torch
from datasets import Dataset
from transformers import AutoTokenizer
import numpy as np
import os
from tqdm import tqdm
from transformers import GPT2Config, GPT2LMHeadModel

# 1. 修改配置以启用交叉注意力
config = GPT2Config.from_pretrained("gpt2", add_cross_attention=True)
 # 关键设置

# 2. 使用修改后的配置加载模型
text_decoder = GPT2LMHeadModel.from_pretrained("gpt2", config=config)
print(text_decoder.config)

# 配置参数
CSV_PATH = "success_titles.csv"
VIDEO_DIR = "../youtube_videos"
FEATURE_DIR = "../video_features"  # 存储特征的目录
BATCH_SIZE = 20  # 每次处理的视频数量（根据内存调整）

# 创建特征存储目录
os.makedirs(FEATURE_DIR, exist_ok=True)
df = pd.read_csv('../data_used/output.csv')
# 分批处理函数

#现在我已经得到了关于视频特征的提取和其对应的title

df = df.dropna(subset=['title'])  # 删除空标题
df['title'] = df['title'].astype(str)  # 强制转换为字符串

# 文本tokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
def tokenize_title(title):
    return tokenizer(
        title,
        padding='max_length',
        truncation=True,
        max_length=30,
        return_tensors='pt'
    )

# 应用tokenizer（确保输入是字符串）
df['tokenized_titles'] = df['title'].apply(tokenize_title)
#特征提取

# 特征提取阶段



# 修改Dataset类加载预提取特征
class FeatureDataset(Dataset):
    def __init__(self, dataframe, features_dir="video_features"):
        self.df = dataframe
        self.features_dir = features_dir
        self.valid_indices = [
            idx for idx, row in dataframe.iterrows()
            if os.path.exists(os.path.join(features_dir, f"{row['video_id']}.pt"))
               and isinstance(row['title'], str)
        ]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        video_id = self.df.iloc[idx]['video_id']
        features_path = os.path.join(self.features_dir, f"{video_id}.pt")
        visual_features = torch.load(features_path)
        title_tokens = self.df.iloc[idx]['tokenized_titles']

        return {
            'visual_features': visual_features,
            'input_ids': title_tokens['input_ids'].squeeze(0),
            'attention_mask': title_tokens['attention_mask'].squeeze(0)
        }

#模型
#视频编码-标题解码模型
import torch.nn as nn
from transformers import GPT2LMHeadModel


# class VideoCaptionModel(nn.Module):
#     def __init__(self, visual_feature_dim=2048, text_model_name='gpt2'):
#         super().__init__()
#         self.visual_encoder = nn.Sequential(
#             nn.Linear(visual_feature_dim, 512),
#             nn.ReLU(),
#             nn.LayerNorm(512)
#         )
#         self.text_decoder = GPT2LMHeadModel.from_pretrained(text_model_name)
#         self.text_decoder.resize_token_embeddings(len(tokenizer))  # 适配我们的tokenizer
#
#         # 交叉注意力投影
#         self.visual_projection = nn.Linear(512, self.text_decoder.config.n_embd)
#
#     def forward(self, visual_features, input_ids, attention_mask):
#         # visual_features: [batch_size, num_frames, visual_feature_dim]
#         batch_size = visual_features.size(0)
#
#         # 编码视觉特征
#         visual_embeds = self.visual_encoder(visual_features)  # [batch_size, num_frames, 512]
#         visual_embeds = self.visual_projection(visual_embeds)  # [batch_size, num_frames, text_emb_dim]
#
#         # 准备decoder输入
#         decoder_outputs = self.text_decoder(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             encoder_hidden_states=visual_embeds,
#             encoder_attention_mask=torch.ones(visual_embeds.shape[:2], device=visual_embeds.device),
#             labels=input_ids
#         )
#
#         return decoder_outputs
class VideoCaptionModel(nn.Module):
    def __init__(self, visual_feature_dim=2048, text_model_name='gpt2'):
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Linear(visual_feature_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512)
        )

        # 修改1：启用交叉注意力
        config = GPT2Config.from_pretrained(text_model_name)
        config.add_cross_attention = True
        self.text_decoder = GPT2LMHeadModel.from_pretrained(text_model_name, config=config)

        # 修改2：调整投影层维度
        self.visual_projection = nn.Linear(512, config.n_embd)

    def forward(self, visual_features, input_ids, attention_mask):
        visual_embeds = self.visual_encoder(visual_features)
        visual_embeds = self.visual_projection(visual_embeds)

        outputs = self.text_decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=visual_embeds,
            encoder_attention_mask=torch.ones(visual_embeds.shape[:2], device=visual_embeds.device),
            labels=input_ids
        )
        return outputs

from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
import os


class VideoFeatureDataset(Dataset):
    def __init__(self, dataframe, feature_dir="video_features"):
        """
        Args:
            dataframe: 包含video_id和tokenized_title的DataFrame
            feature_dir: 存储.pt特征文件的目录
        """
        self.df = dataframe
        self.feature_dir = feature_dir

        # 验证特征文件是否存在
        self.valid_indices = [
            idx for idx, row in self.df.iterrows()
            if os.path.exists(os.path.join(feature_dir, f"{row['video_id']}.pt"))
        ]
        print(f"Found {len(self.valid_indices)} valid video features")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        video_id = self.df.iloc[real_idx]['video_id']

        # 从磁盘加载预提取特征
        features = torch.load(os.path.join(self.feature_dir, f"{video_id}.pt"))

        # 获取对应的标题token
        title_tokens = self.df.iloc[real_idx]['tokenized_titles']

        return {
            'visual_features': features,  # 已存储的特征 [num_frames, feature_dim]
            'input_ids': title_tokens['input_ids'].squeeze(0),
            'attention_mask': title_tokens['attention_mask'].squeeze(0)
        }


# 初始化
model = VideoCaptionModel().cuda()
train_dataset = VideoFeatureDataset(df)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True,num_workers=4,pin_memory=True)

# 优化器
optimizer = AdamW(model.parameters(), lr=5e-5)
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=100, num_training_steps=len(train_loader) * 10
)
def collate_fn(batch):
    return {
        'visual_features': torch.stack([x['visual_features'] for x in batch]),
        'input_ids': torch.stack([x['input_ids'] for x in batch]),
        'attention_mask': torch.stack([x['attention_mask'] for x in batch])
    }

# 损失函数
#criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

if __name__ == "__main__":
    for epoch in range(10):
        model.train()
        total_loss = 0

        for batch in train_loader:
            optimizer.zero_grad()

            visual_features = batch['visual_features'].cuda()
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()

            outputs = model(visual_features, input_ids, attention_mask)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {total_loss / len(train_loader)}")

        # 保存检查点
        torch.save(model.state_dict(), f"model_epoch_{epoch}.pt")