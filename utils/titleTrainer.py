import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, GPT2LMHeadModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
import os
from tqdm import tqdm
from torch import nn

CSV_PATH = "success_titles.csv"
FEATURE_DIR = "../video_features"
os.makedirs(FEATURE_DIR, exist_ok=True)

df = pd.read_csv("../data_used/output.csv")

tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token  # 设置pad token

if 'tokenized_titles' not in df.columns:
    print("Tokenizing titles...")

    def tokenize_title(title):
        return tokenizer(
            title,
            padding="max_length",
            truncation=True,
            max_length=30,
            return_tensors="pt"
        )

    # 存储为可序列化的格式
    df['tokenized_titles'] = df['title'].apply(
        lambda x: {
            'input_ids': tokenize_title(x)['input_ids'][0].tolist(),
            'attention_mask': tokenize_title(x)['attention_mask'][0].tolist()
        }
    )
    df.to_csv('output_with_tokens.csv', index=False) #save the tokenized titles

class VideoFeatureDataset(Dataset):
    def __init__(self, dataframe, feature_dir="video_features"):
        self.df = dataframe
        self.feature_dir = feature_dir

        self.valid_indices = [
            idx for idx, row in self.df.iterrows()
            if os.path.exists(os.path.join(feature_dir, f"{row['video_id']}.pt"))
        ]
        print(f"Found {len(self.valid_indices)} valid samples")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        row = self.df.iloc[real_idx]
        features = torch.load(os.path.join(self.feature_dir, f"{row['video_id']}.pt"))

        title_tokens = row['tokenized_titles']
        if isinstance(title_tokens, str):
            import ast
            title_tokens = ast.literal_eval(title_tokens)

        return {
            'visual_features': features.float(),
            'input_ids': torch.tensor(title_tokens['input_ids']),
            'attention_mask': torch.tensor(title_tokens['attention_mask'])
        }

class VideoCaptionModel(nn.Module):
    def __init__(self, visual_feature_dim=2048):
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Linear(visual_feature_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512)
        )

        self.text_decoder = GPT2LMHeadModel.from_pretrained('gpt2')
        self.text_decoder.resize_token_embeddings(len(tokenizer))

        self.visual_projection = nn.Linear(512, self.text_decoder.config.n_embd)

    def forward(self, visual_features, input_ids=None, attention_mask=None, labels=None):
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

def collate_fn(batch):
    return {
        'visual_features': torch.stack([x['visual_features'] for x in batch]),
        'input_ids': torch.stack([x['input_ids'] for x in batch]),
        'attention_mask': torch.stack([x['attention_mask'] for x in batch])
    }

if __name__ == "__main__":
    # 初始化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoCaptionModel().to(device)

    # 数据集和数据加载器
    train_dataset = VideoFeatureDataset(df)
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )

    optimizer = AdamW(model.parameters(), lr=5e-5)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=100,
        num_training_steps=len(train_loader) * 10
    )

    for epoch in range(10):
        model.train()
        epoch_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            optimizer.zero_grad()

            inputs = {
                'visual_features': batch['visual_features'].to(device),
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device)
            }
            outputs = model(**inputs)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            print(f"Batch Loss: {loss.item():.4f}")

        print(f"Epoch {epoch + 1}, Average Loss: {epoch_loss / len(train_loader):.4f}")
        torch.save(model.state_dict(), f"model_epoch_{epoch + 1}.pt")