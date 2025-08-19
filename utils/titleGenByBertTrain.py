import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import BertModel, BertTokenizer


# Initialize bert model and tokenizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
bert_model = BertModel.from_pretrained('bert-base-uncased')
bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model.to(device)

def extract_bert_features(text, max_length=128):
    #extract BERT features from description
    if pd.isna(text) or not text.strip():
        return torch.zeros(768)

    inputs = bert_tokenizer(
        text,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    ).to(device)

    with torch.no_grad():
        outputs = bert_model(**inputs)

    return outputs.last_hidden_state[:, 0, :].squeeze().cpu()

df = pd.read_csv('sampled_500_videos.csv')  # include video_id, title, views
clip_features_df = pd.read_csv('video_features.csv')  # include frame_features

merged_df = pd.merge(df, clip_features_df, left_on='video_id', right_on='url', how='inner')

from transformers import BertModel, BertTokenizer

def preprocess_metadata(df):
    # numerical features normalization
    numeric_cols = ['views', 'likes', 'dislikes', 'comment_count']
    df[numeric_cols] = np.log1p(df[numeric_cols])
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    category_encoder = OneHotEncoder(sparse=False)
    category_features = category_encoder.fit_transform(df[['category_id']])

    desc_bert_features = np.stack(df['description'].apply(extract_bert_features).astype(np.float32))
    tags_features = df['tags'].apply(lambda x: len(str(x).split('|')) if pd.notna(x) else 0)

    metadata_features = np.hstack([
        df[numeric_cols].values,
        category_features,
        tags_features.values.reshape(-1, 1),
        desc_bert_features
    ])

    return metadata_features


metadata_features = preprocess_metadata(merged_df)
def parse_clip_features(feature_str):
    return np.fromstring(feature_str, sep=',')



#feature fusion
class FeatureFusionModel(torch.nn.Module):
    def __init__(self,
                 clip_feature_dim=512,
                 bert_feature_dim=768,
                 metadata_feature_dim=None,  # 其他元数据特征维度自动计算
                 hidden_dim=256):
        super().__init__()

        self.visual_proj = torch.nn.Linear(clip_feature_dim, hidden_dim)
        self.metadata_proj = torch.nn.Linear(metadata_feature_dim, hidden_dim)

        if metadata_feature_dim and metadata_feature_dim > 0:
            self.metadata_proj = torch.nn.Linear(metadata_feature_dim, hidden_dim)
            self.use_metadata = True
        else:
            self.use_metadata = False

        # fusion layer
        fusion_input_dim = hidden_dim * (2 + int(self.use_metadata))
        self.fusion = torch.nn.Linear(fusion_input_dim, hidden_dim)

    def forward(self, visual_input, metadata_input):
        visual_emb = torch.relu(self.visual_proj(visual_input))
        metadata_emb = torch.relu(self.metadata_proj(metadata_input))
        fused = torch.cat([visual_emb, metadata_emb], dim=-1)
        return torch.relu(self.fusion(fused))


class VideoTitleGenerator(torch.nn.Module):
    def __init__(self, fusion_model, gpt_model_name='gpt2'):
        super().__init__()
        self.fusion_model = fusion_model
        self.gpt = GPT2LMHeadModel.from_pretrained(gpt_model_name)
        self.tokenizer = GPT2Tokenizer.from_pretrained(gpt_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.feature_proj = torch.nn.Linear(256, self.gpt.config.n_embd)

    def forward(self, visual_features, text_features,metadata_features, input_ids, attention_mask=None, labels=None):
        # feature projection
        fused_features = self.fusion_model(
            visual_features,
            text_features,
            metadata_features
        )

        # project to text space
        prefix_emb = self.feature_proj(fused_features).unsqueeze(1)

        # GPT input embedding
        input_embeds = self.gpt.transformer.wte(input_ids)
        combined_embeds = torch.cat([prefix_emb, input_embeds], dim=1)

        # modify attention mask
        if attention_mask is not None:
            prefix_mask = torch.ones(attention_mask.size(0), 1).to(attention_mask.device)
            combined_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        else:
            combined_mask = None


        return self.gpt(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=labels
        )

# training start:
from torch.utils.data import Dataset, DataLoader


class VideoDataset(Dataset):
    def __init__(self, clip_features, bert_features, metadata_features, titles, tokenizer, max_length=30):
        self.clip_features = clip_features
        self.bert_features = bert_features
        self.metadata_features = metadata_features
        self.titles = titles
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.titles[idx]),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'visual_features': torch.tensor(self.clip_features[idx], dtype=torch.float32),
            'text_features': torch.tensor(self.bert_features[idx], dtype=torch.float32),
            'metadata_features': torch.tensor(self.metadata_features[idx], dtype=torch.float32),
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze()
        }




# Initialize
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
clip_features= np.vstack(merged_df['frame_features'].apply(parse_clip_features))
text_features= np.vstack(merged_df['description'].apply(extract_bert_features).astype(np.float32))
metadata_features= np.vstack(merged_df['metadata_features'].apply(lambda x: np.fromstring(x, sep=',')))

dataset = VideoDataset(clip_features, text_features,metadata_features, merged_df['title'], tokenizer)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

fusion_model = FeatureFusionModel().to(device)
model = VideoTitleGenerator(fusion_model).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    total_loss = 0

    for batch in dataloader:
        optimizer.zero_grad()

        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**inputs)

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f'Epoch {epoch + 1}, Loss: {total_loss / len(dataloader)}')


def generate_title(model, visual_feature, text_feature, metadata_feature=None):
    model.eval()

    # READY FOR INPUT
    visual_input = torch.tensor(visual_feature).unsqueeze(0).to(device)
    text_input = torch.tensor(text_feature).unsqueeze(0).to(device)
    meta_input = torch.tensor(metadata_feature).unsqueeze(0).to(device) if metadata_feature is not None else None

    # gen
    input_ids = torch.tensor([[model.tokenizer.eos_token_id]]).to(device)

    for _ in range(30):  # max_length
        with torch.no_grad():
            outputs = model(
                visual_input,
                text_input,
                meta_input,
                input_ids=input_ids
            )

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)
        input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

        if next_token.item() == model.tokenizer.eos_token_id:
            break

    return model.tokenizer.decode(input_ids[0], skip_special_tokens=True)