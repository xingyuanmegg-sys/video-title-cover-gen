import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
import pandas as pd
from tqdm import tqdm

# 1. data preparation
df = pd.read_csv('/title_cover_gen/datasets/USvideos.csv')
df['success_score'] = (df['likes'] + df['comment_count']) / df['views']  # 示例成功指标


top_titles = df.sort_values('success_score', ascending=False).head(10000)['title']

# slice the daaset
train_titles, val_titles = train_test_split(top_titles, test_size=0.2, random_state=42)

# 2. Initialize tokenizer and model
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token  # 使用eos_token作为pad_token

model = GPT2LMHeadModel.from_pretrained('gpt2')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)


# 3. data encode and DataLoader preparation
def encode_titles(titles, tokenizer, max_length=32):
    encodings = tokenizer(
        list(titles),
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )
    return encodings


train_encodings = encode_titles(train_titles, tokenizer)
val_encodings = encode_titles(val_titles, tokenizer)


class TitleDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.input_ids = encodings['input_ids']
        self.attention_mask = encodings['attention_mask']

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels': self.input_ids[idx]  # 对于语言模型，labels通常就是input_ids
        }

    def __len__(self):
        return len(self.input_ids)


train_dataset = TitleDataset(train_encodings)
val_dataset = TitleDataset(val_encodings)

batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# 4. set training parameters
epochs =10
learning_rate = 5e-5
warmup_steps = 500
total_steps = len(train_loader) * epochs

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)


# 5. training loop
def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        scheduler.step()

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    return avg_loss


# 6. train begin
best_val_loss = float('inf')
for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")

    # train
    train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
    print(f"Train Loss: {train_loss:.4f}")

    # validation
    val_loss = evaluate(model, val_loader, device)
    print(f"Validation Loss: {val_loss:.4f}")

    # save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), f"best_model_epoch{epoch}.pt")
        print("Saved best model!")

# 7. save final model
torch.save(model.state_dict(), "../data_used/model_parameters/final_model.pt")
tokenizer.save_pretrained("./title_generator_tokenizer")


# 8. example title generation
def generate_title(prompt, model, tokenizer, device, max_length=32):
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Load the best model
    model.load_state_dict(torch.load("../data_used/model_parameters/final_model.pt"))
    model.to(device)
    # test
    print("\nGenerated Titles:")
    print(generate_title("How to learn", model, tokenizer, device))
    print(generate_title("Best ways to", model, tokenizer, device))
    print(generate_title("Tutorial on", model, tokenizer, device))
    print(generate_title("we", model, tokenizer, device))



