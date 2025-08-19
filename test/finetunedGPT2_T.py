import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tokenizer = GPT2Tokenizer.from_pretrained('../title_generator_tokenizer')

model = GPT2LMHeadModel.from_pretrained('gpt2')

model.load_state_dict(torch.load('../data_used/model_parameters/final_model.pt', map_location=device))
model = model.to(device)
model.eval()
original_model= GPT2LMHeadModel.from_pretrained('gpt2')
original_model=original_model.to(device)
original_model.eval()


# test
def generate_title(prompt, max_length=32):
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



if __name__ == '__main__':
    test_prompts = [
        "car",
        "Best way to",
        "Tutorial on",
        "We should",
        "Top 5 tips for"
    ]

    for prompt in test_prompts:
        print(f"Prompt: {prompt}")
        print(f"Generated: {generate_title(prompt)}\n")
