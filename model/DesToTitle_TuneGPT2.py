# from transformers import GPT2LMHeadModel, GPT2Tokenizer
# import torch
#
# device = "cuda" if torch.cuda.is_available() else "cpu"
#
# tokenizer = GPT2Tokenizer.from_pretrained("D:\\SELF_LEARNING\\title_cover_gen\\title_cover_gen\\title_generator_tokenizer")
#
# model = GPT2LMHeadModel.from_pretrained("gpt2")
# model.load_state_dict(torch.load("model_parameters/final_model.pt"))
# model.to(device)
# model.eval()
#
# def generate_title(prompt, max_length=100):
#     input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
#     output = model.generate(
#         input_ids,
#         max_length=max_length,
#         num_return_sequences=1,
#         do_sample=True,
#         temperature=0.7,
#         pad_token_id=tokenizer.eos_token_id
#     )
#     return tokenizer.decode(output[0], skip_special_tokens=True)
#
# if __name__== '__main__':
#     description = "The camera glides smoothly over vibrant neon signs and busy crosswalks, capturing the essence of urban life. As the sun sets, the city transforms into a dazzling display of lights."
#     prompt = f"Here is a description: {description}\nTitle:"
#     print(generate_title(prompt))
# title_generator.py

from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch


class TitleGenerator:
    def __init__(self, model_path="D:\\SELF_LEARNING\\title_cover_gen\\title_cover_gen\\final_model.pt",
                 tokenizer_path="title_generator_tokenizer"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_path)
        self.model = GPT2LMHeadModel.from_pretrained("gpt2").to(self.device)
        self.model.load_state_dict(torch.load(model_path))
        self.model.to(self.device)
        self.model.eval()

    def generate(self, description, prompt_template=None, max_length=100, **kwargs):
        if prompt_template is None:
            prompt = f"Here is a description: {description}\nTitle:"
        else:
            prompt = prompt_template.format(description=description)

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        default_kwargs = {
            'max_length': max_length,
            'do_sample': True,
            'temperature': 0.7,
            'pad_token_id': self.tokenizer.eos_token_id
        }
        default_kwargs.update(kwargs)

        with torch.no_grad():
            output = self.model.generate(input_ids, **default_kwargs)

        full_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return full_text.replace(prompt, "").strip()

if __name__ == "__main__":
    tg=TitleGenerator()
    description = "The camera glides smoothly over vibrant neon signs and busy crosswalks, capturing the essence of urban life. As the sun sets, the city transforms into a dazzling display of lights."
    print(tg.generate(description))