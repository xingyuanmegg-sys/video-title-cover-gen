from transformers import PegasusForConditionalGeneration, PegasusTokenizer
import torch


def genTitle(description):
    model_name = "google/pegasus-xsum"
    tokenizer = PegasusTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PegasusForConditionalGeneration.from_pretrained(model_name).to(device)
    inputs = tokenizer(description, truncation=True, return_tensors="pt").to(device)

    title_ids = model.generate(
        **inputs,
        max_length=20,
        min_length=5,
        num_beams=4,
        early_stopping=True,
    )

    title = tokenizer.decode(title_ids[0], skip_special_tokens=True)
    return title


if __name__== "__main__":
    description = "The camera glides smoothly over vibrant neon signs and busy crosswalks, capturing the essence of urban life. As the sun sets, the city transforms into a dazzling display of lights."
    title = genTitle(description)
