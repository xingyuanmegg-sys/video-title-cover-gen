from transformers import pipeline

def genTitleByBart(description):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    title = summarizer(description, max_length=15, min_length=5, do_sample=False)[0]['summary_text']
    return title

if __name__ == '__main__':
    description = "The camera glides smoothly over vibrant neon signs and busy crosswalks, capturing the essence of urban life. As the sun sets, the city transforms into a dazzling display of lights."
    title = genTitleByBart(description)
    print("Generated Title:", title)