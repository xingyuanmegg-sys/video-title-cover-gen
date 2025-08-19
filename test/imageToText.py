from transformers import pipeline

class ImageToDescription:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.captioner = pipeline("image-to-text", model=model_name)

    def generate_description(self, image_path):
        return self.captioner(image_path)[0]['generated_text']


if __name__=="__main__":
    image_path = "../result/output_cover.jpg"
    image_to_description = ImageToDescription()
    description = image_to_description.generate_description(image_path)
    print("Generated Description:", description)