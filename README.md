# Set up
run fineTuneGPT to generate tuned model paras named 'final_model.pt'

unzip "title_generator_tokenizer.zip"

pip install -r requirements.txt

python main.py

# File Description

models:
video-to-description: VToDes
description-to-title: DesToTitle_Bart,DesToTitle_TuneGPT2,DesToTitle_Pega
cover generation: coverKeyFrameGen, coverGeneratorKeyFrameModel, cover_stablediffusionbased_gen

# Training Model Description

## **Title Generation**

model1: 

(自回归)

Train and fine-tune an autoregressive language generation model to understand the linguistic patterns that create engaging video titles.

Use **GPT-2** (Generative Pre-trained Transformer 2) model, a large language model based on the Transformer architecture developed by OpenAI.

Employ **autoregressive generation** (generating text one token at a time).

Use **AdamW optimizer** for model fine-tuning.

Implement **linear learning rate warmup schedule**.

The evaluation metric is **cross-entropy loss**.



model2: 

Train a model to extract features from video information and metadata, forming relevant feature prefixes, which can then be fine-tuned with a pre-trained GPT model.

Main Models:

- BERT Model: Used for text feature extraction (BERT-base-uncased)
- GPT-2 Model: Used as a language model for title generation (gpt2)
- CLIP Model: Although not directly loaded in the code, it utilizes pre-extracted CLIP visual features.

Key Technologies:

- Feature Engineering:
  - Logarithmic normalization of numerical features (such as views/likes)
  - One-hot encoding of categorical features (category_id)
  - Text length features (number of tags)
- Multimodal Feature Fusion: Integrating visual, textual, and metadata features
- Transfer Learning: Using pre-trained BERT and GPT-2 models
- Conditional Text Generation: Generating titles based on multimodal input

## Cover Generation

Method1: Key Frame Selection

Model Used: CLIP Model (from OpenAI)
To compute the semantic relevance between images and titles (through zero-shot image classification tasks)

Key steps:

- Key Frame Extraction
  - Based on frame-to-frame differences (cv2.absdiff)
- Image Quality Assessment
  - Color Richness, Contrast, Brightness Uniformity, Edge Density
  - Title Relevance



Method2: Based on Diffusion Models

Technique: Prompt Engineering



## Data Preprocessing

Performs video content analysis by extracting frames from YouTube videos and generating feature representations using the CLIP (Contrastive Language-Image Pretraining) model. 

![img](https://lh7-rt.googleusercontent.com/slidesz/AGV_vUcxXakigaV3_0S8Lg1g8efd-fWZ5GxfeOOSZpOMesZcTT_BmRBpcX6royYa3N_moSKDxY5VIsDZrS6xDR7jJNTLA2EpcflbDrKXaoxdoe7636nwyMQ7rWw0ERGmWWdpbGY9O5e-Vw=s2048?key=GUCkq5LTKq4iok7Hgz_5tGuu)【Dataset we use: Trending YouTube Video Statistics 
retrieved fromhttps://www.kaggle.com/datasets/datasnaek/youtube-new 】

Key Features:

1. **YouTube Video Processing**: Handles video downloading and frame extraction
2. **CLIP Visual Features**: Uses state-of-the-art vision-language model for content understanding
3. **Data Management**: Stores results in CSV with both batch and append modes
4. **Error Resilience**: Comprehensive error handling and cleanup
5. **Hardware Optimization**: Automatically leverages GPU acceleration when available

(Because the video content if download to the local will cost much space. therefore, we use the `yt_dlp` to help us 【speed is relatively slow】) 







