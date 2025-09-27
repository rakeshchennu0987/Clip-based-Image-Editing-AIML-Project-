import gradio as gr
import torch
import numpy as np
from PIL import Image
import yaml
import clip
from trainer.cocoop import CustomCLIP

class Predictor:
    def __init__(self, config_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model = self.clip_model.float().to(self.device)

        self.attri_embed = torch.from_numpy(np.load('./attributes/attribute_pacs.npy')).to(self.device).float()
        self.mask_embed = torch.from_numpy(np.load('./attributes/masks_pacs.npy')).to(self.device).bool()

        self.class_names = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "unknown"]
        self.domain_names = ["art_painting", "cartoon", "photo", "sketch"]

        self.models = {}
        for domain in self.domain_names:
            model = CustomCLIP(
                classnames=self.class_names,
                domainnames=self.domain_names,
                clip_model=self.clip_model,
                config=self.config
            ).to(self.device)
            model_path = f"./test_models/pacs/{domain}ours.pth"
            model.load_state_dict(torch.load(model_path, map_location=self.device), strict=False)
            model.eval()
            self.models[domain] = model

    def preprocess_image(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        return self.preprocess(image).unsqueeze(0).to(self.device)

    def predict(self, image):
        image_tensor = self.preprocess_image(image)
        dummy_label = torch.zeros(1, dtype=torch.long).to(self.device)

        avg_probs = torch.zeros(len(self.class_names), device=self.device)
        for model in self.models.values():
            with torch.no_grad():
                output, _ = model(image_tensor, self.attri_embed, self.mask_embed, dummy_label)
                class_probs = torch.softmax(output, dim=1).squeeze(0)
                avg_probs += class_probs

        avg_probs /= len(self.models)
        confidences = {name: float(avg_probs[i]) for i, name in enumerate(self.class_names)}
        return confidences


def create_gradio_interface():
    predictor = Predictor(config_path="./configs/pacs.yaml")

    with gr.Blocks(css="""
        .gradio-container {max-width: 900px; margin: auto;}
        .title {text-align: center; font-size: 32px; font-weight: bold; margin-bottom: 10px;}
        .subtitle {text-align: center; font-size: 16px; color: #555; margin-bottom: 30px;}
        .image-box {border: 2px solid #ddd; border-radius: 10px; padding: 10px;}
        .output-card {background: #f9f9f9; padding: 20px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.05);}
        .button {background: #4CAF50; color: white; font-weight: bold;}
    """) as demo:

        gr.Markdown('<div class="title">PACS Image Classifier</div>')
        gr.Markdown('<div class="subtitle">Upload an image and get the predicted class label. Model is trained across multiple domains (art, sketch, photo, cartoon).</div>')

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(label="Upload Image", type="pil", elem_classes="image-box")
                submit_btn = gr.Button("Classify", elem_classes="button")
            with gr.Column(scale=1):
                class_output = gr.Label(num_top_classes=3, label="Prediction", elem_classes="output-card")

        submit_btn.click(
            fn=predictor.predict,
            inputs=image_input,
            outputs=class_output
        )

    return demo

if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch()
