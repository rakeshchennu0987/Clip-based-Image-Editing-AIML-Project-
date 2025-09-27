import gradio as gr
import torch
from PIL import Image
from transformers import CLIPTokenizer, CLIPTextModel, CLIPModel, CLIPImageProcessor
from diffusers import StableDiffusionPipeline, AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from prompt_clip import CLIPVisionModelWithPrompt  # Assuming you have this module
import os



# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pretrained_path = "runwayml/stable-diffusion-v1-5"  # Replace with yours
clip_path = "openai/clip-vit-large-patch14"         # Replace with yours

from transformers import CLIPFeatureExtractor
feature_extractor = CLIPFeatureExtractor.from_pretrained(clip_path)

# Load models
print("Loading models...")
tokenizer = CLIPTokenizer.from_pretrained(pretrained_path, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(pretrained_path, subfolder="text_encoder", torch_dtype=torch.float16).to(device)
vae = AutoencoderKL.from_pretrained(pretrained_path, subfolder="vae", torch_dtype=torch.float32).to(device)
unet = UNet2DConditionModel.from_pretrained(pretrained_path, subfolder="unet", torch_dtype=torch.float16).to(device)

pipe = StableDiffusionPipeline(
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    unet=unet,
    scheduler=DDPMScheduler.from_pretrained(pretrained_path, subfolder="scheduler"),
    feature_extractor=feature_extractor,  # <-- Add this line
    safety_checker=None,
    requires_safety_checker=False,
).to(device)


pipe.enable_attention_slicing()
pipe.enable_xformers_memory_efficient_attention()

clip_model = CLIPModel.from_pretrained(clip_path, torch_dtype=torch.float16).to(device)
clip_for_inverse_matrix = clip_model.vision_model.to(device)
image_processor = CLIPImageProcessor.from_pretrained(clip_path)

# Projections
text_proj = clip_model.text_projection.weight.to(device)
inv_text = torch.linalg.pinv(text_proj.float(), atol=0.3).to(device)
visual_projection = clip_model.visual_projection.weight.to(device)

@torch.no_grad()
def generate_fusion(image: Image.Image, prompt: str, edit: bool = True, alpha: float = 0.1, resolution: int = 384):
    # Tokenize prompt
    inputs = tokenizer(prompt, padding="max_length", truncation=True, return_tensors="pt").to(device)
    text_embeddings = pipe.text_encoder(inputs.input_ids)[0]

    # Image embedding via CLIP
    with torch.cuda.amp.autocast():
        clip_image = image_processor(image.convert("RGB"), return_tensors="pt").pixel_values.to(device)
        image_emb = clip_for_inverse_matrix(pixel_values=clip_image).pooler_output.to(device)
        image_emb_proj = (image_emb @ visual_projection.T) @ inv_text.T
        image_emb_proj = torch.nn.functional.layer_norm(image_emb_proj, image_emb_proj.shape[-1:])
        image_emb_proj = 30 * (image_emb_proj / image_emb_proj.norm(dim=1, keepdim=True))
        image_emb_proj = image_emb_proj.to(device)

        # Fuse image and text
        convert_text_embeddings = torch.zeros_like(text_embeddings)
        convert_text_embeddings[:, 0] = text_embeddings[:, 0]
        convert_text_embeddings[:, 1:] = 1.5 * image_emb_proj.unsqueeze(1)

        if edit:
            convert_edit_embeddings = text_embeddings.clone()
            mask_idx = inputs.attention_mask.sum(1)[0] - 1
            convert_edit_embeddings[:, mask_idx:] = image_emb_proj.unsqueeze(1) + alpha * text_embeddings[:, mask_idx:]
            prompt_embeds = convert_edit_embeddings
        else:
            prompt_embeds = convert_text_embeddings

        # Generate image
        result = pipe(
            prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt=None,
            guidance_scale=15.0,
            num_inference_steps=70,
            height=resolution,
            width=resolution
        ).images[0]

    # Return result
    return result

# ---------------- Gradio Interface ----------------
with gr.Blocks() as demo:
    gr.Markdown("## Image + Prompt Fusion using CLIP and Stable Diffusion")

    with gr.Row():
        input_image = gr.Image(type="pil", label="Input Image")
        prompt = gr.Textbox(lines=2, placeholder="Enter a prompt...", label="Text Prompt")

    with gr.Row():
        alpha_slider = gr.Slider(minimum=0.0, maximum=2.0, value=0.1, label="Alpha (Image Influence)")
        edit_checkbox = gr.Checkbox(value=True, label="Use Edit Mode")
        resolution = gr.Slider(minimum=256, maximum=768, step=64, value=384, label="Image Resolution")

    output_image = gr.Image(type="pil", label="Output Image")

    btn = gr.Button("Generate")

    btn.click(fn=generate_fusion, 
              inputs=[input_image, prompt, edit_checkbox, alpha_slider, resolution], 
              outputs=output_image)

demo.launch()
