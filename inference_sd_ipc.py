import argparse
import os
import sys
import random
from glob import glob
from tqdm import tqdm
from PIL import Image
import torch
import transformers
from transformers import CLIPTextModel, CLIPTokenizer, CLIPModel, CLIPImageProcessor
from prompt_clip import CLIPVisionModelWithPrompt
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from huggingface_hub import login

# Configure memory optimizations
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.9,max_split_size_mb:512"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

@torch.no_grad()
def main(args):
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    
    # Authentication handling
    if os.environ.get("HF_TOKEN"):
        try:
            login(token=os.environ["HF_TOKEN"], add_to_git_credential=True)
        except ValueError as e:
            print("ERROR: Invalid Hugging Face token!")
            sys.exit(1)

    try:
        # Load CLIP components first
        feature_extractor = CLIPImageProcessor.from_pretrained(args.clip_path)
        
        # Load Stable Diffusion components
        tokenizer = CLIPTokenizer.from_pretrained(
            args.pretrained_path,
            subfolder="tokenizer"
        )
        
        text_encoder = CLIPTextModel.from_pretrained(
            args.pretrained_path,
            subfolder="text_encoder",
            torch_dtype=torch.float16
        ).to(device)
        
        vae = AutoencoderKL.from_pretrained(
            args.pretrained_path,
            subfolder="vae",
            torch_dtype=torch.float32
        ).to(device)
        
        unet = UNet2DConditionModel.from_pretrained(
            args.pretrained_path,
            subfolder="unet",
            torch_dtype=torch.float16
        ).to(device)

        # Create pipeline with all required components
        pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=DDPMScheduler.from_pretrained(args.pretrained_path, subfolder="scheduler"),
            feature_extractor=feature_extractor,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(device)

        # Enable optimizations
        pipe.enable_attention_slicing(1)
        pipe.enable_xformers_memory_efficient_attention()

    except Exception as e:
        print(f"Model loading failed: {str(e)}")
        sys.exit(1)

    # -------------------------------
    # Load CLIP components for image inversion
    # -------------------------------
    try:
        clip_model = CLIPModel.from_pretrained(
            args.clip_path,
            torch_dtype=torch.float16
        ).to(device)
        clip_for_inverse_matrix = clip_model.vision_model.to(device)
        image_processer = CLIPImageProcessor.from_pretrained(args.clip_path)
    except Exception as e:
        print(f"CLIP loading failed: {str(e)}")
        sys.exit(1)

    # Calculate projections
    with torch.inference_mode():
        # Handle text projection
        text_proj = clip_model.text_projection.weight.to(device)
        inv_text = torch.linalg.pinv(text_proj.float(), atol=0.3).to(device)
        
        # Handle visual projection
        visual_projection = clip_model.visual_projection.weight.to(device)
    del clip_model

    # -------------------------------
    # Define the directory structure for image selection
    # -------------------------------
    styles = ['art_painting', 'photo', 'cartoon', 'sketch']
    objects = ['dog', 'elephant', 'giraffe', 'guitar', 'horse', 'house', 'person']

    # Create negative prompt with all object classes
    negative_prompt = ", ".join(objects)
    print(f"Using negative prompt: '{negative_prompt}'")

    os.makedirs(args.output_dir, exist_ok=True)
    
    # -------------------------------
    # Load prompt list from file
    # -------------------------------
    prompt_list_path = "./prompts/prompts_list_pacs.txt"
    try:
        with open(prompt_list_path, "r") as f:
            prompt_list = [line.strip() for line in f if line.strip()]
    except Exception as e:
        print(f"Prompt list loading failed: {str(e)}")
        sys.exit(1)

    # -------------------------------
    # Iterate 15 times, choosing random images and prompts each time
    # -------------------------------
    for i in range(20):
        # Randomly select style and object, then a random image within that folder
        random_style = random.choice(styles)
        random_object = random.choice(objects)
        image_dir = os.path.join('./pacs_data', random_style, random_object)
        if random_style == "sketch":
            img_list = glob(os.path.join(image_dir, "*.png"))
        else:    
            img_list = glob(os.path.join(image_dir, "*.jpg"))
        
        if len(img_list) == 0:
            print(f"No images found in {image_dir}, skipping this iteration.")
            continue
        
        chosen_img = random.choice(img_list)
        print(f"Iteration {i}: Selected image from style '{random_style}', object '{random_object}'; Path: {chosen_img}")

        # Open the original image
        original_image = Image.open(chosen_img).convert("RGB")
        
        # -------------------------------
        # Select a random prompt from file and prepare text embeddings
        # -------------------------------
        random_prompt = random.choice(prompt_list)
        current_prompt = f"an image of a {random_prompt}"
        inputs = tokenizer(
            current_prompt, 
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            text_embeddings = pipe.text_encoder(inputs.input_ids)[0]

        # -------------------------------
        # Process negative prompt
        # -------------------------------
        
        neg_inputs = tokenizer(
            negative_prompt,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            negative_text_embeddings = pipe.text_encoder(neg_inputs.input_ids)[0].mean(dim=0, keepdim=True)

        # -------------------------------
        # Process the image to create a prompt embedding
        # -------------------------------
        with torch.cuda.amp.autocast():
            clip_image = image_processer(original_image, return_tensors='pt').pixel_values.to(device)
            image_emb = clip_for_inverse_matrix(pixel_values=clip_image).pooler_output.to(device)
            
            # Projection calculations
            image_emb_proj = (image_emb @ visual_projection.T) @ inv_text.T
            image_emb_proj = torch.nn.functional.layer_norm(image_emb_proj, normalized_shape=image_emb_proj.shape[-1:])
            image_emb_proj = 20 * (image_emb_proj / image_emb_proj.norm(dim=1, keepdim=True))
            image_emb_proj = image_emb_proj.to(device)
            
            # Construct prompt embedding by fusing text and image inversion components
            convert_text_embeddings = torch.zeros_like(text_embeddings)
            convert_text_embeddings[:, 0] = text_embeddings[:, 0]
            convert_text_embeddings[:, 1:] = 1.5* image_emb_proj.unsqueeze(1)
            
            if args.edit:
                convert_edit_embeddings = text_embeddings.clone()
                mask_idx = inputs.attention_mask.sum(1)[0] - 1
                convert_edit_embeddings[:, mask_idx:] = image_emb_proj.unsqueeze(1) + args.alpha * text_embeddings[:, mask_idx:]
                prompt_embeds = convert_edit_embeddings
            else:
                prompt_embeds = convert_text_embeddings

        # -------------------------------
        # Generate image using the pipeline with negative prompt
        # -------------------------------
        with torch.cuda.amp.autocast():
            result = pipe(
                prompt=None,
                prompt_embeds=prompt_embeds,
                negative_prompt=None,
                negative_prompt_embeds=negative_text_embeddings,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                height=args.resolution,
                width=args.resolution
            ).images[0]
        
        # -------------------------------
        # Stack the original and the modified images side by side
        # -------------------------------
        original_image_resized = original_image.resize(result.size)
        composite_width = original_image_resized.width + result.width
        composite_height = result.height  # both images have the same height
        composite = Image.new('RGB', (composite_width, composite_height))
        composite.paste(original_image_resized, (0, 0))
        composite.paste(result, (original_image_resized.width, 0))
        
        # Save the composite image using the known class (from pacs_data) and the random prompt from the file
        safe_prompt = random_prompt.replace(" ", "_")
        output_filename = f"{random_style}_{random_object}_no_classes.jpg"
        composite.save(os.path.join(args.output_dir, output_filename))
        print(f"Saved composite image: {output_filename} in {args.output_dir}")
        
        # Cleanup GPU cache to keep our pipeline lean and mean
        torch.cuda.empty_cache()

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # The argument for input_image is no longer used; images are now selected from pacs_data
    parser.add_argument('--prompt', type=str, default="an image of a balloon")
    parser.add_argument("--clip_prompt_length", type=int, default=50)
    parser.add_argument("--num_inference_steps", type=int, default=70)
    parser.add_argument("--save_prefix", type=str, default="")
    parser.add_argument("--onlyprompt", action="store_true", default=False)
    parser.add_argument("--edit", action="store_true", default=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--guidance_scale", type=float, default=12)
    parser.add_argument("--pretrained_path", type=str, required=True)
    parser.add_argument("--clip_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./generated_images")
    parser.add_argument("--seed", type=int, default=10)
    
    args = parser.parse_args()
    main(args)