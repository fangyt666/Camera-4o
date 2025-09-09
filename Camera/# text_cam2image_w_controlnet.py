import argparse
import torch
from diffusers import StableDiffusionPipeline
from camera_embed import CameraSettingEmbedding
from inference import embed_camera_settings

def parse_args():
    parser = argparse.ArgumentParser(description="Generate images with Stable Diffusion and ControlNet using camera settings.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the Stable Diffusion model.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save generated images.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for image generation.")
    parser.add_argument("--focal_length", type=float, default=0.0, help="Focal length of the camera.")
    parser.add_argument("--aperture", type=float, default=0.0, help="Aperture of the camera.")
    parser.add_argument("--iso_speed", type=int, default=0, help="ISO speed rating of the camera.")
    parser.add_argument("--exposure_time", type=float, default=0.0, help="Exposure time of the camera.")
    return parser.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = StableDiffusionPipeline.from_pretrained(args.model_path).to(device)
    cam_embed = CameraSettingEmbedding(embedding_dim=768, hidden_dim=256, num_layers=3, activation='relu', layer_norm=True, zero_init=True, logize_input=True).to(device)

    prompt_embeds = model.tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    negative_prompt_embeds = model.tokenizer("", return_tensors="pt").input_ids.to(device)

    prompt_embeds, negative_prompt_embeds = embed_camera_settings(
        args.focal_length, args.aperture, args.iso_speed, args.exposure_time, prompt_embeds,
        0.0, 0.0, 0, 0.0, negative_prompt_embeds, cam_embed, device
    )

    images = model(prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds).images
    for i, image in enumerate(images):
        image.save(f"{args.output_dir}/generated_image_{i}.png")

if __name__ == "__main__":
    main()