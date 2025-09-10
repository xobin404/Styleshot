import os
import torch
import cv2
from PIL import Image
from diffusers import StableDiffusionPipeline, UNet2DConditionModel, ControlNetModel
from transformers import CLIPVisionModelWithProjection
from huggingface_hub import snapshot_download
from ip_adapter import StyleShot, StyleContentStableDiffusionControlNetPipeline
from annotator.hed import SOFT_HEDdetector
from annotator.lineart import LineartDetector

def initialize_models():
    """初始化所有模型"""
    base_model_path = "models/runwayml/stable-diffusion-v1-5"
    transformer_block_path = "models/laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    styleshot_model_path = "models/Gaojunyao/StyleShot"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 确保模型目录存在
    if not os.path.isdir(base_model_path):
        base_model_path = snapshot_download(base_model_path, local_dir=base_model_path)
    if not os.path.isdir(transformer_block_path):
        transformer_block_path = snapshot_download(transformer_block_path, local_dir=transformer_block_path)
    if not os.path.isdir(styleshot_model_path):
        styleshot_model_path = snapshot_download(styleshot_model_path, local_dir=styleshot_model_path)
    
    ip_ckpt = os.path.join(styleshot_model_path, "pretrained_weight/ip.bin")
    style_aware_encoder_path = os.path.join(styleshot_model_path, "pretrained_weight/style_aware_encoder.bin")
    
    return {
        'device': device,
        'base_model_path': base_model_path,
        'transformer_block_path': transformer_block_path,
        'ip_ckpt': ip_ckpt,
        'style_aware_encoder_path': style_aware_encoder_path
    }

def text_driven_style(style_image_path, prompt, output_path):
    """文本驱动的风格转换"""
    models = initialize_models()
    
    pipe = StableDiffusionPipeline.from_pretrained(models['base_model_path'])
    styleshot = StyleShot(
        models['device'], 
        pipe, 
        models['ip_ckpt'], 
        models['style_aware_encoder_path'], 
        models['transformer_block_path']
    )
    
    image = Image.open(style_image_path)
    generation = styleshot.generate(style_image=image, prompt=[[prompt]])
    generation[0][0].save(output_path)

def image_driven_style(style_image_path, content_image_path, prompt, output_path, preprocessor="Contour"):
    """图像驱动的风格转换"""
    models = initialize_models()
    
    if preprocessor == "Lineart":
        detector = LineartDetector()
    elif preprocessor == "Contour":
        detector = SOFT_HEDdetector()
    else:
        raise ValueError("Invalid preprocessor")
    
    unet = UNet2DConditionModel.from_pretrained(models['base_model_path'], subfolder="unet")
    content_fusion_encoder = ControlNetModel.from_unet(unet)
    
    pipe = StyleContentStableDiffusionControlNetPipeline.from_pretrained(
        models['base_model_path'], 
        controlnet=content_fusion_encoder
    )
    
    styleshot = StyleShot(
        models['device'], 
        pipe, 
        models['ip_ckpt'], 
        models['style_aware_encoder_path'], 
        models['transformer_block_path']
    )
    
    style_image = Image.open(style_image_path)
    
    # 处理内容图像
    content_image = cv2.imread(content_image_path)
    content_image = cv2.cvtColor(content_image, cv2.COLOR_BGR2RGB)
    content_image = detector(content_image)
    content_image = Image.fromarray(content_image)
    
    generation = styleshot.generate(
        style_image=style_image, 
        prompt=[[prompt]], 
        content_image=content_image
    )
    generation[0][0].save(output_path)