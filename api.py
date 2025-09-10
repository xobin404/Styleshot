from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
import tempfile
import torch
from inference_utils import text_driven_style, image_driven_style

styleshot = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global styleshot
    # 初始化代码...
    torch.cuda.empty_cache()
    yield
    # Shutdown
    if styleshot:
        del styleshot
    torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

@app.post("/text-driven")
async def text_driven_api(
    prompt: str,
    style_image: UploadFile = File(...),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as style_temp, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as output_temp:
        
        # 保存上传文件
        style_temp.write(await style_image.read())
        
        # 执行推理
        text_driven_style(style_temp.name, prompt, output_temp.name)
        
        return FileResponse(output_temp.name)

@app.post("/image-driven")
async def image_driven_api(
    prompt: str,
    style_image: UploadFile = File(...),
    content_image: UploadFile = File(...),
    preprocessor: str = "Contour"
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as style_temp, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as content_temp, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as output_temp:
        
        # 保存上传文件
        style_temp.write(await style_image.read())
        content_temp.write(await content_image.read())
        
        # 执行推理
        image_driven_style(
            style_temp.name, 
            content_temp.name, 
            prompt, 
            output_temp.name,
            preprocessor
        )
        
        return FileResponse(output_temp.name)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)