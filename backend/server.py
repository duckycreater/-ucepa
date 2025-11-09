from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from emergentintegrations.llm.openai.image_generation import OpenAIImageGeneration
import base64
import io


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize OpenAI Image Generation
EMERGENT_LLM_KEY = os.environ.get('EMERGENT_LLM_KEY')
image_gen = OpenAIImageGeneration(api_key=EMERGENT_LLM_KEY)

# Define Models
class Photo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_name: str
    filter_applied: Optional[str] = None
    ai_effect: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    image_data: str  # base64 encoded image

class FilterRequest(BaseModel):
    image_data: str
    filter_type: str
    intensity: Optional[float] = 1.0

class AIEffectRequest(BaseModel):
    image_data: str
    effect_prompt: str

# Helper functions for image processing
def apply_basic_filter(image: Image.Image, filter_type: str, intensity: float = 1.0) -> Image.Image:
    """Apply basic filters to image"""
    # Ensure image is in RGB mode
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    if filter_type == "grayscale":
        filtered = image.convert('L').convert('RGB')
    elif filter_type == "sepia":
        grayscale = image.convert('L')
        sepia = Image.new('RGB', image.size)
        pixels = sepia.load()
        gray_pixels = grayscale.load()
        for y in range(image.size[1]):
            for x in range(image.size[0]):
                gray = gray_pixels[x, y]
                r = int(gray * 1.0)
                g = int(gray * 0.95)
                b = int(gray * 0.82)
                pixels[x, y] = (min(r, 255), min(g, 255), min(b, 255))
        filtered = sepia
    elif filter_type == "vintage":
        enhancer = ImageEnhance.Color(image)
        filtered = enhancer.enhance(0.7)
        enhancer = ImageEnhance.Contrast(filtered)
        filtered = enhancer.enhance(0.8)
        enhancer = ImageEnhance.Brightness(filtered)
        filtered = enhancer.enhance(1.1)
    elif filter_type == "blur":
        filtered = image.filter(ImageFilter.GaussianBlur(radius=intensity * 5))
    elif filter_type == "sharpen":
        filtered = image.filter(ImageFilter.SHARPEN)
    elif filter_type == "brightness":
        enhancer = ImageEnhance.Brightness(image)
        filtered = enhancer.enhance(intensity)
    elif filter_type == "contrast":
        enhancer = ImageEnhance.Contrast(image)
        filtered = enhancer.enhance(intensity)
    elif filter_type == "saturation":
        enhancer = ImageEnhance.Color(image)
        filtered = enhancer.enhance(intensity)
    else:
        raise ValueError(f"Invalid filter type: {filter_type}")
    
    # Ensure filtered image is also in RGB mode before blending
    if filtered.mode != 'RGB':
        filtered = filtered.convert('RGB')
    
    # Blend with original based on intensity
    if filter_type in ["grayscale", "sepia", "vintage", "sharpen"]:
        filtered = Image.blend(image, filtered, intensity)
    
    return filtered

def apply_beauty_filter(image: Image.Image, filter_type: str) -> Image.Image:
    """Apply beauty filters to image"""
    # Ensure image is in RGB mode
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    if filter_type == "smooth":
        # Skin smoothing effect
        filtered = image.filter(ImageFilter.SMOOTH_MORE)
        filtered = filtered.filter(ImageFilter.GaussianBlur(radius=1))
    elif filter_type == "glow":
        # Glow effect
        blurred = image.filter(ImageFilter.GaussianBlur(radius=10))
        filtered = Image.blend(image, blurred, 0.3)
        enhancer = ImageEnhance.Brightness(filtered)
        filtered = enhancer.enhance(1.1)
    elif filter_type == "enhance":
        # Face enhancement
        enhancer = ImageEnhance.Contrast(image)
        filtered = enhancer.enhance(1.2)
        enhancer = ImageEnhance.Sharpness(filtered)
        filtered = enhancer.enhance(1.3)
        enhancer = ImageEnhance.Color(filtered)
        filtered = enhancer.enhance(1.1)
    else:
        raise ValueError(f"Invalid beauty filter type: {filter_type}")
    return filtered

def apply_ar_filter(image: Image.Image, filter_type: str) -> Image.Image:
    """Apply AR-like overlays to image"""
    # Ensure image is in RGB mode
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    width, height = image.size
    overlay = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    if filter_type == "glasses":
        # Simple glasses overlay
        glasses_y = int(height * 0.35)
        glasses_width = int(width * 0.6)
        glasses_x = int(width * 0.2)
        
        # Left lens
        draw.ellipse(
            [glasses_x, glasses_y, glasses_x + glasses_width//2 - 20, glasses_y + 80],
            outline=(50, 50, 50, 200),
            width=5
        )
        # Right lens
        draw.ellipse(
            [glasses_x + glasses_width//2 + 20, glasses_y, glasses_x + glasses_width, glasses_y + 80],
            outline=(50, 50, 50, 200),
            width=5
        )
        # Bridge
        draw.line(
            [glasses_x + glasses_width//2 - 20, glasses_y + 40, glasses_x + glasses_width//2 + 20, glasses_y + 40],
            fill=(50, 50, 50, 200),
            width=5
        )
    elif filter_type == "hat":
        # Simple hat overlay
        hat_y = int(height * 0.05)
        hat_width = int(width * 0.5)
        hat_x = int(width * 0.25)
        
        # Hat top
        draw.rectangle(
            [hat_x + 50, hat_y, hat_x + hat_width - 50, hat_y + 60],
            fill=(139, 69, 19, 200)
        )
        # Hat brim
        draw.ellipse(
            [hat_x, hat_y + 50, hat_x + hat_width, hat_y + 100],
            fill=(101, 67, 33, 200)
        )
    elif filter_type == "heart":
        # Heart stickers
        for i in range(5):
            x = int(width * (0.1 + i * 0.2))
            y = int(height * (0.1 + (i % 2) * 0.2))
            size = 50
            draw.ellipse([x, y, x + size, y + size], fill=(255, 105, 180, 150))
            draw.ellipse([x + size//2, y, x + size * 1.5, y + size], fill=(255, 105, 180, 150))
            draw.polygon([
                (x + size//4, y + size),
                (x + size, y + size * 1.5),
                (x + size * 1.25, y + size)
            ], fill=(255, 105, 180, 150))
    elif filter_type == "sparkle":
        # Sparkle effects
        import random
        for _ in range(20):
            x = random.randint(0, width)
            y = random.randint(0, height)
            size = random.randint(10, 30)
            draw.line([x - size, y, x + size, y], fill=(255, 255, 255, 200), width=3)
            draw.line([x, y - size, x, y + size], fill=(255, 255, 255, 200), width=3)
    
    # Composite the overlay
    image_rgba = image.convert('RGBA')
    filtered = Image.alpha_composite(image_rgba, overlay)
    return filtered.convert('RGB')

# API Routes
@api_router.get("/")
async def root():
    return {"message": "Photo Booth API"}

@api_router.post("/apply-filter")
async def apply_filter(request: FilterRequest):
    """Apply filters to image"""
    try:
        # Decode base64 image
        image_bytes = base64.b64decode(request.image_data.split(',')[1] if ',' in request.image_data else request.image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Apply filter based on category
        filter_type = request.filter_type
        
        if filter_type in ["grayscale", "sepia", "vintage", "blur", "sharpen", "brightness", "contrast", "saturation"]:
            filtered_image = apply_basic_filter(image, filter_type, request.intensity)
        elif filter_type in ["smooth", "glow", "enhance"]:
            filtered_image = apply_beauty_filter(image, filter_type)
        elif filter_type in ["glasses", "hat", "heart", "sparkle"]:
            filtered_image = apply_ar_filter(image, filter_type)
        else:
            raise HTTPException(status_code=400, detail="Invalid filter type")
        
        # Convert back to base64
        buffered = io.BytesIO()
        filtered_image.save(buffered, format="PNG")
        filtered_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return JSONResponse(content={
            "success": True,
            "image_data": f"data:image/png;base64,{filtered_base64}"
        })
    except ValueError as e:
        # Invalid filter type or parameter
        logging.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.error(f"Error applying filter: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/apply-ai-effect")
async def apply_ai_effect(request: AIEffectRequest):
    """Apply AI artistic effects to image"""
    try:
        # Note: OpenAI's image generation creates new images from prompts
        # For artistic effects, we'll use the prompt to guide the generation
        prompt = f"Transform this image with {request.effect_prompt} artistic style, maintain the subject and composition"
        
        images = await image_gen.generate_images(
            prompt=prompt,
            model="gpt-image-1",
            number_of_images=1
        )
        
        if images and len(images) > 0:
            image_base64 = base64.b64encode(images[0]).decode('utf-8')
            return JSONResponse(content={
                "success": True,
                "image_data": f"data:image/png;base64,{image_base64}"
            })
        else:
            raise HTTPException(status_code=500, detail="No image was generated")
    except Exception as e:
        logging.error(f"Error applying AI effect: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/photos", response_model=Photo)
async def save_photo(photo_data: Photo):
    """Save photo to database"""
    try:
        doc = photo_data.model_dump()
        doc['timestamp'] = doc['timestamp'].isoformat()
        
        await db.photos.insert_one(doc)
        return photo_data
    except Exception as e:
        logging.error(f"Error saving photo: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/photos", response_model=List[Photo])
async def get_photos():
    """Get all saved photos"""
    try:
        photos = await db.photos.find({}, {"_id": 0}).to_list(1000)
        
        for photo in photos:
            if isinstance(photo['timestamp'], str):
                photo['timestamp'] = datetime.fromisoformat(photo['timestamp'])
        
        return photos
    except Exception as e:
        logging.error(f"Error fetching photos: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.delete("/photos/{photo_id}")
async def delete_photo(photo_id: str):
    """Delete a photo"""
    try:
        result = await db.photos.delete_one({"id": photo_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Photo not found")
        return {"success": True, "message": "Photo deleted"}
    except Exception as e:
        logging.error(f"Error deleting photo: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()