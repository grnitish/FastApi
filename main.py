from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import base64
import os
from pathlib import Path
import httpx
from typing import Optional
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

app = FastAPI()

# Configuration
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")  # e.g., https://your-resource.cognitiveservices.azure.com/
AZURE_API_KEY = os.getenv("AZURE_OPENAI_KEY")
IMAGE_FOLDER = Path("./images")
IMAGE_FOLDER.mkdir(exist_ok=True)


def encode_image_to_base64(image_path: Path) -> str:
    """Read image file and encode to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


@app.post("/analyze-image/{filename}")
async def analyze_image_computer_vision(
    filename: str,
    prompt: Optional[str] = "What's in this image?"
):
    """
    Analyze image using Azure Computer Vision API (GPT-4o with Vision)
    Works with just endpoint and API key - no deployment needed
    """
    try:
        image_path = IMAGE_FOLDER / filename
        
        if not image_path.exists():
            raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
        
        # Read image as bytes
        with open(image_path, "rb") as f:
            image_data = f.read()
        
        # Azure Computer Vision API endpoint
        url = f"{AZURE_ENDPOINT.rstrip('/')}/computervision/imageanalysis:analyze"
        
        # API parameters
        params = {
            "api-version": "2024-02-01",
            "features": "caption,tags,objects,read,smartCrops,people",
            "model-version": "latest",
            "language": "en"
        }
        
        headers = {
            "Ocp-Apim-Subscription-Key": AZURE_API_KEY,
            "Content-Type": "application/octet-stream"
        }
        
        # Make request
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                url,
                params=params,
                headers=headers,
                content=image_data
            )
            response.raise_for_status()
            result = response.json()
        
        # Extract key information
        analysis = {
            "filename": filename,
            "caption": result.get("captionResult", {}).get("text", "No caption available"),
            "confidence": result.get("captionResult", {}).get("confidence", 0),
            "tags": [tag["name"] for tag in result.get("tagsResult", {}).get("values", [])],
            "objects": [obj["tags"][0]["name"] for obj in result.get("objectsResult", {}).get("values", [])],
            "people": len(result.get("peopleResult", {}).get("values", [])),
            "text_detected": [block["lines"] for block in result.get("readResult", {}).get("blocks", [])],
            "metadata": result.get("metadata", {}),
            "raw_response": result  # Full response for reference
        }
        
        return {
            "success": True,
            "filename": filename,
            "analysis": analysis
        }
        
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"Azure API error: {e.response.text}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
@app.get("/health")
async def health_check():
    """Check Azure configuration"""
    return {
        "endpoint": AZURE_ENDPOINT,
        "api_key_configured": bool(AZURE_API_KEY),
        "image_folder": str(IMAGE_FOLDER)
    }


@app.get("/")
async def root():
    return {
        "message": "FastAPI Azure Vision API (No Deployment Required)",
        "endpoints": {
            "POST /analyze-image/{filename}": "Basic image analysis (Computer Vision API)",
            "POST /analyze-image-custom-prompt/{filename}": "Custom prompt analysis (requires OpenAI endpoint)",
            "POST /batch-analyze/": "Analyze all images",
            "GET /list-images/": "List images",
            "GET /health": "Health check"
        }
    }