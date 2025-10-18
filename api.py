import os
import sys
import io
import logging
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add IndexTTS2 to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{ROOT_DIR}/IndexTTS2')
sys.path.append(f'{ROOT_DIR}/IndexTTS2/indextts')

from IndexTTS2.indextts.infer_v2 import IndexTTS2

# Initialize FastAPI app
app = FastAPI(title="IndexTTS2 OpenAI-Compatible TTS API", version="1.0.0")


def setup_cors(app: FastAPI, allow_origins: list = None):
    """
    Setup CORS middleware for the FastAPI app.
    
    Args:
        app: FastAPI application instance
        allow_origins: List of allowed origins. If None or ["*"], allows all origins.
    """
    if allow_origins is None:
        allow_origins = ["*"]
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"CORS enabled with origins: {allow_origins}")


# Global model instance (lazy loading)
indextts_model: Optional[IndexTTS2] = None
VOICES_DIR = Path(__file__).parent / "voices"
EMO_VOICES_DIR = Path(__file__).parent / "voices" / "emo"
MODEL_DIR = Path(__file__).parent / "checkpoints"
SAMPLE_RATE = 22050


class TTSRequest(BaseModel):
    model: Optional[str] = Field(None, description="Model name (ignored)")
    input: str = Field(..., max_length=4096, description="Text to synthesize")
    voice: str = Field(..., description="Voice name from voices directory")
    instructions: Optional[str] = Field(None, description="Emotion description text for emotion control mode")
    response_format: Optional[str] = Field("wav", description="Audio format")
    speed: Optional[float] = Field(1.0, description="Speed control (not supported, kept for compatibility)")
    stream_format: Optional[str] = Field("audio", description="Stream format: audio or sse")


def get_indextts_model(use_fp16: bool = False, use_deepspeed: bool = False, use_cuda_kernel: bool = False) -> IndexTTS2:
    """Lazy load IndexTTS2 model."""
    global indextts_model
    if indextts_model is None:
        logger.info("Loading IndexTTS2 model...")
        
        if not MODEL_DIR.exists():
            raise RuntimeError(f"Model directory not found: {MODEL_DIR}")
        
        config_path = MODEL_DIR / "config.yaml"
        if not config_path.exists():
            raise RuntimeError(f"Config file not found: {config_path}")
        
        indextts_model = IndexTTS2(
            cfg_path=str(config_path),
            model_dir=str(MODEL_DIR),
            use_fp16=use_fp16,
            use_deepspeed=use_deepspeed,
            use_cuda_kernel=use_cuda_kernel
        )
        
        logger.info("IndexTTS2 model loaded successfully")
    
    return indextts_model


def load_voice(voice_name: str) -> str:
    """
    Load voice file (wav) from voices directory.
    
    Args:
        voice_name: Name of the voice (without extension)
    
    Returns:
        Path to the prompt wav file
    
    Raises:
        HTTPException: If voice file not found
    """
    wav_path = VOICES_DIR / f"{voice_name}.wav"
    
    if not wav_path.exists():
        available_voices = sorted(set(
            f.stem for f in VOICES_DIR.glob("*.wav")
        ))
        raise HTTPException(
            status_code=400,
            detail=f"Voice '{voice_name}' not found. Available voices: {', '.join(available_voices)}"
        )
    
    return str(wav_path)


def load_emo_voice(emo_voice_name: str) -> str:
    """
    Load emotion reference voice file (wav) from voices/emo directory.
    
    Args:
        emo_voice_name: Name of the emotion voice (without extension)
    
    Returns:
        Path to the emotion reference wav file
    
    Raises:
        HTTPException: If emotion voice file not found
    """
    wav_path = EMO_VOICES_DIR / f"{emo_voice_name}.wav"
    
    if not wav_path.exists():
        # Create emo directory if it doesn't exist
        if not EMO_VOICES_DIR.exists():
            raise HTTPException(
                status_code=400,
                detail=f"Emotion voices directory not found: {EMO_VOICES_DIR}. Please create voices/emo/ directory."
            )
        
        available_emo_voices = sorted(set(
            f.stem for f in EMO_VOICES_DIR.glob("*.wav")
        ))
        if available_emo_voices:
            raise HTTPException(
                status_code=400,
                detail=f"Emotion voice '{emo_voice_name}' not found. Available emotion voices: {', '.join(available_emo_voices)}"
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Emotion voice '{emo_voice_name}' not found. No emotion voices available in voices/emo/ directory."
            )
    
    return str(wav_path)


def verify_api_key(authorization: Optional[str]) -> None:
    """
    Verify API key if OPENAI_API_KEY environment variable is set.
    
    Args:
        authorization: Authorization header value
    
    Raises:
        HTTPException: If authentication fails
    """
    expected_key = os.environ.get("OPENAI_API_KEY", "").strip()
    
    # If no key is set, skip authentication
    if not expected_key:
        return
    
    # Check authorization header
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header"
        )
    
    # Extract bearer token
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'"
        )
    
    provided_key = authorization[7:]  # Remove "Bearer " prefix
    
    if provided_key != expected_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )


def convert_audio_format(wav_data: np.ndarray, sample_rate: int, format: str) -> bytes:
    """
    Convert audio data to specified format.
    
    Args:
        wav_data: Audio waveform as numpy array
        sample_rate: Sample rate in Hz
        format: Target format (mp3, opus, aac, flac, wav, pcm)
    
    Returns:
        Audio data as bytes
    """
    buffer = io.BytesIO()
    
    # Map format to soundfile subtype
    format_map = {
        "wav": "WAV",
        "flac": "FLAC",
        "pcm": "WAV",  # PCM is just raw WAV
    }
    
    if format in format_map:
        sf.write(buffer, wav_data, sample_rate, format=format_map[format])
        buffer.seek(0)
        return buffer.read()
    elif format in ["mp3", "opus", "aac"]:
        # For MP3/OPUS/AAC, we'd need ffmpeg or similar
        # For simplicity, default to WAV
        logger.warning(f"Format '{format}' not directly supported, returning WAV")
        sf.write(buffer, wav_data, sample_rate, format="WAV")
        buffer.seek(0)
        return buffer.read()
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format: {format}"
        )


def generate_audio_chunks(wav_data: np.ndarray, sample_rate: int, format: str, chunk_size: int = 4096):
    """
    Generate audio data in chunks for streaming.
    
    Args:
        wav_data: Audio waveform as numpy array
        sample_rate: Sample rate in Hz
        format: Target format
        chunk_size: Size of each chunk in bytes
    
    Yields:
        Audio data chunks
    """
    # Convert to target format
    audio_bytes = convert_audio_format(wav_data, sample_rate, format)
    
    # Stream in chunks
    for i in range(0, len(audio_bytes), chunk_size):
        yield audio_bytes[i:i + chunk_size]


@app.post("/v1/audio/speech")
async def create_speech(
    request: TTSRequest,
    authorization: Optional[str] = Header(None),
    x_emo_mode: Optional[str] = Header(None, alias="X-Emo-Mode"),
    x_emo_weight: Optional[float] = Header(None, alias="X-Emo-Weight"),
    x_emo_vector: Optional[str] = Header(None, alias="X-Emo-Vector"),
    x_emo_reference: Optional[str] = Header(None, alias="X-Emo-Reference")
):
    """
    Generate speech from text using IndexTTS2.
    
    OpenAI-compatible endpoint for text-to-speech synthesis.
    
    Custom Headers:
    - X-Emo-Mode: Emotion control mode - "speaker" (default), "reference", "vector", or "text"
    - X-Emo-Weight: Emotion weight/alpha (0.0-1.0, default: 0.65) for reference/vector/text modes
    - X-Emo-Vector: Emotion vector as comma-separated 8 floats (joy,anger,sadness,fear,disgust,depression,surprise,calm)
    - X-Emo-Reference: Emotion reference audio filename from voices/emo/ directory (without .wav extension)
    """
    try:
        # Verify API key if required
        verify_api_key(authorization)
        
        # Validate input
        if not request.input or not request.input.strip():
            raise HTTPException(status_code=400, detail="Input text is required")
        
        # Parse emotion control mode
        mode = (x_emo_mode or "speaker").lower()
        valid_modes = ["speaker", "reference", "vector", "text"]
        if mode not in valid_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid X-Emo-Mode: {mode}. Must be one of {valid_modes}"
            )
        
        # Parse emotion weight
        emo_weight = x_emo_weight if x_emo_weight is not None else 0.65
        if emo_weight < 0.0 or emo_weight > 1.0:
            raise HTTPException(
                status_code=400,
                detail="X-Emo-Weight must be between 0.0 and 1.0"
            )
        
        # Parse emotion vector
        emo_vector = None
        if mode == "vector":
            if x_emo_vector:
                try:
                    emo_vector = [float(x.strip()) for x in x_emo_vector.split(",")]
                    if len(emo_vector) != 8:
                        raise ValueError("Must have exactly 8 values")
                except (ValueError, AttributeError) as e:
                    raise HTTPException(
                        status_code=400,
                        detail=f"X-Emo-Vector must be 8 comma-separated floats: {e}"
                    )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="X-Emo-Vector is required for vector mode"
                )
        
        logger.info(f"Processing with mode={mode}, emo_weight={emo_weight}")
        
        # Load voice file
        prompt_wav_path = load_voice(request.voice)
        
        # Get model
        model = get_indextts_model()
        
        # Prepare emotion parameters based on mode
        emo_audio_prompt = None
        emo_text = None
        use_emo_text = False
        
        if mode == "reference":
            # Use emotion reference audio if provided, otherwise use the same voice
            if x_emo_reference:
                emo_audio_prompt = load_emo_voice(x_emo_reference)
                logger.info(f"Using emotion reference: {x_emo_reference}")
            else:
                emo_audio_prompt = prompt_wav_path
                logger.info("Using speaker voice as emotion reference")
        elif mode == "vector":
            # Emotion vector mode - emo_vector already set
            pass
        elif mode == "text":
            # Emotion text description mode
            if not request.instructions or not request.instructions.strip():
                raise HTTPException(
                    status_code=400,
                    detail="'instructions' field is required for text emotion control mode"
                )
            emo_text = request.instructions
            use_emo_text = True
        # else: mode == "speaker" - use default, no extra emotion control
        
        # Generate output path
        output_path = os.path.join("outputs", f"spk_{int(time.time())}.wav")
        os.makedirs("outputs", exist_ok=True)
        
        # Generate audio
        logger.info(f"Generating audio for voice '{request.voice}': {request.input[:60]}...")
        
        # Map emotion control mode to integer
        mode_map = {
            "speaker": 0,      # emotion from speaker
            "reference": 1,    # emotion from reference audio
            "vector": 2,       # emotion from custom vectors
            "text": 3          # emotion from text description
        }
        emo_control_method = mode_map[mode]
        
        # Call inference
        output = model.infer(
            spk_audio_prompt=prompt_wav_path,
            text=request.input,
            output_path=output_path,
            emo_audio_prompt=emo_audio_prompt,
            emo_alpha=emo_weight,
            emo_vector=emo_vector,
            use_emo_text=use_emo_text,
            emo_text=emo_text,
            use_random=False,
            verbose=False,
            max_text_tokens_per_segment=120,
            do_sample=True,
            top_p=0.8,
            top_k=30,
            temperature=0.8,
            length_penalty=0.0,
            num_beams=3,
            repetition_penalty=10.0,
            max_mel_tokens=1500
        )
        
        # Read generated audio
        audio_data, sr = sf.read(output)
        
        # Ensure mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
        
        # Determine response format
        response_format = request.response_format.lower()
        
        # Map MIME types
        mime_types = {
            "mp3": "audio/mpeg",
            "opus": "audio/opus",
            "aac": "audio/aac",
            "flac": "audio/flac",
            "wav": "audio/wav",
            "pcm": "audio/pcm",
        }
        media_type = mime_types.get(response_format, "audio/wav")
        
        # Return streaming response
        if request.stream_format == "audio" or request.stream_format is None:
            return StreamingResponse(
                generate_audio_chunks(audio_data, sr, response_format),
                media_type=media_type,
                headers={
                    "Content-Disposition": f"attachment; filename=speech.{response_format}",
                    "Transfer-Encoding": "chunked"
                }
            )
        elif request.stream_format == "sse":
            # SSE format not fully implemented, return error
            raise HTTPException(
                status_code=400,
                detail="SSE stream format is not supported in this implementation"
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid stream_format: {request.stream_format}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating speech: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/v1/voices")
async def list_voices(request: Request):
    """List available voices with preview URLs."""
    available_voices = sorted(set(
        f.stem for f in VOICES_DIR.glob("*.wav")
    ))
    
    # Build base URL from request
    base_url = str(request.base_url).rstrip('/')
    
    return {
        "voices": [
            {
                "id": voice,
                "name": voice,
                "preview_url": f"{base_url}/v1/voices/{quote(voice, safe='')}/preview"
            }
            for voice in available_voices
        ]
    }


@app.get("/v1/voices/{voice_name}/preview")
async def get_voice_preview(voice_name: str):
    """
    Get preview audio for a specific voice.
    
    Args:
        voice_name: Name of the voice (without extension)
    
    Returns:
        Audio file for preview
    
    Raises:
        HTTPException 404: If voice file not found
    """
    wav_path = VOICES_DIR / f"{voice_name}.wav"
    
    if not wav_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Voice preview not found: {voice_name}"
        )
    
    return FileResponse(
        path=wav_path,
        media_type="audio/wav",
        filename=f"{voice_name}.wav"
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="IndexTTS2 OpenAI-Compatible TTS API")
    parser.add_argument("--host", type=str, default=None, help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Port to bind (default: 8000)")
    parser.add_argument("--model-dir", type=str, default=None, help="Model directory path (default: ./checkpoints)")
    parser.add_argument("--allow-cors", action="store_true", help="Enable CORS support for cross-origin requests")
    parser.add_argument("--cors-origins", type=str, default="*", help="Comma-separated list of allowed CORS origins (default: *)")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 for inference if available")
    parser.add_argument("--deepspeed", action="store_true", help="Use DeepSpeed to accelerate if available")
    parser.add_argument("--cuda-kernel", action="store_true", help="Use CUDA kernel for inference if available")
    args = parser.parse_args()
    
    # Update model directory if provided
    if args.model_dir:
        MODEL_DIR = Path(args.model_dir)
    
    # Get host and port from args or environment
    host = args.host or os.environ.get("HOST", "0.0.0.0")
    port = args.port or int(os.environ.get("PORT", 8000))
    
    # Setup CORS if requested
    if args.allow_cors:
        if args.cors_origins == "*":
            setup_cors(app, ["*"])
        else:
            origins = [origin.strip() for origin in args.cors_origins.split(",")]
            setup_cors(app, origins)
    
    logger.info(f"Starting IndexTTS2 OpenAI-Compatible TTS API on {host}:{port}")
    if args.allow_cors:
        logger.info(f"CORS is enabled")
    uvicorn.run(app, host=host, port=port)

