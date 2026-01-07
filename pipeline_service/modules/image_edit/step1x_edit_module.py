from __future__ import annotations

import time
from typing import Optional
import torch
from PIL import Image
import gc

from logger_config import logger
from config import Settings


class Step1XEditModule:
    """Step1X-Edit module for image editing operations."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self.regionehelper = None
        self.device = f"cuda:{settings.qwen_gpu}" if torch.cuda.is_available() else "cpu"
        self.dtype = self._resolve_dtype(getattr(settings, 'dtype', 'bf16'))
        self.model_id = getattr(settings, 'step1x_edit_model_id', 'stepfun-ai/Step1X-Edit-v1p2')
        self.num_inference_steps = getattr(settings, 'step1x_num_inference_steps', 50)
        self.true_cfg_scale = getattr(settings, 'step1x_true_cfg_scale', 6.0)
        self.enable_thinking_mode = getattr(settings, 'step1x_enable_thinking', False)
        self.enable_reflection_mode = getattr(settings, 'step1x_enable_reflection', False)
        self.use_regione = getattr(settings, 'step1x_use_regione', False)

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        resolved = mapping.get(dtype.lower(), torch.bfloat16)
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    async def startup(self) -> None:
        """Initialize the Step1X-Edit pipeline."""
        logger.info("Initializing Step1X-Edit pipeline...")
        await self._load_pipeline()
        logger.success("Step1X-Edit pipeline ready.")

    async def shutdown(self) -> None:
        """Shutdown the pipeline and free resources."""
        if self.regionehelper:
            try:
                self.regionehelper.disable()
            except Exception as e:
                logger.warning(f"Error disabling RegionE: {e}")
            self.regionehelper = None
        
        if self.pipe:
            try:
                self.pipe.to("cpu")
            except Exception:
                pass
        self.pipe = None
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Step1X-Edit module closed.")

    def is_ready(self) -> bool:
        """Check if pipeline is loaded and ready."""
        return self.pipe is not None

    async def _load_pipeline(self) -> None:
        """Load the Step1X-Edit pipeline."""
        try:
            from diffusers import Step1XEditPipelineV1P2
        except ImportError:
            raise ImportError(
                "Step1XEditPipelineV1P2 not found. Please install diffusers from: "
                "git clone -b step1xedit_v1p2 https://github.com/Peyton-Chen/diffusers.git"
            )

        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(self.settings.qwen_gpu)
            except Exception as err:
                logger.warning(f"Failed to set CUDA device ({self.settings.qwen_gpu}): {err}")

        t1 = time.time()
        gc.collect()

        logger.info(f"Loading Step1X-Edit model from {self.model_id}...")
        self.pipe = Step1XEditPipelineV1P2.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
        )
        
        gc.collect()
        
        # Move to device
        self.pipe = self.pipe.to(self.device)
        gc.collect()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Setup RegionE helper if enabled
        if self.use_regione:
            try:
                from RegionE import RegionEHelper
                self.regionehelper = RegionEHelper(self.pipe)
                self.regionehelper.set_params()
                self.regionehelper.enable()
                logger.info("RegionE helper enabled for faster inference")
            except ImportError:
                logger.warning("RegionE not installed, continuing without it")
                self.use_regione = False
            except Exception as e:
                logger.warning(f"Failed to enable RegionE: {e}")
                self.use_regione = False

        load_time = time.time() - t1
        logger.success(
            f"Step1X-Edit pipeline ready (loading: {load_time:.2f}s). "
            f"Loaded on {self.device} with dtype={self.dtype}."
        )

    def edit_image(
        self,
        prompt_image: Image.Image,
        seed: int,
        prompt: Optional[str] = None,
    ) -> Image.Image:
        """
        Edit the image using Step1X-Edit.

        Args:
            prompt_image: The input image to edit.
            seed: Random seed for generation.
            prompt: Optional prompt for editing. If None, uses default prompt.

        Returns:
            The edited image.
        """
        if self.pipe is None:
            logger.error("Step1X-Edit model is not loaded")
            raise RuntimeError("Step1X-Edit model is not loaded")

        try:
            start_time = time.time()

            # Default prompt if none provided
            if prompt is None:
                prompt = (
                    "Show this object in left three-quarters view and make sure it is fully visible. "
                    "Turn background neutral solid color contrasting with an object. "
                    "Delete background details. Delete watermarks. Keep object colors. "
                    "Sharpen image details"
                )

            # Ensure image is RGB
            if prompt_image.mode != "RGB":
                prompt_image = prompt_image.convert("RGB")

            # Generate
            generator = torch.Generator(device=self.device).manual_seed(seed)
            
            # Disable progress bars and reduce verbosity
            import os
            import sys
            from contextlib import redirect_stdout, redirect_stderr
            from io import StringIO
            
            old_env = os.environ.get("TRANSFORMERS_VERBOSITY", None)
            os.environ["TRANSFORMERS_VERBOSITY"] = "error"
            
            # Suppress stdout/stderr to hide progress bars
            f = StringIO()
            try:
                with redirect_stdout(f), redirect_stderr(f):
                    pipe_output = self.pipe(
                        image=prompt_image,
                        prompt=prompt,
                        num_inference_steps=self.num_inference_steps,
                        true_cfg_scale=self.true_cfg_scale,
                        generator=generator,
                        enable_thinking_mode=False,  # Disable thinking mode to avoid multiple iterations
                        enable_reflection_mode=False,  # Disable reflection mode to avoid multiple iterations
                    )
            finally:
                if old_env:
                    os.environ["TRANSFORMERS_VERBOSITY"] = old_env
                elif "TRANSFORMERS_VERBOSITY" in os.environ:
                    del os.environ["TRANSFORMERS_VERBOSITY"]

            # Get the final edited image
            if hasattr(pipe_output, 'final_images') and pipe_output.final_images:
                image_edited = pipe_output.final_images[0]
            elif hasattr(pipe_output, 'images') and pipe_output.images:
                image_edited = pipe_output.images[-1]  # Use last image
            else:
                raise ValueError("No images returned from pipeline")

            generation_time = time.time() - start_time

            logger.success(
                f"Edited image generated in {generation_time:.2f}s, "
                f"Size: {image_edited.size}, Seed: {seed}"
            )

            return image_edited

        except Exception as e:
            logger.error(f"Error generating image with Step1X-Edit: {e}")
            import traceback
            traceback.print_exc()
            raise e

