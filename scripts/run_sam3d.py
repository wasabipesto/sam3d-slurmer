#!/usr/bin/env python3
import argparse
import os
import sys

# ------------------------------------------------------------------
# Environment fixes
# ------------------------------------------------------------------
os.environ.setdefault("LIDRA_SKIP_INIT", "1")

SAM3D_ROOT = "/opt/sam-3d-objects"
NOTEBOOK_ROOT = os.path.join(SAM3D_ROOT, "notebook")

sys.path.insert(0, SAM3D_ROOT)
sys.path.insert(0, NOTEBOOK_ROOT)

os.environ["CONDA_PREFIX"] = "/usr/local/cuda"
os.environ["CUDA_HOME"] = "/usr/local/cuda"

# ------------------------------------------------------------------
# Imports - Basic modules first
# ------------------------------------------------------------------
print(f"[INFO] Importing basic modules...")
import torch
print(f"[INFO] Torch loaded.")
import numpy as np
import imageio
import trimesh
print(f"[INFO] Basic modules loaded.")

# ------------------------------------------------------------------
# Monkey patch to fix render_multiview to use gsplat backend
# MUST BE APPLIED BEFORE IMPORTING INFERENCE
# ------------------------------------------------------------------
print(f"[INFO] Applying render_multiview patch for gsplat backend...")
from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils
from sam3d_objects.model.backbone.tdfy_dit.utils.random_utils import sphere_hammersley_sequence

# Store original function
_original_render_multiview = render_utils.render_multiview

def patched_render_multiview(sample, resolution=512, nviews=30):
    """Patched version that uses gsplat backend instead of inria"""
    r = 2
    fov = 40
    cams = [sphere_hammersley_sequence(i, nviews) for i in range(nviews)]
    yaws = [cam[0] for cam in cams]
    pitchs = [cam[1] for cam in cams]
    extrinsics, intrinsics = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        yaws, pitchs, r, fov
    )
    # Key change: explicitly specify gsplat backend
    res = render_utils.render_frames(
        sample,
        extrinsics,
        intrinsics,
        {"resolution": resolution, "bg_color": (0, 0, 0), "backend": "gsplat"},
    )
    return res["color"], extrinsics, intrinsics

# Replace the function
render_utils.render_multiview = patched_render_multiview
print(f"[INFO] render_multiview patched successfully")

# Also patch postprocessing_utils if it has already imported render_multiview
try:
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils
    # Patch the module-level import
    postprocessing_utils.render_multiview = patched_render_multiview
    print(f"[INFO] Also patched postprocessing_utils.render_multiview")
except (ImportError, AttributeError) as e:
    print(f"[INFO] Could not patch postprocessing_utils (this is OK): {e}")

# ------------------------------------------------------------------
# Import Inference modules AFTER patching
# ------------------------------------------------------------------
print(f"[INFO] Importing inference modules...")
from inference import Inference, load_image, load_mask
from inference import ready_gaussian_for_video_rendering, render_video, make_scene
print(f"[INFO] All modules imported.")

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main(args):
    print(f"[INFO] Script started (v36).")
    os.makedirs(args.output_dir, exist_ok=True)

    # --------------------------------------------------------------
    # Load inputs from directory
    # --------------------------------------------------------------
    print(f"[INFO] Loading input files from {args.input_dir}")

    # Find the two files in the input directory
    input_files = [f for f in os.listdir(args.input_dir) if os.path.isfile(os.path.join(args.input_dir, f))]

    if len(input_files) != 2:
        print(f"[ERROR] Expected 2 files in input directory, found {len(input_files)}")
        sys.exit(1)

    # Identify mask and image files
    mask_file = None
    image_file = None

    for filename in input_files:
        if "mask" in filename.lower():
            mask_file = os.path.join(args.input_dir, filename)
        else:
            image_file = os.path.join(args.input_dir, filename)

    if mask_file is None or image_file is None:
        print(f"[ERROR] Could not identify mask and image files. One file should contain 'mask' in the filename.")
        sys.exit(1)

    image = load_image(image_file)
    print(f"[INFO] Image loaded: {image_file}")
    mask = load_mask(mask_file)
    print(f"[INFO] Mask loaded: {mask_file}")

    # --------------------------------------------------------------
    # Initialize inference
    # --------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    inference = Inference(
        config_file=args.pipeline_config,
        compile=False,
    )
    inference._pipeline.rendering_engine = "pytorch3d"
    print(f"[INFO] Inference class loaded.")
    print(f"[INFO] Rendering engine set to: {inference._pipeline.rendering_engine}")

    # --------------------------------------------------------------
    # Run inference
    # --------------------------------------------------------------
    print(f"[INFO] Generating output...")

    # Merge image and mask into RGBA format
    mask_uint8 = mask.astype(np.uint8) * 255
    mask_3d = mask_uint8[..., None]
    rgba_image = np.concatenate([image[..., :3], mask_3d], axis=-1)

    # Try with mesh postprocessing first, fall back to vertex colors if nvdiffrast fails
    use_mesh_postprocess = True

    output = None
    if use_mesh_postprocess:
        try:
            print(f"[INFO] Attempting with mesh postprocessing and texture baking...")
            print(f"[DEBUG] Pipeline rendering engine: {inference._pipeline.rendering_engine}")
            output = inference._pipeline.run(
                image=rgba_image,
                mask=None,
                seed=args.seed,
                stage1_only=False,
                with_mesh_postprocess=True,
                with_texture_baking=True,
                use_vertex_color=True,
                stage1_inference_steps=None,
            )
            print(f"[INFO] Generation complete with mesh postprocessing.")
        except (RuntimeError, ModuleNotFoundError, Exception) as e:
            error_msg = str(e)
            if "nvdiffrast" in error_msg.lower() or "cuda error" in error_msg.lower() or "rendering" in error_msg.lower():
                print(f"[WARNING] Mesh postprocessing failed: {type(e).__name__}: {e}")
                print(f"[INFO] This is likely due to nvdiffrast compatibility issues with your CUDA setup")
                print(f"[INFO] Retrying with vertex colors only...")
                output = None
            else:
                print(f"[ERROR] Unexpected error during mesh postprocessing: {type(e).__name__}: {e}")
                raise

    # Fallback or direct call without postprocessing
    if output is None:
        torch.cuda.empty_cache()  # Clear GPU memory before retry
        output = inference._pipeline.run(
            image=rgba_image,
            mask=None,
            seed=args.seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            use_vertex_color=True,
            stage1_inference_steps=None,
        )
        print(f"[INFO] Generation complete (using vertex colors).")

    # --------------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------------
    print(f"[INFO] Saving outputs...")
    if "gs" in output:
        gs_path = os.path.join(args.output_dir, "object_gs.ply")
        output["gs"].save_ply(gs_path)
        print(f"[OK] Saved Gaussian splats: {gs_path}")
    else:
        print(f"[INFO] No Gaussian splats found.")

    # Save GLB mesh (ready for Blender)
    if "glb" in output and output["glb"] is not None:
        glb_path = os.path.join(args.output_dir, "object_mesh.glb")
        output["glb"].export(glb_path)
        print(f"[OK] Saved GLB mesh: {glb_path}")
    else:
        print(f"[INFO] No GLB meshes found.")

    # Also save OBJ mesh if available
    if "mesh" in output and output["mesh"] is not None and len(output["mesh"]) > 0:
        obj_path = os.path.join(args.output_dir, "object_mesh.obj")
        # Convert MeshExtractResult to trimesh
        mesh_result = output["mesh"][0]
        vertices = mesh_result.vertices.cpu().numpy()
        faces = mesh_result.faces.cpu().numpy()

        # Create trimesh and export
        mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

        # Add vertex colors if available
        if mesh_result.vertex_attrs is not None:
            vertex_colors = mesh_result.vertex_attrs[:, :3].cpu().numpy()
            vertex_colors = (vertex_colors * 255).astype(np.uint8)
            mesh_obj.visual.vertex_colors = vertex_colors

        mesh_obj.export(obj_path)
        print(f"[OK] Saved OBJ mesh: {obj_path}")
    else:
        print(f"[INFO] No OBJ meshes found.")

    # --------------------------------------------------------------
    # Generate rotating GIF (like demo notebook)
    # --------------------------------------------------------------
    if "gs" in output and not args.no_gif:
        print(f"[INFO] Generating rotating GIF...")

        # Validate Gaussian splat data before rendering
        try:
            gs = output["gs"]

            # Detailed validation of Gaussian splat data
            print(f"[DEBUG] Validating Gaussian splat data...")
            num_points = gs.get_xyz.shape[0]
            print(f"[DEBUG] Number of points: {num_points}")

            # Check for invalid point count
            if num_points <= 0:
                print(f"[WARNING] No Gaussian points found, skipping GIF generation")
            elif num_points > 10000000:  # 10 million points
                print(f"[WARNING] Too many Gaussian points ({num_points}), may cause memory issues")
                print(f"[INFO] Skipping GIF generation to avoid crashes")
            else:
                # Validate xyz coordinates
                xyz = gs.get_xyz
                print(f"[DEBUG] XYZ shape: {xyz.shape}, dtype: {xyz.dtype}, device: {xyz.device}")

                # Check for NaN or Inf values
                if torch.isnan(xyz).any():
                    print(f"[WARNING] Gaussian data contains NaN values, skipping GIF generation")
                elif torch.isinf(xyz).any():
                    print(f"[WARNING] Gaussian data contains Inf values, skipping GIF generation")
                else:
                    print(f"[INFO] Gaussian data validated successfully")
                    print(f"[INFO] Rendering {num_points} Gaussian points...")

                    # Clear GPU cache before rendering
                    torch.cuda.empty_cache()

                    # Prepare Gaussian for rendering with error handling
                    try:
                        print(f"[DEBUG] Preparing Gaussian for rendering...")
                        gs_ready = ready_gaussian_for_video_rendering(gs, in_place=False)
                        print(f"[DEBUG] Gaussian prepared successfully")

                        # Validate prepared Gaussian
                        ready_num_points = gs_ready.get_xyz.shape[0]
                        print(f"[DEBUG] Prepared Gaussian has {ready_num_points} points")

                        if ready_num_points != num_points:
                            print(f"[WARNING] Point count changed during preparation ({num_points} -> {ready_num_points})")
                    except Exception as e:
                        print(f"[ERROR] Failed to prepare Gaussian for rendering: {type(e).__name__}: {e}")
                        print(f"[INFO] Skipping GIF generation")
                        gs_ready = None

                    # Render video frames with memory-efficient settings
                    if gs_ready is not None:
                        try:
                            print(f"[DEBUG] Starting video rendering...")
                            print(f"[DEBUG] Resolution: {args.gif_resolution}, Frames: {args.gif_frames}")

                            video = render_video(
                                gs_ready,
                                r=1.5,  # camera distance
                                fov=60,  # field of view
                                pitch_deg=15,  # camera pitch angle
                                yaw_start_deg=-45,  # starting yaw angle
                                resolution=args.gif_resolution,  # output resolution
                                num_frames=args.gif_frames,  # number of frames
                            )["color"]

                            print(f"[DEBUG] Video rendered, {len(video)} frames generated")

                            # Move frames to CPU immediately to free GPU memory
                            video = [frame.copy() if isinstance(frame, np.ndarray) else frame for frame in video]
                            torch.cuda.empty_cache()

                            # Save as GIF
                            gif_path = os.path.join(args.output_dir, "rotating.gif")
                            print(f"[DEBUG] Saving GIF to {gif_path}...")
                            imageio.mimsave(
                                gif_path,
                                video,
                                format="GIF",
                                duration=1000 / args.gif_fps,  # fps
                                loop=0,  # loop indefinitely
                            )
                            print(f"[OK] Saved rotating GIF: {gif_path}")
                        except torch.cuda.OutOfMemoryError as e:
                            print(f"[WARNING] GIF rendering failed due to GPU memory: {e}")
                            print(f"[INFO] Try using --gif-resolution 128 or --gif-frames 30 for lower memory usage")
                            print(f"[INFO] Current settings: resolution={args.gif_resolution}, frames={args.gif_frames}")
                        except (RuntimeError, ValueError, TypeError) as e:
                            print(f"[WARNING] GIF rendering failed: {type(e).__name__}: {e}")
                            print(f"[INFO] This can happen if the Gaussian splat data is invalid or corrupted")
                            print(f"[DEBUG] Error details: {str(e)}")
                        except Exception as e:
                            print(f"[ERROR] Unexpected error during GIF rendering: {type(e).__name__}: {e}")
                            import traceback
                            traceback.print_exc()
        except Exception as e:
            print(f"[WARNING] Could not validate Gaussian splat data: {type(e).__name__}: {e}")
            print(f"[INFO] Skipping GIF generation")
            import traceback
            traceback.print_exc()
    elif args.no_gif:
        print(f"[INFO] GIF generation skipped.")
    else:
        print(f"[INFO] Could not generate GIF, no gs output found.")

    print(f"[INFO] Script complete, exiting.")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-dir", required=True,
                        help="Directory containing exactly 2 files: one image and one mask (with 'mask' in filename)")
    parser.add_argument("--output-dir", default="outputs",
                        help="Output directory")

    parser.add_argument("--pipeline-config",
                        default="/workspace/checkpoints/pipeline.yaml",
                        help="Pipeline YAML config")

    parser.add_argument("--seed", type=int, default=0)

    # GIF Options
    parser.add_argument("--gif-resolution", type=int, default=256,
                        help="Resolution for GIF rendering (default: 256, use lower if OOM)")
    parser.add_argument("--gif-frames", type=int, default=60,
                        help="Number of frames in GIF (default: 60, use lower if OOM)")
    parser.add_argument("--gif-fps", type=int, default=30,
                        help="Frames per second for GIF (default: 30)")
    parser.add_argument("--no-gif", action="store_true",
                        help="Skip GIF generation")

    args = parser.parse_args()
    main(args)
