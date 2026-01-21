# SAM3D Slurmer

These are the scripts I used to get the [sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects) repo working. It works pretty well once you get it built. I got it to run on an A100 in an HPC environment (Slurm) via Apptainer.

To run it, first build the app image. This will probably take over an hour.

```shell
apptainer build app/sam3d.sif app/sam3d.def
```

Go get the model checkpoints and place them in the `checkpoints` folder.

```
checkpoints
├── pipeline.yaml
├── slat_decoder_gs_4.ckpt
├── slat_decoder_gs_4.yaml
├── slat_decoder_gs.ckpt
├── slat_decoder_gs.yaml
├── slat_decoder_mesh.ckpt
├── slat_decoder_mesh.pt
├── slat_decoder_mesh.yaml
├── slat_generator.ckpt
├── slat_generator.yaml
├── ss_decoder.ckpt
├── ss_decoder.yaml
├── ss_encoder.safetensors
├── ss_encoder.yaml
├── ss_generator.ckpt
└── ss_generator.yaml
```

Upload images into the `inputs` folder, each pair under a new subfolder. They should be the same resolution, but one should be only black and white with the white area being the object to extract. The mask image should include "mask" in the filename.

```
inputs
├── toast
│   ├── PXL_20251125_172354166.jpg
│   └── PXL_20251125_172354166.mask.png
...
```

Change the allocation and workdir, then submit a new job:

```shell
nano jobs/sam3d_run.sh # change the allocation and workdir
sbatch jobs/sam3d_run.sh gilgamesh
```

The actual script takes a minute or two on the A100, most of that spent loading dependencies and models.

This script will place resulting files in the `outputs` directory with a structure similar to the input. Logs will go in the `logs` folder.

```
outputs
├── toast
│   ├── object_gs.ply
│   ├── object_mesh.glb
│   ├── object_mesh.obj
│   └── rotating.gif
...
```

This setup is pretty inefficient, but it works. I'd like to add batch processing to save on setup costs in the future.
