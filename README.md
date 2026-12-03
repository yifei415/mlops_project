# 3D Lymph Node Segmentation with MONAI

Given a CT volume and a reference annotation, how much lymph node tissue can a 3D U-Net recover? This project implements patch-based training and whole-volume inference in PyTorch and MONAI. It saves each predicted mask in NIfTI format and records its overlap with the annotation, the number of connected components, and inference time.

## Inside the pipeline

- **Training.** The [U-Net training script](components/train_unet.py) samples 64 × 64 × 64 patches and targets a 50% share of positive patches so that small lymph nodes appear frequently during training. A separate [DynUNet training script](components/train_DynUNet.py) is also included.
- **Inference.** The [inference module](components/inference_monai.py) normalizes each scan and applies the model in 64 × 64 × 64 windows with 25% overlap. It thresholds the output at 0.5, removes connected components smaller than 100 voxels, and saves the mask with the input scan’s affine.
- **Evaluation.** The [pipeline](pipeline.py) compares the mask with the reference annotation using voxel-level Dice, precision, and recall. U-Net and DynUNet load saved checkpoints. The custom ResUNet runs with randomly initialized weights.

## What one run showed

On case `Pat1`, U-Net predicted 332,019 foreground voxels against 170,304 annotated voxels, yet recovered only 16.0% of the annotated foreground. The low precision (8.2%) and Dice score (0.109) show that the extra predicted volume had little overlap with the lymph nodes. These figures describe a single recorded run. [View the experiment log](MLOPS_PROJECT/output/inference_report.csv)

## Run inference on one case

From the repository root, install the inference dependencies in a Python environment:

```bash
python -m pip install torch monai nibabel numpy scipy
```

Supply a CT volume and its matching lymph node annotation locally. The repository includes model checkpoints and example predictions. The input scans and reference labels must be supplied separately. Example layout:

```text
data/LyNoS/Benchmark/Pat1/
    pat1_data.nii.gz
    pat1_labels_LymphNodes.nii.gz
```

Run `python pipeline.py`, enter the number shown for the case directory, then enter `0` for U-Net. The menu lists the first three case directories in alphabetical order. The script uses CUDA when available and otherwise runs on CPU.

Open the resulting mask under `MLOPS_PROJECT/output/Pat1/U-Net/` alongside the source CT and annotation in a NIfTI viewer. Each run also appends a row to `MLOPS_PROJECT/output/inference_report.csv`. The archived CSV contains two row formats. For a fresh log with the current header, rename your local copy of the archived CSV before running the pipeline.
