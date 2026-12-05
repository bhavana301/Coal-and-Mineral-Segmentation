# Coal & Mineral Segmentation

Segmenting coal and mineral regions in microscope images: a classical OpenCV baseline, U-Net models, and a fine-tuned **SegFormer** with **Swin2SR** super-resolution.

Research work with Prof. Yuji Iwahori, Chubu University, Japan (2024).

## Results

| Model | Validation mean IoU |
|---|---|
| **SegFormer-B2 (fine-tuned)** | **0.9968** |

SegFormer was evaluated on a held-out 20% validation split (375 batches).

## Pipeline

1. **Super-resolution:** Swin2SR upscales low-resolution microscope images before segmentation (`swin2sr_resolution_savebmp.ipynb`).
2. **Classical baseline:** grayscale thresholding, adaptive thresholding, morphology, contour filtering and bounding-box merging separate white mineral patches from gray coal (`mineral_segementation (1).ipynb`, summarized in `Report (2) (2).pdf`).
3. **Deep learning:**
   - U-Net trained from scratch (`coal_segmentation_unet.ipynb`)
   - U-Net with a pretrained ResNet-34 encoder and BCE + Jaccard loss (`coalsegmentationbackboneresnet34 (4).ipynb`)
   - SegFormer-B2 (`nvidia/segformer-b2-finetuned-ade-512-512`) fine-tuned for 2 classes with AdamW and a linear LR schedule, 15 epochs (`segformer_code_withresults.ipynb`)

## Stack

PyTorch · Hugging Face Transformers · Swin2SR · TensorFlow/Keras · segmentation-models · OpenCV · scikit-learn

## Run it

The notebooks were run on Kaggle and Google Colab with a GPU. Open any notebook, point the dataset paths at your own image and mask folders, and run the cells top to bottom.

## Note

The research dataset is not included in this repo.
