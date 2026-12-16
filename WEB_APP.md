# Cat or Dog? Upload UI

This repo now includes a Streamlit interface in `app.py`.

## Start the app

1. Install dependencies from the project root:

   ```bash
   pip install -r requirements-app.txt
   ```

2. Put the saved **ResNet18** weights at `outputs/resnet18.pt`.

   The original training script saves this file automatically after training, but the
   repository deliberately ignores `*.pt` files, so it is **not included on GitHub**.
   If you have not trained the model yet, follow the instructions in `README.md`
   to download the dataset and run `cnn_cats_dogs.py`.

3. Run:

   ```bash
   streamlit run app.py
   ```

4. Upload a JPG, PNG, or WEBP (up to 10 MB) and select **Classify Image**.

The app displays your uploaded image, a Cat/Dog prediction, the top-class
probability, and probabilities for both classes.

## Model handling

- Builds exactly the ResNet18 architecture used in `cnn_cats_dogs.py` with a
  two-class output head.
- Loads weights with `weights_only=True` and CPU inference.
- Uses classes `Cat`, `Dog` in the training code's alphabetical order.
- Reads image size from `outputs/metrics.json` when present (96 for the published
  test run, defaulting to 96).
- Reproduces the evaluation preprocessing: resize to `int(img_size * 1.15)`
  square, center crop, ImageNet mean/std normalization.
- Never returns dummy or random classifications when weights are absent.

**Important:** the README's 94.3% result is historical test-set accuracy,
not a promise of accuracy or a per-image confidence score.
