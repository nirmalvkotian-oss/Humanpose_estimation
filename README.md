
# Human Pose Estimation with MoveNet

A Google Colab project that performs real-time 17-keypoint human pose estimation on custom images and animated GIF/video sequences using TensorFlow Hub's MoveNet models on a T4 GPU.

## Features
- **17-Keypoint Detection:** Tracks major body joints (face, shoulders, elbows, wrists, hips, knees, and ankles) and renders skeleton overlays.
- **Model Variants:** Supports switching between `MoveNet Lightning` (`192x192`, optimised for speed) and `MoveNet Thunder` (`256x256`, optimised for higher accuracy).
- **Smart Cropping for Video/GIFs:** Uses frame-to-frame intelligent cropping based on previous keypoint detections to keep the subject centred and maintain prediction quality.
- **Custom Media Support:** Runs inference on uploaded `.jpg`/`.png` photos as well as custom `.gif` sequences.

## Key Fix for Custom GIFs
`tf.image.decode_gif` throws a channel mismatch error (`InvalidArgumentError`) on GIFs that contain transparency (4 channels) or WebP-encoded frames. This notebook resolves it by decoding and normalising every frame to 3-channel RGB with Pillow:

```python
from PIL import Image, ImageSequence

with Image.open(image_path) as im:
    frames = [np.array(frame.convert('RGB')) for frame in ImageSequence.Iterator(im)]

image = tf.convert_to_tensor(np.array(frames), dtype=tf.uint8)
