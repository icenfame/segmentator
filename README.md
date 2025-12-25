# Segmentator

Foreground segmentator based on a principle of two frames difference. Frames with a static background and moving object can be segmented to remove a background.

## Usage

```python
from segmentator import imageSegmentation

bbox, image = imageSegmentation("./input/1/0.png", "./input/1/1.png")
```

### Parameters

`inputImage` — Path to input image

`nextFrame` — Path to next frame of input image

`imageSavePath` — Path to save output image

`cropImage` — **True/False** (default: **True**)

`showContour` — **True/False** (default: **False**)

`contourOffset` — **Number** (default: **50**)

### Returns

`bbox` — Tuple of bbox coords

`image` — OpenCV image

## Test cases

### Run test case

```bash
cd segmentator
python3 ./test/test_runner.py --test_case "./test_suite/test_case0.json"
```

### Args help

```bash
python3 ./test/test_runner.py --help
```
