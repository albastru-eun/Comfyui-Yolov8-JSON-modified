# Modified version of Comfyui-Yolov8-JSON for Custom Models

This is a modified version of [Comfyui-Yolov8-JSON](https://github.com/prodogape/Comfyui-Yolov8-JSON) with support for loading custom YOLOv8 models.

Modifications include support for loading custom YOLOv8 models including custom labels from:

ComfyUI/input/yolov8/

## MODEL

This node supports both the original YOLOv8 models and custom YOLOv8 models.

### Original YOLOv8 Models

The original YOLOv8 models can be automatically downloaded or manually placed in the default model directory:

```text
ComfyUI/
└── models/
    └── yolov8/
        ├── yolov8n.pt
        ├── yolov8s.pt
        ├── yolov8m.pt
        ├── yolov8l.pt
        ├── yolov8x.pt
        ├── yolov8n-seg.pt
        ├── yolov8s-seg.pt
        ├── yolov8m-seg.pt
        ├── yolov8l-seg.pt
        └── yolov8x-seg.pt
```

These models can be downloaded automatically by the node, or manually downloaded from [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).

### Custom YOLOv8 Models

For custom-trained YOLOv8 models, place the `.pt` model file in the following directory:

```text
ComfyUI/
└── input/
    └── yolov8/
        ├── custom_model.pt
        └── another_custom_model.pt
```

> **Important:** Custom YOLOv8 models must be placed under `ComfyUI/input/`.

After placing the model in this directory, restart ComfyUI if necessary and select the custom model from the corresponding YOLOv8 model node.

For example:

```text
ComfyUI/input/yolov8/my_custom_model.pt
```

The custom model can then be used for object detection with the **Load Yolov8 Model From Path** node.

<img width="611" height="512" alt="image" src="https://github.com/user-attachments/assets/76c09d4a-7464-4ab8-96cb-d8ab125ac072" />

