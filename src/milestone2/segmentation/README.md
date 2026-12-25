# Stage 07: three-class semantic segmentation

Run from the project root with the project Python environment:

    $env:TORCH_HOME = "$PWD/milestone2/torch_cache"
    python -m src.milestone2.segmentation.run

The model is DeepLabV3 with an ImageNet pretrained MobileNetV3 encoder. Defaults: 10 epochs, AdamW, learning rate 0.0001, batch size 4, seed 480. Both inputs resize to 256x256; masks use nearest neighbour. A shared random horizontal flip affects TRAIN image and mask together. VAL and TEST are deterministic. All pixels, including border, contribute to cross-entropy.

Frozen split checks run through the shared reader. Every raw mask is checked for IDs 1/2/3 before mapping pet/background/border to 0/1/2. Background-only annotations remain in their original splits. The audit scans TEST annotations for validity only; model selection uses VAL aggregate mean IoU exclusively.

Confusion rows are ground truth, columns are predictions. Counts accumulate across the entire split before calculating IoU. Class IoU = TP / (TP + FP + FN). Classes with zero union are excluded from mean IoU and recorded as null. Pixel accuracy is total correct pixels / total pixels. Earliest epoch wins a validation tie.

Outputs: trimap audit, configuration, best/last checkpoints, epoch losses/metrics/timing, curves, a one-time TEST marker and metrics, Table 2.2 CSV, and six deterministic examples. A TEST marker prevents accidental repeated scoring. Last checkpoint stores optimizer state but the runner does not support resuming yet.

ببساطة: الـ trimap هي قناع فيه ثلاث قيم: الحيوان، الخلفية، وحدود الحيوان. بنحوّل 1 و2 و3 إلى 0 و1 و2. بنستخدم nearest neighbour عند تغيير حجم القناع علشان ما نخترعش فئات جديدة بين البكسلات.

IoU بتقيس مساحة التقاطع بين المنطقة المتوقعة والمنطقة الصحيحة، مقسومة على مساحة اتحادهما. مثلاً لو التقاطع 60 بكسل والاتحاد 100، النتيجة 0.6. بنحسبها لكل فئة، وبعدها ناخد المتوسط. الحساب بيجمع البكسلات على كل صور المجموعة قبل حساب النسب.
