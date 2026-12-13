"""Convert the official TensorFlow EfficientNetB0 ImageNet checkpoint (AutoAugment), as ported to
PyTorch by timm (tf_efficientnet_b0_aa-827b6e33.pth, GitHub release v0.1-weights), into
keras.applications.EfficientNetB0, then check the Keras model against timm on real images.

Usage: python convert_efficientnetb0.py <timm .pth> <train class zip> <output .weights.h5>
Needs torch and timm only for this one-time conversion; the project notebook needs neither.
"""
import hashlib
import io
import os
import sys
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import torch
import timm
import keras
import tensorflow as tf
from PIL import Image

PTH, SAMPLE_ZIP, OUT = sys.argv[1:4]
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

sha = hashlib.sha256(open(PTH, "rb").read()).hexdigest()
assert sha.startswith("827b6e33"), sha          # timm names each file after its SHA-256 prefix
state = torch.load(PTH, map_location="cpu", weights_only=True)
sd = {k: v.numpy() for k, v in state.items() if not k.endswith("num_batches_tracked")}

model = keras.applications.EfficientNetB0(weights=None)          # 224 x 224 input, 1000 classes
used, assigned = set(), set()


def take(key):
    used.add(key)
    return sd[key]


def conv(key):          # torch (out, in, kh, kw) to Keras (kh, kw, in, out)
    return take(key).transpose(2, 3, 1, 0)


def depthwise(key):     # torch (channels, 1, kh, kw) to Keras (kh, kw, channels, 1)
    return take(key).transpose(2, 3, 0, 1)


def bn(prefix):         # gamma, beta, moving mean, moving variance
    return [take(f"{prefix}.{p}") for p in ("weight", "bias", "running_mean", "running_var")]


def put(name, arrays):
    layer = model.get_layer(name)
    current = layer.get_weights()
    assert [w.shape for w in current] == [a.shape for a in arrays], (name, [w.shape for w in current], [a.shape for a in arrays])
    layer.set_weights(arrays)
    assigned.add(name)


put("stem_conv", [conv("conv_stem.weight")])
put("stem_bn", bn("bn1"))
for stage, repeats in enumerate([1, 2, 2, 3, 3, 4, 1]):
    for j in range(repeats):
        k, t = f"block{stage + 1}{chr(97 + j)}_", f"blocks.{stage}.{j}."
        if stage == 0:      # depthwise separable block, no expansion
            put(k + "dwconv", [depthwise(t + "conv_dw.weight")])
            put(k + "bn", bn(t + "bn1"))
            put(k + "project_conv", [conv(t + "conv_pw.weight")])
            put(k + "project_bn", bn(t + "bn2"))
        else:               # inverted residual block
            put(k + "expand_conv", [conv(t + "conv_pw.weight")])
            put(k + "expand_bn", bn(t + "bn1"))
            put(k + "dwconv", [depthwise(t + "conv_dw.weight")])
            put(k + "bn", bn(t + "bn2"))
            put(k + "project_conv", [conv(t + "conv_pwl.weight")])
            put(k + "project_bn", bn(t + "bn3"))
        put(k + "se_reduce", [conv(t + "se.conv_reduce.weight"), take(t + "se.conv_reduce.bias")])
        put(k + "se_expand", [conv(t + "se.conv_expand.weight"), take(t + "se.conv_expand.bias")])
put("top_conv", [conv("conv_head.weight")])
put("top_bn", bn("bn2"))
put("predictions", [take("classifier.weight").T, take("classifier.bias")])

# Input normalization inside the Keras model, (x / 255 - mean) / std, as in keras.applications EfficientNet.
norm = next(layer for layer in model.layers if isinstance(layer, keras.layers.Normalization))
norm.set_weights([MEAN.astype("float32"), (STD ** 2).astype("float32"), np.array(0)])
norm.finalize_state()
assigned.add(norm.name)

unused = set(sd) - used
unassigned = {l.name for l in model.layers if l.weights} - assigned
print(f"timm tensors used {len(used)} of {len(sd)}, unused {sorted(unused)}; Keras layers with weights left unassigned {sorted(unassigned)}")
assert not unused and not unassigned

# Check against timm on real training images, resized as in the project (shorter side 150, center crop, then 224).
zf = zipfile.ZipFile(SAMPLE_ZIP)
names = sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg")))[:48]
imgs = []
for n in names:
    im = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
    s = 150 / min(im.size)
    im = im.resize((max(150, round(im.size[0] * s)), max(150, round(im.size[1] * s))), Image.BILINEAR)
    l, t = (im.size[0] - 150) // 2, (im.size[1] - 150) // 2
    imgs.append(np.asarray(im.crop((l, t, l + 150, t + 150)), dtype="float32"))
x224 = tf.image.resize(np.stack(imgs), (224, 224), method="bilinear").numpy()

keras_feat = keras.Model(model.input, model.get_layer("avg_pool").output).predict(x224, verbose=0)
keras_prob = model.predict(x224, verbose=0)
ref = timm.create_model("tf_efficientnet_b0", pretrained=False)
ref.load_state_dict(state, strict=True)
ref.eval()
with torch.no_grad():
    xt = torch.from_numpy(((x224 / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2).astype("float32"))
    feats = ref.forward_features(xt)
    timm_feat = ref.forward_head(feats, pre_logits=True).numpy()
    timm_prob = torch.softmax(ref.forward_head(feats), dim=1).numpy()

rel = np.abs(keras_feat - timm_feat).max() / np.abs(timm_feat).max()
print(f"{len(names)} images: penultimate features max abs difference {np.abs(keras_feat - timm_feat).max():.2e} "
      f"(relative to max feature {rel:.2e}); class probabilities max abs difference {np.abs(keras_prob - timm_prob).max():.2e}; "
      f"top 1 ImageNet class agreement {np.mean(keras_prob.argmax(1) == timm_prob.argmax(1)):.3f}")
assert rel < 1e-3

model.save_weights(OUT)
print("saved", OUT, "sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
