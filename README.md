# SHARP Studio for RK3588

**[Apple ML-SHARP](https://github.com/apple-aiml-research/ml-sharp)** is a research model that reconstructs a 3D Gaussian scene from a single photo. It uses that scene to render nearby viewpoints. This project brings ML-SHARP to Rockchip RK3588, with FP16 encoders on the NPU, a CPU decoder, and an interactive browser preview.

## Horse scene demo

![Full SHARP Studio dashboard showing the horse scene, download controls, and processing timings](docs/horse-dashboard.jpg)

*SHARP Studio reconstructs this scene from a single photo. Dragging the view shifts the mountains relative to the horse.*

![Animated horse scene demonstrating the background shift in the 3D viewer](docs/horse-demo.gif)

## Quick start on RK3588

Use an ARM64 RK3588 board with a working RKNPU driver, Python 3.11 or 3.12, and [Node.js 22](https://nodejs.org/en/download). The app is distributed as source. The compiled encoders and CPU decoder weights are available on [Hugging Face](https://huggingface.co/HanzoHuang/sharp-studio-rk3588) and take about **1.47 GB** on disk. Review the [Apple research model terms](LICENSE_MODEL) before downloading.

### Install the app

```bash
sudo apt update
sudo apt install -y ca-certificates curl git libgomp1 python3 python3-venv
```

```bash
git clone https://github.com/Hanzo-Huang/sharp-studio-rk3588.git
cd sharp-studio-rk3588
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download the models

```bash
hf download HanzoHuang/sharp-studio-rk3588 --revision v0.1.1 --include 'models/*' --local-dir .
```

The download goes into `models/` and can resume after an interruption.

### Fetch the pinned ML-SHARP source

```bash
sharp_rev=aed6527499ef91cba3b54c18d49a870f25947190
mkdir -p .upstream/ml-sharp
curl -fsSL --retry 2 "https://codeload.github.com/apple-aiml-research/ml-sharp/tar.gz/$sharp_rev" -o /tmp/ml-sharp-"$sharp_rev".tar.gz
tar -xzf /tmp/ml-sharp-"$sharp_rev".tar.gz -C .upstream/ml-sharp --strip-components=1
```

### Build the web UI

```bash
npm --prefix frontend ci
npm --prefix frontend run build
```

```bash
mkdir -p web/ui
cp frontend/dist/index.html web/index.html
cp frontend/dist/ui/* web/ui/
```

### Fetch the RKNN runtime and start the app

Download the pinned ARM64 RKNN library from Rockchip and verify its checksum before installing it.

```bash
rknn_rev=2c723177a94fac65cbc036d722907ddbc91980cf
rknn_url="https://raw.githubusercontent.com/airockchip/rknn-toolkit2/$rknn_rev"
mkdir -p vendor
curl -fsSL --retry 2 "$rknn_url/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" \
  -o vendor/librknnrt.so.part &&
  printf '%s  %s\n' 4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0 vendor/librknnrt.so.part |
  sha256sum -c - && mv vendor/librknnrt.so.part vendor/librknnrt.so
```

With the Python environment active, start the server from the repository root.

```bash
SHARP_BACKEND=rknn SHARP_CHECKPOINT=models/runtime.pt SHARP_NPU_CORE=parallel \
  python -m uvicorn sharp_studio.server:app --host 0.0.0.0 --port 8765
```

Open `http://<board-ip>:8765/` in a WebGL 2 browser on the same trusted network. Upload a JPEG, PNG, or WebP, or select the built-in astronaut photo. Generate a scene, then drag to explore its depth. **Download preview (.splat)** saves the browser preview. **Download PLY** exports the full scene on demand.

## Build the models from source

Build on an **x86-64 Linux host** and copy the artifacts to the board, or build directly on an **ARM64 RK3588**. Both routes use the same Apple checkpoint and export commands.

### Export ONNX and pack the CPU weights

On the build machine, follow [Install the app](#install-the-app) and [Fetch the pinned ML-SHARP source](#fetch-the-pinned-ml-sharp-source). Use the active app environment for export.

```bash
mkdir -p models
curl -fL --retry 2 -C - https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt -o models/sharp_2572gikvuh.pt.part
mv models/sharp_2572gikvuh.pt.part models/sharp_2572gikvuh.pt
```

```bash
python -m tools.export_onnx --resume
python -m tools.pack_runtime
```

### Option A · Compile on x86-64 Linux

Run the [RKNN compiler](#run-the-rknn-compiler) on the host. On the board, follow the quick start through [Build the web UI](#build-the-web-ui), skipping the Hugging Face download. Transfer the compiled models and CPU weights. Replace `user@rk3588` with the board's SSH address and adjust the checkout path if needed.

```bash
board=user@rk3588
tar -cf - models/runtime.pt models/rknn |
  ssh "$board" 'tar -xf - -C ~/sharp-studio-rk3588'
```

On the board, [fetch the RKNN runtime and start the app](#fetch-the-rknn-runtime-and-start-the-app).

### Option B · Compile directly on RK3588

Run the [RKNN compiler](#run-the-rknn-compiler) on the board. Then [build the web UI](#build-the-web-ui) and [fetch the RKNN runtime and start the app](#fetch-the-rknn-runtime-and-start-the-app) using the app’s `.venv`.

### Run the RKNN compiler

Build the compiler image on the machine where you will run it. The image installs and verifies the pinned Rockchip SDK for the host architecture and isolates its PyTorch version from the app. Compilation writes eight FP16 stages to `models/rknn/`.

```bash
docker build -t sharp-rknn-compiler - < Dockerfile.compiler
```

For x86-64 Linux, run as your user.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" sharp-rknn-compiler --resume
```

For RK3588, pass through the board's RKNPU device and use the container's default root user.

```bash
docker run --rm --device /dev/dri -v "$PWD:/work" sharp-rknn-compiler --resume
```

```bash
sudo chown -R "$(id -u):$(id -g)" models/rknn
```

## Project layout

| Directory | Contents |
| --- | --- |
| `sharp_studio/` | FastAPI server, SHARP inference, RKNN bindings, and scene export |
| `frontend/` | React dashboard source |
| `web/` | WebGL viewer, browser workflow, and sample photo |
| `tools/` | ONNX export, CPU weight packaging, and RKNN compilation |

## How it works

```mermaid
flowchart LR
    A[Photo upload] --> B[CPU: resize and tile]
    B --> C[NPU: patch and global image encoders]
    C --> D[CPU: depth fusion and Gaussian decoder]
    D --> E[Compact SPLAT preview]
    E --> F[WebGL 2 viewer]
    D --> G[Retained full Gaussian data]
    G -->|Download PLY| H[Metric conversion and SHARP PLY export]
```

SHARP uses a 1536 × 1536 model input. The RKNN port splits each 24-block transformer into four six-block stages. Three FP16 patch contexts share weights and process independent tiles in parallel, one per NPU core. The single global image uses all three cores. PyTorch on the CPU merges the features and decodes the Gaussians. The browser renders a budgeted preview of up to 600,000 splats. PLY export uses SHARP's upstream writer and retains the full predicted scene and camera metadata. The board only performs that export when requested, then reuses it for subsequent downloads while the job is retained.

## Performance and bottleneck

Measured on a Seeed reComputer RK3588 Dev Kit with a 1260 × 840 photo from the [SHARP gallery](https://apple-aiml-research.github.io/ml-sharp/). Prediction excludes initial model loading, preview packing, and download time.

| Configuration | Prediction |
| --- | ---: |
| Sequential FP16 encoder, original CPU layout | 153.2 s |
| Sequential FP16 encoder, channels-last CPU layout | 122.1 s |
| Parallel FP16 encoder, channels-last CPU layout | **102.8 s** |

The optimized run spent about **20 s on the NPU encoders** and **83 s on the CPU path**, with depth fusion (about 39 s) and Gaussian feature decoding (about 27 s) leading the CPU profile. Running the 35 patch tiles concurrently cut patch encoding from 37.8 to 18.9 s, with exactly matching feature tensors in that test. The faster CPU layout reduced CPU time from about 114 to 83 s.

A separate browser verification packed the 19.2 MB preview in **0.5 s** after inference. The first PLY click took **10.8 s**, including export and download of the 66.1 MB file containing 1,179,648 Gaussians. The preview was available before that click. An INT8 test on the first six-block stage reduced median latency from 305 ms to 221 ms, but held-out cosine similarity fell from 0.99988 to 0.47045. The supported configuration uses FP16.

## Credits and terms

This independent research port uses Apple's [ML-SHARP](https://github.com/apple-aiml-research/ml-sharp) model. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. The RKNN artifacts you build are model derivatives for research use. Changes include partitioning the patch and image transformers and compiling their weights and operators to FP16 for RK3588. See [the model license](LICENSE_MODEL) for the terms.

The dashboard uses [shadcn/ui](https://github.com/shadcn-ui/ui), whose [license notice](docs/LICENSE-shadcn.md) is included.
