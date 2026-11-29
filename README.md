````markdown
# LATrack

## Installation and Usage

### Step 1: Download the Code

Download `LATrack-Complete version of the code.7z`. It contains the complete source code.

### Step 2: Extract the Archive (Ubuntu)

If `7z` is not installed, install it first:

```bash
sudo apt-get update
sudo apt-get install -y p7zip-full
```

Extract the archive and enter the project directory:

```bash
7z x "LATrack-Complete version of the code.7z"
cd "LATrack-Complete version of the code"   # Adjust to the actual extracted folder name
```

### Step 3: Create the Virtual Environment

Create a virtual environment named `LATrack` with Python 3.10.15 (using Conda):

```bash
conda create -n LATrack python=3.10.15 -y
conda activate LATrack
```

> **Note:** If you do not use Conda, you can use `venv` with a local Python 3.10.15 interpreter:
>
> ```bash
> python3.10 -m venv LATrack
> source LATrack/bin/activate
> ```

### Step 4: Install Dependencies

With the `LATrack` environment activated, go to the project root directory and install the requirements:

```bash
cd "LATrack-Complete version of the code"
pip install -r requirements.txt
```

> **Note:** If PyTorch is listed in `requirements.txt`, make sure the installed version matches your CUDA driver. For the correct installation command, see https://pytorch.org.

### Step 5: Configure Dataset Paths

Open `consts.yaml` and change the dataset paths to the locations of your datasets:

```yaml
# Example only. Keep the existing key names in consts.yaml
# and change only the path values to match your system.
# dataset_root: /path/to/your/datasets
```

### Step 6: Place the Pretrained Models

Put the pretrained model files into the `pretrained_models/` folder:

```bash
mkdir -p pretrained_models
# Copy your pretrained model files into this folder, for example:
# cp /path/to/your/model.pth pretrained_models/
```
通过网盘分享的文件：Models
链接: https://pan.baidu.com/s/1_zc_mPv6SZfd4dD-_E0MDw?pwd=Wwww 提取码: Wwww



### Step 7: Train the Model

Edit `train.sh` to set the parameters for your environment, such as the dataset path, GPU device ID, and output directory. Then run:

```bash
bash train.sh
```

### Step 8: Test the Model

Edit `test.sh` to set the parameters for testing, such as the checkpoint path, dataset path, and GPU device ID. Then run:

```bash
bash test.sh
```

## Contact

If you have any questions about the code, please contact: **2468443377@qq.com**
````
