# Stable-Time Path Planning

## 1. Installation

To reproduce our ablation results, please install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html#) environment on a Linux machine with Nvidia GPU.<br>
You may need to install the following apt packages:
```bash
sudo apt-get install libboost-dev
```
Please config the conda environment:
```bash
cd ~/DPtraj/deepPathPlan
conda create -n <your_env_name> python=3.8
conda activate <your_env_name>
pip install -r requirements.txt
```


## 2. Reproducing the Model
### 2.1 Download Training Data
Please download, unzip and place the [Data](https://drive.google.com/file/d/1uuQsWTBYMzHI0RcXgpFg6Ft-3lf6-fRD/view?usp=drive_link) as the directory `~/totalData`. The completed dataset is suggested for reproducing the model as we found rich data makes performances better.

### 2.2 Training
You can easily retrain the model by running `PathNet/train_ours.py`:

```bash
cd ~/DPtraj/deepPathPlan
python PathNet/train_ours.py
```

### 2.3 Visualizing the Results
Once the model converges, you can visualize it:

```bash
cd ~/DPtraj/deepPathPlan
python PathNet/visualizer_tojit.py
```

> **Note:** This script will utilize `torch.jit.trace` to generate a model file that can be directly invoked by LibTorch, allowing you to seamlessly integrate it into our ROS program.

## 3. Experiment logs and model

1. Training log [`model.pkl.txt`](deepPathPlan/models/model.pkl.txt)
2. Validation log [`model.pklStep.txt`](deepPathPlan/models/model.pklStep.txt)
3. Reproduced model [`model.pkl`](https://drive.google.com/file/d/13o9flu4yo451FzMRhiEFF8PYq2dcNoDo/view?usp=sharing)

> Results may vary with training settings and package versions. For 16 GB GPUs, the training script defaults to a batch size of 32. The paper used 64.

Parts of [`resnet.py`](deepPathPlan/PathNet/resnet.py) are adapted from [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) under the [MIT license](deepPathPlan/PathNet/LICENSE.pytorch-cifar).

## 4. Contact

If you have any questions, please feel free to contact Zhichao HAN (<zhichaohan@zju.edu.cn>) or Mengze TIAN(<mengze.tian@epfl.ch>).
