# 机器视觉课程实验

## 给老师演示

1. 在当前电脑打开项目目录，双击 **开始演示.cmd**。也可以在 PowerShell 运行下面的命令。
2. 输入编号后按回车。程序读取“实验用图”中对应的照片，重新运行算法，在默认浏览器打开本次结果。点击图片可查看大图。
3. 先指给老师看原图，再看中间步骤和输出。检测坐标、模型分数等在页面下方。切回命令窗口即可继续选择，输入 0 退出。
4. 离线回看可直接打开各实验的结果页。每次重跑会更新该实验的结果文件。

~~~powershell
.\开始演示.cmd
~~~

| 输入 | 实验 | 现场演示重点 |
| --- | --- | --- |
| 1 | [图像滤波与特征](results/1/index.html) | 比较双方向梯度与单方向响应，再看颜色分布和纹理编码 |
| 2 | [车道线检测](results/2/index.html) | 从候选边缘到左右车道边界，在原图坐标系读出端点 |
| 3 | [手写学号识别](results/3/index.html) | 对比分割后的十个数字与整串预测，查看末位概率 |
| 4 | [校园共享单车检测](results/4/index.html) | 放大右侧停车区，使用编号对照坐标与置信度 |

批量验证可运行 `.\开始演示.cmd all --no-open`，单项验证例如 `.\开始演示.cmd 3 --no-open`。结果写入 `results/1` 至 `results/4`。模型已放在 `models`，现场运行无需训练或联网。课堂讲解见[实验报告](实验报告.md)。

## 环境配置与复现

本机项目环境名为 `zhy`，取自本机 Git 作者名 zhanghaoyang 的首字母。使用 Python 3.10.20，从本机已安装依赖的 Conda 解释器运行 `python -m venv --without-pip --system-site-packages zhy`，继承 PyTorch 2.5.1、torchvision 0.20.1、OpenCV 4.13.0、Pillow 12.2.0 和 NumPy 2.2.6。演示使用 CPU；训练脚本有 CUDA 时使用 GPU。

在另一台 Windows 电脑安装 Python 3.10 后，在项目根目录新建独立环境。保留项目中的原图与两个模型文件。

~~~powershell
py -3.10 -m venv zhy
.\zhy\Scripts\python.exe -m pip install -r requirements.txt
.\开始演示.cmd
~~~

如需复训数字模型，运行 `.\zhy\Scripts\python.exe train_digits.py --epochs 15`。首次复训将下载 MNIST，检查 SHA-256 后开始训练；每轮更新 `models/mnist-cnn.pt`。COCO 单车检测直接载入 torchvision 发布的  SSDLite320 MobileNetV3 Large权重，文件 SHA-256 为 `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2`。[MNIST 数据文件](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) · [COCO 权重文件](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth)

`demo.py` 提供菜单和结果页；`labs.py` 实现四项算法；`train_digits.py` 定义数字分类网络及训练过程。输入图片在读取时根据 EXIF 校正方向，报告坐标以校正后的原图左上角为原点，x 向右，y 向下。

## 实验四的训练代码

当前演示使用 torchvision 发布的 COCO 预训练检测权重。项目另提供 `train_bikes.py` 用于微调。准备 COCO 2017 的 `train2017/` 和 `annotations/instances_train2017.json`，放在同一数据根目录。脚本选择带有自行车（类别 ID 2）标注的训练照片，保留同图中其他有效目标的标注，从官方权重开始优化分类损失和边界框回归损失。

~~~powershell
.\zhy\Scripts\python.exe train_bikes.py --coco-root D:\datasets\coco --epochs 3
~~~

请将命令中的目录替换为实际 COCO 数据目录。输出文件为 `models/bikes-finetuned.pth`。报告中的 12 个检测框来自官方权重在校园照片上的推理。[COCO 数据下载](https://cocodataset.org/#download)
