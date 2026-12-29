# TICNN

> **Paper:** [Enabling scale and rotation invariance in convolutional neural networks with retina like transformation](https://doi.org/10.1016/j.neunet.2025.107395) · **DOI:** [10.1016/j.neunet.2025.107395](https://doi.org/10.1016/j.neunet.2025.107395) · **Journal:** Neural Networks (2025)

Research implementation of transformation-invariant convolutional neural networks (TICNN) with retina-like transformation, transformation-aware neural networks and reference-based training for scale and rotation invariance.

**Research topics:** scale invariance; rotation invariance; retina-like transformation; transformation-aware neural networks; brain-inspired computer vision.

**Citation:** See [CITATION.cff](CITATION.cff) for machine-readable citation metadata and the canonical published article DOI.

The code of paper “Enabling Scale and Rotation Invariance in Convolutional Neural Networks with Retina Like Transformation”

This paper has been accepted by Neural Networks, and the code is now releasing gradually.

<figure style="text-align: center;">
    <img src="img/fig1.png" alt="Model Architecture" style="width:500px;">
    <figcaption>Figure 1: Overview</figcaption>
</figure>

<figure style="text-align: center;">
    <img src="img/ticnn.jpg" alt="Model Architecture" style="width:500px;">
    <figcaption>Figure 2: Model Architecture</figcaption>
</figure>

## For MNIST Large Scale dataset:

- **Download the dataset**:
  - Download the dataset from [MNIST Large Scale, Jansson and Lindeberg (2021)](https://zenodo.org/record/3820247) and put it in `/zjh/data/`.

- **Training**:
  - Run the following command to train the model:
    ```bash
    cd Scale
    python main_TICNN_LeNet_LS.py
    ```

- **Testing**:
  - Run the following command to test the model:
    ```bash
    cd Scale
    python main_TICNN_LeNet_LS_test.py
    ```

## For Caltech101 dataset:

  - Download the scaled Caltech101 form: 通过网盘分享的文件：caltech101_scale.rar
  链接: https://pan.baidu.com/s/13zF3sGypWK0Kb_-ejJlCIQ?pwd=3gby 提取码: 3gby 复制这段内容后打开百度网盘手机App，操作更方便哦 
  --来自百度网盘超级会员v9的分享 

  and put it in `/zjh/data/`.

- **Training**:
  - Run the following command to train the model:
    ```bash
    cd Scale
    python main_TICNN_ResNet18_Caltech101.py
    ```

- **Testing**:
  - Run the following command to test the model:
    ```bash
    cd Scale
    python main_TICNN_ResNet18_Caltech101_test.py
    ```

## Pretrained weights

  - 通过网盘分享的文件：model_zoo.zip
链接: https://pan.baidu.com/s/1F5T7gW6tjqKJXBs4781U7g?pwd=22bq 提取码: 22bq 复制这段内容后打开百度网盘手机App，操作更方便哦 
--来自百度网盘超级会员v9的分享


## Reference

Please cite the following paper if you use this code in your research:

```bibtex
@article{zhang2025enabling,
  title={Enabling scale and rotation invariance in convolutional neural networks with retina like transformation},
  author={Zhang, Jiahong and Li, Guoqi and Su, Qiaoyi and Cao, Lihong and Tian, Yonghong and Xu, Bo},
  journal={Neural Networks},
  pages={107395},
  year={2025},
  publisher={Elsevier}
}
```
