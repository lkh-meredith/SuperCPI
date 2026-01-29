# SuperCPI
This is code of our paper titled "Cross-modal Prompt Interaction with Optimal Layer Search for Vision-Language Model".

## Install

* Build conda enviroment

  ```
  #create a conda environment
  conda create -y -n SuperCPI python=3.9

  # Activate the environment
  conda activate SuperCPI

  #Install torch and torchvision (refer to https://pytorch.org)
  pip install torch==2.1.2+cu118 torchaudio==2.1.2+cu118 torchvision==0.16.2+cu118
  ```
* Install `dassl` enviroment. Follow the instructions described [here](https://github.com/KaiyangZhou/Dassl.pytorch#installation) to install it.
* Clone this project and install requirements

  ```
  pip install -r requirements.txt
  ```

## Download Dataset:

Please refer to CoOp's [DATASETS.md](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md) file to download the corresponding eight datasets in our paper, and put them into the `data/` file.

## Train and Evaluate

Please revise the dataset path in the configure file `configs/trainer/SuperCPI` and run the commands from `scripts/SuperCPI/`.
For example, the commands of training SuperCPI on Caltech101 for 20 epochs and evaluating are as follows.

### Few-shot learning setting

1 shot: `bash scripts/SuperCPI/main.sh caltech101 20 1`

2 shot: `bash scripts/SuperCPI/main.sh caltech101 20 2`

4shot: `bash scripts/SuperCPI/main.sh caltech101 20 4`

8 shot: `bash scripts/SuperCPI/main.sh caltech101 20 8`

16shot: `bash scripts/SuperCPI/main.sh caltech101 20 16`

After the experiments are finished, you can use `parse_test_res.py` to calculate the average results instead of mannually looking into the log files. For the experiments of 1 shot, the file structure of `output/` is

```
output
|-- SuperCPI/
|    |-- caltech101/
|    |    |-- 1shots/
|    |    |    |-- seed1/
|    |    |    |-- seed2/
|    |    |    |-- seed3/
```

To calculate the average results for this folder, you can run

`python parse_test_res.py output/SuperCPI/caltech101/1shots`

## Acknowledgements

Our code is based on CoOp and MaPLe repositories and corresponding reference paper. We thank all the authors for releasing their code.