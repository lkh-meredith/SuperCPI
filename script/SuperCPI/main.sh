#!/bin/bash

# custom config
DATA=""
TRAINER=SUPERCPI

DATASET=$1
MAX_EPOCH=$2
SHOTS=$3  # number of shots (1, 2, 4, 8, 16)

NCTX=2 #number of context tokens

CFG=vit_b16_ep20_batch4  # config file

SUBSAMPLES=all
NUM_WORKERS=12
FUSION_DEPTH=None
BATCH_SIZE=4
SEARCH=True
WARMUP_SEARCH_EPOCH=1
for SEED in 1 2 3
do
    DIR=./output/${TRAINER}/few_shots/${DATASET}/${SHOTS}shots/seed${SEED}/
    CUDA_VISIBLE_DEVICES=0 python ./train_surper.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file ./configs/datasets/${DATASET}.yaml \
    --config-file ./configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    TRAINER.SURPER_IPC_PRO.N_CTX ${NCTX} \
    TRAINER.SURPER_IPC_PRO.FUSION_DEPTH ${FUSION_DEPTH} \
    TRAINER.SURPER_IPC_PRO.SEARCH ${SEARCH} \
    TRAINER.SURPER_IPC_PRO.WARMUP_SEARCH_EPOCH ${WARMUP_SEARCH_EPOCH} \
    DATASET.NUM_SHOTS ${SHOTS} \
    DATASET.SUBSAMPLE_CLASSES ${SUBSAMPLES} \
    DATALOADER.TRAIN_X.BATCH_SIZE ${BATCH_SIZE}\
    DATALOADER.NUM_WORKERS ${NUM_WORKERS} \
    OPTIM.MAX_EPOCH ${MAX_EPOCH}
done

