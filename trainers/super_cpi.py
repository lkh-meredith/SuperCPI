import os.path as osp
from collections import OrderedDict
import time
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import datetime
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import (MetricMeter, AverageMeter, mkdir_if_missing)
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
# from models.ipc_model import InteractivePromptCLIP
from clip import clip
from tqdm import tqdm
import random

from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
_tokenizer = _Tokenizer()

def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    design_details = {"trainer": 'SUPERCPI',
                      "visual_ctx_length": cfg.TRAINER.SUPERCPI.N_CTX,
                      "text_ctx_length": cfg.TRAINER.SUPERCPI.N_CTX,
                      "search_stage": cfg.TRAINER.SUPERCPI.SEARCH,
                      "fusion_depth": cfg.TRAINER.SUPERCPI.FUSION_DEPTH
                      }
    model = clip.build_model(state_dict or model.state_dict(), design_details, pro=True)

    return model

class Cross_mapping_layer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mapping = nn.Linear(in_dim, out_dim) #

    def forward(self, query_prompt):
        query_prompt = query_prompt.mean(dim=1)
        query_prompt_proj = self.mapping(query_prompt)

        return query_prompt_proj


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, num=None, print_info=False):
        super().__init__()
        n_cls = len(classnames) #100
        nctx = cfg.TRAINER.SUPERCPI.N_CTX
        ctx_init = cfg.TRAINER.SUPERCPI.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]  # 512
        clip_imsize = clip_model.input_resolution  # 224
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        # initialize text context
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        prefix_text = ctx_init
        classnames = [name.replace("_", " ") for name in classnames]
        # name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        hard_prompts = [prefix_text + " " + name + "." for name in classnames]

        tokenized_hard_prompts = torch.cat([clip.tokenize(p) for p in hard_prompts])  # (n_cls, n_tkn) #100 77
        with torch.no_grad():
            self.text_hard_prompt_embedding = clip_model.token_embedding(tokenized_hard_prompts).type(dtype)  # 100 77 512

        # initialize visual context
        ctx_vectors_visual = torch.empty(nctx, 768, dtype=dtype)  # 4 768
        nn.init.normal_(ctx_vectors_visual, std=0.02)
        self.prompts_visual = nn.Parameter(ctx_vectors_visual)

        # random initialization for text prompt
        ctx_vectors_text = torch.empty(nctx, ctx_dim, dtype=dtype) # 4 512
        nn.init.normal_(ctx_vectors_text, std=0.02)
        random_prefix_prompt = " ".join(["X"] * nctx)
        self.prompts_opt_text = nn.Parameter(ctx_vectors_text)
        if num != None:
            print(f"{num}th MultiPromptLearner has constructed!")
            if print_info:
                print(f'Initial textual context: "{ctx_init}"')
                print(f"random textual context: {random_prefix_prompt}")
                print(f"Number of SUPERCPI text context words (tokens): {nctx}")
                print(f"Number of SUPERCPI visual context words (tokens): {nctx}")

        else:
            print('SUPERCPI design: Multi-modal Prompt Learning')
            print(f'Initial textual context: "{ctx_init}"')
            print(f"random textual context: {random_prefix_prompt}")
            print(f"Number of SUPERCPI text context words (tokens): {nctx}")
            print(f"Number of SUPERCPI visual context words (tokens): {nctx}")

        prompts = [random_prefix_prompt + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn) #100 77
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)  # 100 77 512
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + nctx:, :])

        self.n_cls = n_cls
        self.tokenized_prompts = tokenized_prompts
        self.tokenized_hard_prompts = tokenized_hard_prompts

    def construct_prompts(self, ctx, prefix, suffix, label=None):

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(  # 100 77 512
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts

    def forward(self):
        t_ctx = self.prompts_opt_text  # 4 512

        if t_ctx.dim() == 2:
            t_ctx = t_ctx.unsqueeze(0).expand(self.n_cls, -1, -1) #100 4 512

        prefix = self.token_prefix  # 100 1 512
        suffix = self.token_suffix  # 100 64 512
        prompts_text = self.construct_prompts(t_ctx, prefix, suffix)  # 100 77 512

        prompts_visual = self.prompts_visual  # 12 768
        # Now the other way around
        # We will project the textual prompts from 512 to 768
        return prompts_text, prompts_visual, self.text_hard_prompt_embedding

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class Encoder_PRO(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        #visual
        self.conv1_visual = clip_model.conv1_visual
        self.class_embedding_visual = clip_model.class_embedding_visual
        self.positional_embedding_visual = clip_model.positional_embedding_visual
        self.ln_pre_visual = clip_model.ln_pre_visual
        self.ln_post_visual = clip_model.ln_post_visual
        self.proj_visual = clip_model.proj_visual

        #CPI layers
        self.resblocks = clip_model.resblocks

        # language
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, x_visual, visual_ctx, prompts_text, tokenized_prompts, fusion_depth=None,
                t2v_mapping_layer=None, v2t_mapping_layer=None):

        # visual pre-pro
        x_visual = self.conv1_visual(x_visual)  # shape = [*, width, grid, grid]
        x_visual = x_visual.reshape(x_visual.shape[0], x_visual.shape[1], -1)  # shape = [*, width, grid ** 2]
        x_visual = x_visual.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x_visual = torch.cat(
            [self.class_embedding_visual.to(x_visual.dtype) + torch.zeros(x_visual.shape[0], 1, x_visual.shape[-1],
                                                                          dtype=x_visual.dtype, device=x_visual.device),
             x_visual], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x_visual = x_visual + self.positional_embedding_visual.to(x_visual.dtype)

        # After positional embeddings, we will attach prompts with the model, remember only those
        # are trainable parameters here in whole image encoder.
        visual_ctx = visual_ctx.expand(x_visual.shape[0], -1, -1)
        x_visual = torch.cat([x_visual, visual_ctx], dim=1)  # 4 209 768

        # Normal code as before
        x_visual = self.ln_pre_visual(x_visual)

        x_visual = x_visual.permute(1, 0, 2)  # NLD -> LND # 209 4 768

        # text pre pro
        x_text = prompts_text + self.positional_embedding.type(self.dtype)  # 100 77 512
        x_text = x_text.permute(1, 0, 2)  # NLD -> LND # 77 100 512
        # Pass as the list, as nn.sequential cannot process multiple arguments in the forward pass

        combined = [x_visual, x_text, fusion_depth+1, 0, t2v_mapping_layer, v2t_mapping_layer]  # attention_mask third argument is the counter which denotes depth of prompt

        outputs = self.resblocks(combined)

        # visual post_pro
        x_visual = outputs[0]
        x_visual = x_visual.permute(1, 0, 2)  # LND -> NLD  4 213 768

        x_visual = self.ln_post_visual(x_visual[:, 0, :])

        if self.proj_visual is not None:
            x_visual = x_visual @ self.proj_visual.half()  # 4 512

        # text post_pro
        x_text = outputs[1]  # extract the x back from here
        x_text = x_text.permute(1, 0, 2)  # LND -> NLD
        x_text = self.ln_final(x_text).type(self.dtype) #100 512

        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x_text = x_text[torch.arange(x_text.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection.half()  # 100 512

        return x_visual, x_text

class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.fusion_depth = cfg.TRAINER.SUPERCPI.FUSION_DEPTH  # -1-11
        self.search_stage = cfg.TRAINER.SUPERCPI.SEARCH

        self.active_index_buffer = []
        self.up_weight_buffer = []
        self.log_probs_buffer = []

        # Initialize module
        if self.search_stage:
            self.layer_alphas = nn.Parameter(torch.zeros(12))

            self.t2v_mapping_layer_list = nn.ModuleList(
                [Cross_mapping_layer(clip_model.embed_dim, clip_model.vision_width)
                 for _ in range(12)])
            self.v2t_mapping_layer_list = nn.ModuleList(
                [Cross_mapping_layer(clip_model.vision_width, clip_model.embed_dim)
                 for _ in range(12)])

            self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)

            self.tokenized_prompts = self.prompt_learner.tokenized_prompts
            self.tokenized_hard_prompts = self.prompt_learner.tokenized_hard_prompts


        elif self.fusion_depth != -1:
            assert self.fusion_depth != None
            self.t2v_mapping_layer = Cross_mapping_layer(clip_model.embed_dim, clip_model.vision_width)
            self.v2t_mapping_layer = Cross_mapping_layer(clip_model.vision_width, clip_model.embed_dim)

            self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)

            self.tokenized_prompts = self.prompt_learner.tokenized_prompts
            self.tokenized_hard_prompts = self.prompt_learner.tokenized_hard_prompts

        else: #self.fusion_depth == -1
            assert self.fusion_depth != None
            self.t2v_mapping_layer = None
            self.v2t_mapping_layer = None
            self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)

            self.tokenized_prompts = self.prompt_learner.tokenized_prompts
            self.tokenized_hard_prompts = self.prompt_learner.tokenized_hard_prompts

        self.encoder = Encoder_PRO(clip_model)

        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.n_cls = len(classnames)

    def get_fusion_depth(self):
        probs = F.softmax(self.layer_alphas, dim=0).data.cpu().numpy()
        fusion_depth = int(np.argmax(probs))
        full_str = 'The num of fusion depth is ' + str(fusion_depth+1) + ' !'
        print(probs.tolist())
        print(full_str)
        return fusion_depth, probs.tolist()

    def forward(self, image, kab_update_state=None):
        logit_scale = self.logit_scale.exp()

        if self.search_stage:
            if not kab_update_state:
                fusion_depth = random.randint(0, len(self.layer_alphas) - 1)

            else:
                probs = F.softmax(self.layer_alphas, dim=0)
                fusion_depth = torch.multinomial(probs.data, 1)[0].item()

                self.active_index_buffer.append(fusion_depth)
                up_weight = 0.01 * probs[fusion_depth] * (1 - probs[fusion_depth])
                self.up_weight_buffer.append(up_weight)

                log_probs = torch.log(probs[fusion_depth])
                self.log_probs_buffer.append(log_probs)

            self.t2v_mapping_layer = self.t2v_mapping_layer_list[fusion_depth] #0-11
            self.v2t_mapping_layer = self.v2t_mapping_layer_list[fusion_depth]

        else:
            assert self.fusion_depth != None
            fusion_depth = self.fusion_depth

        if self.t2v_mapping_layer != None:
            self.t2v_mapping_layer.half()
        if self.v2t_mapping_layer != None:
            self.v2t_mapping_layer.half()

        prompts_text, prompts_visual, hard_text_prompt = self.prompt_learner()

        image_features, text_features = self.encoder(image.type(self.dtype), prompts_visual,
                                                   prompts_text, self.tokenized_prompts, fusion_depth,
                                                   t2v_mapping_layer=self.t2v_mapping_layer,
                                                   v2t_mapping_layer=self.v2t_mapping_layer
                                                   )

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        return logits


@TRAINER_REGISTRY.register()
class SUPERCPI(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.SUPERCPI.PREC in ["fp16", "fp32", "amp"] # CLIP's default precision is fp16

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        # initialize
        self.search_stage = cfg.TRAINER.SUPERCPI.SEARCH
        self.fusion_depth = cfg.TRAINER.SUPERCPI.FUSION_DEPTH #[-1,11], -1 denotes VL independent
        self.warmup_search_epoch = cfg.TRAINER.SUPERCPI.WARMUP_SEARCH_EPOCH

        self.arch_loss_buffer = []
        self.loss_ce_buffer = []
        self.score_buffer = []
        self.reward_buffer = []


        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.SUPERCPI.PREC == "fp32" or cfg.TRAINER.SUPERCPI.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                if "t2v_mapping_layer" in name:
                    param.requires_grad_(True)
                elif "v2t_mapping_layer" in name:
                    param.requires_grad_(True)
                elif "t2v_mapping_layer_list" in name:
                    param.requires_grad_(True)
                elif "v2t_mapping_layer_list" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        pytorch_total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Updated parameters count: {pytorch_total_params / 1e6:.2f}M")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # NOTE: only give prompt_learner to the optimizer
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("model", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.SUPERCPI.PREC == "amp" else None


    def before_train(self):
        directory = self.cfg.OUTPUT_DIR
        if self.cfg.RESUME:
            directory = self.cfg.RESUME
        self.start_epoch = self.resume_model_if_exist(directory)

        # Initialize summary writer
        if self.search_stage:
            writer_dir = osp.join(self.output_dir, "tensorboard")
            mkdir_if_missing(writer_dir)
            self.init_writer(writer_dir)

        # Remember the starting time (for computing the elapsed time)
        self.time_start = time.time()

    def train(self):
        self.before_train()  # prepare
        if self.search_stage:
            self.kab_test_iter = iter(self.val_loader)
        else:
            self.kab_test_iter = None

        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.run_epoch_kab()

            if not self.search_stage:
                self.after_epoch() #保存模型

        best_fusion_depth = self.after_train()
        return best_fusion_depth

    def after_train(self):
        print("Finish training")

        do_test = not self.cfg.TEST.NO_TEST
        fusion_depth = None
        if do_test:
            if self.cfg.TEST.FINAL_MODEL == "best_val":
                print("Deploy the model with the best val performance")
                self.load_model(self.output_dir)
            else:
                print("Deploy the last-epoch model")

            if self.search_stage:
                self.search_stage = False
                fusion_depth, prob_list = self.model.get_fusion_depth()

                self.model.search_stage = self.search_stage

                print(f"=== Max {fusion_depth + 1} fusion depth model evaluation test data ===")
                self.model.fusion_depth = fusion_depth
                self.model.t2v_mapping_layer = self.model.t2v_mapping_layer_list[fusion_depth]
                self.model.v2t_mapping_layer = self.model.v2t_mapping_layer_list[fusion_depth]
                self.test(split="test", fusion_depth=fusion_depth + 1)

            else:
                print("=== Evaluation in test data ===")
                self.test(split="test")

        # Show elapsed time
        elapsed = round(time.time() - self.time_start)
        elapsed = str(datetime.timedelta(seconds=elapsed))
        print(f"Elapsed: {elapsed}")

        # Close writer
        self.close_writer()

        return fusion_depth


    def run_epoch_kab(self):
        losses = MetricMeter()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        self.num_batches = len(self.train_loader_x)

        end = time.time()
        for self.batch_idx, batch in enumerate(self.train_loader_x):
            self.set_model_mode("train")
            data_time.update(time.time() - end)

            loss_summary = self.forward_backward(batch)
            batch_time.update(time.time() - end)
            losses.update(loss_summary)

            meet_freq = (self.batch_idx + 1) % self.cfg.TRAIN.PRINT_FREQ == 0
            only_few_batches = self.num_batches < self.cfg.TRAIN.PRINT_FREQ
            if meet_freq or only_few_batches:
                nb_remain = 0
                nb_remain += self.num_batches - self.batch_idx - 1
                nb_remain += (self.max_epoch - self.epoch - 1) * self.num_batches
                eta_seconds = batch_time.avg * nb_remain
                eta = str(datetime.timedelta(seconds=int(eta_seconds)))

                info = []
                info += [f"epoch [{self.epoch + 1}/{self.max_epoch}]"]
                info += [f"batch [{self.batch_idx + 1}/{self.num_batches}]"]
                info += [f"time {batch_time.val:.3f} ({batch_time.avg:.3f})"]
                info += [f"data {data_time.val:.3f} ({data_time.avg:.3f})"]
                info += [f"{losses}"]
                info += [f"lr {self.get_current_lr():.4e}"]
                info += [f"eta {eta}"]
                print(" ".join(info))

            n_iter = self.epoch * self.num_batches + self.batch_idx

            if self.search_stage:
                for name, meter in losses.meters.items():
                    self.write_scalar("train/" + name, meter.avg, n_iter)
                self.write_scalar("train/lr", self.get_current_lr(), n_iter)

            end = time.time()

        return losses

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        # scaler = self.scaler
        prec = self.cfg.TRAINER.SUPERCPI.PREC

        if prec == "fp16":
            kab_update_state = False #不进行search
            logits = model(image, kab_update_state) #随机采样一种情况进行训练
            loss = F.cross_entropy(logits, label)

            optim.zero_grad()
            loss.backward()
            optim.step()

            if self.search_stage:
                if self.epoch >= self.warmup_search_epoch:
                    try:
                        eval_batch = next(self.kab_test_iter)

                    except StopIteration:
                        self.kab_test_iter = iter(self.val_loader)
                        eval_batch = next(self.kab_test_iter)

                    kab_update_state = True
                    avg_score, avg_arch_loss, avg_loss_ce, max_reward = self.kab_update_step(eval_batch, kab_update_state)

                    n_iter = self.num_batches * self.epoch + self.batch_idx

                    print(f"iter {n_iter} step",'Avg arch Loss %.4f\t Avg ce loss %.4f\t Avg Score %.4f\t Max Reward %.4f\t' % (
                        avg_arch_loss, avg_loss_ce, avg_score, max_reward))
                    _, prob_list = self.model.get_fusion_depth()

                    for i in range(len(prob_list)):
                        self.write_scalar(f"search/prob_fusion_layer{i+1}", prob_list[i], n_iter)

                    self.write_scalar(f"search/max_reward", max_reward, n_iter)
                    self.write_scalar(f"search/avg_score", avg_score, n_iter)
                    self.write_scalar(f"search/avg_arch_loss", avg_arch_loss, n_iter)
                    self.write_scalar(f"search/avg_loss_ce", avg_loss_ce, n_iter)

                    self.model.active_index_buffer = []
                    self.model.up_weight_buffer = []
                    self.arch_loss_buffer = []
                    self.loss_ce_buffer = []
                    self.score_buffer = []
                    self.reward_buffer = []

                else:
                    pass

            loss_summary = {"loss": loss.item()}

            if (self.batch_idx + 1) == self.num_batches:
                self.update_lr()

            return loss_summary

    def kab_update_step(self, eval_batch, kab_update_state):
        eval_image, eval_label = self.parse_batch_test(eval_batch)

        self.set_model_mode("eval")
        for i in range(10):
            with torch.no_grad():
                self.evaluator.reset()
                logits = self.model(eval_image, kab_update_state=kab_update_state)
                loss_ce = F.cross_entropy(logits, eval_label)
                self.loss_ce_buffer.append(loss_ce)

                self.evaluator.process(logits, eval_label)
                print(f"=== search/epoch{self.epoch+1}/batch{self.batch_idx}/{i}th sampling ===")
                results = self.evaluator.evaluate()

                score = results["accuracy"]
                self.score_buffer.append(score)

        arch_loss = 0
        if self.model.layer_alphas.grad is not None:
            self.model.layer_alphas.grad.data.zero_()

        for log_probs in self.model.log_probs_buffer:
            arch_loss = arch_loss + log_probs

        self.model.log_probs_buffer = []
        arch_loss = -arch_loss
        self.arch_loss_buffer.append(arch_loss)

        avg_arch_loss = sum(self.arch_loss_buffer) / len(self.arch_loss_buffer)
        avg_score = sum(self.score_buffer) / len(self.score_buffer)
        avg_loss_ce = sum(self.loss_ce_buffer) / len(self.loss_ce_buffer)

        for i in range(10):
            reward = self.score_buffer[i] - avg_score
            self.reward_buffer.append(reward)

        for j in range(10):
            sample = self.model.active_index_buffer[j]
            self.model.layer_alphas.data[sample] += self.reward_buffer[j] * self.model.up_weight_buffer[j]

        max_reward = max(self.reward_buffer)

        return avg_score, avg_arch_loss, avg_loss_ce, max_reward


    @torch.no_grad()
    def test(self, split=None, fusion_depth=None):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            logits = self.model_inference(input)

            self.evaluator.process(logits, label)

        results = self.evaluator.evaluate()

        return list(results.values())[0]


    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def parse_batch_test(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]

            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)