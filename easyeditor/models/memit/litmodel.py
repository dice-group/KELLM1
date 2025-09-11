import copy
import os
import pdb
from typing import Optional, Any, Union

import deepspeed
import lightning as L
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS
from torch import nn, optim
from torch.optim.adam import Adam

import cfg as c
import torch

local_rank = int(os.getenv("LOCAL_RANK", "0"))
world_size = c.gpu_num # int(os.getenv("WORLD_SIZE", "1"))


class LitAutoModel(L.LightningModule):

    def __init__(self, model):
        super().__init__()
        self.model = model
        # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)

    def training_step(self, batch, batch_idx):
        input_ids, output_ids = batch
        outputs = self.model(input_ids)
        loss = nn.functional.cross_entropy(outputs.logits.view(-1, outputs.logits.shape[-1]), output_ids.view(-1))
        self.log('train loss', loss)
        if c.batch_per_save != 0 and batch_idx % c.batch_per_save == 0:
            self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-train loss={loss:.2f}.ckpt')
        return loss

    def validation_step(self, batch, batch_idx):
        input_ids, output_ids = batch
        outputs = self.model(input_ids)
        loss = nn.functional.cross_entropy(outputs.logits.view(-1, outputs.logits.shape[-1]), output_ids.view(-1))
        self.log('val loss', loss)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=c.lr_short)
        return optimizer

def dot(a, b):
    # res = 0
    # for _a, _b in zip(a, b):
    #     if _a is None or _b is None: continue
    #     res += torch.dot(_a.view(-1), _b.view(-1))
    return sum([torch.dot(a[i].view(-1), b[i].view(-1)) for i in range(len(a))])
    # return res

class LitModelForAdjust(L.LightningModule):

    def __init__(self, model: nn.Module, model0: Optional[nn.Module] = None, accumulate_step=1, copy_model: bool = False):
        super().__init__()
        self.model = model
        self.automatic_optimization = False
        self.model0 = model0
        self.accumulate = accumulate_step
        self.accumulated_grad = None
        self.accumulated_loss_short = None
        self.accumulated_loss0 = None
        self.accumulated_grad_short = None
        self.grad_parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.parameters0 = None
        self.copy_model = copy_model
        # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)

    def clear_accumulated_var(self):
        self.accumulated_grad = [torch.zeros_like(p) for p in self.grad_parameters]
        self.accumulated_grad_short = [torch.zeros_like(p) for p in self.grad_parameters]
        self.accumulated_loss_short = 0
        self.accumulated_loss0 = 0

    def on_train_start(self) -> None:
        if self.copy_model and self.model0 is None:
            self.model0 = copy.deepcopy(self.model)
        else:
            self.parameters0 = [p.detach().clone() for p in self.model.parameters() if p.requires_grad]
        if self.accumulate > 1:
            self.clear_accumulated_var()
        self.model.train()

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids

        output = self.model(input_id_short)

        optimizer.zero_grad()
        loss_short = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]), output_id_short.view(-1)).to(torch.float32)
        if torch.isnan(loss_short):
            print('loss_short is nan')
            return
        if self.accumulate > 1: self.accumulated_loss_short += loss_short / self.accumulate

        with torch.no_grad():
            parameters_bak = [p.detach().clone() for p in self.grad_parameters]
            if self.copy_model:
                output = self.model0(input_id_short)
            else:
                for p, q in zip(self.grad_parameters, self.parameters0):
                    p.data = q.data
                output = self.model(input_id_short)
                for p, q in zip(self.grad_parameters, parameters_bak):
                    p.data = q.data
        loss0 = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]), output_id_short.view(-1)).detach()
        if torch.isnan(loss0):
            print('loss0 is nan')
            return
        if self.accumulate > 1: self.accumulated_loss0 += loss0 / self.accumulate

        self.log('loss0', loss0, sync_dist=True)
        self.log('train loss short', loss_short, sync_dist=True)
        self.log('absolute error', torch.abs(loss0.detach() - loss_short.detach()), sync_dist=True)
        self.log('relative error', torch.abs(loss0.detach() - loss_short.detach()) / loss0.detach(), sync_dist=True)

        self.manual_backward(loss_short / self.accumulate)

        grad_short = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]

        if self.accumulate > 1:
            self.accumulated_grad_short = [self.accumulated_grad_short[i] + grad_short[i] for i in range(len(grad_short))]

        optimizer.zero_grad()
        output = self.model(input_id_long)
        loss_long = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]), output_id_long.view(-1))
        if torch.isnan(loss_long):
            print('loss_long is nan')
            return

        self.log('train loss long', loss_long)
        self.manual_backward(loss_long / self.accumulate)

        grad_long = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]
        optimizer.zero_grad()
        dot_short_long = dot(grad_short, grad_long)
        dot_short_short = dot(grad_short, grad_short)
        orthogonal_factor = dot_short_long / (dot_short_short + c.divide_eps)

        orthogonal_vector = [(grad_long[i] - orthogonal_factor * grad_short[i]) for i in range(len(grad_short))]

        # grad = [orthogonal_vector[i] + adjust_factor * grad_short[i] for i in range(len(grad_short))]
        if self.accumulate > 1:
            self.accumulated_grad = [self.accumulated_grad[i] + orthogonal_vector[i] for i in range(len(grad_short))]
            if (batch_idx + 1) % self.accumulate == 0:
                adjust_factor = (self.accumulated_loss0 - self.accumulated_loss_short) / (dot(self.accumulated_grad_short, self.accumulated_grad_short) + c.divide_eps) * (1 + c.adjust_t)
                loss = sum([torch.sum(p * g.detach()) for p, g in zip(self.grad_parameters, self.accumulated_grad)])
                self.log('train orthogonal loss', loss, sync_dist=True)
                self.manual_backward(loss)
                optimizer.step()
                for p, g in zip(self.grad_parameters, self.accumulated_grad_short):
                    p.data = p.data + adjust_factor * g
                self.clear_accumulated_var()
        else:
            adjust_factor = (loss0 - loss_short) / (dot_short_short + c.divide_eps) * (1 + c.adjust_t)
            loss = sum([torch.sum(p * g) for p, g in zip(self.grad_parameters, orthogonal_vector)])
            # loss = 0
            # for p, g in zip(self.grad_parameters, orthogonal_vector):
            #     if g is not None:
            #         print('g is not None')
            #         loss += torch.sum(p * g.detach())
            # loss = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]), output_id_long.view(-1))
            # for p, g in zip(self.grad_parameters, orthogonal_vector):
            #     p.grad = g
            self.log('train orthogonal loss', loss, sync_dist=True)
            # if loss != 0:
            self.manual_backward(loss)
            optimizer.step()
            for p, g in zip(self.grad_parameters, grad_short):
                if g is not None:
                    p.data += adjust_factor * g
        if c.batch_per_save != 0 and batch_idx % c.batch_per_save == 0:
            self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-short={loss_short:.2f}-long={loss_long}.ckpt')

    def validation_step(self, batch, batch_idx):
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids
        output_short = self.model(input_id_short)
        loss_short = nn.functional.cross_entropy(output_short.logits.view(-1, output_short.logits.shape[-1]), output_id_short.view(-1))
        self.log('val loss short', loss_short, sync_dist=True)
        output_long = self.model(input_id_long)
        loss_long = nn.functional.cross_entropy(output_long.logits.view(-1, output_long.logits.shape[-1]), output_id_long.view(-1))
        self.log('val loss long', loss_long, sync_dist=True)

    def configure_optimizers(self):
        # optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        optimizer = Adam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        return optimizer

class ClassicLitModelForAdjust(L.LightningModule):
    def __init__(self, model: nn.Module, accumulate_step=1):
        super().__init__()
        self.model = model
        self.automatic_optimization = False
        self.grad_parameters = [p for p in self.model.parameters() if p.requires_grad]
        for x in self.model.parameters():
            deepspeed.zero.register_external_parameter(self, x)
        # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)


    def on_train_start(self) -> None:
        self.model.train()

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids

        optimizer.zero_grad()
        output = self.model(input_id_long, labels=output_id_long)
        loss_long = output.loss

        self.manual_backward(loss_long / 2)
        output = self.model(input_id_short, labels=output_id_short)
        loss_short = output.loss

        self.log('train loss long', loss_long)
        self.log('train loss short', loss_short)
        self.manual_backward(loss_short / 2)

        if torch.isnan(loss_long) or torch.isnan(loss_short):
            optimizer.zero_grad()

        optimizer.step()

        if c.batch_per_save != 0 and batch_idx % c.batch_per_save == 0:
            self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-long={loss_long}.ckpt')

    def validation_step(self, batch, batch_idx):
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids
        output_short = self.model(input_id_short, label=output_id_short)
        loss_short = output_short.loss
        if not torch.isnan(loss_short):
            self.log('val loss short', loss_short, sync_dist=True)
        output_long = self.model(input_id_long, label=output_id_long)
        loss_long = output_long.loss
        if not torch.isnan(loss_long):
            self.log('val loss long', loss_long, sync_dist=True)

    def on_validation_epoch_end(self):
        loss_short = torch.stack([x['loss_short'] for x in self.validation_step_outputs])
        loss_long = torch.stack([x['loss_long'] for x in self.validation_step_outputs])
        short_variance = torch.var(loss_short[~torch.isnan(loss_short)])
        long_variance = torch.var(loss_long[~torch.isnan(loss_long)])
        self.log('val short variance', short_variance, sync_dist=True)
        self.log('val long variance', long_variance, sync_dist=True)
        print('validation finished with short variance:', short_variance, 'long variance:', long_variance)
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        # optimizer = Adam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        return optimizer


class FinetuneModel(L.LightningModule):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.automatic_optimization = False
        self.grad_parameters = [p for p in self.model.parameters() if p.requires_grad]
        for x in self.model.parameters():
            deepspeed.zero.register_external_parameter(self, x)
        self.validation_step_outputs = []
        # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)


    def on_train_start(self) -> None:
        self.model.train()

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        input_id, output_id = batch[0]

        optimizer.zero_grad()
        output = self.model(input_id, labels=output_id)
        loss = output.loss

        self.manual_backward(loss / 2)

        input_id, output_id = batch[1]

        output = self.model(input_id, labels=output_id)
        loss = output.loss

        self.manual_backward(loss / 2)

        self.log('train loss long', loss)

        if torch.isnan(loss):
            optimizer.zero_grad()

        optimizer.step()

        if c.batch_per_save != 0 and batch_idx % c.batch_per_save == 0:
            self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-loss={loss}.ckpt')

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        input_id, output_id = batch
        output = self.model(input_id, labels=output_id)
        loss = output.loss
        if dataloader_idx == 0:
            self.log('val loss short', loss, sync_dist=True, add_dataloader_idx=False)
        else:
            self.log('val loss long', loss, sync_dist=True, add_dataloader_idx=False)
        if dataloader_idx == 0:
            self.validation_step_outputs.append({'loss_short': loss})

    def on_validation_epoch_end(self):
        if len(self.validation_step_outputs) == 0:
            return
        loss_short = torch.stack([x['loss_short'] for x in self.validation_step_outputs])
        short_variance = torch.var(loss_short[~torch.isnan(loss_short)])
        self.log('val short variance', short_variance, sync_dist=True)
        print('validation finished with short variance:', short_variance)
        print('validation finished with short variance:', short_variance)
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        # optimizer = Adam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        return optimizer

# TODO ZZ
class LitModelForAdjustSingleModel(L.LightningModule):

    def __init__(self, model: nn.Module, model_type: Union[str, None] = None, accumulate_step=1):
        super().__init__()
        self.model = model
        self.automatic_optimization = False
        self.accumulate = accumulate_step
        self.accumulated_grad = None
        self.accumulated_loss_short = None
        self.accumulated_loss0 = None
        self.accumulated_grad_short = None
        self.validation_step_outputs = []
        self.model_type = model_type
        for x in self.model.parameters():
            deepspeed.zero.register_external_parameter(self, x)
        self.grad_parameters = [p for p in self.model.parameters() if p.requires_grad]
        # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)

    def clear_accumulated_var(self):
        self.accumulated_grad = [torch.zeros_like(p) for p in self.grad_parameters]
        self.accumulated_grad_short = [torch.zeros_like(p) for p in self.grad_parameters]
        self.accumulated_loss_short = 0
        self.accumulated_loss0 = 0

    def on_train_start(self) -> None:
        if self.accumulate > 1:
            self.clear_accumulated_var()
        self.model.train()
        # if c.val_at_first: self.trainer.validate(self, self.trainer.val_dataloaders)

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids
        optimizer.zero_grad()
        if self.model_type in ['chatglm3']:
            output = self.model(input_id_short, labels=output_id_short)
            loss_short = output.loss
        elif self.model_type in ['llama']:
            output = self.model(input_id_short)
            loss_short = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]),
                                                     output_id_short.view(-1))
        else:
            raise ValueError('model type not supported')
        if self.accumulate > 1: self.accumulated_loss_short += loss_short / self.accumulate

        self.log('train loss short', loss_short, sync_dist=True)

        self.manual_backward(loss_short)
        # loss_short.backward()

        grad_short = [deepspeed.utils.safe_get_full_grad(p) for p in self.grad_parameters]
        # grad_short = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]

        if self.accumulate > 1:
            self.accumulated_grad_short = [self.accumulated_grad_short[i] + grad_short[i] for i in
                                           range(len(grad_short))]

        optimizer.zero_grad()
        if self.model_type in ['chatglm3']:
            output = self.model(input_id_long, labels=output_id_long)
            loss_long = output.loss
        elif self.model_type in ['llama']:
            output = self.model(input_id_long)
            loss_long = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]),
                                                     output_id_long.view(-1))
        else:
            raise ValueError('model type not supported')

        self.log('train loss long', loss_long)
        self.manual_backward(loss_long / self.accumulate)

        grad_long = [deepspeed.utils.safe_get_full_grad(p) for p in self.grad_parameters]
        # grad_long = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]
        optimizer.zero_grad()
        dot_short_long = dot(grad_short, grad_long)
        dot_short_short = dot(grad_short, grad_short)
        orthogonal_factor = dot_short_long / (dot_short_short + c.divide_eps)

        orthogonal_vector = [(grad_long[i] - orthogonal_factor * grad_short[i]) for i in range(len(grad_short))]

        # grad = [orthogonal_vector[i] + adjust_factor * grad_short[i] for i in range(len(grad_short))
        loss = sum([torch.sum(p * g) for p, g in zip(self.grad_parameters, orthogonal_vector)])
        self.log('train orthogonal loss', loss, sync_dist=True)
        # if loss != 0:
        self.manual_backward(loss)
        if torch.isnan(loss_long) or torch.isnan(loss_short):
            optimizer.zero_grad()
            print('loss nan')
        optimizer.step()

        if c.batch_per_save and (batch_idx + 1) % c.batch_per_save == 0:
            self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-short={loss_short:.2f}-long={loss_long}.ckpt')
        # if (batch_idx + 1) % c.batch_per_valid == 0:
        #     self.trainer.validate(self, self.trainer.val_dataloaders)

    def validation_step(self, batch, batch_idx):
        input_ids, output_ids = batch
        input_id_short, input_id_long = input_ids
        output_id_short, output_id_long = output_ids
        if self.model_type in ['chatglm3']:
            output = self.model(input_id_short, labels=output_id_short)
            loss_short = output.loss
        elif self.model_type in ['llama']:
            output = self.model(input_id_short)
            loss_short = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]),
                                                     output_id_short.view(-1))
        else:
            raise ValueError('model type not supported')
        if not torch.isnan(loss_short):
            self.log('val loss short', loss_short, sync_dist=True)
        output_long = self.model(input_id_long, labels=output_id_long)
        loss_long = output_long.loss
        if not torch.isnan(loss_long):
            self.log('val loss long', loss_long, sync_dist=True)
        self.validation_step_outputs.append({'loss_short': loss_short, 'loss_long': loss_long})

    def on_validation_epoch_end(self):
        loss_short = torch.stack([x['loss_short'] for x in self.validation_step_outputs])
        loss_long = torch.stack([x['loss_long'] for x in self.validation_step_outputs])
        short_variance = torch.var(loss_short[~torch.isnan(loss_short)])
        long_variance = torch.var(loss_long[~torch.isnan(loss_long)])
        self.log('val short variance', short_variance, sync_dist=True)
        self.log('val long variance', long_variance, sync_dist=True)
        print('validation finished with short variance:', short_variance, 'long variance:', long_variance)
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        # optimizer = Adam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
        return optimizer

# class LitModelForAdjustSingleModel(L.LightningModule):
#
#     def __init__(self, model: nn.Module, accumulate_step=1):
#         super().__init__()
#         self.model = model
#         self.automatic_optimization = False
#         self.accumulate = accumulate_step
#         self.accumulated_grad = None
#         self.accumulated_loss_short = None
#         self.accumulated_loss0 = None
#         self.accumulated_grad_short = None
#         for x in self.model.parameters():
#             deepspeed.zero.register_external_parameter(self, x)
#         self.grad_parameters = [p for p in self.model.parameters() if p.requires_grad]
#         self.validation_step_outputs = []
#         # self.text2text_generator = Text2TextGenerationPipeline(self.model, self.tokenizer)
#
#     def clear_accumulated_var(self):
#         self.accumulated_grad = [torch.zeros_like(p) for p in self.grad_parameters]
#         self.accumulated_grad_short = [torch.zeros_like(p) for p in self.grad_parameters]
#         self.accumulated_loss_short = 0
#         self.accumulated_loss0 = 0
#
#     def on_train_start(self) -> None:
#         if self.accumulate > 1:
#             self.clear_accumulated_var()
#         self.model.train()
#         # if c.val_at_first: self.trainer.validate(self, self.trainer.val_dataloaders)
#
#     def training_step(self, batch, batch_idx):
#         optimizer = self.optimizers()
#         input_ids, output_ids = batch
#         input_id_short, input_id_long = input_ids
#         output_id_short, output_id_long = output_ids
#
#         output = self.model(input_id_short)
#
#         optimizer.zero_grad()
#         loss_short = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]),
#                                                  output_id_short.view(-1))
#         if self.accumulate > 1: self.accumulated_loss_short += loss_short / self.accumulate
#
#         self.log('train loss short', loss_short, sync_dist=True)
#
#         self.manual_backward(loss_short)
#         # loss_short.backward()
#
#         grad_short = [deepspeed.utils.safe_get_full_grad(p) for p in self.grad_parameters]
#         # grad_short = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]
#
#         if self.accumulate > 1:
#             self.accumulated_grad_short = [self.accumulated_grad_short[i] + grad_short[i] for i in
#                                            range(len(grad_short))]
#
#         optimizer.zero_grad()
#         output = self.model(input_id_long)
#         loss_long = nn.functional.cross_entropy(output.logits.view(-1, output.logits.shape[-1]),
#                                                 output_id_long.view(-1))
#
#         self.log('train loss long', loss_long)
#         self.manual_backward(loss_long / self.accumulate)
#
#         grad_long = [deepspeed.utils.safe_get_full_grad(p) for p in self.grad_parameters]
#         # grad_long = [p.grad.detach() if p.grad is not None else torch.zeros_like(p.data) for p in self.grad_parameters]
#         optimizer.zero_grad()
#         dot_short_long = dot(grad_short, grad_long)
#         dot_short_short = dot(grad_short, grad_short)
#         orthogonal_factor = dot_short_long / (dot_short_short + c.divide_eps)
#
#         orthogonal_vector = [(grad_long[i] - orthogonal_factor * grad_short[i]) for i in range(len(grad_short))]
#
#         # grad = [orthogonal_vector[i] + adjust_factor * grad_short[i] for i in range(len(grad_short))]
#         if self.accumulate > 1:
#             self.accumulated_grad = [self.accumulated_grad[i] + orthogonal_vector[i] for i in range(len(grad_short))]
#             if (batch_idx + 1) % self.accumulate == 0:
#                 adjust_factor = (self.accumulated_loss0 - self.accumulated_loss_short) / (
#                             dot(self.accumulated_grad_short, self.accumulated_grad_short) + c.divide_eps) * (
#                                             1 + c.adjust_t)
#                 loss = sum([torch.sum(p * g.detach()) for p, g in zip(self.grad_parameters, self.accumulated_grad)])
#                 self.log('train orthogonal loss', loss, sync_dist=True)
#                 self.manual_backward(loss)
#                 optimizer.step()
#                 for p, g in zip(self.grad_parameters, self.accumulated_grad_short):
#                     p.data = p.data + adjust_factor * g
#                 self.clear_accumulated_var()
#         else:
#             loss = sum([torch.sum(p * g) for p, g in zip(self.grad_parameters, orthogonal_vector)])
#             self.log('train orthogonal loss', loss, sync_dist=True)
#             # if loss != 0:
#             self.manual_backward(loss)
#             if torch.isnan(loss_long) or torch.isnan(loss_short):
#                 optimizer.zero_grad()
#                 print('loss nan')
#             optimizer.step()
#
#         if (batch_idx + 1) % c.batch_per_save == 0:
#             self.trainer.save_checkpoint(f'checkpoint-epoch={self.current_epoch}-batch={batch_idx}-short={loss_short:.2f}-long={loss_long}.ckpt')
#         # if (batch_idx + 1) % c.batch_per_valid == 0:
#         #     self.trainer.validate(self, self.trainer.val_dataloaders)
#
#     def validation_step(self, batch, batch_idx):
#         input_ids, output_ids = batch
#         input_id_short, input_id_long = input_ids
#         output_id_short, output_id_long = output_ids
#         output_short = self.model(input_id_short)
#         loss_short = nn.functional.cross_entropy(output_short.logits.view(-1, output_short.logits.shape[-1]), output_id_short.view(-1))
#         if not torch.isnan(loss_short):
#             self.log('val loss short', loss_short, sync_dist=True)
#         output_long = self.model(input_id_long)
#         loss_long = nn.functional.cross_entropy(output_long.logits.view(-1, output_long.logits.shape[-1]), output_id_long.view(-1))
#         if not torch.isnan(loss_long):
#             self.log('val loss long', loss_long, sync_dist=True)
#         self.validation_step_outputs.append({'loss_short': loss_short, 'loss_long': loss_long})
#
#     def on_validation_epoch_end(self):
#         loss_short = torch.stack([x['loss_short'] for x in self.validation_step_outputs])
#         loss_long = torch.stack([x['loss_long'] for x in self.validation_step_outputs])
#         short_variance = torch.var(loss_short[~torch.isnan(loss_short)])
#         long_variance = torch.var(loss_long[~torch.isnan(loss_long)])
#         self.log('val short variance', short_variance)
#         self.log('val long variance', long_variance)
#         print('validation finished with short variance:', short_variance, 'long variance:', long_variance)
#         self.validation_step_outputs.clear()
#
#     def configure_optimizers(self):
#         optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
#         # optimizer = Adam(self.grad_parameters, lr=c.lr_adjust, eps=c.adam_eps)
#         return optimizer