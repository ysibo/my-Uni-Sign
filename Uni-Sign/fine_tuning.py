import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from models import Uni_Sign
import utils as utils
from datasets import S2T_Dataset
import os
import time
import argparse, json, datetime
from pathlib import Path
import math
import sys
from timm.optim import create_optimizer
from models import get_requires_grad_dict
from SLRT_metrics import translation_performance, islr_performance, wer_list
from transformers import get_scheduler
from config import *


# 自定义日志类：同时输出到终端和文件
class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_file = open(filename, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()  # 确保立即写入

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def main(args):
    utils.init_distributed_mode_ds(args)

    # 在主进程中初始化日志文件
    if utils.is_main_process():
        log_file_path = os.path.join(args.output_dir, 'outputlog')
        sys.stdout = TeeLogger(log_file_path)
        sys.stderr = TeeLogger(log_file_path)

    print(args)
    utils.set_seed(args.seed)

    print(f"Creating dataset:")

    train_data = S2T_Dataset(path=train_label_paths[args.dataset],
                             args=args, phase='train')
    print(train_data)
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_data, shuffle=True)
    train_dataloader = DataLoader(train_data,
                                  batch_size=args.batch_size,
                                  num_workers=args.num_workers,
                                  collate_fn=train_data.collate_fn,
                                  sampler=train_sampler,
                                  pin_memory=args.pin_mem,
                                  drop_last=True)

    test_data = S2T_Dataset(path=test_label_paths[args.dataset],
                            args=args, phase='test')
    print(test_data)
    # test_sampler = torch.utils.data.distributed.DistributedSampler(test_data,shuffle=False)
    test_sampler = torch.utils.data.SequentialSampler(test_data)
    test_dataloader = DataLoader(test_data,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 collate_fn=test_data.collate_fn,
                                 sampler=test_sampler,
                                 pin_memory=args.pin_mem)

    if "How2Sign" not in args.dataset:
        dev_data = S2T_Dataset(path=dev_label_paths[args.dataset],
                               args=args, phase='dev')
        print(dev_data)
        # dev_sampler = torch.utils.data.distributed.DistributedSampler(dev_data,shuffle=False)
        dev_sampler = torch.utils.data.SequentialSampler(dev_data)
        dev_dataloader = DataLoader(dev_data,
                                    batch_size=args.batch_size,
                                    num_workers=args.num_workers,
                                    collate_fn=dev_data.collate_fn,
                                    sampler=dev_sampler,
                                    pin_memory=args.pin_mem)
    else:
        dev_dataloader = test_dataloader

    print(f"Creating model:")
    model = Uni_Sign(args=args)

    model.cuda()
    model.train()
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    if args.finetune != '':
        print('***********************************')
        print('Load Checkpoint...')
        print('***********************************')
        state_dict = torch.load(args.finetune, map_location='cpu')['model']

        ret = model.load_state_dict(state_dict, strict=True)
        print('Missing keys: \n', '\n'.join(ret.missing_keys))
        print('Unexpected keys: \n', '\n'.join(ret.unexpected_keys))

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module
    n_parameters = utils.count_parameters_in_MB(model_without_ddp)
    print(f'number of params: {n_parameters}M')

    optimizer = create_optimizer(args, model_without_ddp)
    lr_scheduler = get_scheduler(
        name='cosine',
        optimizer=optimizer,
        num_warmup_steps=int(args.warmup_epochs * len(train_dataloader) / args.gradient_accumulation_steps),
        num_training_steps=int(args.epochs * len(train_dataloader) / args.gradient_accumulation_steps),
    )

    model, optimizer, lr_scheduler = utils.init_deepspeed(args, model, optimizer, lr_scheduler)
    model_without_ddp = model.module.module
    # print(model_without_ddp)
    print(optimizer)

    output_dir = Path(args.output_dir)

    start_time = time.time()
    max_accuracy = 0
    if args.task == "CSLR":
        max_accuracy = 1000

    if args.eval:
        if utils.is_main_process():
            if args.task != "ISLR" and "How2Sign" not in args.dataset:
                print("📄 dev result")
                evaluate(args, dev_dataloader, model, model_without_ddp, phase='dev')
            print("📄 test result")
            evaluate(args, test_dataloader, model, model_without_ddp, phase='test')

        return
    print(f"Start training for {args.epochs} epochs")

    # 初始化最佳指标字典（用于跟踪不同任务的最佳性能）
    max_accuracy = {
        'SLT': 0,  # BLEU-4, 越高越好
        'ISLR': 0,  # top1_acc_pi, 越高越好
        'CSLR': 1000  # WER, 越低越好
    }

    for epoch in range(0, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        # 计算当前epoch的全局step偏移量
        steps_per_epoch = len(train_dataloader)
        global_step_offset = epoch * steps_per_epoch

        # 训练一个epoch，期间每15个step会评估和保存
        train_stats = train_one_epoch(
            args, model, train_dataloader, optimizer, epoch,
            output_dir=str(output_dir) if args.output_dir else None,
            model_without_ddp=model_without_ddp,
            dev_dataloader=dev_dataloader,
            test_dataloader=test_dataloader,
            max_accuracy=max_accuracy,
            global_step_offset=global_step_offset
        )

        if args.output_dir and utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch,
                         'n_parameters': n_parameters}
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    # 关闭日志文件
    if utils.is_main_process() and hasattr(sys.stdout, 'close'):
        sys.stdout.close()
        if hasattr(sys.stderr, 'close'):
            sys.stderr.close()


def train_one_epoch(args, model, data_loader, optimizer, epoch, output_dir=None,
                    model_without_ddp=None, dev_dataloader=None, test_dataloader=None,
                    max_accuracy=None, global_step_offset=0):
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}/{}]'.format(epoch, args.epochs)
    print_freq = 15
    optimizer.zero_grad()

    target_dtype = None
    if model.bfloat16_enabled():
        target_dtype = torch.bfloat16

    total_steps = len(data_loader)
    eval_interval = 15  # 每15个step评估并保存一次

    for step, (src_input, tgt_input) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        if target_dtype != None:
            for key in src_input.keys():
                if isinstance(src_input[key], torch.Tensor):
                    src_input[key] = src_input[key].to(target_dtype).cuda()

        if args.task == "CSLR":
            tgt_input['gt_sentence'] = tgt_input['gt_gloss']
        stack_out = model(src_input, tgt_input)

        total_loss = stack_out['loss']
        model.backward(total_loss)
        model.step()

        loss_value = total_loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # 计算全局step
        current_global_step = global_step_offset + step + 1

        # 每eval_interval个step：保存checkpoint + 评估dev集 + 更新best_checkpoint
        if output_dir is not None and ((step + 1) % eval_interval == 0 or step == total_steps - 1):
            # 1. 保存当前checkpoint
            checkpoint_name = f'checkpoint_epoch{epoch}_step{step}.pth'
            checkpoint_path = Path(output_dir) / checkpoint_name
            print(f"\n[SAVE] Saving checkpoint at epoch {epoch}, step {step} (global step: {current_global_step})")
            utils.save_on_master({
                'model': get_requires_grad_dict(model_without_ddp),
                'epoch': epoch,
                'step': step,
                'global_step': current_global_step,
            }, checkpoint_path)

            # 2. 在dev集和test集上评估（所有进程参与，分布式评估）
            if dev_dataloader is not None:
                print(f"\n[EVAL] Evaluating at epoch {epoch}, step {step}")
                eval_stats = evaluate(args, dev_dataloader, model, model_without_ddp, phase='dev')
                test_stats = evaluate(args, test_dataloader, model, model_without_ddp, phase='test')

                # 3. 如果性能更好，保存best_checkpoint（仅主进程）
                if utils.is_main_process() and eval_stats is not None:
                    is_better = False
                    if args.task == "SLT" and eval_stats["bleu4"] > max_accuracy["SLT"]:
                        max_accuracy["SLT"] = eval_stats["bleu4"]
                        is_better = True
                    elif args.task == "ISLR" and eval_stats["top1_acc_pi"] > max_accuracy["ISLR"]:
                        max_accuracy["ISLR"] = eval_stats["top1_acc_pi"]
                        is_better = True
                    elif args.task == "CSLR" and eval_stats["wer"] < max_accuracy["CSLR"]:
                        max_accuracy["CSLR"] = eval_stats["wer"]
                        is_better = True

                    if is_better:
                        if args.task == "SLT":
                            checkpoint_name = f'best_checkpoint_epoch{epoch}_step{step}_bleu4{eval_stats["bleu4"]:.2f}.pth'
                        elif args.task == "ISLR":
                            checkpoint_name = f'best_checkpoint_epoch{epoch}_step{step}_acc{eval_stats["top1_acc_pi"]:.2f}.pth'
                        elif args.task == "CSLR":
                            checkpoint_name = f'best_checkpoint_epoch{epoch}_step{step}_wer{eval_stats["wer"]:.2f}.pth'

                        best_checkpoint_path = Path(output_dir) / checkpoint_name
                        print(f"[BEST] Saving best checkpoint: {checkpoint_name}")
                        utils.save_on_master({
                            'model': get_requires_grad_dict(model_without_ddp),
                            'epoch': epoch,
                            'step': step,
                            'global_step': current_global_step,
                            'dev_stats': eval_stats,
                            'test_stats': test_stats,
                        }, best_checkpoint_path)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def evaluate(args, data_loader, model, model_without_ddp, phase):
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    target_dtype = None
    if model.bfloat16_enabled():
        target_dtype = torch.bfloat16

    with torch.no_grad():
        tgt_pres = []
        tgt_refs = []
        tgt_name = []

        for step, (src_input, tgt_input) in enumerate(metric_logger.log_every(data_loader, 10, header)):
            if target_dtype != None:
                for key in src_input.keys():
                    if isinstance(src_input[key], torch.Tensor):
                        src_input[key] = src_input[key].to(target_dtype).cuda()

            if args.task == "CSLR":
                tgt_input['gt_sentence'] = tgt_input['gt_gloss']
            stack_out = model(src_input, tgt_input)

            total_loss = stack_out['loss']
            metric_logger.update(loss=total_loss.item())

            output = model_without_ddp.generate(stack_out,
                                                max_new_tokens=100,
                                                num_beams=4,
                                                )

            for i in range(len(output)):
                tgt_pres.append(output[i])
                tgt_refs.append(tgt_input['gt_sentence'][i])
                tgt_name.append(src_input['name_batch'][i])

    tokenizer = model_without_ddp.mt5_tokenizer
    padding_value = tokenizer.eos_token_id

    pad_tensor = torch.ones(150 - len(tgt_pres[0])).cuda() * padding_value
    tgt_pres[0] = torch.cat((tgt_pres[0], pad_tensor.long()), dim=0)

    tgt_pres = pad_sequence(tgt_pres, batch_first=True, padding_value=padding_value)
    tgt_pres = tokenizer.batch_decode(tgt_pres, skip_special_tokens=True)

    # fix mt5 tokenizer bug
    if args.dataset == 'CSL_Daily' and args.task == "SLT":
        tgt_pres = [' '.join(list(r.replace(" ", '').replace("\n", ''))) for r in tgt_pres]
        tgt_refs = [' '.join(list(r.replace("，", ',').replace("？", "?").replace(" ", ''))) for r in tgt_refs]

    if args.task == "SLT":
        bleu_dict, rouge_score = translation_performance(tgt_refs, tgt_pres)
        for k, v in bleu_dict.items():
            metric_logger.meters[k].update(v)
        metric_logger.meters['rouge'].update(rouge_score)
        if args.eval and (args.dataset == 'How2Sign' or args.dataset == 'OpenASL'):
            # BLEURT # follow GloFE
            # Due to the long processing time, only --eval will be executed.
            from bleurt import score
            checkpoint = "./BLEURT-20"
            scorer = score.BleurtScorer(checkpoint)
            scores_bleurt = scorer.score(references=tgt_refs[:], candidates=tgt_pres[:])
            # assert isinstance(scores, list) and len(scores) == 1
            print('BLEURT:', sum(scores_bleurt) / len(scores_bleurt))

    elif args.task == "ISLR":
        top1_acc_pi, top1_acc_pc = islr_performance(tgt_refs, tgt_pres)
        metric_logger.meters['top1_acc_pi'].update(top1_acc_pi)
        metric_logger.meters['top1_acc_pc'].update(top1_acc_pc)

    elif args.task == "CSLR":
        wer_results = wer_list(hypotheses=tgt_pres, references=tgt_refs)
        print(wer_results)
        for k, v in wer_results.items():
            metric_logger.meters[k].update(v)

    # # gather the stats from all processes
    # metric_logger.synchronize_between_processes()

    if utils.is_main_process() and utils.get_world_size() == 1 and args.eval:
        with open(args.output_dir + f'/{phase}_tmp_pres.txt', 'w') as f:
            for i in range(len(tgt_pres)):
                f.write(f"sample: {tgt_name[i]}, prediction: " + tgt_pres[i] + '\n')
        with open(args.output_dir + f'/{phase}_tmp_refs.txt', 'w') as f:
            for i in range(len(tgt_refs)):
                f.write(f"sample: {tgt_name[i]}, ground-truth: " + tgt_refs[i] + '\n')

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


if __name__ == '__main__':
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    parser = argparse.ArgumentParser('Uni-Sign scripts', parents=[utils.get_args_parser()])
    args = parser.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
