import argparse
import os
import torch
import warnings
import model.fdasm as fdasm
from data_processor import data_loader
from trainer import valid_bsds, valid_set
from torch import nn

warnings.filterwarnings("ignore")

def main(args):
    global model

    # 加载模型
    if args.model == 'fdasmnet':
        model = fdasm.FDASM(sensing_rate=args.sensing_rate)

    if MULTI_GPU:
        model = nn.DataParallel(model, device_ids=device_ids)
    model.to(device)

    # 加载预训练模型权重
    if os.path.exists(args.weight_path):
        print(f"Loading model weights from {args.weight_path}")
        state_dict = torch.load(args.weight_path, map_location=device)
        if MULTI_GPU:
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Weight file {args.weight_path} not found.")

    # 加载数据
    _, test_loader_bsds, test_loader_set11 = data_loader(args)

    # 测试模型性能
    with torch.no_grad():
        psnr1, ssim1 = valid_bsds(test_loader_bsds, model, None, args.model, False)
        print("BSDS--PSNR: %.2f--SSIM: %.4f" % (psnr1, ssim1))
        psnr3, ssim3 = valid_set(test_loader_set11, model, None, args.model, False)
        print("Set11--PSNR: %.2f--SSIM: %.4f" % (psnr3, ssim3))

        avg_psnr = (psnr1 + psnr3) / 2.00
        avg_ssim = (ssim1.item()  + ssim3.item()) / 2.00
        print("Average--PSNR: %.2f--SSIM: %.4f" % (avg_psnr, avg_ssim))

        # 保存测试结果
        with open('test_metrics_log.txt', 'a') as f:
            if f.tell() == 0:  # 检查文件是否为空
                f.write("Model\tSensingRate\tPSNR-BSDS\tSSIM-BSDS\tPSNR-Set14\tSSIM-Set14\tAvgPSNR\tAvgSSIM\n")
            f.write(f"{args.model}\t{args.sensing_rate:.6f}\t{psnr1:.2f}\t{ssim1:.4f}\t"
                    f"{psnr3:.2f}\t{ssim3:.4f}\t{avg_psnr:.2f}\t{avg_ssim:.4f}\n")


if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='fdasmnet',
                        help='choose model to test')
    parser.add_argument('--sensing-rate', type=float, default=0.50000,
                        choices=[0.50000, 0.25000, 0.12500, 0.06250, 0.03125],
                        help='set sensing rate')
    parser.add_argument('--weight-path', default='', type=str,
                        help='path to the trained model weights')
    parser.add_argument('--batch-size', default=1, type=int,
                        metavar='N', help='mini-batch size for testing (default: 1)')
    parser.add_argument('--block-size', default=32, type=int,
                        metavar='N', help='block size (default: 32)')
    parser.add_argument('--image-size', default=96, type=int,
                        metavar='N', help='image size used for testing (default: 96)')

    args = parser.parse_args()

    # 确定运行设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MULTI_GPU = torch.cuda.device_count() > 1
    device_ids = list(range(torch.cuda.device_count()))

    print(f"Testing {args.model} with sensing rate {args.sensing_rate}")
    main(args)

# python test_fdasm.py --model fdasmnet --sensing-rate 0.0625 --weight-path trained_model/9_fdasmnet_0.0625.pth --batch-size 1 --block-size 32 --image-size 96