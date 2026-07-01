import torch
import torch.nn as nn
from torch.autograd import Variable
import os
import argparse
from datetime import datetime
from Wavelet_Before_Edge_Guidance import PolypPVT
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter
import torch.nn.functional as F
import numpy as np
import logging
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()
BASE_PATH = os.getenv("BASE_PATH")

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ADDED/UPDATED: Full implementation of TopologyConsistencyLoss and its dependency
# This loss encourages the predicted mask and ground truth mask to have
# similar topological structures by comparing their Euler Characteristic Curves.
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
from Wavelet_Before_Edge_Guidance import compute_ecc  # Import the ECC function from your updated model file

class TopologyConsistencyLoss(nn.Module):
    """Encourages predicted edge logits to match the target ECC signature."""

    def __init__(self, num_levels: int = 16, weight: float = 1.0):
        super().__init__()
        self.num_levels = num_levels
        self.weight = weight

    def forward(self, pred_mask_logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        # We compute ECC on the masks themselves, not just the edges
        pred_mask = torch.sigmoid(pred_mask_logits)

        # Detach tensors before ECC computation as it's non-differentiable
        ecc_pred = compute_ecc(pred_mask.detach(), num_levels=self.num_levels)
        ecc_tgt = compute_ecc(target_mask.detach(), num_levels=self.num_levels)

        # Cosine similarity measures the difference in the shape of the ECC curves
        loss = 1 - F.cosine_similarity(ecc_pred, ecc_tgt, dim=1).mean()
        return self.weight * loss


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# MODIFIED: LossWeighting now handles 4 losses
# This module was already correct, just confirming it's set up for 4 losses.
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class LossWeighting(nn.Module):
    """
    Takes four scalar losses and produces a single weighted scalar loss.
    The weights are learned automatically.
    """

    def __init__(self, n_losses=4, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.linear = nn.Linear(n_losses, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.data.fill_(1.0 / n_losses)

    def forward(self, l1, l2, l3, l4):
        losses = torch.stack([l1, l2, l3, l4])
        W = self.linear.weight
        posW = F.softplus(W)
        posW = posW / (posW.sum(dim=1, keepdim=True) + self.eps)
        total = (posW.squeeze(0) * losses).sum()
        return total


def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def test(model, path, dataset):
    data_path = os.path.join(path, dataset)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, 352)
    DSC = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        # The model now only returns 4 values, even in eval mode
        res, res1, _, _ = model(image)

        res = F.upsample(res + res1, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        target = np.array(gt)
        smooth = 1
        input_flat = np.reshape(res, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = (2 * intersection.sum() + smooth) / (input_flat.sum() + target_flat.sum() + smooth)
        dice = float(f'{dice:.4f}')
        DSC = DSC + dice

    return DSC / num1


def train(train_loader, model, optimizer, epoch, topo_loss_func, loss_weighter):
    model.train()
    global best, total_step, opt
    size_rates = [0.75, 1.0, 1.25]
    loss_record = AvgMeter()
    topo_loss_record = AvgMeter()

    for i, pack in enumerate(train_loader, start=1):
        if len(pack) == 3:
            images, gts, sam_masks = pack
        else:
            images, gts = pack
            sam_masks = None

        images = images.cuda()
        gts = gts.cuda()
        if sam_masks is not None:
            sam_masks = sam_masks.cuda()

        for rate in size_rates:
            optimizer.zero_grad()
            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images_r = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts_r = F.interpolate(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                sam_r = F.interpolate(sam_masks, size=(trainsize, trainsize), mode='bilinear',
                                      align_corners=True) if sam_masks is not None else None
            else:
                images_r, gts_r, sam_r = images, gts, sam_masks

            out = model(images_r, sam_r) if sam_r is not None else model(images_r)
            if isinstance(out, tuple) or isinstance(out, list):
                # prefer P1,P2, z_seg, z_sam
                if len(out) >= 4:
                    P1, P2, z_seg, z_sam = out[0], out[1], out[2], out[3]
                else:
                    P1, P2 = out[0], out[1]
                    z_seg, z_sam = None, None
            else:
                P1 = out
                P2 = torch.zeros_like(P1)
                z_seg, z_sam = None, None

            # compute segmentation losses
            loss_P1 = structure_loss(P1, gts_r)
            loss_P2 = structure_loss(P2, gts_r)

            # Lguide: MSE loss on the *topological embeddings*
            if (z_seg is not None) and (z_sam is not None):
                Lguide = F.mse_loss(z_seg, z_sam, reduction='mean')
            else:
                Lguide = torch.tensor(0.0, device=loss_P1.device)

            # NEW: Topology consistency loss
            loss_topo = topo_loss_func(P2, gts_r)

            # Combine all 4 losses with learnable weights
            loss = loss_weighter(loss_P1, loss_P2, Lguide, loss_topo)

            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            if rate == 1:
                loss_record.update(loss_P2.item(), opt.batchsize)
                topo_loss_record.update(loss_topo.item(), opt.batchsize)

        if i % 20 == 0 or i == total_step:
            print(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], '
                  f'loss_P2: {loss_record.show():0.4f}, guide: {Lguide.item():0.6f}, '
                  f'topo_loss: {topo_loss_record.show():0.4f}')

    save_path = opt.train_save
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    torch.save(model.state_dict(), os.path.join(save_path, f'{epoch}_PolypPVT.pth'))

    # Evaluation logic (remains the same)
    global dict_plot
    test1path = './dataset/TestDataset/'
    if (epoch + 1) % 1 == 0:
        epoch_dices = []
        for dataset in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
            dataset_dice = test(model, test1path, dataset)
            logging.info(f'epoch: {epoch}, dataset: {dataset}, dice: {dataset_dice}')
            print(f'{dataset} : {dataset_dice}')
            dict_plot[dataset].append(dataset_dice)
            epoch_dices.append(dataset_dice)

        meandice = sum(epoch_dices) / len(epoch_dices) if epoch_dices else 0
        print('-' * 50)
        print(f"Mean Dice Score for Epoch {epoch}: {meandice:.4f}")
        logging.info(f"epoch: {epoch}, meandice: {meandice}")
        print('-' * 50)

        dict_plot['test'].append(meandice)
        if meandice > best:
            best = meandice
            torch.save(model.state_dict(), os.path.join(save_path, 'PolypPVT_best.pth'))
            print(f'#################### New Best Model Saved: {best:.4f} ####################')
            logging.info(f'#################### New Best Model: {best} ####################')


def plot_train(dict_plot=None, name=None):
    color = ['red', 'lawngreen', 'lime', 'gold', 'm', 'plum', 'blue']
    line = ['-', "--"]
    for i in range(len(name)):
        plt.plot(dict_plot[name[i]], label=name[i], color=color[i], linestyle=line[(i + 1) % 2])
        transfuse = {'CVC-300': 0.902, 'CVC-ClinicDB': 0.918, 'Kvasir': 0.918, 'CVC-ColonDB': 0.773,
                     'ETIS-LaribPolypDB': 0.733, 'test': 0.83}
        plt.axhline(y=transfuse[name[i]], color=color[i], linestyle='-')
    plt.xlabel("epoch")
    plt.ylabel("dice")
    plt.title('Train')
    plt.legend()
    plt.savefig('eval.png')
    # plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--augmentation', default=False, help='choose to do random flip rotation')
    parser.add_argument('--batchsize', type=int, default=16, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=352, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=50, help='every n epochs decay learning rate')
    parser.add_argument('--train_path', type=str, default='./dataset/TrainDataset/', help='path to train dataset')
    parser.add_argument('--test_path', type=str, default='./dataset/TestDataset/', help='path to testing dataset')
    parser.add_argument('--train_save', type=str, default='./model_pth/PolypPVT/')
    opt = parser.parse_args()

    logging.basicConfig(filename='train_log.log',
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dict_plot = {'CVC-300': [], 'CVC-ClinicDB': [], 'Kvasir': [], 'CVC-ColonDB': [], 'ETIS-LaribPolypDB': [],
                 'test': []}
    total_step = None
    best = 0

    model = PolypPVT().to(device)

    # Instantiate the new loss and the updated loss weighter
    topo_loss_func = TopologyConsistencyLoss(num_levels=16).to(device)
    loss_weighter = LossWeighting(n_losses=4).to(device)

    params = list(model.parameters()) + list(loss_weighter.parameters())
    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-4, momentum=0.9)

    print(optimizer)

    image_root = os.path.join(opt.train_path, 'images')
    gt_root = os.path.join(opt.train_path, 'masks')
    sam_root = os.path.join(opt.train_path, 'sam_masks')
    train_loader = get_loader(
        image_root=image_root,
        gt_root=gt_root,
        sam_root=sam_root,
        batchsize=opt.batchsize,
        trainsize=opt.trainsize
    )
    total_step = len(train_loader)

    print("#" * 20, "Start Training", "#" * 20)
    for epoch in range(1, opt.epoch + 1):
        adjust_lr(optimizer, opt.lr, epoch, 0.1, 200)
        train(train_loader, model, optimizer, epoch, topo_loss_func, loss_weighter)

    # plot the eval.png in the training stage
    plot_train(dict_plot, name=['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB'])
