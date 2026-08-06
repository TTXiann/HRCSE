import numpy as np


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, weight):
        self.val = val
        self.avg = val
        self.sum = val * weight
        self.count = weight
        self.initialized = True

    def update(self, val, weight=1):
        if not self.initialized:
            self.initialize(val, weight)
        else:
            self.add(val, weight)

    def add(self, val, weight):
        self.val = val
        self.sum += val * weight
        self.count += weight
        self.avg = self.sum / self.count


class ConfuseMatrixMeter(AverageMeter):
    def __init__(self, n_class):
        super(ConfuseMatrixMeter, self).__init__()
        self.n_class = n_class

    def update_cm(self, pr, gt, weight=1):
        val = get_confuse_matrix(num_classes=self.n_class, label_gts=gt, label_preds=pr)
        self.update(val, weight)


def cm2score_multiclass(confusion_matrix):
    """
    True multi-class metrics: per-class Precision / Recall / F1 / IoU, plus multi-class OA and Kappa.
    rows=gt, cols=pred; class 0 is treated as background.
    """
    cm = confusion_matrix.astype(np.float64)
    eps = np.finfo(np.float32).eps
    num_classes = cm.shape[0]

    scores = {}
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    total = cm.sum()

    for c in range(num_classes):
        tp = cm[c, c]
        fp = col_sums[c] - tp
        fn = row_sums[c] - tp

        precision = tp / (tp + fp + eps)
        recall    = tp / (tp + fn + eps)
        f1        = 2 * precision * recall / (precision + recall + eps)
        iou       = tp / (tp + fp + fn + eps)

        scores[f'class_{c}'] = {
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'IoU': iou,
        }

    oa = np.trace(cm) / (total + eps)

    if total > 0:
        po = np.trace(cm) / total
        pe = (row_sums * col_sums).sum() / (total * total + eps)
        kappa = (po - pe) / (1 - pe + eps)
    else:
        kappa = 0.0

    scores['OA'] = oa
    scores['Kappa'] = kappa
    return scores


class MultiClassConfuseMatrixMeter(ConfuseMatrixMeter):
    """Built on ConfuseMatrixMeter, computes true multi-class metrics without collapsing non-background classes."""

    def get_scores(self):
        scores_dict = cm2score_multiclass(self.sum)
        return scores_dict



def get_confuse_matrix(num_classes, label_gts, label_preds):
    def __fast_hist(label_gt, label_pred):
        """
        Collect values for Confusion Matrix
        For reference, please see: https://en.wikipedia.org/wiki/Confusion_matrix
        :param label_gt: <np.array> ground-truth
        :param label_pred: <np.array> prediction
        :return: <np.ndarray> values for confusion matrix
        """
        mask = (label_gt >= 0) & (label_gt < num_classes)
        hist = np.bincount(
            num_classes * label_gt[mask].astype(int) + label_pred[mask], minlength=num_classes**2).reshape(num_classes, num_classes)
        return hist

    confusion_matrix = np.zeros((num_classes, num_classes))

    for lt, lp in zip(label_gts, label_preds):
        confusion_matrix += __fast_hist(lt.flatten(), lp.flatten())
    return confusion_matrix
