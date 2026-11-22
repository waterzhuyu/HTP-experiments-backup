"""Probe matched E3-prime representations against frozen rhythm-rule labels."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from . import stage4_pilot10_rhythm_labels as labels_source
from .stage3_e3prime_pilot10_model import ARMS
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_u_source import label_receipt, read_label_split


TASKS = labels_source.TASKS
CLASSES = (0, 1)


def read_targets(city, manifest, prior_sha, pilot_labels, evidence):
    folder, proof, producer = label_receipt(city, 'rhythm_labels', 'rhythm', evidence)
    if (producer['kind'] != 'stage4_pilot10_rhythm_labels' or producer['status'] != 'completed'
            or producer['city'] != city or producer['seed'] != 42 or producer['population'] != str(manifest)
            or producer['prior_sha256'] != prior_sha or producer['test_dispatch_allowed'] is not False):
        raise ValueError('Both rhythm targets must use the same frozen city, split and TRAIN prior')
    paths = sorted(set(code_paths(labels_source.__file__)) | {'third_party/htp/stage4_evaluation.py'})
    verify_code(producer, evidence, paths=paths)
    evidence.check(folder / 'protocol.json', producer['protocol_sha256'])
    out = {}
    for split, source in pilot_labels.items():
        ids = source['traj_ids']
        labels = read_label_split(folder, proof, producer, split, ids, evidence)
        y = labels['labels']
        if (tuple(labels['label_columns']) != TASKS or y.shape != (len(ids), len(TASKS))
                or y.dtype.kind != 'i' or not np.isin(y, (-1, *CLASSES)).all()):
            raise ValueError('Expected signed binary labels with an explicit unsupported mask')
        out[split] = (ids, y)
    return out


def select_targets(source, requested):
    ids, labels = source
    index = np.searchsorted(ids, requested)
    if np.any(index >= len(ids)) or not np.array_equal(ids[index], requested):
        raise ValueError('Requested probe identities must be in the frozen rhythm-label split')
    return labels[index]


def binary_scores(y, scores):
    if not len(y):
        return dict(confusion=None, accuracy=None, macro_f1=None, positive_f1=None,
                    balanced_accuracy=None, average_precision=None)
    predicted = (scores >= .5).astype(np.int8)
    matrix = confusion_matrix(y, predicted, labels=CLASSES)
    two_classes = np.unique(y).size == 2
    return dict(confusion=matrix.tolist(), accuracy=float(np.mean(y == predicted)),
                macro_f1=float(f1_score(y, predicted, labels=CLASSES, average='macro', zero_division=0)),
                positive_f1=float(f1_score(y, predicted, zero_division=0)),
                balanced_accuracy=float((matrix.diagonal() / matrix.sum(axis=1)).mean()) if two_classes else None,
                average_precision=float(average_precision_score(y, scores)) if two_classes else None)


def classify(train, labels, val, truth):
    if (train.ndim != 2 or val.ndim != 2 or train.shape[1] != val.shape[1] or len(train) != len(labels)
            or len(val) != len(truth) or not np.isfinite(train).all() or not np.isfinite(val).all()):
        raise ValueError('Expected finite, paired probe features on all supported rows')
    if not len(labels) or not len(truth):
        return dict(fit='undefined', metrics=None)
    classes = np.unique(labels)
    if len(classes) == 1:
        scores = np.full(len(truth), classes.item(), dtype=np.float64)
        fit = 'constant_training_class'
    else:
        centre = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1.
        model = LogisticRegression(C=1., class_weight='balanced', solver='lbfgs', max_iter=1000, random_state=42)
        model.fit((train - centre) / scale, labels)
        if model.n_iter_[0] == model.max_iter:
            raise ValueError('Fixed TRAIN classifier did not converge')
        scores = model.predict_proba((val - centre) / scale)[:, 1]
        fit = 'train_logistic'
    return dict(fit=fit, metrics=binary_scores(truth, scores))


def evaluate(results, targets, requested):
    train, validation = (results[s] for s in ('train', 'validation'))
    train_y, val_y = (select_targets(targets[s], requested[s]) for s in ('train', 'validation'))
    train_controls, val_controls = (x['controls'] for x in (train, validation))
    pairs = {'prior_only': (train_controls, val_controls)}
    for arm in ARMS:
        pairs[arm] = (np.column_stack((train['features'][arm], train_controls)),
                      np.column_stack((validation['features'][arm], val_controls)))
    scores = {}
    for col, name in enumerate(TASKS):
        y, truth = train_y[:, col], val_y[:, col]
        train_mask, val_mask = y >= 0, truth >= 0
        scores[name] = dict(
            train_requested=len(y), validation_requested=len(truth),
            train_support=[int(np.count_nonzero(y == label)) for label in CLASSES],
            validation_support=[int(np.count_nonzero(truth == label)) for label in CLASSES],
            train_unsupported=int(np.count_nonzero(~train_mask)),
            validation_unsupported=int(np.count_nonzero(~val_mask)),
            arms={arm: classify(x[train_mask].astype(np.float64), y[train_mask],
                                vx[val_mask].astype(np.float64), truth[val_mask])
                  for arm, (x, vx) in pairs.items()})
    return dict(scope='Frozen rule-derived rhythm labels on complete requested VAL; unsupported labels are recorded.',
                feature='Ordered 480 RQ histogram values and shared TRAIN-prior controls, or controls only',
                classifier='Supported TRAIN standardization; L2 logistic C=1, balanced classes, threshold 0.5',
                seed=42, tasks=scores)
