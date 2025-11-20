import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, confusion_matrix, classification_report


def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def directional_accuracy_reg(y_true, y_pred):
    signs_true = np.sign(y_true)
    signs_pred = np.sign(y_pred)
    return accuracy_score(signs_true, signs_pred)


def directional_accuracy_cls(y_true, y_pred):
    pred_labels = np.argmax(y_pred, axis=1)
    return accuracy_score(y_true, pred_labels)


def get_confusion_matrix(y_true, y_pred):
    pred_labels = np.argmax(y_pred, axis=1)
    return confusion_matrix(y_true, pred_labels)


def get_classification_report(y_true, y_pred):
    pred_labels = np.argmax(y_pred, axis=1)
    return classification_report(y_true, pred_labels)