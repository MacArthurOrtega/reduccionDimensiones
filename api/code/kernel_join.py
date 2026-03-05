
from api.code.load_data import load_data
from . import kernel_cmds
from . import kernel_le
from . import kernel_isomap
from . import kernel_ltsa
from . import kernel_hessian
from . import kernel_modified
from . import kernel_se
from . import kernel_standard
from . import kernel_lle
from . import kernel_identity_matrix
import numpy as np
import time
from .nxcurve import quality_curve
from api.code.kernel_pca import kernel_pca
from api.code.graph_data import graph_data


def kernel_join(
        alfa_1, alfa_2, alfa_3, alfa_4,
        alfa_5, alfa_6, alfa_7, alfa_8,
        num_dim=2, type_dataset="sphere"):
    tic = time.time()
    # Load data
    data, label = load_data(type_dataset)
    # Matrix kernel
    K = None
    if (alfa_1 > 0):
        K = np.dot(kernel_cmds.kcmds(data, num_dim), alfa_1)
    if (alfa_2 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_le.kle(data, num_dim), alfa_2), K], axis=0)
        else:
            K = np.dot(kernel_le.kle(data, num_dim), alfa_2)
    if (alfa_3 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_isomap.kisomap(data, num_dim), alfa_3), K], axis=0)
        else:
            K = np.dot(kernel_isomap.kisomap(data, num_dim), alfa_3)
    if (alfa_4 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_ltsa.kltsa(data, num_dim), alfa_4), K], axis=0)
        else:
            K = np.dot(kernel_ltsa.kltsa(data, num_dim), alfa_4)
    if (alfa_5 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_hessian.khessian(data, num_dim), alfa_5), K], axis=0)
        else:
            K = np.dot(kernel_hessian.khessian(data, num_dim), alfa_5)
    if (alfa_6 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_modified.kmodified(data, num_dim), alfa_6), K], axis=0)
        else:
            K = np.dot(kernel_modified.kmodified(data, num_dim), alfa_6)
    if (alfa_7 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_se.kse(data, num_dim), alfa_7), K], axis=0)
        else:
            K = np.dot(kernel_se.kse(data, num_dim), alfa_7)
    if (alfa_8 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_standard.kstandard(data, num_dim), alfa_8), K], axis=0)
        else:
            K = np.dot(kernel_standard.kstandard(data, num_dim), alfa_8)
    toc = time.time()

    #Graficar de forma local, para hacer pruebas
    #graph_data(data, K, label)

    if (num_dim == 2):
        return {
            "processing_time": round(toc - tic, 4),
            "x": K[:, 0],
            "y": K[:, 1], "labels": label
        }
    else:
        return {
            "processing_time": round(toc - tic, 4),
            "x": K[:, 0],
            "y": K[:, 1],
            "z": K[:, 2],
            "labels": label
        }


def kernel_matrix(
        alfa_1, alfa_2, alfa_3, alfa_4,
        num_dim=2, type_dataset="sphere",
        method_type="kernel"):
    tic = time.time()
    # Load dataset
    data, label = load_data(type_dataset)
    # Matrix kernel
    K = None
    if (alfa_1 > 0):
        K = np.dot(kernel_cmds.kcmds(data, num_dim, only_kenel=True), alfa_1)
    if (alfa_2 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_le.kle(data, num_dim, only_kenel=True), alfa_2), K], axis=0)
        else:
            K = np.dot(kernel_le.kle(data, num_dim, only_kenel=True), alfa_2)
    if (alfa_3 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_lle.klle(data, num_dim, only_kenel=True), alfa_3), K], axis=0)
        else:
            K = np.dot(kernel_lle.klle(data, num_dim, only_kenel=True), alfa_3)
    if (alfa_4 > 0):
        if (K is not None):
            K = np.sum(
                [np.dot(kernel_identity_matrix.identity_matriz(data, num_dim, only_kenel=True), alfa_4), K], axis=0)
        else:
            K = np.dot(kernel_identity_matrix.identity_matriz(
                data, num_dim, only_kenel=True), alfa_4)
    if (method_type == "kernel"):
        # PCA
        pca_data = kernel_pca(K, num_dim)
    else:
        # GSDR
        V = kernel_pca(np.dot(K, K), num_dim)
        pca_data = np.dot(K, V[:, :num_dim])
    toc = time.time()
    if (num_dim == 2):
        return {
            "processing_time": round(toc - tic, 4),
            "x": pca_data[:, 0],
            "y": pca_data[:, 1], "labels": label
        }
    else:
        return {
            "processing_time": round(toc - tic, 4),
            "x": pca_data[:, 0],
            "y": pca_data[:, 1],
            "z": pca_data[:, 2],
            "labels": label
        }


def kernel_quality_curve(data_rd, type_dataset="sphere"):
    # load data
    data, label = load_data(type_dataset)
    cdata, auc, name, n_neighbors, cdatax = quality_curve(
        data, data_rd, 20, 'r', False)

    return {"cdata": cdata * 100, "auc": auc, "name": name, "knn": n_neighbors, "cdatax": cdatax}
