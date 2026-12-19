import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import pickle
import torch as t
from torch_geometric.data import Data, InMemoryDataset
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding
import config_load
from utils import minmax, get_node_idx
from scipy.sparse import csr_matrix
from sklearn.preprocessing import minmax_scale

EPS = 1e-8


def arg_parse():
    parser = argparse.ArgumentParser(description="Data Preprocess.")
    parser.add_argument(
        "-j", "--joint", dest="joint", help="to package joint data", action="store_true"
    )
    parser.add_argument(
        "-p", "--patient", dest="patient", help="to package patient data", default=False, nargs="*"
    )
    parser.add_argument(
        "-r",
        "--reverse",
        dest="reverse",
        help="to package reverse patient data",
        action="store_true",
    )
    parser.add_argument("--pan", dest="pan", default=False)
    return parser.parse_args()


def get_cell_line(data_dir):
    if "Breast_Cancer" in data_dir:
        cell_line = "/MCF7"
    elif "Leukemia" in data_dir:
        cell_line = "/K562"
    elif "AML" in data_dir:
        cell_line = "/" + data_dir.split("/")[-1]
    elif "MODIG" in data_dir:
        cell_line = "/MODIG"
    else:
        print(f"Invalid directory {data_dir}.")
    return cell_line


def read_table_to_np(table_file, sep="\t", dtype=float, start_col=1):
    data = pd.read_csv(table_file, sep=sep)
    data = data.iloc[:, start_col:].to_numpy().astype(dtype)
    return data


def scipy_sparse_to_torch_sparse(scipy_sparse_matrix):
    if not isinstance(scipy_sparse_matrix, (csr_matrix)):
        raise ValueError("输入必须是 Scipy 的 CSR 或 CSC 稀疏矩阵")

    coo = scipy_sparse_matrix.tocoo()
    row_indices = torch.from_numpy(coo.row).long()
    col_indices = torch.from_numpy(coo.col).long()
    indices = torch.stack([row_indices, col_indices], dim=0)

    values = torch.tensor(coo.data, dtype=torch.float32).clone().detach()

    shape = coo.shape
    return torch.sparse_coo_tensor(indices, values, size=shape)


def get_hic_mat(
    data_dir="data/Breast_Cancer_Matrix",
    drop_rate=0.0,
    reduce="svd",
    reduce_dim=5,
    resolution="10KB",
    type="ice",
    norm="log",
    enhance=True,
    denoise_strength=0.5,
):
    """Load the gene contact matrix for graph construction or dimension reduction."""
    DEFAULT_RESO = "10KB"
    cell_line = get_cell_line(data_dir)
    sample_rate = str(round(10 * (1 - drop_rate)))

    def get_hic_dir():
        if type == "ice":
            if sample_rate == "10" and resolution == DEFAULT_RESO:
                hic_dir = f"{data_dir}{cell_line}_Hi-C_Ice"
            else:
                hic_dir = f"{data_dir}/drop_hic_ice/{resolution}/{sample_rate}_{cell_line[1:]}_ICE_downsample.csv"
        elif type == "int":
            hic_dir = f"{data_dir}{cell_line}_Hi-C"
        print(f"Loading Hi-C matrix from {hic_dir} ......")
        return hic_dir

    def normalize_hic_data(data, method, reduce):
        UP_THRESHOLD = 10000
        DOWN_THRESHOLD = 5
        LOG_THRESHOLD = 0.7

        if method == "log":
            data = np.log10(data + EPS)
            if reduce != False:
                return data
            else:
                data[data < LOG_THRESHOLD] = 0
        elif method == "square":
            data[data > UP_THRESHOLD] = 10000
            data[data <= DOWN_THRESHOLD] = 0
            data = data**0.1
        elif method == "binary":
            data = np.log10(data + EPS)
            data[data < LOG_THRESHOLD] = 0
            data[data > LOG_THRESHOLD] = 1
        else:
            raise ValueError(f"Invalid normalization method: {method}")
        return data

    def compute_graph_laplacian(adj_matrix):
        deg = np.sum(adj_matrix, axis=1)
        deg[deg == 0] = 1
        deg_sqrt_inv = 1 / np.sqrt(deg)
        return np.eye(adj_matrix.shape[0]) - adj_matrix * deg_sqrt_inv[:, np.newaxis] * deg_sqrt_inv

    def adaptive_graph_denoiser(matrix, strength=0.3):
        n = matrix.shape[0]

        local_var = np.zeros(n)
        window = 5
        for i in range(n):
            start = max(0, i - window)
            end = min(n, i + window + 1)
            window_data = matrix[start:end, start:end]
            local_var[i] = np.std(window_data) if window_data.size > 1 else 0

        noise_threshold = np.percentile(local_var[local_var > 0], 75)
        noise_mask = local_var > noise_threshold

        if np.sum(noise_mask) > 0:
            adj = (matrix > np.percentile(matrix[matrix > 0], 80)).astype(float)
            laplacian = compute_graph_laplacian(adj)

            alpha = np.clip(strength * (local_var / noise_threshold), 0.1, 0.8)
            smoothing_matrix = np.eye(n) - alpha[:, np.newaxis] * laplacian

            denoised = matrix.copy()
            denoised[noise_mask] = smoothing_matrix[noise_mask][:, noise_mask] @ matrix[noise_mask]
            return denoised
        return matrix

    if reduce == "n2v":
        hic_data = read_table_to_np(f"/N2V_embedding_{reduce_dim}.csv")
        return minmax_scale(hic_data, axis=1)

    hic_data = read_table_to_np(get_hic_dir(), sep="\t", dtype=float, start_col=1)

    hic_data = normalize_hic_data(hic_data, method=norm, reduce=reduce)

    if enhance and hic_data.shape[0] <= 10000:
        hic_data = adaptive_graph_denoiser(hic_data, strength=denoise_strength)
        print(f"Applied adaptive graph denoiser (strength={denoise_strength})")

    reducer_dict = {
        "svd": TruncatedSVD(n_components=reduce_dim, algorithm="arpack"),
        "svdr": TruncatedSVD(n_components=reduce_dim),
        "nmf": NMF(
            n_components=reduce_dim,
            init="nndsvd",
            solver="mu",
            beta_loss="frobenius",
            max_iter=10000,
            tol=1e-6,
            l1_ratio=1,
        ),
        "t-sne": TSNE(n_components=reduce_dim, learning_rate="auto", init="pca"),
        "isomap": Isomap(n_components=reduce_dim),
        "lle": LocallyLinearEmbedding(n_components=reduce_dim),
    }

    hic_data += 8 if reduce == "nmf" else 0

    if reduce in reducer_dict:
        reducer = reducer_dict[reduce]
        hic_data = reducer.fit_transform(hic_data)

    return minmax_scale(hic_data, axis=0)


def get_ppi_mat(
    ppi_name="CPDB", drop_rate=0.0, from_list=False, random_seed=42, reduce=False, pan=False
):
    """Load the protein interaction matrix."""
    prefix = "data" if not pan else f"data/{pan}"
    if reduce:
        ppi_dir = prefix + f"/{ppi_name}/N2V_ppi_embedding_15.csv"
        print(f"Loading PPI feature from {ppi_dir} ......")
        return read_table_to_np(ppi_dir)

    ppi_dir = prefix + f"/{ppi_name}/{ppi_name}_matrix.csv"
    print(f"Loading PPI matrix from {ppi_dir} ......")
    data = pd.read_csv(ppi_dir, sep="\t").to_numpy()[:, 1:]

    data = enhance_ppi_matrix(data)
    return data


def enhance_ppi_matrix(ppi_matrix):
    print("Enhancing PPI matrix with available methods...")

    ppi_matrix = adjust_by_network_topology(ppi_matrix)

    ppi_matrix = enhance_by_protein_complexes(ppi_matrix)

    return ppi_matrix


def adjust_by_network_topology(ppi_matrix):
    print("  - Calculating topological features (Vectorized)...")

    adj_bin = (ppi_matrix > 0).astype(float)

    common_neighbors_mat = adj_bin @ adj_bin

    degree_centrality = np.sum(adj_bin, axis=1)
    max_degree = np.max(degree_centrality) if np.max(degree_centrality) > 0 else 1

    deg_i = degree_centrality.reshape(-1, 1)
    deg_j = degree_centrality.reshape(1, -1)
    min_deg_mat = np.minimum(deg_i, deg_j)
    degree_factor_mat = min_deg_mat / max_degree

    clustering_coeff = calculate_clustering_coefficient(ppi_matrix)
    cc_i = clustering_coeff.reshape(-1, 1)
    cc_j = clustering_coeff.reshape(1, -1)
    clustering_factor_mat = (cc_i + cc_j) / 2

    adjustment_mat = (
        0.5
        + 0.3 * (common_neighbors_mat / 10.0)
        + 0.1 * degree_factor_mat
        + 0.1 * clustering_factor_mat
    )
    adjustment_mat = np.clip(adjustment_mat, 0, 1.5)

    enhanced_matrix = np.where(ppi_matrix > 0, ppi_matrix * adjustment_mat, ppi_matrix)

    return enhanced_matrix


def calculate_clustering_coefficient(adj_matrix):
    adj_bin = (adj_matrix > 0).astype(float)

    triangles = np.sum(adj_bin * (adj_bin @ adj_bin), axis=1) / 2.0

    degree = np.sum(adj_bin, axis=1)
    possible_triangles = degree * (degree - 1) / 2.0

    clustering_coeff = np.zeros_like(degree)
    mask = possible_triangles > 0
    clustering_coeff[mask] = triangles[mask] / possible_triangles[mask]

    return clustering_coeff


def enhance_by_protein_complexes(ppi_matrix):
    enhanced_matrix = ppi_matrix.copy()

    try:
        from sklearn.cluster import DBSCAN
        from sklearn.decomposition import TruncatedSVD

        svd = TruncatedSVD(n_components=10)
        features = svd.fit_transform(ppi_matrix)

        clustering = DBSCAN(eps=0.8, min_samples=3).fit(features)
        labels = clustering.labels_

        complexes = []
        unique_labels = set(labels)
        for label in unique_labels:
            if label != -1:
                complex_nodes = np.where(labels == label)[0]
                if len(complex_nodes) >= 3:
                    complexes.append(complex_nodes)

        for complex_nodes in complexes:
            for i in complex_nodes:
                for j in complex_nodes:
                    if i != j and ppi_matrix[i, j] > 0:
                        enhanced_matrix[i, j] = enhanced_matrix[j, i] = ppi_matrix[i, j] * 1.4

    except Exception as e:
        print(f"Protein complex detection failed: {e}. Skipping complex enhancement.")

    return enhanced_matrix


def get_label(data_dir="data/Breast_Cancer_Matrix", reverse=False, slice=None):
    cell_line = get_cell_line(data_dir)
    label_dir = data_dir + cell_line
    label_dir += "-Label.txt" if not reverse else "-test-Label.txt"

    data = read_table_to_np(label_dir, dtype=int).transpose()[0]

    if slice is not None:
        data = data[slice]

    labeled_idx = []
    labels = np.zeros((len(data), 2), dtype=float)

    for i in range(len(data)):
        if data[i] != 0:
            labeled_idx.append(i)

            if data[i] == -1:
                labels[i][0] = 1

            else:
                labels[i][1] = 1
    return labels, labeled_idx


def get_node_feat(hic_feat=None, data_dir="data/Breast_Cancer_Matrix"):
    cell_line = get_cell_line(data_dir)

    feat = read_table_to_np(data_dir + cell_line + "-Normalized-Nodefeature-Matrix.csv", sep=",")

    feat = feat[:, :10] if cell_line != "/MODIG" else feat

    pos = np.arange(feat.shape[0])
    return feat, pos


def construct_edge(mat):
    """Convert the processed matrix to a sparse edge representation."""
    num_nodes = mat.shape[0]
    edges = []
    val = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if mat[i, j] > 0:
                edges.append([i, j])
                val.append(mat[i, j])

    edge_dim = 1
    edges = np.transpose(edges)
    val = np.reshape(val, (-1, edge_dim))
    return edges, edge_dim, val


def build_pyg_data(node_mat, node_lab, mat, pos):
    x = t.tensor(node_mat, dtype=torch.float)
    y = t.tensor(node_lab, dtype=torch.long)
    pos = t.tensor(pos, dtype=torch.int)

    edge_index, edge_dim, edge_feat = construct_edge(mat)
    edge_index = t.tensor(edge_index, dtype=torch.long)
    edge_feat = t.tensor(edge_feat, dtype=torch.float)

    data = Data(
        x=x.clone(),
        y=y.clone(),
        edge_index=edge_index,
        edge_attr=edge_feat,
        pos=pos,
        edge_dim=edge_dim,
    )

    print(
        f"Number of edges: {data.num_edges}, Dimensionality of edge: {edge_dim},\nNubmer of nodes: {data.num_nodes}"
    )

    return data


class CancerDataset(InMemoryDataset):
    def __init__(self, data=None):
        super(CancerDataset, self).__init__(".", None, None)
        self.data = data or get_data()
        self.data.num_classes = 2
        self.data, self.slices = self.collate([self.data])

    def get_idx_split(self, i):
        train_idx = torch.where(self.data.train_mask[:, i])[0]
        test_idx = torch.where(self.data.test_mask)[0]
        valid_idx = torch.where(self.data.valid_mask[:, i])[0]
        return {"train": train_idx, "test": test_idx, "valid": valid_idx}

    def get_feature_dict(self):
        if self.data.num_node_features == 10:
            feature_idx = {
                "ATAC": [0],
                "CTCF": [1, 2, 3],
                "H3K4me3": [4, 5],
                "H3K27ac": [6, 7],
                "SNV": [8],
                "CNV": [9],
            }
        elif self.data.num_node_features == 8:
            feature_idx = {
                "ATAC": [0],
                "CTCF": [1],
                "H3K27ac": [2],
                "Hi-C": [i for i in range(3, self.data.num_node_features)],
            }
        for i in range(len(feature_idx["CTCF"])):
            feature_idx[f"CTCF-{i + 1}"] = [i + feature_idx["CTCF"][0]]
        if "H3K4me3" in feature_idx:
            for i in range(len(feature_idx["H3K4me3"])):
                feature_idx[f"H3K4me3-{i + 1}"] = [i + feature_idx["H3K4me3"][0]]
        for i in range(len(feature_idx["H3K27ac"])):
            feature_idx[f"H3K27ac-{i + 1}"] = [i + feature_idx["H3K27ac"][0]]
        return feature_idx

    def feature_disturb(self, disturb_dict, random_seed=42):
        print(f"Doing below distrubs: \n {disturb_dict}")
        indices = set(torch.arange(self.data.num_node_features).tolist())
        feature_dict = self.get_feature_dict()
        remove_idx, random_idx = [], []
        for feature in disturb_dict["random"]:
            random_idx.extend(feature_dict[feature])
        for feature in disturb_dict["remove"]:
            remove_idx.extend(feature_dict[feature])
        if random_idx:
            random_idx = torch.tensor(random_idx, dtype=torch.long)
            np.random.seed(random_seed)
            random_feat = minmax(
                np.random.normal(0, 0.1, size=(self.data.x.shape[0], random_idx.shape[0]))
            )
            self.data.x[:, random_idx] = torch.tensor(random_feat, dtype=torch.float)
        reserved_idx = torch.tensor(list(indices - set(remove_idx)), dtype=torch.long)
        self.data.x = self.data.x[:, reserved_idx]
        if "PPI" in disturb_dict["add"]:
            ppi_feat = get_ppi_mat(reduce=True)
            self.data.x = torch.cat([self.data.x, torch.tensor(ppi_feat, dtype=torch.float)], dim=1)

    def network_disturb(self, drop_rate=0.0, random_seed=42):
        if not (0 <= drop_rate < 1):
            raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
        num_edges = self.data.edge_attr.shape[0]
        rng = np.random.default_rng(random_seed)

        keep_ratio = 1 - drop_rate
        sample_size = int(num_edges * keep_ratio)

        if drop_rate > 0 and num_edges > 0:
            sample_idx = rng.choice(np.arange(num_edges), size=sample_size, replace=False)

            self.data.edge_index = self.data.edge_index[:, sample_idx]
            self.data.edge_attr = self.data.edge_attr[sample_idx]
        return self

    def update_hic(self, configs):
        hic_feat = get_hic_mat(
            data_dir=configs["data_dir"],
            drop_rate=configs["hic_drop_rate"],
            reduce=configs["hic_reduce"],
            reduce_dim=configs["hic_reduce_dim"],
            resolution=configs["resolution"],
            type=configs["hic_type"],
            norm=configs["hic_norm"],
        )
        feature_dict = self.get_feature_dict()
        self.data.x = self.data.x[:, : feature_dict["Hi-C"][0]]
        self.data.x = torch.cat([self.data.x, torch.tensor(hic_feat, dtype=torch.float)], dim=1)

    def perturb_features(self, nodes, perturbs):
        indices_x = []
        indices_y = []
        values = []
        node_idxs = get_node_idx(nodes)
        feature_idx = self.get_feature_dict()
        for node_idx in node_idxs:
            for feature, value in perturbs.items():
                indices_x.append(node_idx)
                indices_y.append(feature_idx[feature][0])
                values.append(value)
        indices = (torch.LongTensor(indices_x), torch.LongTensor(indices_y))
        values = torch.Tensor(values)
        self.data.x[indices] = values

    def __repr__(self):
        return "{}()".format(self.__class__.__name__)


def create_cv_dataset(train_idx_list, valid_idx_list, test_idx, hic_data=None, ppi_data=None):
    data = [hic_data, ppi_data] if hic_data and ppi_data else hic_data or ppi_data
    num_nodes = ppi_data.num_nodes if ppi_data else hic_data.num_nodes
    num_folds = len(train_idx_list)

    train_mask = np.zeros((num_nodes, num_folds), dtype=bool)
    valid_mask = np.zeros((num_nodes, num_folds), dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    for i in range(num_folds):
        train_mask[train_idx_list[i], i] = True
        valid_mask[valid_idx_list[i], i] = True
    test_mask[test_idx] = True

    if isinstance(data, list):
        data[0].train_mask = data[1].train_mask = torch.tensor(train_mask, dtype=torch.bool)
        data[0].valid_mask = data[1].valid_mask = torch.tensor(valid_mask, dtype=torch.bool)
        data[0].test_mask = data[1].test_mask = torch.tensor(test_mask, dtype=torch.bool)
        data[0].unlabeled_mask = data[1].unlabeled_mask = ~torch.logical_or(
            data[0].train_mask[:, 0], torch.logical_or(data[0].valid_mask[:, 0], data[0].test_mask)
        )
        cv_dataset = dict(hic=CancerDataset(data=data[0]), ppi=CancerDataset(data=data[1]))

    else:
        data.train_mask = torch.tensor(train_mask, dtype=torch.bool)
        data.valid_mask = torch.tensor(valid_mask, dtype=torch.bool)
        data.test_mask = torch.tensor(test_mask, dtype=torch.bool)

        data.unlabeled_mask = ~torch.logical_or(
            data.train_mask[:, 0], torch.logical_or(data.valid_mask[:, 0], data.test_mask)
        )
        cv_dataset = CancerDataset(data=data)
    return cv_dataset


def post_process(dataset, configs, disturb_list=None):
    def hic_needed_update(configs):
        needed = (
            configs["hic_drop_rate"] != 0.0
            or configs["hic_reduce"] != "svd"
            or configs["hic_reduce_dim"] != 5
            or configs["resolution"] != "10KB"
            or configs["hic_type"] != "ice"
        )
        return needed and (configs["hic_reduce"] != False)

    random_seed = configs["random_seed"]
    if isinstance(dataset, CancerDataset):
        if configs["ppi_drop_rate"]:
            print("Dropping PPI edges ......")
            dataset.network_disturb(configs["ppi_drop_rate"], random_seed)
        if hic_needed_update(configs):
            print("Updating Hi-C for experimental need ......")
            dataset.update_hic(configs)
        if disturb_list is not None:
            dataset.feature_disturb(disturb_list, random_seed)


def get_data(configs, disturb_list=None, stable=True):
    """Build the two graphs or read the cached graphs and their existing split masks."""
    cv_folds = configs["cv_folds"]
    data_dir = configs["data_dir"]
    hic = configs["hic"]
    hic_drop_rate = configs["hic_drop_rate"]
    hic_norm = configs["hic_norm"]
    hic_reduce = (
        configs["hic_reduce"] if configs["graph"] not in ["dual", "plusc", "onlyc"] else False
    )
    hic_reduce_dim = configs["hic_reduce_dim"]
    hic_type = configs["hic_type"]
    load_data = configs["load_data"]
    ppi = configs["ppi"]

    if ppi != "CPDB":
        stable = False
    ppi_drop_rate = configs["ppi_drop_rate"]
    random_seed = configs["random_seed"]
    resolution = configs["resolution"]

    if disturb_list is None:
        disturb_list = {
            "add": [],
            "remove": [],
            "random": [],
        }
    else:
        for key in ["add", "remove", "random"]:
            if key not in disturb_list:
                disturb_list[key] = []

    cell_line = get_cell_line(data_dir)

    pan = cell_line[1:] if configs["pan"] else False

    def get_dataset_dir(stable):
        if hic_reduce:
            print("-----")
            if configs["reverse"]:
                dataset_suffix = f"_{ppi}_dataset_r_final" if stable else f"_{ppi}_dataset_r"
            else:
                dataset_suffix = f"_{ppi}_dataset_final" if stable else f"_{ppi}_dataset"

        else:
            dataset_suffix = "_dataset_" + configs["graph"]

        if configs["joint"]:
            dataset_suffix += "_joint"

        dataset_dir = os.path.join(data_dir, cell_line[1:] + dataset_suffix + ".pkl")

        return dataset_dir

    print(f"load_data = {load_data}")

    if load_data:
        dataset_dir = get_dataset_dir(stable)
        print(f"Loading dataset from: {dataset_dir} ......")
        with open(dataset_dir, "rb") as f:
            cv_dataset = pickle.load(f)
        if not hic:
            disturb_list["remove"].append("Hi-C")

        post_process(cv_dataset, configs, disturb_list)

        return cv_dataset

    hic_mat = (
        get_hic_mat(
            data_dir=data_dir,
            drop_rate=hic_drop_rate,
            reduce=hic_reduce,
            reduce_dim=hic_reduce_dim,
            resolution=resolution,
            type=hic_type,
            norm=hic_norm,
        )
        if hic
        else None
    )

    ppi_mat = (
        get_ppi_mat(ppi, drop_rate=ppi_drop_rate, from_list=False, random_seed=random_seed, pan=pan)
        if ppi
        else None
    )

    node_mat, pos = get_node_feat(hic_feat=hic_mat if hic_reduce else None, data_dir=data_dir)

    if configs["joint"]:
        zero_rows = np.all(ppi_mat == 0, axis=1)
        zero_cols = np.all(ppi_mat == 0, axis=0)
        non_zero_rows = ~zero_rows
        non_zero_cols = ~zero_cols
        non_zero_idx = np.where(non_zero_rows)[0]
        ppi_mat = ppi_mat[non_zero_rows][:, non_zero_cols]
        node_mat = node_mat[non_zero_rows]
        pos = np.arange(len(non_zero_idx))

    node_lab, labeled_idx = get_label(
        data_dir, reverse=configs["reverse"], slice=non_zero_idx if configs["joint"] else None
    )

    labeled_lab = [node_lab[i][1] for i in labeled_idx]

    train_idx_list, valid_idx_list = [], []

    random1 = random_seed
    train_valid_idx, test_idx, train_valid_lab, test_lab = train_test_split(
        labeled_idx, labeled_lab, test_size=0.25, stratify=labeled_lab, random_state=random1
    )

    random2 = random_seed
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random2)

    for train_labeled_idx, valid_labeled_idx in skf.split(train_valid_idx, train_valid_lab):
        valid_idx_list.append([train_valid_idx[i] for i in valid_labeled_idx])
        train_idx_list.append([train_valid_idx[i] for i in train_labeled_idx])

    if configs["graph"] != "plusc":
        hic_data = (
            build_pyg_data(node_mat, node_lab, hic_mat, pos)
            if configs["graph"] == "dual" or configs["graph"] == "onlyc"
            else None
        )

        ppi_data = build_pyg_data(node_mat, node_lab, ppi_mat, pos) if ppi else None

    else:
        mat = minmax(hic_mat + ppi_mat, -1)
        hic_data = None
        ppi_data = build_pyg_data(node_mat, node_lab, mat, pos)

    cv_dataset = create_cv_dataset(
        train_idx_list.copy(), valid_idx_list.copy(), test_idx.copy(), hic_data, ppi_data
    )

    print(cv_dataset)

    dataset_dir = get_dataset_dir(stable=False)
    print(f"Finished! Saving dataset to {dataset_dir} ......")

    with open(dataset_dir, "wb") as f:
        pickle.dump(cv_dataset, f)

    post_process(cv_dataset, configs, disturb_list)
    return cv_dataset


if __name__ == "__main__":
    configs = config_load.get()
    args = arg_parse()
    configs["load_data"] = False
    configs["joint"] = args.joint

    if args.reverse:
        configs["reverse"] = True

    if args.patient:
        for patient in args.patient:
            configs["data_dir"] = f"data/AML_Matrix/{patient}"
            data = get_data(configs)
        sys.exit()

    if args.pan:
        configs["data_dir"] = f"data/{args.pan}"
        configs["cv_folds"] = 5
        configs["hic"] = False
        configs["pan"] = True
        configs["random_seed"] = 41

    data = get_data(configs)
