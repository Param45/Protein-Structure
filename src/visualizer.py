
import sys
import os
from typing import List
import logging
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.feature_extractor import ProteinFeatures
from src.graph_builder import ProteinGraph

logger = logging.getLogger(__name__)

def plot_distance_matrix(graph: ProteinGraph, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    N = graph.n_nodes

    ca_norm = graph.node_features[:, 16:19].astype(np.float64)
    ca_coords = ca_norm + graph.centroid

    diff = ca_coords[:, np.newaxis, :] - ca_coords[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(dist_matrix, cmap='viridis', origin='upper')
    cbar = plt.colorbar(im, ax=ax, label='Distance (A)')

    ax.set_xlabel('Residue Index')
    ax.set_ylabel('Residue Index')
    ax.set_title(f'Pairwise CA Distance Matrix - {graph.pdb_id}')

    ss_colors = {'H': 'red', 'E': 'blue', 'C': 'gray'}
    for i in range(N):
        ss_h = float(graph.node_features[i, 12])
        ss_e = float(graph.node_features[i, 13])
        if ss_h > 0.5:
            ss = 'H'
        elif ss_e > 0.5:
            ss = 'E'
        else:
            ss = 'C'
        color = ss_colors[ss]

        ax.plot([i, i], [-0.5, 0], color=color, linewidth=2, clip_on=False)
        ax.plot([-0.5, 0], [i, i], color=color, linewidth=2, clip_on=False)

    plt.tight_layout()
    path = os.path.join(output_dir, f'{graph.pdb_id.lower()}_distance_matrix.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved distance matrix plot to {path}")
    return path

def plot_ss_distribution(features: ProteinFeatures, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    labels = ['Helix (H)', 'Sheet (E)', 'Coil (C)']
    values = [
        features.ss_distribution.get('H', 0.0),
        features.ss_distribution.get('E', 0.0),
        features.ss_distribution.get('C', 0.0),
    ]
    colors = ['#E74C3C', '#3498DB', '#95A5A6']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.8)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.1%}', ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Fraction')
    ax.set_title(f'Secondary Structure Distribution - {features.pdb_id}')
    ax.set_ylim(0, max(values) * 1.2 + 0.05)

    plt.tight_layout()
    path = os.path.join(output_dir, f'{features.pdb_id.lower()}_ss_distribution.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved SS distribution plot to {path}")
    return path

def plot_ramachandran(features: ProteinFeatures, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 8))

    rect_helix = Rectangle((-80, -60), 40, 40,
                           linewidth=1, edgecolor='red', facecolor='red',
                           alpha=0.1, label='Helix region')
    ax.add_patch(rect_helix)

    rect_beta1 = Rectangle((-160, 100), 100, 80,
                           linewidth=1, edgecolor='blue', facecolor='blue',
                           alpha=0.1, label='Sheet region')
    ax.add_patch(rect_beta1)

    rect_beta2 = Rectangle((-160, -180), 100, 30,
                           linewidth=1, edgecolor='blue', facecolor='blue',
                           alpha=0.1)
    ax.add_patch(rect_beta2)

    ss_colors = {'H': '#E74C3C', 'E': '#3498DB', 'C': '#95A5A6'}
    ss_labels_plotted = set()

    for res in features.residues:
        if math.isnan(res.phi) or math.isnan(res.psi):
            continue
        color = ss_colors.get(res.ss_label, '#95A5A6')
        label = None
        if res.ss_label not in ss_labels_plotted:
            label_map = {'H': 'Helix', 'E': 'Sheet', 'C': 'Coil'}
            label = label_map.get(res.ss_label, 'Coil')
            ss_labels_plotted.add(res.ss_label)
        ax.scatter(res.phi, res.psi, c=color, s=15, alpha=0.7,
                   edgecolors='none', label=label)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xlabel('Phi (degrees)')
    ax.set_ylabel('Psi (degrees)')
    ax.set_title(f'Ramachandran Plot - {features.pdb_id}')
    ax.axhline(y=0, color='gray', linewidth=0.5, linestyle='--')
    ax.axvline(x=0, color='gray', linewidth=0.5, linestyle='--')
    ax.set_aspect('equal')
    ax.legend(loc='upper right')

    plt.tight_layout()
    path = os.path.join(output_dir, f'{features.pdb_id.lower()}_ramachandran.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved Ramachandran plot to {path}")
    return path

def plot_contact_graph(graph: ProteinGraph, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    N = graph.n_nodes
    G = nx.Graph()
    G.add_nodes_from(range(N))

    edge_styles = {
        0: {'color': '#BDC3C7', 'width': 0.5, 'label': 'Sequential'},
        1: {'color': '#3498DB', 'width': 0.8, 'label': 'Spatial'},
        2: {'color': '#2ECC71', 'width': 1.0, 'label': 'H-bond'},
        3: {'color': '#E67E22', 'width': 1.0, 'label': 'Hydrophobic'},
    }

    large_protein = N > 100

    edge_collections = {t: [] for t in range(4)}
    E = graph.edge_index.shape[1] if graph.edge_index.ndim == 2 else 0

    for e_idx in range(E):
        src = int(graph.edge_index[0, e_idx])
        tgt = int(graph.edge_index[1, e_idx])
        if src >= tgt:
            continue
        edge_type = int(round(float(graph.edge_features[e_idx, 0]) * 3.0))
        edge_type = min(max(edge_type, 0), 3)

        if large_protein and edge_type == 0:
            continue
        edge_collections[edge_type].append((src, tgt))
        G.add_edge(src, tgt)

    fig, ax = plt.subplots(figsize=(12, 10))

    pos = nx.spring_layout(G, seed=42, k=2.0 / max(np.sqrt(N), 1), iterations=50)

    node_colors = []
    node_sizes = []
    for i in range(N):
        ss_h = float(graph.node_features[i, 12])
        ss_e = float(graph.node_features[i, 13])
        if ss_h > 0.5:
            node_colors.append('#E74C3C')
        elif ss_e > 0.5:
            node_colors.append('#3498DB')
        else:
            node_colors.append('#95A5A6')

        density = float(graph.node_features[i, 15])
        node_sizes.append(max(20, 200 * density))

    legend_handles = []
    for t in range(4):
        if edge_collections[t]:
            style = edge_styles[t]
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_collections[t],
                edge_color=style['color'], width=style['width'],
                alpha=0.6, ax=ax
            )
            legend_handles.append(
                plt.Line2D([0], [0], color=style['color'],
                           linewidth=style['width'] * 2,
                           label=f"{style['label']} ({len(edge_collections[t])})")
            )

    nx.draw_networkx_nodes(
        G, pos, node_color=node_colors, node_size=node_sizes,
        alpha=0.8, ax=ax, edgecolors='black', linewidths=0.3
    )

    ax.legend(handles=legend_handles, loc='upper left', fontsize=9)
    ax.set_title(f'Residue Contact Graph - {graph.pdb_id}')
    ax.axis('off')

    plt.tight_layout()
    path = os.path.join(output_dir, f'{graph.pdb_id.lower()}_contact_graph.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved contact graph plot to {path}")
    return path

def plot_3d_backbone(features: ProteinFeatures, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ss_colors_map = {'H': '#E74C3C', 'E': '#3498DB', 'C': '#95A5A6'}

    for chain_id in features.chain_ids:
        start, end = features.chain_boundaries[chain_id]
        chain_residues = features.residues[start:end]

        xs = [r.ca_coords[0] for r in chain_residues]
        ys = [r.ca_coords[1] for r in chain_residues]
        zs = [r.ca_coords[2] for r in chain_residues]

        ax.plot(xs, ys, zs, color='gray', alpha=0.4, linewidth=0.8)

        for r in chain_residues:
            color = ss_colors_map.get(r.ss_label, '#95A5A6')
            ax.scatter(r.ca_coords[0], r.ca_coords[1], r.ca_coords[2],
                       c=color, s=15, alpha=0.8, edgecolors='none')

    for label, color in [('Helix', '#E74C3C'), ('Sheet', '#3498DB'), ('Coil', '#95A5A6')]:
        ax.scatter([], [], [], c=color, s=40, label=label)
    ax.legend(loc='upper left')

    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel("Z (Å)", labelpad=12)
    ax.set_title(f'3D Backbone Trace - {features.pdb_id}')

    fig.subplots_adjust(right=0.88)
    path = os.path.join(output_dir, f'{features.pdb_id.lower()}_3d_backbone.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved 3D backbone plot to {path}")
    return path

def generate_all_visualizations(
    features: ProteinFeatures, graph: ProteinGraph, output_dir: str
) -> List[str]:
    paths = []
    paths.append(plot_distance_matrix(graph, output_dir))
    paths.append(plot_ss_distribution(features, output_dir))
    paths.append(plot_ramachandran(features, output_dir))
    paths.append(plot_contact_graph(graph, output_dir))
    paths.append(plot_3d_backbone(features, output_dir))
    logger.info(f"Generated all 5 visualizations in {output_dir}")
    return paths
