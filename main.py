import sys
import os
import argparse
import logging
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Bio.PDB import PDBParser as BioPDBParser

from src.parser import parse_pdb
from src.feature_extractor import extract_features
from src.graph_builder import build_graph
from src.encoder import encode, save_encoded, load_encoded
from src.decoder import decode
from src.validator import validate, print_validation_report
from src.visualizer import generate_all_visualizations


def main():
    parser = argparse.ArgumentParser(
        description='SE(3)-Invariant Hierarchical Protein Graph Pipeline'
    )
    parser.add_argument('--pdb_path', type=str, default='data/7rfw.pdb',
                        help='Path to a local PDB file (default: data/7rfw.pdb)')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory (default: outputs)')
    parser.add_argument('--skip_viz', action='store_true',
                        help='Skip visualization generation')
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger('main')

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()
    logger.info("Starting protein pipeline...")

    pdb_path = args.pdb_path
    if not os.path.exists(pdb_path):
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")
    raw = parse_pdb(pdb_path)

    pdb_id = raw.pdb_id
    logger.info(f"Loaded PDB: {pdb_id}")

    bio_parser = BioPDBParser(QUIET=True)
    structure = bio_parser.get_structure(pdb_id, pdb_path)

    logger.info("Extracting features...")
    features = extract_features(raw, pdb_path, structure)
    logger.info(f"  Residues: {features.n_residues}, Chains: {features.n_chains}")
    logger.info(f"  Rg: {features.radius_of_gyration:.2f} A")

    logger.info("Building graph...")
    graph = build_graph(features)

    n_edges = graph.edge_index.shape[1] if graph.edge_index.ndim == 2 else 0
    edge_types = (graph.edge_features[:, 0] * 3.0).astype(int) if n_edges > 0 else []
    edge_counts = {t: int((edge_types == t).sum()) for t in range(4)} if n_edges > 0 else {t: 0 for t in range(4)}

    logger.info(f"  Nodes: {graph.n_nodes}, Edges: {n_edges}")
    logger.info(f"  Edge counts: seq={edge_counts[0]}, sp={edge_counts[1]}, "
                f"hb={edge_counts[2]}, hy={edge_counts[3]}")
    logger.info(f"  SSE nodes: {graph.sse_graph_nodes.shape[0]}")

    logger.info("Encoding...")
    encoded = encode(graph)

    npz_path = save_encoded(encoded, args.output_dir)
    logger.info(f"  Saved to: {npz_path}")

    logger.info("Decoding (from memory)...")
    decoded = decode(encoded)

    logger.info("Validating memory encode-decode round-trip...")
    report = validate(features, graph, encoded, decoded)

    logger.info("Loading saved encoding from disk...")
    loaded_encoded = load_encoded(npz_path)
    
    logger.info("Decoding disk-loaded representation...")
    loaded_decoded = decode(loaded_encoded)
    
    logger.info("Validating disk-loaded encode-decode round-trip...")
    loaded_report = validate(features, graph, loaded_encoded, loaded_decoded)
    
    # Ensure both pass
    report.all_passed = report.all_passed and loaded_report.all_passed
    report.summary += f"\n\n========================================\nDisk-loaded Validation:\n========================================\n{loaded_report.summary}"

    print_validation_report(loaded_report)

    report_path = os.path.join(args.output_dir, f'{pdb_id.lower()}_validation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report.summary)
    logger.info(f"  Saved validation report to: {report_path}")

    viz_paths = []
    if not args.skip_viz:
        logger.info("Generating visualizations...")
        viz_paths = generate_all_visualizations(features, graph, args.output_dir)
        for p in viz_paths:
            logger.info(f"  Generated: {p}")
    else:
        logger.info("Skipping visualizations (--skip_viz)")

    csv_path = os.path.join(args.output_dir, f'{pdb_id.lower()}_physicochemical_summary.csv')
    decoded.physicochemical_summary.to_csv(csv_path, index=True)
    logger.info(f"  Saved physicochemical summary to: {csv_path}")

    elapsed = time.time() - start_time
    n_sse = graph.sse_graph_nodes.shape[0]

    validation_status = "ALL PASSED" if report.all_passed else "SOME FAILED"
    validation_mark = "OK" if report.all_passed else "!!"

    print()
    print("+==================================================+")
    print("|          Protein Pipeline - Run Summary           |")
    print("+==================================================+")
    print(f"| PDB ID        : {pdb_id:<33s}|")
    print(f"| Residues      : {features.n_residues:<33d}|")
    print(f"| Chains        : {features.n_chains:<33d}|")
    print(f"| Total Edges   : {n_edges} (seq:{edge_counts[0]}, sp:{edge_counts[1]}, hb:{edge_counts[2]}, hy:{edge_counts[3]})" +
          " " * max(0, 33 - len(f"{n_edges} (seq:{edge_counts[0]}, sp:{edge_counts[1]}, hb:{edge_counts[2]}, hy:{edge_counts[3]})")) + "|")
    print(f"| SSE Nodes     : {n_sse:<33d}|")
    print(f"| Encoded Shape : nodes({graph.n_nodes},{graph.node_features.shape[1]}) edges({n_edges},{graph.edge_features.shape[1]}) g({graph.global_features.shape[0]})" +
          " " * max(0, 15) + "|")
    print(f"| Rg            : {features.radius_of_gyration:.2f} A" +
          " " * max(0, 33 - len(f"{features.radius_of_gyration:.2f} A")) + "|")
    print(f"| Validation    : {validation_status} {validation_mark}" +
          " " * max(0, 33 - len(f"{validation_status} {validation_mark}")) + "|")
    print(f"| Time          : {elapsed:.1f}s" +
          " " * max(0, 33 - len(f"{elapsed:.1f}s")) + "|")
    print("+==================================================+")
    print()

    # List all output files
    print("Output files:")
    all_outputs = [npz_path, report_path, csv_path] + viz_paths
    json_path = npz_path.replace('_encoded.npz', '_residue_metadata.json')
    if os.path.exists(json_path):
        all_outputs.insert(1, json_path)
    for p in all_outputs:
        print(f"  {p}")

    return report.all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
