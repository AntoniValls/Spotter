from pathlib import Path
import numpy as np


def filter_results(res: dict, threshold_dict: dict, verbose: bool = True):

    ok            = res['ok']
    pred_lat      = res.get("lat", float("nan"))
    pred_lon      = res.get("lon", float("nan"))
    error_d       = res.get("error_d", float("nan"))
    reason        = res.get("reason", "unknown")
    conf          = res.get("confidence_score", 0)
    inliers       = res.get("inliers", 0)
    rmse          = res.get("reproj_rmse_px", 0)
    ref_file      = res.get("reference_file", "?")
    ref_matches   = res.get("reference_matches", 0)
    total_matches = res.get("matches", 0)

    if verbose:
        print(f"  raw result : ok={ok}  error={error_d:.1f}m  "
              f"conf={conf:.3f}  inliers={inliers}  rmse={rmse:.2f}px")
        print(f"  prediction : ({pred_lat:.5f},{pred_lon:.5f})  jump={threshold_dict['jump']:.1f}m")
        print(f"  best_ref   : {Path(ref_file).name}  ref_matches={ref_matches}  total_matches={total_matches}")

    if not ok:
        return False, f"Engine rejected: {reason}"

    jump = threshold_dict['jump']
    if jump > threshold_dict['jump_threshold']:
        return False, f"Implausible jump ({jump:.1f}m > jump_threshold={threshold_dict['jump_threshold']:.1f}m)"

    # conf_score = rmse / inliers² — lower is better.
    # Data shows clean separation: good matches avg 0.030, false-locks all ≥ 0.099.
    max_conf = threshold_dict.get('max_conf', 0.12)
    if conf > max_conf:
        return False, f"Weak match (conf={conf:.3f} > {max_conf:.2f})"

    return True, f"Error_d={error_d:.1f}m"
